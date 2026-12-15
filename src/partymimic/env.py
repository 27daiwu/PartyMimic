"""Motion-tracking simulator on mjlab (MuJoCo-Warp).

The environment is a thin batched wrapper: it applies the joint setpoint, steps MuJoCo-Warp, labels
the transition with the analytic reward/termination of :mod:`partymimic.mdp`, and resets episodes to
reference-motion states drawn by return-based bin sampling (SuperMimic paper Appendix D.1). Domain randomization
(:mod:`partymimic.dr`) and the policy's sensing (:mod:`partymimic.sensing`) follow ``RobotSpec``.
"""

from __future__ import annotations

import torch
import mujoco_warp as mjwarp
import warp as wp
from mjlab.entity.data import EntityData
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.scene import Scene, SceneCfg
from mjlab.sim import MujocoCfg, Simulation, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from . import grip, terrain
from .dr import DomainRandomizer, XiLayout, raise_torsion_condim
from .mdp import MAX_STEP_REWARD, MDP, flatten_state
from .motion import CONTROL_DT, MotionLib
from .deploy_guard import g1_actuator_table, guard_step_from_vel   # V2.13 B-line (no-op when deploy_slew is None)
from .robot import RobotSpec
from .rotations import mat_to_quat, quat_to_mat, so3_exp
from .sensing import ObsPipeline


# A python scalar written through a tensor index (x[ids] = 0.0) is copied host-to-device from pageable memory, which
# synchronizes the stream: 13 of the 14 host syncs per training step came from the reset path.
# The same writes with a device-side 0-dim value do not synchronize and give identical values.
def _dev_scalar(t: torch.Tensor, v):
    return torch.full((), v, dtype=t.dtype, device=t.device)


def _clear_state(self, env_ids=None) -> None:  # mjlab EntityData.clear_state without host syncs
    if self.is_actuated:
        env_ids = self._resolve_env_ids(env_ids)
        for t in (self.joint_pos_target, self.joint_vel_target, self.joint_effort_target, self.tendon_len_target,
                  self.tendon_vel_target, self.tendon_effort_target, self.site_effort_target):  # fmt: skip
            t[env_ids] = _dev_scalar(t, 0.0)


def _sim_reset(self, env_ids=None) -> None:  # mjlab Simulation.reset without host syncs
    with wp.ScopedDevice(self.wp_device):
        if env_ids is None:
            self._reset_mask.fill_(True)
        else:
            self._reset_mask.fill_(False)
            self._reset_mask[env_ids] = _dev_scalar(self._reset_mask._tensor, True)
        if self.use_cuda_graph and self.reset_graph is not None:
            wp.capture_launch(self.reset_graph)
        else:
            mjwarp.reset_data(self.wp_model, self.wp_data, reset=self._reset_mask_wp)


EntityData.clear_state, Simulation.reset = _clear_state, _sim_reset

DECIMATION = 4  # 4 physics substeps of 5 ms per 50 Hz control step
PHYSICS_DT = CONTROL_DT / DECIMATION


def make_scene_cfg(robot: RobotSpec, num_envs: int) -> SceneCfg:
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": robot.robot_cfg()},
        spec_fn=terrain.add_to_spec if terrain.enabled else None,
    )


def make_sim(robot: RobotSpec, jacobian: str | None = None) -> SimulationCfg:
    # Torsional friction only acts on contacts with condim >= 4, so dr.raise_torsion_condim() raises the condim of the
    # torsion geoms on the compiled model *before* it is put on the device (see its docstring: MuJoCo-Warp sizes the
    # constraint rows for the condim at put_model time, and raising it afterwards silently ran condim-4 contacts with a
    # condim-3 budget - NaN with the sparse Jacobian, non-reproducible dynamics with the dense one).  With the condim
    # raised in time, both Jacobians agree with MuJoCo's CPU reference (V2.15 scripted yaw test: same yaw to 4 decimals,
    # same nefc 112/168), so torsion runs keep the default Jacobian; `jacobian` overrides it (the zero-shot A/B uses
    # "dense" for a dense-without-torsion control).
    # The budget is doubled for torsion runs: a condim-4 contact takes 2*(4-1) = 6 pyramid rows instead of 4, and
    # constraints beyond njmax are dropped (standing G1 already needs 168 of the 500 default rows).
    torsion = getattr(getattr(robot, "dr", None), "torsion_range", None) is not None
    return SimulationCfg(
        njmax=robot.njmax * 2 if torsion else robot.njmax,
        nconmax=robot.nconmax,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="pyramidal",
            jacobian=jacobian or "auto",
            solver="newton",
            iterations=100,
            ls_iterations=50,
            tolerance=1e-6,
            ccd_iterations=35,
        ),
    )


def _bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    """_bin_ema over the samples with weight wt = 1 (the others weight 0): fixed size, no host-side selection."""
    sums = torch.zeros_like(stat).index_add_(0, bins, torch.where(wt > 0, x, 0.0))  # NaN * 0 would still be NaN
    cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def _bin_ema(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, old: float) -> torch.Tensor:
    """EMA update of per-bin statistics with possibly repeated bin indices: the samples of a bin are averaged, then
    one EMA step is taken for every bin that received at least one sample (no host sync)."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x)
    cnt = torch.zeros_like(stat).index_add_(0, bins, torch.ones_like(x))
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


class TrackingSim:
    """Batched motion-tracking simulator for the robot of ``robot``."""

    v19_soft_sat = None  # V1.9 (B2): callable target -> soft-saturated target (set by train.py --v19_soft_sat_margin); None = off
    pa = None  # V2.8 (T1): partymimic.phase_tables.PhaseAware (train.py sets it with --pa_sample); None = the V2.7 reset sampling / reset noise bit for bit

    def __init__(self, sim_cfg: SimulationCfg, num_envs: int, robot: RobotSpec, motion: MotionLib, mdp: MDP,
                 device: str, gamma: float = 0.99, eval_mode: bool = False, max_episode_steps: int = 500,
                 reset_noise: bool = True, randomize: bool | None = None, fail_reset: float = 0.0, div_k: int = 0,
                 div_tau: float = 0.5):  # fmt: skip
        """``randomize`` (default: not eval_mode) switches domain randomization, observation noise and
        delay, and pushes; ``eval_mode`` switches evaluation bookkeeping (no auto-reset, episode starts
        exactly on the reference)."""
        self.device = device
        self.scene = Scene(make_scene_cfg(robot, num_envs), device=device)
        model = self.scene.compile()
        raise_torsion_condim(model, robot)  # V2.15: the condim of the torsion geoms has to be raised before put_model
        self.sim = Simulation(num_envs=num_envs, cfg=sim_cfg, model=model, device=device)
        self.scene.initialize(mj_model=self.sim.mj_model, model=self.sim.model, data=self.sim.data)
        self.robot = self.scene["robot"]
        assert list(self.robot.joint_names) == list(robot.joint_names), self.robot.joint_names
        self.N = num_envs
        self.J = robot.num_joints
        self.spec = robot
        self.motion, self.mdp, self.gamma = motion, mdp, gamma
        self.eval_mode = eval_mode
        self.randomize = (not eval_mode) if randomize is None else randomize
        self.max_episode_steps = max_episode_steps if not eval_mode else 10**9
        self.reset_noise = reset_noise and not eval_mode
        dev = self.device
        self.default_q = self.robot.data.default_joint_pos[0].clone()
        self.alpha = torch.tensor(robot.action_scale_list(), device=dev)
        # P4: per-env command delay (physics substeps, set by DomainRandomizer.startup) and the previous control step's target
        self.cmd_delay = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.prev_target = self.default_q.unsqueeze(0).repeat(self.N, 1).clone()
        self.lag_lo = self.lag_hi = 0  # upstream --act_lag (lo, hi): random command delay, off by default; see set_act_lag
        # V2.13 B-line: deployment guard replication (None = off, nothing below runs)
        self.deploy_slew = robot.dr.deploy_slew
        if self.deploy_slew is not None:
            kp, kd, eff, vel = g1_actuator_table(robot.joint_names)
            self._g_kp = torch.tensor(kp, device=dev, dtype=torch.float32)
            self._g_kd = torch.tensor(kd, device=dev, dtype=torch.float32)
            self._g_eff = torch.tensor(eff, device=dev, dtype=torch.float32)
            self._g_vel = torch.tensor(vel, device=dev, dtype=torch.float32)
            # guard.cpp:286 -- the slew seed is the MEASURED q on taking control; refreshed at every reset
            self.prev_guard_target = self.default_q.unsqueeze(0).repeat(self.N, 1).clone()

        # ---- sim context xi (layout in partymimic.dr; paper setup: friction, joint offsets, com offset) ----
        self.layout = XiLayout(robot, dev)
        assert self.layout.dim == mdp.xi_dim, (self.layout.dim, mdp.xi_dim)
        self.xi = torch.zeros(self.N, self.layout.dim, device=dev)
        if terrain.enabled:  # per-world box sizes; the boxes share the ground's friction (the robot's is the pair's)
            mj = self.sim.mj_model
            self.terrain_geom = torch.tensor([mj.geom(f"terrain{i}").id for i in range(terrain.BOXES)], device=dev)
            self.terrain_mocap = torch.tensor([int(mj.body_mocapid[mj.body(f"terrain{i}").id]) for i in range(terrain.BOXES)],
                                              device=dev)
            self.sim.expand_model_fields(("geom_aabb", "geom_rbound", "geom_size"))
        self.randomizer = DomainRandomizer(robot, self.layout, self, eval_mode=not self.randomize)
        if terrain.enabled:
            self.randomizer.ground_geoms = torch.cat((self.randomizer.ground_geoms, self.terrain_geom))
        self.randomizer.startup(self.xi)
        self.grip = None
        if grip.enabled:
            wb = [kin_name for kin_name in robot.tracked_bodies if "_wrist_" in kin_name]
            wb = [next(n for n in wb if n.startswith(s)) for s in ("left", "right")]
            self.grip = grip.GripSim(self, wb, grip.capsule_offsets(robot.mjcf_path, wb), train=self.randomize)

        # ---- sensing (stateful signal chain only if the robot defines one) ----
        self.pipe = ObsPipeline(robot, mdp, self.layout, dev, PHYSICS_DT)
        self.obs_fresh = torch.ones(self.N, dtype=torch.bool, device=dev)
        self._obs = self._obs_state = None
        if robot.sensing.imu is not None:
            m = self.sim.mj_model
            adr = lambda name: int(m.sensor_adr[m.sensor(f"robot/{name}").id])  # noqa: E731
            self._gyro_adr, self._accel_adr = adr(robot.sensing.imu.gyro_sensor), adr(robot.sensing.imu.accel_sensor)
        self.push_timer = torch.zeros(self.N, device=dev)
        self.push_enabled = robot.dr.push_interval_s is not None and self.randomize
        if self.push_enabled:
            self.push_timer.uniform_(*robot.dr.push_interval_s)

        # ---- episode bookkeeping ----
        self.f = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_step = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.a_prev = torch.zeros(self.N, self.J, device=dev)
        self.start_bin = torch.zeros(self.N, dtype=torch.long, device=dev)
        self.ep_disc_ret = torch.zeros(self.N, device=dev)
        self.ep_ret = torch.zeros(self.N, device=dev)
        self.G_max = MAX_STEP_REWARD / (1 - gamma)
        self.bin_G = torch.full((motion.num_bins,), 0.0, device=dev)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=dev)
        # InstantTrack: share of resets sent one bin before recent failure points (per-bin termination rate)
        self.fail_reset = fail_reset
        # train.py --reset_alloc lp: an alloc.Allocator's share (alloc_lambda) is mixed into the reset distribution; with
        # alloc set but alloc_lambda 0 it only records the reset shares (--start_alloc)
        self.alloc, self.alloc_lambda = None, 0.0
        self.alloc_last = False  # True: the adaptive share is mixed in last (over the release distribution + failures)
        # per-bin statistics average the episodes of a bin that end in the same step first (as supermimic_vibed's
        # update_bin_returns; index_put_ with duplicate indices would keep an arbitrary one)
        self.bin_fail = torch.zeros(motion.num_bins, device=dev)
        # --div_k: the uniform share of the reset distribution by motion diversity instead of duration: k-means
        # clusters of the bins' motion features, cluster mass ~ (bins in the cluster)^div_tau, uniform inside
        self.div_p = None
        if div_k > 0:
            lab = motion.bin_clusters(div_k)
            n_c = torch.bincount(lab, minlength=div_k).float()
            mass = torch.where(n_c > 0, n_c.clamp(min=1) ** div_tau, torch.zeros_like(n_c))
            self.div_p = (mass / mass.sum())[lab] / n_c[lab]
        prev = torch.arange(motion.num_bins, device=dev) - 1
        self.bin_prev = torch.where((prev >= 0) & (motion.bin_clip[prev.clamp(min=0)] == motion.bin_clip), prev, prev + 1)
        self.done_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.failed_eval = torch.zeros(self.N, dtype=torch.bool, device=dev)
        self.reset(torch.arange(self.N, device=dev))

    @property
    def num_envs(self) -> int:
        return self.N

    # ------------------------------------------------------------------ state
    def state(self):
        # root state from the free joint (qpos/qvel are current after a step; derived xpos lag a substep)
        idx = self.robot.indexing
        root_q = self.sim.data.qpos[:, idx.free_joint_q_adr]
        root_v = self.sim.data.qvel[:, idx.free_joint_v_adr]
        p = root_q[:, :3] - self.scene.env_origins
        R = quat_to_mat(root_q[:, 3:7])  # MuJoCo uses wxyz
        # free joint velocity: world-frame linear velocity of the root origin, angular velocity in the root frame
        w = (R @ root_v[:, 3:6].unsqueeze(-1)).squeeze(-1)
        d = self.robot.data
        return (p, R, root_v[:, :3].clone(), w, d.joint_pos.clone(), d.joint_vel.clone())

    # ------------------------------------------------------------------ reset
    def sample_frames(self, n: int, gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``gate`` (reset_masked): a 0-dim bool; the running average bin_w_avg only advances where it is true (the
        eager reset samples only when an episode ended)."""
        m = self.motion
        pa = self.pa if (self.pa is not None and self.pa.cfg.sample) else None
        if pa is None:
            soft = torch.softmax(-25.0 * self.bin_G / self.G_max, 0)
        else:  # V2.8 --pa_sample: lower temperature and a cap on one bin's share (short clips: the winner took 93.5% of the softmax mass)
            soft = pa.cap_softmax(torch.softmax(-pa.cfg.soft_temp * self.bin_G / self.G_max, 0))
        if gate is None:
            self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        else:
            self.bin_w_avg.copy_(torch.where(gate, self.bin_w_avg * 0.999 + 0.001 * soft, self.bin_w_avg))
        floor = 1.0 / m.num_bins if self.div_p is None else self.div_p
        if self.alloc is not None and self.alloc_lambda > 0 and not self.alloc_last:
            probs = (1 - self.alloc_lambda) * floor + self.alloc_lambda * self.alloc.bin_probs()
        else:
            probs = 0.5 * floor + 0.4 * soft + 0.1 * self.bin_w_avg / self.bin_w_avg.sum()
        if pa is not None:  # bins made of padded hold frames carry less mass, bins with take-off / landing windows more (mean frame weight of the bin)
            probs = probs * pa.bin_scale
            probs = probs / probs.sum()
        if self.fail_reset > 0:
            fail = torch.zeros_like(self.bin_fail).index_add_(0, self.bin_prev, self.bin_fail)
            fail = fail / fail.sum().clamp(min=1e-6)
            probs = (1 - self.fail_reset) * probs + self.fail_reset * torch.where(fail.sum() > 0, fail, probs)
        if self.alloc is not None and self.alloc_lambda > 0 and self.alloc_last:
            probs = (1 - self.alloc_lambda) * probs + self.alloc_lambda * self.alloc.bin_probs()
        if self.alloc is not None:
            self.alloc.record_mixed(probs)
        bins = torch.multinomial(probs, n, replacement=True)
        start = m.bin_start[bins]
        clip_end = m.clip_end[m.bin_clip[bins]]
        if pa is not None:  # frame inside the bin ~ frame weight (hold frames down, the windows before take-off / landing up)
            return pa.draw_frames(bins, n, clip_end), bins
        end = torch.minimum(start + 50, clip_end)  # keep >= 1 step before the clip end
        f = start + (torch.rand(n, device=self.device) * (end - start).float()).long()
        # a clip's last bin can hold only its last frame (start == clip_end)
        return torch.minimum(f, clip_end - 1), bins

    def _noise_scale(self, frames: torch.Tensor):
        """V2.8 --pa_sample: factor on the rotation / velocity reset noise inside the take-off / flight / landing windows. The reset always writes the REFERENCE root linear and
        angular velocity and joint velocities (ref_state), so an airborne reset carries the reference momentum; the noise around it shrinks (reset_noise_scale) instead of
        being forbidden. Identity when the option is off."""
        if self.pa is None or not self.pa.cfg.sample:
            return lambda x: x
        s = self.pa.noise_scale[frames].unsqueeze(-1)
        return lambda x: x * s

    def _oem_start(self, q: torch.Tensor, frames: torch.Tensor):
        """P4: with probability dr.reset_oem_prob an episode starting in the first dr.reset_oem_frames frames of its clip starts from a
        factory-WalkRun standing joint pose (random member of dr.reset_oem_poses + noise) while the reference is still the SSB start."""
        c = self.spec.dr
        if c.reset_oem_prob <= 0 or not c.reset_oem_poses or not self.reset_noise:
            return q, torch.zeros(q.shape[0], dtype=torch.bool, device=self.device)
        if getattr(self, '_oem_poses', None) is None:  # built on the first (eager) reset: no host->device copy inside a graph capture
            self._oem_poses = torch.tensor(c.reset_oem_poses, device=self.device, dtype=q.dtype)
        poses = self._oem_poses
        n = q.shape[0]
        a, b = (torch.randint(0, len(poses), (n,), device=self.device) for _ in range(2))
        w = torch.rand(n, 1, device=self.device)
        pose = w * poses[a] + (1 - w) * poses[b] + torch.randn_like(q) * c.reset_oem_noise
        early = (frames - self.motion.clip_start[self.motion.clip_id[frames]]) < c.reset_oem_frames
        use = early & (torch.rand(n, device=self.device) < c.reset_oem_prob)
        return torch.where(use.unsqueeze(-1), pose, q), use

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None):
        if len(env_ids) == 0:
            return
        n = len(env_ids)
        dev = self.device
        seeded = None
        if frames is None:
            frames, bins = self.sample_frames(n)
            if self.grip is not None:
                frames, bins, seeded = self.grip.seed_frames(frames, bins)
        else:
            bins = self.motion.frame_bin[frames]
        m, c = self.motion, self.spec.dr
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        ns = self._noise_scale(frames)
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(n, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(ns(u(c.reset_rot))) @ R
            v = v + ns(u(c.reset_lin_vel))
            w = w + ns(u(c.reset_ang_vel))
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + ns(torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel))
        q, oem = self._oem_start(q, frames)
        p = p - torch.stack([torch.zeros_like(p[:, 0]), torch.zeros_like(p[:, 0]), 0.06 * oem.float()], -1)  # OEM stance is lower than the SSB start
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        if self.deploy_slew is not None:
            self.prev_guard_target[env_ids] = q.clone()          # guard.cpp:286 at take-over == episode start
        # mjlab's reset clears solver warm-start data and actuator targets, so it runs before the writes
        self.sim.reset(env_ids)
        self.scene.reset(env_ids)
        pose = torch.cat((p + self.scene.env_origins[env_ids], mat_to_quat(R)), -1)
        self.robot.write_root_link_pose_to_sim(pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim(torch.cat((v, w), -1), env_ids=env_ids)
        self.robot.write_joint_position_to_sim(q, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim(qd, env_ids=env_ids)
        self.robot.set_joint_position_target(q, env_ids=env_ids)
        self.prev_target[env_ids] = q
        self.f[env_ids] = frames
        self.ep_step.index_fill_(0, env_ids, 0)  # index_fill_: no host sync (see _dev_scalar)
        self.a_prev.index_fill_(0, env_ids, 0.0)
        self.start_bin[env_ids] = bins
        self.ep_disc_ret.index_fill_(0, env_ids, 0.0)
        self.ep_ret.index_fill_(0, env_ids, 0.0)
        self.randomizer.reset(self.xi, env_ids)  # after scene.reset, which would restore actuator defaults
        if terrain.enabled:
            boxes = self.motion.terrain_boxes[self.motion.clip_id[frames]]
            self.xi[env_ids, self.layout.slices["terrain"]] = boxes.flatten(-2)
            self._place_terrain(boxes, env_ids)
        if self.grip is not None:
            mask = torch.zeros(self.N, dtype=torch.bool, device=dev)
            mask[env_ids] = True
            self.grip.seeded.zero_()
            if seeded is not None:
                self.grip.seeded[env_ids] = seeded
            self.grip.reset_masked(mask)
        self.obs_fresh.index_fill_(0, env_ids, True)

    def reset_masked(self, mask: torch.Tensor, frames: torch.Tensor | None = None):
        """reset() of the worlds where ``mask`` is true, as fixed-size masked updates of all worlds (no host-side ids, so
        it can be captured in a CUDA graph). Worlds outside the mask are left bitwise unchanged; the reset worlds get the
        same values as reset() would give them for the same frames and random draws (random draws are made for all
        worlds, so the random stream differs from reset()). Only the configuration used here is supported: no pushes,
        no sensing state, no per-episode mjlab randomization terms, no actuator delays."""
        assert not self.eval_mode and not self.pipe.stateful and not self.push_enabled
        assert (self.spec.dr.static or (not self.randomizer._terms and self.spec.dr.solref_geoms is None)) and self.spec.dr.com_mass_range is None
        N, dev, m, c = self.N, self.device, self.motion, self.spec.dr
        d = mask
        d1 = d.unsqueeze(-1)
        if frames is None:
            frames, bins = self.sample_frames(N, gate=d.any())
            if self.grip is not None:
                frames, bins, seeded = self.grip.seed_frames(frames, bins)
                self.grip.seeded.copy_(seeded)
        else:
            bins = m.frame_bin[frames]
            if self.grip is not None:
                self.grip.seeded.zero_()
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(frames))
        ns = self._noise_scale(frames)
        if self.reset_noise:
            u = lambda half: torch.stack([torch.empty(N, device=dev).uniform_(-h, h) for h in half], -1)  # noqa: E731
            p = p + u(c.reset_pos)
            R = so3_exp(ns(u(c.reset_rot))) @ R
            v = v + ns(u(c.reset_lin_vel))
            w = w + ns(u(c.reset_ang_vel))
            q = q + torch.empty_like(q).uniform_(-c.reset_joint_pos, c.reset_joint_pos)
            if c.reset_joint_vel > 0:
                qd = qd + ns(torch.empty_like(qd).uniform_(-c.reset_joint_vel, c.reset_joint_vel))
        q, oem = self._oem_start(q, frames)
        p = p - torch.stack([torch.zeros_like(p[:, 0]), torch.zeros_like(p[:, 0]), 0.06 * oem.float()], -1)  # OEM stance is lower than the SSB start
        q = torch.clamp(q, self.mdp.kin.q_lo, self.mdp.kin.q_hi)
        # Simulation.reset (solver warm start, controls, ...) of the masked worlds, before the writes
        sim = self.sim
        sim._reset_mask.copy_(d)
        with wp.ScopedDevice(sim.wp_device):
            if sim.use_cuda_graph and sim.reset_graph is not None:
                wp.capture_launch(sim.reset_graph)
            else:
                mjwarp.reset_data(sim.wp_model, sim.wp_data, reset=sim._reset_mask_wp)
        # Scene.reset: the robot's actuator targets (no actuator delays, no sensors; the terrain has no state)
        ed = self.robot.data
        for t in (ed.joint_pos_target, ed.joint_vel_target, ed.joint_effort_target, ed.tendon_len_target,
                  ed.tendon_vel_target, ed.tendon_effort_target, ed.site_effort_target):  # fmt: skip
            t.masked_fill_(d.view(-1, *([1] * (t.dim() - 1))), 0.0)
        # the writes of reset(): root pose, root velocity (angular in the new root frame), joints, position targets
        idx = self.robot.indexing
        qa, va = idx.free_joint_q_adr, idx.free_joint_v_adr
        qpos, qvel = sim.data.qpos, sim.data.qvel
        pose = torch.cat((p + self.scene.env_origins, mat_to_quat(R)), -1)
        qpos[:, qa] = torch.where(d1, pose, qpos[:, qa])
        qvel[:, va] = torch.where(d1, torch.cat((v, quat_apply_inverse(pose[:, 3:7], w)), -1), qvel[:, va])
        qpos[:, idx.joint_q_adr] = torch.where(d1, q, qpos[:, idx.joint_q_adr])
        qvel[:, idx.joint_v_adr] = torch.where(d1, qd, qvel[:, idx.joint_v_adr])
        ed.joint_pos_target.copy_(torch.where(d1, q, ed.joint_pos_target))
        self.prev_target.copy_(torch.where(d1, q, self.prev_target))
        self.f.copy_(torch.where(d, frames, self.f))
        self.ep_step.masked_fill_(d, 0)
        self.a_prev.masked_fill_(d1, 0.0)
        self.start_bin.copy_(torch.where(d, bins, self.start_bin))
        self.ep_disc_ret.masked_fill_(d, 0.0)
        self.ep_ret.masked_fill_(d, 0.0)
        self.randomizer.reset_masked(self.xi, d)
        if terrain.enabled:
            sl = self.layout.slices["terrain"]
            boxes = self.motion.terrain_boxes[self.motion.clip_id[frames]]
            self.xi[:, sl] = torch.where(d1, boxes.flatten(-2), self.xi[:, sl])
            self._place_terrain(self.xi[:, sl].unflatten(-1, (terrain.BOXES, terrain.BOX)))
        if self.grip is not None:
            self.grip.reset_masked(d)
        self.obs_fresh |= d

    def _place_terrain(self, boxes: torch.Tensor, env_ids: torch.Tensor | None = None) -> None:
        """Boxes [n, terrain.BOXES, terrain.BOX] into worlds env_ids (None: all worlds, as fixed-size writes)."""
        model, data = self.sim.model, self.sim.data
        half, yaw = boxes[..., 3:6], boxes[..., 6] / 2
        zero = torch.zeros_like(yaw)
        quat = torch.stack((yaw.cos(), zero, zero, yaw.sin()), -1)
        pos = boxes[..., :3] + (self.scene.env_origins if env_ids is None else self.scene.env_origins[env_ids]).unsqueeze(-2)
        w = slice(None) if env_ids is None else env_ids[:, None]
        g, mc = self.terrain_geom, self.terrain_mocap
        model.geom_size[w, g] = half
        model.geom_rbound[w, g] = half.norm(dim=-1)
        model.geom_aabb[w, g, 1] = half
        data.mocap_pos[w, mc] = pos
        data.mocap_quat[w, mc] = quat

    def step_tail_masked(self, out: dict) -> dict:
        """step_tail() without host-side ids (capturable): bin statistics of the ended episodes and reset_masked. Instead
        of per-episode tensors, out gets n_done and the sums ep_len_sum / ep_ret_norm_sum over the ended episodes."""
        done, term, f = out["done"], out["term"], out["f"]
        dw = done.float()
        T = self.ep_step.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (self.ep_ret / T) / (1 - self.gamma))
        G = self.ep_disc_ret + boot
        self.bin_G.copy_(_bin_ema_w(self.bin_G, self.start_bin, G, dw, 0.8))
        if self.fail_reset > 0:
            fb = self.motion.frame_bin[f.clamp(max=self.motion.num_frames - 1)]
            bf = torch.where(done.any(), self.bin_fail * 0.999, self.bin_fail)
            self.bin_fail.copy_(_bin_ema_w(bf, fb, term.float(), dw, 0.9))
        out["n_done"] = dw.sum()
        out["ep_len_sum"] = (T * dw).sum()
        out["ep_ret_norm_sum"] = (self.ep_ret / (T * MAX_STEP_REWARD) * dw).sum()
        self.reset_masked(done)
        return out

    def refresh(self):
        """Recompute derived quantities (body poses) so the robot's mjlab data match ``state()`` after a reset."""
        self.sim.forward()

    # ------------------------------------------------------------------ observation
    def _imu_site(self) -> tuple[torch.Tensor, torch.Tensor]:
        d = self.sim.data.sensordata
        return d[:, self._gyro_adr : self._gyro_adr + 3], d[:, self._accel_adr : self._accel_adr + 3]

    def observe(self) -> torch.Tensor:
        """Policy observation of the current state (training: noisy; eval: noise- and delay-free)."""
        S = self.state()
        if not self.pipe.stateful:
            o = self.mdp.obs(S, self.a_prev, self.xi, self.f)
            self._obs = self.mdp.add_noise(o) if self.randomize else o
            return self._obs
        if self._obs_state is None or self.obs_fresh.any():
            # just reset: filters start converged on the true values (accelerometer: gravity only)
            fresh = self.obs_fresh.unsqueeze(-1)
            Rs = S[1] @ self.pipe.site_rot if self.spec.sensing.imu is not None else S[1]
            gyro = (Rs.transpose(-1, -2) @ S[3].unsqueeze(-1)).squeeze(-1)
            accel = Rs[..., 2, :] * 9.81
            init = self.pipe.init_state(S, self.xi, gyro, accel)
            init["prev_raw"] = self.pipe.raw_obs(init, S, self.a_prev, self.xi, self.f)
            st = init if self._obs_state is None else {k: torch.where(fresh, init[k], x) for k, x in self._obs_state.items()}
        else:
            st = self._obs_state
        raw = self.pipe.raw_obs(st, S, self.a_prev, self.xi, self.f)
        self._obs, self._obs_state = self.pipe.observe(st, raw, noise=self.randomize, delay=self.randomize)
        self.obs_fresh[:] = False
        return self._obs

    def _push(self, done: torch.Tensor) -> torch.Tensor:
        """Root velocity kicks at random intervals (between steps, after s1 is recorded)."""
        self.push_timer -= CONTROL_DT
        due = (self.push_timer <= 0) & ~done
        ids = due.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            c = self.spec.dr
            _, _, v, w, _, _ = self.state()
            kick = torch.stack([torch.empty(len(ids), device=self.device).uniform_(-h, h) for h in c.push_velocity], -1)
            vel = torch.cat((v[ids], w[ids]), -1) + kick
            self.robot.write_root_link_velocity_to_sim(vel, env_ids=ids)
            self.push_timer[ids] = torch.empty(len(ids), device=self.device).uniform_(*c.push_interval_s)
        return due

    # ------------------------------------------------------------------ step
    def set_act_lag(self, lo: int, hi: int) -> None:
        """Command lag of lo..hi physics substeps, drawn per control step and env (training randomization only): the
        previous joint target holds for that many substeps of the step. The first step of an episode is not delayed,
        as its a_prev (zero) does not describe the reset target.

        ``lo = hi = 0`` (the default) switches it off; with both this and the per-env P4 command delay (``--cmd_delay``)
        active, this one wins (one delay mechanism per step: the substeps either track the previous or the new target)."""
        assert 0 <= lo <= hi <= DECIMATION, (lo, hi)
        self.lag_lo, self.lag_hi = lo, hi

    def step(self, a: torch.Tensor) -> dict:
        out = self.step_core(a)
        if self.eval_mode:
            self.failed_eval |= out["term"] & ~self.done_eval
            self.done_eval |= out["done"]
            return out
        return self.step_tail(out)

    def step_core(self, a: torch.Tensor) -> dict:
        """The step up to the episode ends: no host synchronization (pushes aside), so it can be captured in a CUDA
        graph (train.py --collect_graph). The simulator wrapper rebinds f, ep_step and a_prev."""
        if self.pipe.stateful and self._obs is None:
            self.observe()
        o, o_state = self._obs, self._obs_state
        self._obs = None
        S = self.state()
        f = self.f.clone()
        xi = self.xi.clone()
        a_prev = self.a_prev.clone()
        ep_step = self.ep_step.clone()
        target = self.default_q + xi[:, 1 : 1 + self.J] + self.alpha * a
        if self.v19_soft_sat is not None:  # V1.9 (B2) opt-in, NOT deployable (diagnostic): action -> target soft saturation before the guard clamp
            target = self.v19_soft_sat(target)
        if self.spec.dr.target_clip is not None:  # deployment guard semantics: the target never leaves the hard joint limits
            m_ = self.spec.dr.target_clip
            target = torch.clamp(target, self.mdp.kin.q_lo + m_, self.mdp.kin.q_hi - m_)
        if self.deploy_slew is not None:  # V2.13 B-line: POS (above) -> SLEW -> TORQUE -> POS2, exactly as the deployed guard
            frac, tfrac = self.deploy_slew
            g_out, _, _ = guard_step_from_vel(
                target, self.robot.data.joint_pos, self.robot.data.joint_vel, self.prev_guard_target,
                self._g_vel, self._g_kp, self._g_kd, self._g_eff, self.mdp.kin.q_lo, self.mdp.kin.q_hi,
                CONTROL_DT, speed_frac=frac, pos_margin=0.005, torque_frac=tfrac, with_mask=False)
            # CUDA-graph safe: copy into the PRE-ALLOCATED state instead of rebinding a tensor that was
            # allocated inside the capture (that variant produced an illegal memory access at 4096 envs).
            self.prev_guard_target.copy_(g_out)
            target = g_out
        # one command-delay mechanism per step: upstream's random --act_lag (off by default) or the P4 per-env --cmd_delay
        if self.randomize and self.lag_hi > 0:  # --act_lag: a fresh random delay per env and step, none on an episode's first step
            lag = torch.randint(self.lag_lo, self.lag_hi + 1, (self.N,), device=self.device)
            lag = torch.where(ep_step == 0, 0, lag).unsqueeze(-1)
        elif self.spec.dr.cmd_delay[1] > 0:  # P4: the env's fixed delay in physics substeps
            lag = self.cmd_delay.unsqueeze(-1)
        else:
            lag = None
        if lag is None:
            self.robot.set_joint_position_target(target)
        for _sub in range(DECIMATION):
            if lag is not None:  # the first `lag` substeps of a control step still track the previous target (a_{t-1})
                self.robot.set_joint_position_target(torch.where(_sub < lag, self.prev_target, target))
            self.scene.write_data_to_sim()
            if self.grip is not None:
                self.grip.substep(PHYSICS_DT)
            self.sim.step()
            self.scene.update(PHYSICS_DT)
            if self.pipe.stateful:
                gyro, accel = self._imu_site() if self.spec.sensing.imu is not None else (None, None)
                self._obs_state = self.pipe.filter_update(self._obs_state, self.robot.data.joint_vel, gyro, accel, self.xi,
                                                          PHYSICS_DT, noise=self.randomize)  # fmt: skip
        if lag is not None:  # the next step's delayed substeps track this target (was at the end of step_core; same value)
            self.prev_target.copy_(target)
        S1 = self.state()
        f1 = f + 1
        r, terms = self.mdp.reward(S1, f1, a, a_prev, terms=True)
        if self.grip is not None:
            r_grip = self.grip.reward()
            r = r + r_grip
        term = self.mdp.termination(S1, f1)
        s, s1 = flatten_state(S), flatten_state(S1)
        # a simulator blow-up (possible under extreme randomization) ends the episode and stays out of the statistics
        bad = ~(torch.isfinite(s1).all(-1) & torch.isfinite(r)) | (s1.abs() > 1e3).any(-1) | (r.abs() > 1e2)
        r = torch.where(bad, 0.0, r)
        s1 = torch.where(bad.unsqueeze(-1), s, s1)
        term = term | bad
        clip_end = self.motion.clip_end[self.motion.clip_id[f]]
        timeout = (f1 >= clip_end) | (ep_step + 1 >= self.max_episode_steps)
        done = term | timeout
        out = {
            "s": s, "a": a.clone(), "a_prev": a_prev, "f": f, "s1": s1, "r": r,
            "term": term, "done": done, "ep_step": ep_step, "xi": xi, "terms": terms, "cut": done,
        }  # fmt: skip
        if self.pipe.stateful:
            out["o"], out["obs_state"] = o, self.pipe.pack(o_state)
        if self.grip is not None:
            out["r_grip"] = torch.where(bad, 0.0, r_grip)
            self.grip.control(f1, ep_step + 1)
        if self.push_enabled:
            out["cut"] = done | self._push(done)
        # bookkeeping
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = f1
        self.ep_step = ep_step + 1
        self.a_prev = a.clone()
        return out

    def step_tail(self, out: dict) -> dict:
        """Episode ends of a training step: bin statistics and resets of the ended episodes (host-side ids)."""
        done, term, f = out["done"], out["term"], out["f"]
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            # bin return estimate; truncated episodes bootstrap with their mean reward
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            self.bin_G.copy_(_bin_ema(self.bin_G, b, G, 0.8))
            if self.fail_reset > 0:
                # termination rate of the bin where each episode ended (decays toward 0 as bins are mastered)
                fb = self.motion.frame_bin[f[ids].clamp(max=self.motion.num_frames - 1)]
                self.bin_fail.mul_(0.999)  # bins no episode ends in any more fade out
                self.bin_fail.copy_(_bin_ema(self.bin_fail, fb, term[ids].float(), 0.9))
        if len(ids) > 0:
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * MAX_STEP_REWARD)
            self.reset(ids)
        return out

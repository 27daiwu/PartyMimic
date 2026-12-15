"""Simulator domain randomization and the layout of the sim context xi.

Every randomized simulator parameter is part of xi, which the world model and critic see (the
policy does not). The defaults are the paper's G1 setup: friction once per env, joint (encoder)
offsets per episode, and a CoM offset of ``RobotSpec.com_body`` once per env. A robot can switch on
more terms in ``RobotSpec.dr``; each is applied with the corresponding mjlab ``dr`` function where
mjlab has one, and its values are read back from the model into xi.
"""

from __future__ import annotations

import dataclasses
import math
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import RecomputeLevel
from mjlab.managers.scene_entity_config import SceneEntityCfg

from . import grip, terrain

if TYPE_CHECKING:
    from .robot import RobotSpec


TORSION_FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
"""Foot bodies of a robot whose collision geoms are unnamed (the bodies ``contact.sole_points`` samples too)."""


def ground_geom_mask(mj, weld: bool):
    """Boolean mask of the model's ground geoms. ``weld=False``: ``geom_bodyid == 0``, the geoms of the world body,
    which selects nothing in mjlab, whose floor is the static body "terrain". ``weld=True`` (upstream 0897936): the
    geoms of every body welded to the world, that floor included."""
    return mj.body_weldid[mj.geom_bodyid] == 0 if weld else mj.geom_bodyid == 0


def torsion_geom_ids(mj, robot: RobotSpec) -> list[int]:
    """The geoms whose contacts carry the torsional friction term: the regex over the model's geom names, or - for
    unnamed collision geoms (g1's URDF-converted MJCF) - the colliding geoms of ``TORSION_FOOT_BODIES``.  Reads a CPU
    ``MjModel`` (before or after it is put on the device)."""
    c = robot.dr
    names = [mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(mj.ngeom)]
    sel = [g for g, n in enumerate(names) if n and re.fullmatch(c.torsion_geoms, n)]
    if not sel:
        bodies = [(mujoco.mj_id2name(mj, mujoco.mjtObj.mjOBJ_BODY, int(b)) or "").split("/")[-1] for b in range(mj.nbody)]
        feet = {i for i, b in enumerate(bodies) if b in TORSION_FOOT_BODIES}
        sel = [g for g in range(mj.ngeom) if int(mj.geom_bodyid[g]) in feet and (mj.geom_contype[g] or mj.geom_conaffinity[g])]
    return sel


def raise_torsion_condim(mj, robot: RobotSpec) -> list[int]:
    """Raise the condim of the torsion geoms to 4 on the CPU model, **before** it is put on the device.

    MuJoCo-Warp derives ``nmaxcondim`` / ``nmaxpyramid`` and the shape of ``contact.efc_address`` from the model's
    condim when the model is put on the device (``mujoco_warp._src.io.put_model``).  Raising condim afterwards - on the
    batched model, as :class:`DomainRandomizer` does - leaves those sizes at condim 3 while a condim-4 contact needs
    ``2 * (4 - 1) = 6`` pyramid rows: the extra rows are dropped, and the batched dynamics stop matching MuJoCo's CPU
    reference (V2.15: two envs with identical state and forces diverged within a second, and the sparse Jacobian
    returned NaN).  So the term has to be applied to the model itself before the ``Simulation`` is created; every
    caller that builds a sim with ``torsion_range`` set must call this first (env.TrackingSim, tools/check_contact_friction.py)."""
    if getattr(robot.dr, "torsion_range", None) is None:
        return []
    sel = torsion_geom_ids(mj, robot)
    assert sel, f"torsion DR: no geom matches {robot.dr.torsion_geoms!r} and no colliding geom on {TORSION_FOOT_BODIES}"
    old = sorted({int(mj.geom_condim[g]) for g in sel})
    if min(old) < 4:
        mj.geom_condim[sel] = 4
        print(f"torsion DR: condim {old} -> 4 on {len(sel)} foot geoms, on the model before it is put on the device "
              f"(MuJoCo ignores the torsional friction of condim-3 contacts)", flush=True)
    return sel


@dataclass(frozen=True)
class DomainRandCfg:
    friction_range: tuple[float, float] = (0.3, 1.2)
    """Contact friction, sampled once per env."""
    friction_geoms: str | None = None
    """Regex of the robot geoms that get it (None: every robot geom). Robot geoms win over the
    ground either by MuJoCo's max-of-pair rule (ground at the bottom of the range) or by priority."""
    ground_weld: bool = False
    """How the ground geoms are selected. False: ``geom_bodyid == 0``, which selects nothing in mjlab, whose floor is
    the static body "terrain" - the ground then keeps MuJoCo's friction 1.0 and, by the max-of-pair rule, masks the
    whole sampled range below it (every run before V2.15). True (upstream 0897936): the geoms of the bodies welded to
    the world, which includes that floor: the ground gets ``friction_range[0]`` and the robot's sampled friction
    decides the contact. ``train.py`` resolves it per run and records the resolved bool in args.json: a new run gets
    True, a run continued with --init / --resume keeps its checkpoint's value, --ground_weld / --no-ground_weld force
    it (a historical run is reproduced with --no-ground_weld). --dr_torsion / --terrain need it and turn it on."""
    joint_offset: dict[str, float] = field(default_factory=lambda: {".*": 0.01})
    """Joint regex -> half-range (rad) of the encoder offset, per episode: the policy reads q + bias and
    the PD target moves by -bias, as on a robot whose encoder zero is off."""
    com_mass_range: tuple[float, float] | None = None
    """None: ``com_body`` CoM offset once per env. Otherwise ``com_body`` is randomized per episode by
    pseudo-inertia: mass scale in this range and CoM shift in ``RobotSpec.com_range``."""
    link_mass_range: tuple[float, float] | None = None
    """Per-link mass scale (inertia scaled with it, pseudo-inertia), per episode."""
    link_mass_exclude: tuple[str, ...] = ()
    """Bodies kept out of the link-mass term (``com_body`` always is)."""
    solref_geoms: str | None = None
    solref_timeconst: tuple[float, float] = (0.02, 0.02)
    solref_dampratio: tuple[float, float] = (1.0, 1.0)
    """Contact solref of ``solref_geoms`` (shared across them), per episode."""
    pd_gain_scale: tuple[tuple[tuple[int, ...], tuple[float, float], tuple[float, float]], ...] = ()
    """(actuator ids, kp scale range, kd scale range), per joint and episode."""
    armature_range: tuple[float, float] | None = None
    damping_range: tuple[float, float] | None = None
    """Per-joint scale of the rotor armature / passive joint damping, per episode."""
    torsion_range: tuple[float, float] | None = None
    torsion_geoms: str = ".*foot[0-9]*_.*collision"
    torsion_eval: float = 0.01
    """Torsional friction (m) of ``torsion_geoms``, once per env (evaluation: torsion_eval); the ground's is set to the
    bottom of the range, since MuJoCo takes the max of a pair (unless one geom has the higher priority, which then
    decides alone: mjlab's G1 feet do). None: the MJCF's (RP1: 0.2, which holds a foot's yaw).
    The regex covers both foot naming conventions: RP1 / RP1H ``left_foot_center_collision`` and G1
    ``left_foot1_collision`` (upstream's ``.*_foot_.*_collision`` matches neither of G1's), with or without mjlab's
    ``robot/`` prefix. A robot whose collision geoms are unnamed (g1, the URDF-converted MJCF) falls back to the
    colliding geoms of ``TORSION_FOOT_BODIES``.
    MuJoCo reads the torsional component only from contacts with condim >= 4 (the geoms' MJCFs declare 3), so the
    randomizer raises the condim of these geoms to 4; without that the term would be written and never used.
    tools/check_contact_friction.py verifies the resulting contacts."""
    static: bool = False
    """Draw solref, PD gains, armature and damping once per env (startup) instead of per episode: the collection
    graph's masked reset supports no per-episode terms."""
    push_interval_s: tuple[float, float] | None = None
    push_velocity: tuple[float, ...] = (0.0,) * 6
    """Root velocity kick (x, y, z, roll, pitch, yaw half-ranges) every push_interval_s."""
    wrist_payload: float = 0.0
    payload_p0: float = 0.25
    """--wrist_payload: point mass (kg) added at each wrist link's center of mass, once per env: none with probability
    payload_p0, else uniform in [0, wrist_payload] per wrist."""
    reset_pos: tuple[float, float, float] = (0.05, 0.05, 0.01)
    reset_rot: tuple[float, float, float] = (0.1, 0.1, 0.2)
    reset_lin_vel: tuple[float, float, float] = (0.5, 0.5, 0.2)
    reset_ang_vel: tuple[float, float, float] = (0.52, 0.52, 0.78)
    reset_joint_pos: float = 0.1
    reset_joint_vel: float = 0.0
    """Half-ranges of the offsets from the reference state at episode start."""
    # ---- P4 opt-in terms (graph-compatible: sampled once per env / per reset, no host sync). All default off. ----
    pd_gain_startup: tuple[tuple[float, float], tuple[float, float]] | None = None
    """((kp scale lo, hi), (kd scale lo, hi)): independent per-joint scale of the PD gains, once per env (xi gets kp, kd)."""
    pd_gain_global: tuple[tuple[float, float], tuple[float, float]] | None = None
    """((kp lo, hi), (kd lo, hi)): one extra scale shared by all joints of an env (systematic gain mismatch), on top of pd_gain_startup."""
    cmd_delay: tuple[int, int] = (0, 0)
    """Per-env command delay in physics substeps (inclusive range, once per env; 1 substep = 5 ms): the first k substeps of a
    control step still track the previous target. xi gets the delay; the world model sees a_{t-1}."""
    reset_oem_prob: float = 0.0
    reset_oem_poses: tuple[tuple[float, ...], ...] = ()
    reset_oem_frames: int = 25
    reset_oem_noise: float = 0.03
    """With this probability an episode that starts in the first reset_oem_frames frames of a clip starts from a joint pose drawn
    around one of reset_oem_poses (factory-WalkRun standing poses) instead of the reference pose (WalkRun hand-over start)."""
    # ---- YTHN opt-in terms (all default off; sampled once per env at startup, graph-compatible) ----
    effort_scale: tuple[float, float] | None = None
    """Per-joint, per-env scale of the actuator torque limit (actuatorfrcrange), once per env; xi gets it. Trains against the
    torque saturation of the real drive (a policy that leans on the full 50 Nm ankle saturation falls when it is not there)."""
    mass_scale: tuple[float, float] | None = None
    """One scale of every body mass (and inertia) of the robot per env (battery / cable / payload mismatch); xi gets it."""
    deploy_slew: tuple[float, float] | None = None
    """V2.13 B-line: replicate the deployment guard SLEW+TORQUE stages in training.
    (target_speed_frac, torque_cmd_frac); None = off (bit-identical to the previous training). With it on, the
    command chain is POS -> SLEW -> TORQUE -> POS2 exactly as deploy/partymimic_cpp/src/guard.cpp, using the
    previous tick's FINAL target as the slew seed (seeded with q at every reset) and the same gains/limits as the
    robot (verified bit-identical, src/partymimic/deploy_guard.py:g1_actuator_table)."""
    target_clip: float | None = None
    """Deployment-guard semantics: the PD target is clamped to [hard lo + margin, hard hi - margin] (rad) before it reaches the
    actuator, as the C++ runner's guard does (None: the policy's target is passed through unclamped, as in training so far)."""


def apply_cli(robot: RobotSpec, a_: dict) -> RobotSpec:
    """``robot`` with the command-line domain-randomization switches of the run arguments ``a_`` applied: the same spec
    train.py builds (``--wrist_payload``, ``--dr_kp`` / ``--dr_kd``, ``--dr_solref`` / ``--dr_dampratio``,
    ``--dr_armature``, ``--dr_damping``, ``--dr_torsion``), so an evaluation reproduces the run's randomization instead of
    silently dropping its terms. Keys missing from ``a_`` (a historical run) count as off. The ground selection
    (``--ground_weld``) is left to the caller: it also depends on --terrain."""
    rng = lambda s: tuple(float(x) for x in s.split(","))  # noqa: E731

    if a_.get("wrist_payload", 0) > 0:
        robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, wrist_payload=a_["wrist_payload"],
                                                                 payload_p0=a_.get("payload_p0", 0.25)))
    terms = {}
    if a_.get("dr_kp"):
        groups = len(robot.robot_cfg().articulation.actuators)  # mjlab actuator groups; gains drawn per joint within each
        terms["pd_gain_scale"] = ((tuple(range(groups)), rng(a_["dr_kp"]), rng(a_.get("dr_kd") or a_["dr_kp"])),)
    if a_.get("dr_solref"):
        terms.update(solref_geoms=".*_collision", solref_timeconst=rng(a_["dr_solref"]),
                     solref_dampratio=rng(a_.get("dr_dampratio") or "1,1"))  # fmt: skip
    if a_.get("dr_armature"):
        terms["armature_range"] = rng(a_["dr_armature"])
    if a_.get("dr_damping"):
        terms["damping_range"] = rng(a_["dr_damping"])
    if a_.get("dr_torsion"):
        terms["torsion_range"] = rng(a_["dr_torsion"])
    if terms:
        robot = dataclasses.replace(robot, dr=dataclasses.replace(robot.dr, static=True, **terms))
    return robot


def _match(patterns: dict[str, float], names, default: float = 0.0) -> list[float]:
    out = []
    for n in names:
        val = default
        for pat, v in patterns.items():
            if re.fullmatch(pat, n):
                val = v
        out.append(val)
    return out


class XiLayout:
    """Slices of xi and its normalization (center, half-range) for the networks."""

    def __init__(self, robot: RobotSpec, device: str):
        c, s = robot.dr, robot.sensing
        J = robot.num_joints
        self.slices: dict[str, slice] = {}
        centers, scales = [], []

        def add(name: str, center: list[float], scale: list[float]):
            n = sum(sl.stop - sl.start for sl in self.slices.values())
            self.slices[name] = slice(n, n + len(center))
            centers.extend(center), scales.extend(scale)

        lo, hi = c.friction_range
        add("friction", [(lo + hi) / 2], [(hi - lo) / 2])
        add("joint_offset", [0.0] * J, [max(h, 1e-6) for h in _match(c.joint_offset, robot.joint_names)])
        add("com", [0.0] * 3, [0.05] * 3)  # fixed scale (the paper setup's normalization)
        if c.com_mass_range is not None:
            add("com_mass", [sum(c.com_mass_range) / 2], [(c.com_mass_range[1] - c.com_mass_range[0]) / 2])
        self.link_bodies: list[str] = []
        if c.link_mass_range is not None:
            m = mujoco.MjModel.from_xml_path(robot.mjcf_path)
            excl = (robot.com_body, *c.link_mass_exclude)
            self.link_bodies = [m.body(b).name for b in range(1, m.nbody)
                                if not any(re.fullmatch(p, m.body(b).name) for p in excl)]  # fmt: skip
            add("link_mass", [sum(c.link_mass_range) / 2] * len(self.link_bodies),
                [(c.link_mass_range[1] - c.link_mass_range[0]) / 2] * len(self.link_bodies))  # fmt: skip
        if c.wrist_payload > 0:
            add("payload", [c.wrist_payload / 2] * 2, [c.wrist_payload / 2] * 2)  # left, right wrist (kg)
        if c.solref_geoms is not None:
            add("solref", [sum(c.solref_timeconst) / 2, sum(c.solref_dampratio) / 2],
                [max((c.solref_timeconst[1] - c.solref_timeconst[0]) / 2, 1e-6),
                 max((c.solref_dampratio[1] - c.solref_dampratio[0]) / 2, 1e-6)])  # fmt: skip
        if c.pd_gain_scale or c.pd_gain_startup is not None:
            add("kp", [1.0] * J, [0.2] * J)
            add("kd", [1.0] * J, [0.5] * J)
        if c.cmd_delay[1] > 0:
            add("delay", [c.cmd_delay[1] / 2], [max(c.cmd_delay[1] / 2, 1e-6)])
        if c.effort_scale is not None:
            add("effort", [sum(c.effort_scale) / 2] * J, [max((c.effort_scale[1] - c.effort_scale[0]) / 2, 1e-6)] * J)
        if c.mass_scale is not None:
            add("mass", [sum(c.mass_scale) / 2], [max((c.mass_scale[1] - c.mass_scale[0]) / 2, 1e-6)])
        if c.armature_range is not None:
            add("armature", [sum(c.armature_range) / 2] * J, [(c.armature_range[1] - c.armature_range[0]) / 2] * J)
        if c.damping_range is not None:
            add("damping", [sum(c.damping_range) / 2] * J, [(c.damping_range[1] - c.damping_range[0]) / 2] * J)
        if c.torsion_range is not None:
            add("torsion", [sum(c.torsion_range) / 2], [max((c.torsion_range[1] - c.torsion_range[0]) / 2, 1e-6)])
        if s.imu is not None:
            add("imu_tilt", [0.0, 0.0], [max(s.imu.tilt, 1e-6)] * 2)
            add("gyro_bias", [0.0] * 3, [max(s.imu.gyro_bias, 1e-6)] * 3)
        if s.joint_vel_filter is not None:
            lo, hi = s.joint_vel_filter.tau_scale_range
            add("qd_tau_scale", [(lo + hi) / 2], [max((hi - lo) / 2, 1e-6)])
        if grip.enabled:  # the held object (grip.FIELDS), written by the simulator / imagination every step
            add("grip", list(grip.CENTER), list(grip.SCALE))
            grip.XI_ON = self.slices["grip"].start
        if terrain.enabled:  # raw boxes, last (terrain.with_scan replaces them by the height scan)
            add("terrain", [0.0] * terrain.XI_DIM, [1.0] * terrain.XI_DIM)
        self.dim = len(centers)
        self.center = torch.tensor(centers, device=device)
        self.scale = torch.tensor(scales, device=device)

    def normalize(self, xi: torch.Tensor) -> torch.Tensor:
        return (xi - self.center) / self.scale

    def get(self, xi: torch.Tensor, name: str) -> torch.Tensor:
        return xi[..., self.slices[name]]


def layout_from_args(a_: dict, device: str = "cpu") -> XiLayout:
    """The xi layout a run with the arguments ``a_`` had: the same spec train.py builds for its own arguments
    (``--wrist_payload`` / ``--dr_*``; keys missing from ``a_`` count as off). Used to tell which context entries a
    checkpoint already has when it is used as ``--init``. The grip flag position is left as the caller's layout set
    it (``grip.XI_ON`` is a module-level side effect of building a layout)."""
    from .robot import get_robot  # local import: robot.py imports this module

    keep = grip.XI_ON
    try:
        return XiLayout(apply_cli(get_robot(a_["robot"]), a_), device)
    finally:
        grip.XI_ON = keep


def widen_cols(old: dict[str, slice], new: dict[str, slice], prefix: int, dim: int) -> torch.Tensor:
    """Column indices of the input ``prefix + xi + rest`` of a network trained with the xi layout ``old`` inside the
    ``dim``-wide input of a network whose xi layout is ``new``: the slices keep their names, the entries ``new`` adds
    stay at zero weights. Raises ValueError when the two layouts cannot be mapped onto each other."""
    cols, used = [torch.arange(prefix)], prefix
    for name, sl in old.items():
        if name not in new:
            raise ValueError(f"sim-context slice '{name}' of the checkpoint is not in this run's layout")
        w = sl.stop - sl.start
        if new[name].stop - new[name].start != w:
            raise ValueError(f"sim-context slice '{name}' is {w} wide in the checkpoint and "
                             f"{new[name].stop - new[name].start} wide in this run")
        cols.append(prefix + new[name].start + torch.arange(w))
        used += w
    cols.append(torch.arange(prefix + sum(s.stop - s.start for s in new.values()), dim))  # the entries after xi
    return torch.cat(cols)


class DomainRandomizer:
    """Samples and applies the per-env simulator parameters of ``robot.dr`` and writes them into xi.

    ``env`` is the :class:`partymimic.env.TrackingSim` (it carries ``scene``, ``sim``, ``num_envs`` and
    ``device``, which mjlab's ``dr`` functions use).
    """

    def __init__(self, robot: RobotSpec, layout: XiLayout, env, eval_mode: bool):
        self.cfg, self.spec, self.layout, self.env = robot.dr, robot, layout, env
        self.eval_mode = eval_mode
        c, sim, ent = self.cfg, env.sim, env.robot
        dev = env.device
        self.J = robot.num_joints
        self.com_body_id = ent.indexing.body_ids[ent.find_bodies(robot.com_body)[0][0]]
        self.joint_offset_half = torch.tensor(_match(c.joint_offset, robot.joint_names), device=dev)
        geom_names = ent.geom_names
        self.friction_geoms = (ent.indexing.geom_ids if c.friction_geoms is None else
                               ent.indexing.geom_ids[[i for i, n in enumerate(geom_names) if re.fullmatch(c.friction_geoms, n)]])  # fmt: skip
        mj = sim.mj_model  # ground: geoms of the world body (local) or of the bodies welded to it (upstream, --ground_weld)
        self.ground_geoms = torch.nonzero(torch.as_tensor(ground_geom_mask(mj, c.ground_weld), device=dev)).flatten()
        if c.solref_geoms is not None:
            sel = [i for i, n in enumerate(geom_names) if n and re.fullmatch(c.solref_geoms, n)]
            if not sel:  # unnamed collision geoms (g1: the URDF-converted MJCF): every colliding geom of the robot
                g = ent.indexing.geom_ids.cpu().numpy()
                sel = [i for i, j in enumerate(g) if mj.geom_contype[j] or mj.geom_conaffinity[j]]
                print(f"solref DR: no robot geom matches {c.solref_geoms!r}; using its {len(sel)} colliding geoms", flush=True)
            self.solref_geoms = ent.indexing.geom_ids[sel]
        if c.torsion_range is not None:
            sel = [i for i, n in enumerate(geom_names) if n and re.fullmatch(c.torsion_geoms, n)]
            if not sel:  # unnamed collision geoms (g1: the URDF-converted MJCF): the colliding geoms of the foot bodies
                feet = [b for b in TORSION_FOOT_BODIES if b in ent.body_names]
                foot_ids = set(ent.indexing.body_ids[[ent.body_names.index(b) for b in feet]].cpu().numpy().tolist())
                g = ent.indexing.geom_ids.cpu().numpy()
                sel = [i for i, j in enumerate(g) if mj.geom_bodyid[j] in foot_ids and (mj.geom_contype[j] or mj.geom_conaffinity[j])]
                assert sel, f"torsion DR: no robot geom matches {c.torsion_geoms!r} and no colliding geom on {feet}"
                print(f"torsion DR: no robot geom matches {c.torsion_geoms!r}; using the {len(sel)} colliding geoms of {feet}", flush=True)
            self.torsion_geoms = ent.indexing.geom_ids[sel]
            # MuJoCo uses the torsional component only for contacts with condim >= 4, and a geom with the higher priority
            # decides its contact's condim alone: the MJCFs declare 3, so the term has to raise it or it is inert.
            # raise_torsion_condim() does that on the model before it is put on the device (the only place where the
            # batched solver's row budget is sized for it); reaching this branch means the sim was built without it.
            old = sorted({int(mj.geom_condim[j]) for j in self.torsion_geoms.cpu().numpy()})
            if min(old) < 4:
                ids = self.torsion_geoms
                sim.model.geom_condim[ids] = 4
                mj.geom_condim[ids.cpu().numpy()] = 4
                print("WARNING: torsion DR raised condim 3 -> 4 after the model was put on the device: MuJoCo-Warp sizes "
                      "its constraint rows for the condim at put_model time, so these contacts run with a stale budget and "
                      "the dynamics do not match MuJoCo's CPU reference. Build the sim through env.TrackingSim (or call "
                      "partymimic.dr.raise_torsion_condim on the compiled model) instead.", flush=True)
        self.dof_ids = ent.indexing.joint_v_adr
        assert list(ent.joint_names) == list(robot.joint_names), "xi's per-joint slices index the entity's joints"

        # mjlab dr terms used per episode, with their resolved entity configs
        self._terms: list[tuple] = []
        if c.com_mass_range is not None:
            (t1, t2, t3) = robot.com_range
            cfg = SceneEntityCfg("robot", body_names=(robot.com_body,))
            alpha = (math.log(c.com_mass_range[0]) / 2, math.log(c.com_mass_range[1]) / 2)
            self._terms.append((dr.pseudo_inertia, cfg, dict(alpha_range=alpha, t1_range=t1, t2_range=t2, t3_range=t3)))
        if c.link_mass_range is not None:
            cfg = SceneEntityCfg("robot", body_names=tuple(f"^{re.escape(b)}$" for b in layout.link_bodies))
            alpha = (math.log(c.link_mass_range[0]) / 2, math.log(c.link_mass_range[1]) / 2)
            self._terms.append((dr.pseudo_inertia, cfg, dict(alpha_range=alpha)))
            self.link_body_ids = ent.indexing.body_ids[[ent.body_names.index(b) for b in layout.link_bodies]]
        for act_ids, kp, kd in c.pd_gain_scale:
            cfg = SceneEntityCfg("robot", actuator_ids=list(act_ids))
            self._terms.append((dr.pd_gains, cfg, dict(kp_range=kp, kd_range=kd, operation="scale")))
        if c.armature_range is not None:
            cfg = SceneEntityCfg("robot", joint_names=(".*",))
            self._terms.append((dr.joint_armature, cfg, dict(ranges=c.armature_range, operation="scale", shared_random=False)))
        if c.damping_range is not None:
            cfg = SceneEntityCfg("robot", joint_names=(".*",))
            self._terms.append((dr.joint_damping, cfg, dict(ranges=c.damping_range, operation="scale", shared_random=False)))
        fields = {"geom_friction"}
        self._pd_startup_cfg = None
        if c.pd_gain_startup is not None:
            self._pd_startup_cfg = SceneEntityCfg("robot", actuator_ids=list(range(len(ent.actuators))))
            fields.update(dr.pd_gains.model_fields)
        if c.com_mass_range is None and not eval_mode:
            fields.add("body_ipos")
        if c.wrist_payload > 0:
            wn = [n for n in robot.tracked_bodies if "_wrist_" in n]
            wn = [next(n for n in wn if n.startswith(s)) for s in ("left", "right")]
            self.wrist_body_ids = ent.indexing.body_ids[[ent.body_names.index(n) for n in wn]]
            fields.add("body_mass")
        if c.solref_geoms is not None:
            fields.add("geom_solref")
        if c.effort_scale is not None:
            fields.add("actuator_forcerange")
        if c.mass_scale is not None:
            fields.update(("body_mass", "body_inertia"))
        for func, cfg, _ in self._terms:
            cfg.resolve(env.scene)
            fields.update(func.model_fields)
        if self._pd_startup_cfg is not None:
            self._pd_startup_cfg.resolve(env.scene)
        self.recompute = max((func.recompute for func, _, _ in self._terms), default=RecomputeLevel.none)
        sim.expand_model_fields(tuple(sorted(fields)))

    # ------------------------------------------------------------------ once per env
    def startup(self, xi: torch.Tensor):
        c, sim, N, dev = self.cfg, self.env.sim, self.env.num_envs, self.env.device
        xi[:, self.layout.slices["friction"]] = 1.0 if self.eval_mode else torch.empty(N, 1, device=dev).uniform_(*c.friction_range)
        # ground (world body): lowest friction of the range, since MuJoCo takes the max of a pair
        sim.model.geom_friction[:, self.ground_geoms, 0] = c.friction_range[0] if not self.eval_mode else 1.0
        sim.model.geom_friction[:, self.friction_geoms, 0] = xi[:, self.layout.slices["friction"]]
        if c.torsion_range is not None:
            lo, hi = c.torsion_range
            tor = (torch.full((N, 1), c.torsion_eval, device=dev) if self.eval_mode else
                   torch.empty(N, 1, device=dev).uniform_(lo, hi))
            xi[:, self.layout.slices["torsion"]] = tor
            sim.model.geom_friction[:, self.ground_geoms, 1] = min(lo, c.torsion_eval)
            sim.model.geom_friction[:, self.torsion_geoms, 1] = tor
        if c.com_mass_range is None and not self.eval_mode:
            com = torch.stack([torch.empty(N, device=dev).uniform_(lo, hi) for lo, hi in self.spec.com_range], -1)
            xi[:, self.layout.slices["com"]] = com
            default_com = sim.get_default_field("body_ipos")[self.com_body_id]
            sim.model.body_ipos[:, self.com_body_id] = default_com + com
        if "com_mass" in self.layout.slices:
            xi[:, self.layout.slices["com_mass"]] = 1.0
        for name in ("link_mass", "kp", "kd", "armature", "damping"):
            if name in self.layout.slices:
                xi[:, self.layout.slices[name]] = 1.0
        if c.pd_gain_startup is not None and not self.eval_mode:
            env = self.env
            dr.pd_gains(env, None, asset_cfg=self._pd_startup_cfg, kp_range=c.pd_gain_startup[0], kd_range=c.pd_gain_startup[1], operation="scale")
            if c.pd_gain_global is not None:
                gk = torch.empty(N, 1, device=dev).uniform_(*c.pd_gain_global[0]); gd = torch.empty(N, 1, device=dev).uniform_(*c.pd_gain_global[1])
                for act in env.robot.actuators:
                    ids = act.global_ctrl_ids
                    sim.model.actuator_gainprm[:, ids, 0] = sim.model.actuator_gainprm[:, ids, 0] * gk
                    sim.model.actuator_biasprm[:, ids, 1] = sim.model.actuator_biasprm[:, ids, 1] * gk
                    sim.model.actuator_biasprm[:, ids, 2] = sim.model.actuator_biasprm[:, ids, 2] * gd
            kp = torch.ones(N, self.J, device=dev); kd = torch.ones(N, self.J, device=dev)
            dg, db = sim.get_default_field("actuator_gainprm"), sim.get_default_field("actuator_biasprm")
            for act in env.robot.actuators:  # BuiltinPositionActuator: kp = gainprm[0] (= -biasprm[1]), kd = -biasprm[2]
                ids = act.global_ctrl_ids
                kp[:, act.target_ids] = sim.model.actuator_gainprm[:, ids, 0] / dg[ids, 0]
                kd[:, act.target_ids] = sim.model.actuator_biasprm[:, ids, 2] / db[ids, 2]
            xi[:, self.layout.slices["kp"]], xi[:, self.layout.slices["kd"]] = kp, kd
        if "delay" in self.layout.slices:
            k = torch.zeros(N, device=dev) if self.eval_mode else torch.randint(c.cmd_delay[0], c.cmd_delay[1] + 1, (N,), device=dev).float()
            self.env.cmd_delay = k.long()
            xi[:, self.layout.slices["delay"]] = k.unsqueeze(-1)
        if "solref" in self.layout.slices:
            xi[:, self.layout.slices["solref"]] = sim.get_default_field("geom_solref")[self.solref_geoms[0]]
        if "qd_tau_scale" in self.layout.slices:
            xi[:, self.layout.slices["qd_tau_scale"]] = 1.0
        mass_scale = None
        if "mass" in self.layout.slices:
            mass_scale = torch.ones(N, 1, device=dev) if self.eval_mode else torch.empty(N, 1, device=dev).uniform_(*c.mass_scale)
            xi[:, self.layout.slices["mass"]] = mass_scale
            dm, di = sim.get_default_field("body_mass"), sim.get_default_field("body_inertia")
            sim.model.body_mass[:] = dm.unsqueeze(0) * mass_scale
            sim.model.body_inertia[:] = di.unsqueeze(0) * mass_scale.unsqueeze(-1)
            sim.recompute_constants(RecomputeLevel.set_const)
        if "effort" in self.layout.slices:
            es = torch.ones(N, self.J, device=dev) if self.eval_mode else torch.empty(N, self.J, device=dev).uniform_(*c.effort_scale)
            xi[:, self.layout.slices["effort"]] = es
            dfr = sim.get_default_field("actuator_forcerange")
            for act in self.env.robot.actuators:  # one position actuator per joint (ctrl id == target id order)
                ids = act.global_ctrl_ids
                sim.model.actuator_forcerange[:, ids, 0] = dfr[ids, 0] * es[:, act.target_ids]
                sim.model.actuator_forcerange[:, ids, 1] = dfr[ids, 1] * es[:, act.target_ids]
        if "payload" in self.layout.slices:
            kg = torch.zeros(N, 2, device=dev)
            if not self.eval_mode:
                kg = torch.rand(N, 2, device=dev) * c.wrist_payload * (torch.rand(N, 1, device=dev) >= c.payload_p0)
            xi[:, self.layout.slices["payload"]] = kg
            b = self.wrist_body_ids
            base = sim.get_default_field("body_mass")[b] if mass_scale is None else sim.get_default_field("body_mass")[b] * mass_scale
            sim.model.body_mass[:, b] = base + kg
            sim.recompute_constants(RecomputeLevel.set_const)
        if c.static and not self.eval_mode:
            self._params(xi, torch.arange(N, device=dev))

    # ------------------------------------------------------------------ per episode
    def reset_masked(self, xi: torch.Tensor, mask: torch.Tensor):
        """reset() of the worlds where mask is true (joint offsets only; TrackingSim.reset_masked checks the config)."""
        if self.eval_mode:
            return
        sl = self.layout.slices["joint_offset"]
        new = (2 * torch.rand(xi.shape[0], self.J, device=xi.device) - 1) * self.joint_offset_half
        xi[:, sl] = torch.where(mask.unsqueeze(-1), new, xi[:, sl])

    def reset(self, xi: torch.Tensor, env_ids: torch.Tensor):
        if self.eval_mode:
            return
        c, sim, env, L = self.cfg, self.env.sim, self.env, self.layout
        n, dev = len(env_ids), env.device
        xi[env_ids, L.slices["joint_offset"]] = (2 * torch.rand(n, self.J, device=dev) - 1) * self.joint_offset_half
        if not c.static:
            self._params(xi, env_ids)

    def _params(self, xi: torch.Tensor, env_ids: torch.Tensor):
        """solref, the mjlab terms and the sensing terms of env_ids, read back into xi."""
        c, sim, env, L = self.cfg, self.env.sim, self.env, self.layout
        n, dev = len(env_ids), env.device
        if c.solref_geoms is not None:
            tc = torch.empty(n, 1, device=dev).uniform_(*c.solref_timeconst)
            dr_ = torch.empty(n, 1, device=dev).uniform_(*c.solref_dampratio)
            sim.model.geom_solref[env_ids[:, None], self.solref_geoms, 0] = tc
            sim.model.geom_solref[env_ids[:, None], self.solref_geoms, 1] = dr_
            xi[env_ids, L.slices["solref"]] = torch.cat((tc, dr_), -1)
        for func, cfg, params in self._terms:
            func(env, env_ids, asset_cfg=cfg, **params)
        if self.recompute > RecomputeLevel.none:
            sim.recompute_constants(self.recompute)
        # read the applied values back into xi
        if c.com_mass_range is not None:
            b = self.com_body_id
            xi[env_ids, L.slices["com_mass"]] = (sim.model.body_mass[env_ids, b] / sim.get_default_field("body_mass")[b]).unsqueeze(-1)
            xi[env_ids, L.slices["com"]] = sim.model.body_ipos[env_ids, b] - sim.get_default_field("body_ipos")[b]
        if c.link_mass_range is not None:
            b = self.link_body_ids
            xi[env_ids, L.slices["link_mass"]] = sim.model.body_mass[env_ids[:, None], b] / sim.get_default_field("body_mass")[b]
        if c.pd_gain_scale:
            kp = torch.ones(n, self.J, device=dev)
            kd = torch.ones(n, self.J, device=dev)
            gain, bias = sim.get_default_field("actuator_gainprm"), sim.get_default_field("actuator_biasprm")
            for act in env.robot.actuators:  # position actuators: mjlab's dr.pd_gains scales gainprm[0], biasprm[1, 2]
                u = act.global_ctrl_ids
                kp[:, act.target_ids] = sim.model.actuator_gainprm[env_ids[:, None], u, 0] / gain[u, 0]
                kd[:, act.target_ids] = sim.model.actuator_biasprm[env_ids[:, None], u, 2] / bias[u, 2]
            xi[env_ids, L.slices["kp"]], xi[env_ids, L.slices["kd"]] = kp, kd
        if c.armature_range is not None:
            xi[env_ids, L.slices["armature"]] = sim.model.dof_armature[env_ids[:, None], self.dof_ids] / sim.get_default_field("dof_armature")[self.dof_ids]
        if c.damping_range is not None:
            default = sim.get_default_field("dof_damping")[self.dof_ids]
            xi[env_ids, L.slices["damping"]] = torch.where(default > 0, sim.model.dof_damping[env_ids[:, None], self.dof_ids] / default.clamp(min=1e-9), 1.0)
        # sensing terms (they shape what the policy reads, so the world model and critic get them too)
        s = self.spec.sensing
        if s.imu is not None:
            xi[env_ids, L.slices["imu_tilt"]] = torch.empty(n, 2, device=dev).uniform_(-s.imu.tilt, s.imu.tilt)
            xi[env_ids, L.slices["gyro_bias"]] = torch.empty(n, 3, device=dev).uniform_(-s.imu.gyro_bias, s.imu.gyro_bias)
        if s.joint_vel_filter is not None:
            xi[env_ids, L.slices["qd_tau_scale"]] = torch.empty(n, 1, device=dev).uniform_(*s.joint_vel_filter.tau_scale_range)

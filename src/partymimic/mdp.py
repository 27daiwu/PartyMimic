"""Analytic MDP heads shared by the simulator and the world model (SuperMimic paper Appendix A).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world linear/angular
velocity of the root link frame, joint positions and velocities. ``J`` is the number of joints.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from . import grip, terrain
from .contact import ContactCfg
from .kinematics import Kinematics
from .motion import CONTROL_DT, SPARSE5_ERR, MotionLib
from .phase_tables import geo_angle
from .rotations import mat_to_6d, mm3, mv3, quat_to_mat, mat_to_quat, rot_angle_sq, so3_log, yaw_mat
from .sensing import SensingCfg, obs_noise


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def obs_err_dim(interface: str = "joint", obs_err: str = "none") -> int:
    """Size of the decoder-only block at the end of the observation (--interface sparse5 / --obs_err kp: MDP.kp_err)."""
    return SPARSE5_ERR if interface == "sparse5" or obs_err == "kp" else 0


def obs_dim(J: int, interface: str = "joint", obs_err: str = "none") -> int:
    return J + J + 3 + 3 + J + 6 + grip.hold_dim() + obs_err_dim(interface, obs_err)


def obs_scale(J: int, interface: str = "joint", obs_err: str = "none") -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6),
         torch.ones(grip.hold_dim()), torch.ones(obs_err_dim(interface, obs_err)))  # fmt: skip
    )


CONTACT_Z = 0.045  # ankle-roll link origin height below which a foot counts as in contact (as in tools/eval_metrics.py)
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9
    term_height: float = 0.25
    term_tilt: float = 0.8
    w_wrist: float = 0.0
    wrist_std: float = 0.05
    w_target_limit: float = 0.0
    """YTHN opt-in: penalty (per rad, summed over joints) on the part of the PD target default + alpha * a that lies beyond the
    hard joint limits (less target_margin): the deployed guard clamps those targets, so the torque they promise is never sent."""
    target_margin: float = 0.005
    """--wrist_kernel: extra position kernel w_wrist exp(-e / wrist_std^2) on the wrists (e: mean squared error)."""
    # ---- V2.12 reward ablations (research/v211/real: PD targets 0.5-1.8 rad ahead of the measured joints at 5-10 Hz; wrists 0.6-1.0 rad off) ----
    # all OFF by default: with these weights at 0 the reward and the terms dict are bit-identical to robust_d_v1.
    w_target_lead: float = 0.0
    """V2.12 (a): penalty (NEGATIVE, x dt) w * mean_j |q_target - q| in rad, q_target = default_q + action_alpha * a = the PD setpoint the policy
    commands in THIS tick and q the measured joint position of the same tick. L1 (not squared) by choice: linear in the 0.5-1.8 rad leads of the
    real-robot logs, so the gradient does not vanish for the small leads and a constant offset is not ignored."""
    w_target_lead_rate: float = 0.0
    """V2.12 (a): penalty (NEGATIVE, x dt) w * mean_j (d lead)^2 on the lead's first difference over one control tick,
    d lead = action_alpha * (a - a_prev) - qd * CONTROL_DT (q_t - q_{t-1} ~ qd_t * dt: the trainer's reward call has no q_{t-1});
    i.e. the action-rate term minus the joint's own motion, so a target jump the joint follows is free, a jump it cannot follow is not."""
    wrist_frame: str = "world"
    """--wrist_frame pelvis: the wrist kernels compare wrist poses in the robot's / reference's own pelvis frame, so leg
    and root errors do not count (world: positions against the root-re-anchored reference, as the body kernels)."""
    w_wrist_ori: float = 0.0
    """V2.12 (c) / --wrist_ori_kernel (upstream alias): kernel w * exp(-e / wrist_ori_std^2) (x dt) on the two wrist links (tracked bodies
    with '_wrist_' in the name), e = mean squared SO(3) log error |log(R_ref^T R_sim)|^2 of their orientation vs the re-anchored
    reference body orientation, expressed in --wrist_frame."""
    wrist_ori_std: float = 0.3
    w_wrist_joint: float = 0.0
    """V2.12 (c): kernel w * exp(-e / wrist_joint_std^2) (x dt) on the 6 wrist joint angles (roll / pitch / yaw of each arm: the joints driving the
    bodies named *wrist*), e = mean squared error vs the reference joint positions motion.q[f]."""
    wrist_joint_std: float = 0.3
    w_rate_ref: float = 0.0
    """--rate_ref: weight (<= 0) of the leg joints' setpoint change beyond the reference's, sum over legs of
    (alpha (a - a_prev) - qd_ref dt)^2 (rad^2): fast motion the reference asks for is not penalized."""
    w_foot: float = 0.0
    foot_w_std: float = 1.5
    foot_v_std: float = 0.3
    """--foot_stance: bounded reward w_foot c_ref exp(-|w_f - w_ref|^2 / foot_w_std^2 - |v_f - v_ref|^2 / foot_v_std^2)
    per foot while the reference foot is down: rocking and slipping against the reference foot's own motion."""
    contact_floor: bool = False
    """--contact_floor: the contact reward's simulated contact indicator against the clip's own foot floor (as the
    reference's), not the fixed CONTACT_Z (the RP1 standing ankle origin sits at 4.2-4.7 cm, LAFAN1 at 6-7 cm)."""


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J



class MDP:
    def __init__(self, kin: Kinematics, motion: MotionLib, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg = SensingCfg(), cfg: RewardCfg = RewardCfg()):  # fmt: skip
        self.kin, self.motion, self.cfg = kin, motion, cfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo, self.soft_hi = mid - half * cfg.soft_limit_factor, mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.interface = motion.interface  # MotionLib.set_interface before the MDP is built
        self.obs_err = motion.obs_err
        self.obs_dim, self.xi_dim = obs_dim(J, self.interface, self.obs_err), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        if terrain.enabled:
            self.critic_extra += terrain.SCAN_DIM - terrain.XI_DIM
        self.obs_noise = obs_noise(sensing, J, self.interface, self.obs_err).to(dev)
        self.obs_scale = obs_scale(J, self.interface, self.obs_err).to(dev)
        self.wrists = [j for j, i in enumerate(kin.tracked_idx) if "_wrist_" in kin.body_names[i]]
        assert cfg.w_wrist == 0 or len(self.wrists) == 2, self.wrists
        assert cfg.w_wrist_ori == 0 or len(self.wrists) == 2, self.wrists
        assert cfg.wrist_frame in ("world", "pelvis"), cfg.wrist_frame
        self.wrist_j = sorted({kin.joint_idx[i] for i in range(kin.num_bodies) if "wrist" in kin.body_names[i]})  # V2.12 (c): joints driving the *wrist* bodies
        assert cfg.w_wrist_joint == 0 or len(self.wrist_j) == 6, self.wrist_j
        # InstantTrack contact reward (training only): tracked-body indices of the feet, set by the trainer
        self.feet: list[int] = []
        # action scale per joint (rad; action units -> rad), set by the trainer: --w_target_limit / V2.12 read it as
        # self.action_alpha, --rate_ref as self.alpha (one tensor, two names: see the property below)
        self.alpha: torch.Tensor | None = None
        self.legs: list[int] = []  # --rate_ref: the leg joints, set by the trainer
        self.ccfg = ContactCfg()  # V1.7 (C2) contact-aware options; the default is the V1.6 reward bit for bit
        self.sole_loc: torch.Tensor | None = None  # (2, 14, 3) sole sample points in the ankle frame (set with the labels)
        self.sole_r = 0.01
        self.v19 = None  # V1.9 (B2) opt-in training-side constraint terms (partymimic.v19.V19Terms); None = the V1.8 reward bit for bit
        self.pa = None  # V2.8 (T1) opt-in phase-aware tables (partymimic.phase_tables.PhaseAware, flags in phase_cfg); None = the V2.7 reward / termination bit for bit

    @property
    def action_alpha(self) -> torch.Tensor | None:
        """V1.7 / V2.12 name of the per-joint action scale (``self.alpha``): one tensor, kept under both names so the local
        reward terms and upstream's --rate_ref term read the same value."""
        return self.alpha

    @action_alpha.setter
    def action_alpha(self, v: torch.Tensor | None) -> None:
        self.alpha = v

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        dq0 = xi[..., 1 : 1 + q.shape[-1]]
        g_b = -R[..., 2, :]  # R^T (0,0,-1)
        rel = mat_to_6d(mm3(Rt, self.motion.root_R[f]))
        o = (q - self.default_q - dq0, qd, mv3(Rt, w), g_b, a_prev, rel)
        if grip.hold_dim():  # the hold flag (the interface's grasp command)
            o += (xi[..., grip.XI_ON : grip.XI_ON + 1],)
        if self.interface == "sparse5" or self.obs_err == "kp":
            o += (self.kp_err(R, q - dq0, f),)
        return torch.cat(o, -1)

    def kp_err(self, R, q, f) -> torch.Tensor:
        """--interface sparse5 observation block: wrist / ankle position errors (4 x 3), their so3_log orientation errors
        (4 x 3) and the head orientation error (3) of the robot (forward kinematics of the joint positions q for the
        root attitude R) against reference frame f, each side relative to its own pelvis heading frame."""
        m, kp = self.motion, self.motion.kp[1:]  # head, wrists, ankles
        bp, bR = self.kin.pose(mm3(yaw_mat(R).transpose(-1, -2), R), q, kp)
        Ht = yaw_mat(m.root_R[f]).transpose(-1, -2).unsqueeze(-3)
        rp = mv3(Ht, m.kp_p[f][..., 1:, :] - m.root_p[f].unsqueeze(-2))
        rR = mm3(Ht, m.kp_R[f][..., 1:, :, :])
        e_R = so3_log(mm3(rR.transpose(-1, -2), bR))
        return torch.cat(((bp - rp)[..., 1:, :].flatten(-2), e_R[..., 1:, :].flatten(-2), e_R[..., 0, :]), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0, train: bool = False):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        ``w_contact`` > 0 adds the InstantTrack contact term: a smooth foot-contact indicator (ankle-roll
        origin below 4.5 cm) matched to the reference's contact state, plus low horizontal foot speed while
        the reference foot is down. Evaluation keeps ``w_contact = 0``, i.e. the paper's reward."""
        c, m = self.cfg, self.motion
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = self.kin.forward(p, R, v, w, q, qd)
        rp, rR = m.root_p[f], m.root_R[f]
        # reference bodies re-anchored to the robot's root (xy + yaw), as in BeyondMimic
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        mbp, mbR, mbv, mbw = m.bodies(f)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), mbp - rp.unsqueeze(-2))
        ref_bR = mm3(dR.unsqueeze(-3), mbR)
        e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
        e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
        e_lv = ((mbv - bv) ** 2).sum(-1).mean(-1)
        e_av = ((mbw - bw) ** 2).sum(-1).mean(-1)
        e_rp = ((rp - p) ** 2).sum(-1)
        e_ro = rot_angle_sq(rR, R)
        cc = self.ccfg
        if cc.zmp_relax > 0 and w_contact > 0:  # (e) training reward only (like the contact term); widen the body / root POSITION kernels where the reference is dynamically infeasible (capped, never dropped)
            zs = 1 + cc.zmp_relax * m.ref_infeas[f]
            zs2 = zs * zs
        else:
            zs2 = 1.0

        def track(c):
            return (
                torch.exp(-e_pos / (c.body_pos_std**2 * zs2))
                + torch.exp(-e_ori / c.body_ori_std**2)
                + torch.exp(-e_lv / c.body_linvel_std**2)
                + torch.exp(-e_av / c.body_angvel_std**2)
                + 0.5 * torch.exp(-e_rp / (c.root_pos_std**2 * zs2))
                + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
            )

        r_track = track(c)
        if c.w_wrist > 0:  # --wrist_kernel (off by default): position kernel on the wrists; the orientation kernel is the V2.12 term below
            W = self.wrists
            if c.wrist_frame == "pelvis":
                Rt, rRt = R.transpose(-1, -2).unsqueeze(-3), rR.transpose(-1, -2).unsqueeze(-3)
                wp = mv3(Rt, bp[..., W, :] - p.unsqueeze(-2))
                wp_ref = mv3(rRt, mbp[..., W, :] - rp.unsqueeze(-2))
            else:
                wp, wp_ref = bp[..., W, :], ref_bp[..., W, :]
            e_wr = ((wp_ref - wp) ** 2).sum(-1).mean(-1)
            r_track = r_track + c.w_wrist * torch.exp(-e_wr / c.wrist_std**2)
        r_rate = ((a - a_prev) ** 2).sum(-1)
        r_lim = (torch.relu(q - self.soft_hi) + torch.relu(self.soft_lo - q)).sum(-1)
        pa = self.pa if (train and self.pa is not None and self.pa.cfg.reward) else None  # V2.8 --pa_reward: training reward only
        if pa is None:
            r = (r_track + c.w_action_rate * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        else:
            r_track = self._pa_track(S, f, (bp, bR, bv, bw), zs2)
            r_lim_fl = (torch.relu(q - pa.soft_hi_fl) + torch.relu(pa.soft_lo_fl - q)).sum(-1)  # flight window: wider soft joint limits
            r_lim = torch.where(pa.flight[f], r_lim_fl, r_lim)
            r = (r_track + c.w_action_rate * pa.rate_scale[f] * r_rate + c.w_joint_limit * r_lim) * CONTROL_DT
        if c.w_rate_ref != 0:  # --rate_ref (off by default): the leg setpoints' change beyond the reference's own joint motion
            L = self.legs
            e_rate = (self.alpha[L] * (a - a_prev)[..., L] - m.qd[f][..., L] * CONTROL_DT) ** 2
            r = r + c.w_rate_ref * e_rate.sum(-1) * CONTROL_DT
        if c.w_target_limit != 0.0:
            tgt = self.default_q + self.action_alpha * a
            r_tl = (torch.relu(tgt - (self.kin.q_hi - c.target_margin)) + torch.relu((self.kin.q_lo + c.target_margin) - tgt)).sum(-1)
            r = r + c.w_target_limit * r_tl * CONTROL_DT
        x12 = {}  # V2.12 opt-in terms; reported in the terms dict only when their weight is on (the default dict stays bit-identical to robust_d_v1)
        if c.w_target_lead != 0.0 or c.w_target_lead_rate != 0.0:  # (a) PD-target lead of the SAME tick: q_target = default_q + alpha * a vs the measured q
            lead = (self.default_q + self.action_alpha * a) - q
            if c.w_target_lead != 0.0:
                e_lead = lead.abs().mean(-1)  # L1 [rad], mean over joints
                r = r + c.w_target_lead * e_lead * CONTROL_DT
                x12["target_lead"] = e_lead
            if c.w_target_lead_rate != 0.0:
                e_dlead = ((self.action_alpha * (a - a_prev) - qd * CONTROL_DT) ** 2).mean(-1)  # (d lead / tick)^2, mean over joints
                r = r + c.w_target_lead_rate * e_dlead * CONTROL_DT
                x12["target_lead_rate"] = e_dlead
        if c.w_wrist_ori > 0 or c.w_wrist_joint > 0:  # (c) wrist kernels: the body-position kernel barely sees wrist roll / yaw
            if c.w_wrist_ori > 0:
                if c.wrist_frame == "pelvis":  # upstream --wrist_frame: the wrist orientation in each side's own pelvis frame
                    Rt, rRt = R.transpose(-1, -2).unsqueeze(-3), rR.transpose(-1, -2).unsqueeze(-3)
                    wR, wR_ref = mm3(Rt, bR[..., self.wrists, :, :]), mm3(rRt, mbR[..., self.wrists, :, :])
                else:
                    wR, wR_ref = bR[..., self.wrists, :, :], ref_bR[..., self.wrists, :, :]
                e_wo = rot_angle_sq(wR_ref, wR).mean(-1)  # squared SO(3) log error of the two wrist links
                r = r + c.w_wrist_ori * torch.exp(-e_wo / c.wrist_ori_std**2) * CONTROL_DT
                x12["e_wrist_ori"] = e_wo
            if c.w_wrist_joint > 0:
                e_wj = ((m.q[f][..., self.wrist_j] - q[..., self.wrist_j]) ** 2).mean(-1)  # 6 wrist roll / pitch / yaw angles vs the reference
                r = r + c.w_wrist_joint * torch.exp(-e_wj / c.wrist_joint_std**2) * CONTROL_DT
                x12["e_wrist_joint"] = e_wj
        rc = getattr(m, "ref_contact", None)  # MotionLib.set_ref_contact (set by the trainer), else the fixed 4.5 cm
        if c.w_foot > 0:  # --foot_stance (off by default): the stance foot's own motion against the reference foot's
            c_foot = rc[f] if rc is not None else (m.body_p[f][..., self.feet, 2] < CONTACT_Z).float()
            e_w = ((bw - mbw)[..., self.feet, :] ** 2).sum(-1) / c.foot_w_std**2
            e_v = ((bv - mbv)[..., self.feet, :] ** 2).sum(-1) / c.foot_v_std**2
            r = r + c.w_foot * (c_foot * torch.exp(-e_w - e_v)).mean(-1) * CONTROL_DT
        if w_contact > 0:
            fz, rz = bp[..., self.feet, 2], m.body_p[f][..., self.feet, 2]
            if terrain.enabled:  # foot height above the terrain under it
                fz = fz - terrain.top(m.terrain_boxes[m.clip_id[f]], bp[..., self.feet, 0], bp[..., self.feet, 1])
            z_on = m.ref_floor[f] + m.ref_margin if c.contact_floor else CONTACT_Z  # --contact_floor (off by default)
            if cc.source == "refine":  # V1.7: contact_refine stance / swing (soft on uncertain frames)
                c_ref = m.ref_contact_refine[f]
            else:
                c_ref = rc[f] if rc is not None else (rz < CONTACT_Z).float()
                if pa is not None and pa.cfg.contact_sidecar and m.ph_contact is not None:  # V2.8: the sidecar's contact label replaces the legacy label where the clip has one
                    c_ref = torch.where(m.ph_valid[f].unsqueeze(-1), m.ph_contact[f], c_ref)
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            pa_c = pa is not None and pa.cfg.contact_sidecar and m.ph_contact is not None and self.sole_loc is not None  # V2.8: sidecar label vs the robot's sole contact
            need_sole = cc.feat == "sole" or cc.terms or pa_c
            if need_sole:
                hs, vpt, vzpt = self._sole_state(bp, bR, bv, bw)
            if cc.feat == "sole" or pa_c:  # tilt-invariant: lowest sole point (the ankle-origin height is ~35 mm + heel/toe geometry)
                c_sim = torch.sigmoid((cc.sole_h - hs) / cc.sole_tau)
            else:
                c_sim = torch.sigmoid((z_on - fz) / 0.005)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3**2)
            if cc.conf_weight > 0:  # uncertain / inferred frames count less (soft label)
                r_contact = r_contact * ((1 - cc.conf_weight) + cc.conf_weight * m.ref_conf[f])
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
            if cc.terms:
                st, sw, sb = m.ref_hi_stance[f], m.ref_hi_swing[f], m.ref_stable[f]
                if cc.w_consist != 0:  # (a) confident stance: sole on the floor; confident swing: not dragged below the reference foot
                    drag = torch.relu(m.ref_sole_h[f] - hs - 0.005)
                    r_a = st * c_sim + sw * torch.exp(-((drag / 0.01) ** 2))
                    r = r + cc.w_consist * r_a.mean(-1) * CONTROL_DT
                if cc.w_slip != 0:  # (b) narrow kernel on the horizontal speed of the contact point, stable stance only
                    r = r + cc.w_slip * (sb * torch.exp(-(vpt / cc.slip_std) ** 2)).mean(-1) * CONTROL_DT
                if cc.w_smooth != 0:  # (c) d c_sim / dt of a planted foot (load flicker proxy), stable stance only
                    dcdt = c_sim * (1 - c_sim) / cc.sole_tau * vzpt
                    r = r + cc.w_smooth * (sb * torch.exp(-((dcdt / cc.smooth_std) ** 2))).mean(-1) * CONTROL_DT
                if cc.w_foot_xy != 0:  # (d1) stable-stance foot vs the reference footprint in the WORLD frame (L1, capped: gradient does not vanish)
                    e_f = (bp[..., self.feet, :2] - m.body_p[f][..., self.feet, :2]).norm(dim=-1)
                    r = r - cc.w_foot_xy * (sb * (e_f / cc.foot_cap).clamp(max=1.0)).mean(-1) * CONTROL_DT
            if cc.w_root_l1 != 0:  # (d2) world-frame root XY drift against the (consistent) reference root, L1 capped
                e_x = (p[..., :2] - rp[..., :2]).norm(dim=-1)
                r = r - cc.w_root_l1 * (e_x / cc.root_cap).clamp(max=1.0) * CONTROL_DT
        if train and self.v19 is not None:  # V1.9 (B2): training reward only (evaluation / simulator reward unchanged)
            if pa is not None and pa.cfg.v19_flight_off:  # V2.8: v19 slip / swing terms off inside the flight window
                r = r + self.v19(self, S, (bp, bR, bv, bw), f, a, gate=1.0 - pa.flight_f[f])
            else:
                r = r + self.v19(self, S, (bp, bR, bv, bw), f, a)
        if terms:
            return r, {
                "track": r_track * CONTROL_DT,
                "e_body_pos": e_pos,
                "e_body_ori": e_ori,
                "e_root_pos": e_rp,
                "action_rate": r_rate,
                "joint_limit": r_lim,
            } | x12
        return r

    def _pa_track(self, S, f, B, zs2) -> torch.Tensor:
        """V2.8 --pa_reward: the tracking reward (6 kernels + wrist kernel, same formulas as ``reward``) with TIME-SHIFT TOLERANCE: it is evaluated against the reference frames f+d,
        |d| <= k(phase of f) (k = 0 in support: exactly the original kernels), a quadratic shift penalty is subtracted, and the shifts are combined by their softmax weights
        (softmax over d of the penalised reward / shift_tau: the best-matching shift dominates, the combination is smooth). In the flight window three more kernels are added
        (each evaluated at the same shift): wide attitude, angular momentum of the tracked bodies, and the smooth pelvis-height kernel relative to the reference with the
        non-ballistic excess as slack; the wrist kernel is widened there. Returns the per-step tracking reward before x dt."""
        c, m, pa, pc = self.cfg, self.motion, self.pa, self.pa.cfg
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = B
        k = pa.k[f]
        fl = pa.flight_f[f]
        rs = []
        ds = list(range(-pa.kmax, pa.kmax + 1))
        L = pa.centroidal_L(bp, bR, bv, bw) if pc.w_am > 0 else None
        for d in ds:
            fd = pa.shifted(f, d)
            rp, rR = m.root_p[fd], m.root_R[fd]
            dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
            anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
            ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[fd] - rp.unsqueeze(-2))
            ref_bR = mm3(dR.unsqueeze(-3), m.body_R[fd])
            e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
            e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
            e_lv = ((m.body_v[fd] - bv) ** 2).sum(-1).mean(-1)
            e_av = ((m.body_w[fd] - bw) ** 2).sum(-1).mean(-1)
            e_rp = ((rp - p) ** 2).sum(-1)
            e_ro = rot_angle_sq(rR, R)
            r_d = (
                torch.exp(-e_pos / (c.body_pos_std**2 * zs2))
                + torch.exp(-e_ori / c.body_ori_std**2)
                + torch.exp(-e_lv / c.body_linvel_std**2)
                + torch.exp(-e_av / c.body_angvel_std**2)
                + 0.5 * torch.exp(-e_rp / (c.root_pos_std**2 * zs2))
                + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
            )
            if c.w_wrist > 0:
                e_wr = ((ref_bp - bp)[..., self.wrists, :] ** 2).sum(-1).mean(-1)
                wstd2 = c.wrist_std**2 * torch.where(pa.flight[f], pc.wrist_widen**2, 1.0)
                r_d = r_d + c.w_wrist * torch.exp(-e_wr / wstd2)
            if pc.w_att > 0:
                r_d = r_d + fl * pc.w_att * torch.exp(-((geo_angle(R, rR, True) / pc.att_std) ** 2))
            if pc.w_zrel > 0:
                z_ref = rp[..., 2]
                ez = torch.relu((z_ref - pa.extra[f]) - p[..., 2]) + torch.relu(p[..., 2] - z_ref)
                r_d = r_d + fl * pc.w_zrel * torch.exp(-((ez / pc.zrel_std) ** 2))
            if pc.w_am > 0:
                r_d = r_d + fl * pc.w_am * torch.exp(-(((L - pa.am_ref[fd]) ** 2).sum(-1)) / pc.am_std**2)
            if d != 0:
                r_d = r_d - pc.shift_pen * (d / k.clamp(min=1).float()) ** 2
                r_d = torch.where(k >= abs(d), r_d, torch.full_like(r_d, -1e4))  # outside this frame's tolerance: never selected
            rs.append(r_d)
        if len(rs) == 1:
            return rs[0]
        X = torch.stack(rs, -1)
        wgt = torch.softmax(X.detach() / pc.shift_tau, -1)  # the selection weights carry no gradient (the soft assignment is not a learning signal; its 1/tau-scaled derivative made the policy gradient noisy)
        return (wgt * X).sum(-1)

    def _sole_state(self, bp, bR, bv, bw):
        """Per foot: lowest sole point height [m], its horizontal speed and vertical velocity (rigid-body velocity of that point; ankle-link origin velocity + w x r)."""
        F = self.feet
        loc = self.sole_loc  # (2,14,3)
        R = bR[..., F, :, :]  # (...,2,3,3)
        off = torch.einsum("...fij,fpj->...fpi", R, loc)  # (...,2,14,3) sample offsets in the world frame
        z = bp[..., F, 2].unsqueeze(-1) + off[..., 2]
        k = z.argmin(-1, keepdim=True)  # (...,2,1)
        h = z.gather(-1, k).squeeze(-1) - self.sole_r
        o = off.gather(-2, k.unsqueeze(-1).expand(*k.shape, 3)).squeeze(-2)  # (...,2,3) offset of the lowest point
        v = bv[..., F, :] + torch.cross(bw[..., F, :], o, dim=-1)
        return h, v[..., :2].norm(dim=-1), v[..., 2]

    def termination(self, S, f) -> torch.Tensor:
        p, R = S[0], S[1]
        if self.pa is not None and self.pa.cfg.term:  # V2.8 --pa_term: phase-aware (windows from the sidecar; outside them the original tests)
            zm, tm, fm = self.pa.term_margins(p, R, f, self.cfg.term_height, self.cfg.term_tilt)
            return (zm > 0) | (tm > 0) | (fm > 0)
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        return (e_z > self.cfg.term_height) | (e_tilt > self.cfg.term_tilt)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """Differentiable termination probability for imagined rollouts."""
        p, R = S[0], S[1]
        if self.pa is not None and self.pa.cfg.term:  # V2.8 --pa_term: the same tests as termination(), as sigmoids (geodesic scale soft_tilt_tau inside the windows)
            zm, tm, fm = self.pa.term_margins(p, R, f, self.cfg.term_height, self.cfg.term_tilt)
            tt_f = torch.where(self.pa.tilt_gate[f], self.pa.cfg.soft_tilt_tau, tt)
            return 1 - (1 - torch.sigmoid(zm / tz)) * (1 - torch.sigmoid(tm / tt_f)) * (1 - torch.sigmoid(fm / tz))
        rp, rR = self.motion.root_p[f], self.motion.root_R[f]
        e_z = (rp[..., 2] - p[..., 2]).abs()
        e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
        alive = (1 - torch.sigmoid((e_z - self.cfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - self.cfg.term_tilt) / tt))
        return 1 - alive

    def critic_features(self, S, f, xi) -> torch.Tensor:
        """Critic input: invariant state, goal, sim context, and robot-vs-reference errors."""
        m = self.motion
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        Ht = H.transpose(-1, -2)
        rp, rR = m.root_p[f], m.root_R[f]
        bp = self.kin.forward(p, R, v, w, q, qd)[0]
        dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
        anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
        ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[f] - rp.unsqueeze(-2))
        e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
        e_root = mv3(Ht, rp - p)
        rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
        return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, terrain.with_scan(S, xi)), -1)

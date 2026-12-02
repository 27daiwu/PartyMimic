"""V1.9 (B2) training-side constraint terms (opt-in; every weight 0 = OFF = the V1.8 reward / environment, bit for bit).

All terms are pure torch on the quantities the analytic reward head already has (state S, tracked-body FK (bp, bR, bv, bw), action a, reference frame f):
no host sync, fixed shapes -> usable inside torch.compile / CUDA graphs, differentiable through the world model (SHAC imagination).
Weights are penalty MAGNITUDES (> 0 = penalise); the term enters the TRAINING reward only (MDP.reward(train=True)); the evaluation reward is unchanged.

  a. soft position limit   --v19_soft_pos_w      smooth quadratic zone penalty d^2, d = depth into [limit - margin, limit] / margin, on the PD target default + alpha a
                                                 (and on the measured q); joints selected by regex (default: both ankle rolls). (legged_gym/mjlab soft_dof_pos_limit idea, smooth.)
                           --v19_soft_sat_margin  action -> target SOFT SATURATION (tanh inside the margin zone) in the simulator. NOT DEPLOYABLE: the C++ guard hard-clamps
                                                 only; a policy trained through a soft saturator hands the guard un-saturated targets. Diagnostic only.
  b. root / foot consistency --v19_slip_w        horizontal speed of the ACTUALLY grounded sole point (grounded = own sole height, not the reference label) ... 1-exp(-(v/std)^2)
                           --v19_root_drift_w    world-XY root drift against the reference root, L1 shape capped at --v19_root_drift_cap (non-vanishing gradient; label-free
                                                 variant of contact.ContactCfg.w_root_l1)
  c. foot height           --v19_pen_w           sole penetration below the floor: (relu(-h_sole - tol)/scale)^2
                           --v19_swing_w         swing-phase sole height tracking: gate(ref sole height > gate_h) * (1 - exp(-((h - h_ref)/std)^2))
  d. joint velocity        --v19_vel_w           (relu(|qd| - factor * vel_limit) / vel_limit)^2 summed over joints, hardware vel limits (policy_params of the deploy package)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from .motion import CONTROL_DT

# hardware joint velocity limits [rad/s] (policy_params.txt vel_lim of the deployed package; 0 = not limited in the table -> ignored)
HW_VEL_LIM = {
    r".*_hip_(pitch|roll|yaw)_joint": 32.0, r".*_knee_joint": 20.0, r".*_ankle_(pitch|roll)_joint": 37.0, r"waist_yaw_joint": 32.0,
    r".*_shoulder_(pitch|roll|yaw)_joint": 37.0, r".*_elbow_joint": 37.0, r".*_wrist_roll_joint": 37.0, r".*_wrist_(pitch|yaw)_joint": 22.0,
}


@dataclass
class V19Cfg:
    soft_pos_w: float = 0.0
    soft_pos_margin: float = 0.08  # rad; the zone [limit - margin, limit]
    soft_pos_joints: str = r".*_ankle_roll_joint"
    soft_pos_on_q: bool = True  # also penalise the measured joint position
    soft_sat_margin: float = 0.0  # env: action -> target soft saturation (0 = off)
    soft_sat_joints: str = r".*_ankle_roll_joint"
    slip_w: float = 0.0
    slip_std: float = 0.15  # m/s
    grounded_h: float = 0.012  # sole height at which the foot counts 0.5 grounded [m]
    grounded_tau: float = 0.005
    root_drift_w: float = 0.0
    root_drift_cap: float = 1.0  # m
    pen_w: float = 0.0
    pen_tol: float = 0.001  # m
    pen_scale: float = 0.01  # m
    swing_w: float = 0.0
    swing_std: float = 0.03  # m
    swing_gate_h: float = 0.04  # reference sole height above which a foot is a swing foot [m]
    swing_gate_w: float = 0.01
    vel_w: float = 0.0
    vel_factor: float = 0.9

    @property
    def reward_enabled(self) -> bool:
        return any(w != 0 for w in (self.soft_pos_w, self.slip_w, self.root_drift_w, self.pen_w, self.swing_w, self.vel_w))

    @property
    def needs_sole(self) -> bool:
        return any(w != 0 for w in (self.slip_w, self.pen_w, self.swing_w))

    @property
    def enabled(self) -> bool:
        return self.reward_enabled or self.soft_sat_margin != 0


def _select(names, pattern: str) -> list[int]:
    idx = [i for i, n in enumerate(names) if re.fullmatch(pattern, n)]
    return idx


def soft_saturate(t: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, margin: float) -> torch.Tensor:
    """C1-smooth saturation: identity below hi - margin, hi - margin + margin*tanh((t - (hi - margin))/margin) above (asymptote = hi); mirrored at lo."""
    s_hi, s_lo = hi - margin, lo + margin
    up = s_hi + margin * torch.tanh((t - s_hi) / margin)
    dn = s_lo - margin * torch.tanh((s_lo - t) / margin)
    return torch.where(t > s_hi, up, torch.where(t < s_lo, dn, t))


class V19Terms:
    """Built once by train.py after mdp.feet / mdp.sole_loc exist. Call: ``mdp.v19(mdp, S, (bp, bR, bv, bw), f, a)`` -> reward addition (already x CONTROL_DT)."""

    def __init__(self, cfg: V19Cfg, joint_names, mdp):
        self.cfg = cfg
        dev = mdp.default_q.device
        self.lo, self.hi = mdp.kin.q_lo, mdp.kin.q_hi
        self.idx = torch.tensor(_select(joint_names, cfg.soft_pos_joints), dtype=torch.long, device=dev)
        if cfg.soft_pos_w != 0:
            assert len(self.idx) > 0, f"--v19_soft_pos_joints {cfg.soft_pos_joints!r} matches no joint"
            assert cfg.soft_pos_margin > 0
        vl = torch.zeros(len(joint_names), device=dev)
        for pat, v in HW_VEL_LIM.items():
            for i in _select(joint_names, pat):
                vl[i] = v
        self.vel_idx = torch.nonzero(vl > 0).squeeze(-1)
        self.vel_lim = vl[self.vel_idx]
        if cfg.needs_sole:
            assert mdp.sole_loc is not None and len(mdp.feet) == 2, "v19 foot terms need mdp.sole_loc and the two foot bodies"

    # ------------------------------------------------------------------ pieces
    def _zone(self, x: torch.Tensor) -> torch.Tensor:
        """sum over the selected joints of d_hi^2 + d_lo^2, d = depth into the margin zone / margin (1 at the limit, > 1 beyond it)."""
        c, i = self.cfg, self.idx
        x, lo, hi = x[..., i], self.lo[i], self.hi[i]
        d = torch.relu(x - (hi - c.soft_pos_margin)) / c.soft_pos_margin
        e = torch.relu((lo + c.soft_pos_margin) - x) / c.soft_pos_margin
        return (d * d + e * e).sum(-1)

    @staticmethod
    def sole_height(mdp, bp_z, bR) -> torch.Tensor:
        """lowest sole sample point height above the floor minus the sole sphere radius, per foot (..., 2); bp_z (..., 2) ankle-link heights, bR (..., 2, 3, 3)."""
        off_z = torch.einsum("...fj,fpj->...fp", bR[..., 2, :], mdp.sole_loc)  # z row of R times the sample offsets (..., 2, 14)
        return (bp_z.unsqueeze(-1) + off_z).amin(-1) - mdp.sole_r

    # ------------------------------------------------------------------ reward
    def __call__(self, mdp, S, B, f, a, gate=None) -> torch.Tensor:
        """``gate`` (V2.8 --pa_reward): optional (...) factor on the slip and swing terms (0 inside the flight window); None = the V1.9 terms unchanged."""
        c = self.cfg
        p, R, v, w, q, qd = S
        bp, bR, bv, bw = B
        pen = 0.0
        if c.soft_pos_w != 0:
            tgt = mdp.default_q + mdp.action_alpha * a
            z = self._zone(tgt) + (self._zone(q) if c.soft_pos_on_q else 0.0)
            pen = pen + c.soft_pos_w * z
        if c.slip_w != 0 or c.pen_w != 0:
            hs, vpt, _ = mdp._sole_state(bp, bR, bv, bw)  # (..., 2)
            if c.slip_w != 0:
                grounded = torch.sigmoid((c.grounded_h - hs) / c.grounded_tau)
                t_slip = c.slip_w * (grounded * (1 - torch.exp(-((vpt / c.slip_std) ** 2)))).mean(-1)
                pen = pen + (t_slip if gate is None else gate * t_slip)
            if c.pen_w != 0:
                pen = pen + c.pen_w * ((torch.relu(-hs - c.pen_tol) / c.pen_scale) ** 2).mean(-1)
        if c.swing_w != 0:
            m = mdp.motion
            hs = mdp._sole_state(bp, bR, bv, bw)[0]
            F = mdp.feet
            h_ref = self.sole_height(mdp, m.body_p[f][..., F, 2], m.body_R[f][..., F, :, :])
            sgate = torch.sigmoid((h_ref - c.swing_gate_h) / c.swing_gate_w)
            t_sw = c.swing_w * (sgate * (1 - torch.exp(-(((hs - h_ref) / c.swing_std) ** 2)))).mean(-1)
            pen = pen + (t_sw if gate is None else gate * t_sw)
        if c.root_drift_w != 0:
            rp = mdp.motion.root_p[f]
            e = (((p[..., :2] - rp[..., :2]) ** 2).sum(-1) + 1e-8).sqrt()
            pen = pen + c.root_drift_w * (e / c.root_drift_cap).clamp(max=1.0)
        if c.vel_w != 0:
            ex = torch.relu(qd[..., self.vel_idx].abs() - c.vel_factor * self.vel_lim) / self.vel_lim
            pen = pen + c.vel_w * (ex * ex).sum(-1)
        return -pen * CONTROL_DT


def make_soft_sat(cfg: V19Cfg, joint_names, q_lo, q_hi):
    """env hook: target -> soft-saturated target on the selected joints (None when off)."""
    if cfg.soft_sat_margin == 0:
        return None
    idx = torch.tensor(_select(joint_names, cfg.soft_sat_joints), dtype=torch.long, device=q_lo.device)
    assert len(idx) > 0, f"--v19_soft_sat_joints {cfg.soft_sat_joints!r} matches no joint"
    lo, hi, m = q_lo[idx], q_hi[idx], cfg.soft_sat_margin

    def fn(target: torch.Tensor) -> torch.Tensor:
        out = target.clone()
        out[..., idx] = soft_saturate(target[..., idx], lo, hi, m)
        return out

    return fn

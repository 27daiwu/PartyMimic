"""Deployment-guard command chain, replicated for TRAINING (V2.13 B-line).

Why: the deployed runner does not send the policy target to the drive. Every tick the raw target
goes through SafetyGuard::filter_command (deploy/partymimic_cpp/src/guard.cpp:271-338)

    POS  : clip into [pos_lo + margin, pos_hi - margin]
    SLEW : clip into prev_target +- (vel_lim * target_speed_frac * dt)
    TORQUE: shrink the position error so that kp*e - kd*dq stays within +- torque_frac*effort
    POS2 : clip again (only binds when the MEASURED q is outside the range)

and only then is q_cmd formed (runner.cpp:835) and the authority blend applied. The trainer has
had POS (opt-in `target_clip`) but **no SLEW and no TORQUE stage**, so a policy trained so far has
never seen the command it will actually be sent (audit M4; with V2.13 target_speed_frac = 0.80 the
slew binds 3.5x more than before). This module is the exact replica, as a pure function.

Contract:
  * `prev_target` is the state: the FINAL guarded target of the previous tick (guard.cpp:310). It is
    seeded with the measured q on the first tick after taking control (guard.cpp:286) and must be
    reset to q at every episode reset.
  * `dt` is the control period (0.02 s); the drive holds the result for the whole control tick,
    which is what `cmd_delay` then delays by 0..25 ms.
  * everything is per-env batched: shapes (N_env, N_joint).

`deploy_guard_chain(..., enabled=False)` returns the input untouched, so a config with the feature
off is bit-identical to today's training.
"""
from __future__ import annotations

import torch

N_JOINTS = 29


def guard_step_from_vel(target, q, dq, prev_target, vel, kp, kd, effort, lo, hi, dt,
                        speed_frac=0.80, pos_margin=0.005, torque_frac=1.0, enabled=True, with_mask=True):
    """Exact SafetyGuard::filter_command for one tick, batched over envs.

    target, q, dq, prev_target, vel, kp, kd, effort, lo, hi: (N_env, N_joint) tensors.
    Returns (q_cmd, prev_target_next, mask).
    """
    if not enabled:
        return (target, prev_target, (torch.zeros_like(target, dtype=torch.int64) if with_mask else None))
    lo_m, hi_m = lo + pos_margin, hi - pos_margin
    mask = torch.zeros_like(target, dtype=torch.int64) if with_mask else None

    # 1) POS
    t = torch.maximum(torch.minimum(target, hi_m), lo_m)
    if with_mask: mask = mask | (t != target).to(torch.int64)

    # 2) SLEW (relative to the previous final target, seeded with q at takeover)
    step = vel * speed_frac * dt
    sl = torch.maximum(torch.minimum(t, prev_target + step), prev_target - step)
    if with_mask: mask = mask | ((sl != t).to(torch.int64) * 2)
    t = sl

    # 3) TORQUE: shrink the position error, tau = kp*e - kd*dq must stay inside +-torque_frac*effort
    Lt = torque_frac * effort
    a = kd * dq
    e = t - q
    safe_kp = torch.where(kp > 0, kp, torch.ones_like(kp))
    e_lo = (-Lt + a) / safe_kp
    e_hi = (Lt + a) / safe_kp
    ec = torch.maximum(torch.minimum(e, e_hi), e_lo)
    clipped = (ec != e) & (kp > 0)
    t = torch.where(kp > 0, q + ec, t)
    if with_mask: mask = mask | (clipped.to(torch.int64) * 4)

    # 4) POS2
    t2 = torch.maximum(torch.minimum(t, hi_m), lo_m)
    if with_mask: mask = mask | ((t2 != t).to(torch.int64) * 8)
    return t2, t2, mask


def authority_blend(q_guard, q_hold, authority):
    """runner.cpp:835 -- q_cmd = q_hold + authority * (q_guard - q_hold)."""
    return q_hold + authority * (q_guard - q_hold)


def reset_prev_target(q):
    """guard.cpp:286 -- on taking control the slew seed is the MEASURED q."""
    return q.clone()

def g1_actuator_table(joint_names):
    """(kp, kd, effort, vel) per joint, in `joint_names` order, from the TRAINED G1 constants.

    The audit (research/v213/audit/CONSISTENCY.md §1) proved these are bit-identical to the shipped
    `policy_params.txt` (kp/kd/effort max |delta| = 0.0), so building the training-side guard from the
    repo constants cannot disagree with the robot's table.
    """
    from partymimic.g1 import g1_constants as GC
    kp, kd, eff, vel = [], [], [], []
    for name in joint_names:
        e, v, arm = GC.motor_of(name)
        kp.append(GC._kp(arm))
        kd.append(2.0 * GC.DAMPING_RATIO * arm * GC.NATURAL_FREQ)
        eff.append(e)
        vel.append(v)
    return kp, kd, eff, vel

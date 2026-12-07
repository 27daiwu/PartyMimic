"""V2.13 E8 — lead-in joint-limit press: a pure, testable diagnostic.

Motivation (research/v213/REPORT.md §11.5/§11.7): in Sim2Sim, 13 of the 16 deployed policies
hold at least one joint at or against its hard limit during the 1 s frozen lead-in, while the
joint's own reference is mid-range. Every rollout still completes its clip, so no whole-body
metric (MPJPE, survival, tilt) can see it — but on the real robot the joint has no travel left
to absorb a body roll, which is exactly how `tyt_exp_ppdynfeas-y6` hit JOINT_LIMIT at dance_t
-0.48 s. No existing Sim2Sim metric compares the raw policy target with pos_lo/pos_hi.

This module is a DIAGNOSTIC (like pmpipe.metrics12): it adds numbers to a validation record,
it does not change any decision. Nothing here touches the deployed guard.

Definitions
    u        = (q - pos_lo) / (pos_hi - pos_lo)          position inside the joint range
    util     = 1 - 2*min(u, 1-u)                          0 % = mid-range, 100 % = at a limit
                                                          (u outside [0,1] clips to 100 %)
    remain   = min(q - pos_lo, pos_hi - q)                travel left to the nearest stop
                                                          (NEGATIVE = commanded past the stop)
    near     = remain <= near_rad                         one-sided on purpose: a target driven
                                                          0.1 rad THROUGH the stop has zero (negative)
                                                          travel left and must count as pressed
    PRESS    = util >= util_thr AND mean(near) >= frac_thr (a one-tick edge touch is not a press)
    bias     = mean(q - ref)                              how far the target sits from the reference
"""
from __future__ import annotations

import json

import numpy as np

NEAR_RAD = 0.05
UTIL_THR = 0.95
FRAC_THR = 0.50


def limit_press(qt, ref, pos_lo, pos_hi, near_rad: float = NEAR_RAD,
                util_thr: float = UTIL_THR, frac_thr: float = FRAC_THR, names=None) -> dict:
    """qt, ref: (n_ticks, n_joints) raw policy targets / reference positions; pos_lo/hi: (n_joints,).

    Returns a JSON-able dict: per-joint util / bias / near fraction, the PRESS list, the worst
    joint by utilisation, and a 'press' boolean.
    """
    qt = np.asarray(qt, float)
    ref = np.asarray(ref, float)
    lo = np.asarray(pos_lo, float)
    hi = np.asarray(pos_hi, float)
    if qt.ndim != 2 or ref.shape != qt.shape:
        raise ValueError(f"qt/ref must be (n,J) with the same shape, got {qt.shape} / {ref.shape}")
    n, J = qt.shape
    if lo.shape != (J,) or hi.shape != (J,):
        raise ValueError(f"pos_lo/pos_hi must have {J} entries, got {lo.shape} / {hi.shape}")
    span = np.where(hi > lo, hi - lo, np.nan)
    # SIGNED distance to the nearest limit (negative outside the range), normalised by the half-span:
    # 0 at mid-range, 1 at a hard limit, >1 (clipped) beyond it -- identical to
    # util = 1 - 2*min(u, 1-u) with u = (q - lo)/span, which is what research/v213/e8 used.
    d = np.minimum(qt - lo, hi - qt)
    util = np.clip(1.0 - d / (span / 2.0), 0.0, 1.0)
    near = d <= near_rad
    bias = qt - ref
    per = {}
    press = []
    for j in range(J):
        nm = names[j] if names else str(j)
        d = dict(util_max=float(np.max(util[:, j])),
                 util_mean=float(np.mean(util[:, j])),
                 bias_mean=float(np.mean(bias[:, j])),
                 bias_min=float(np.min(bias[:, j])),
                 bias_max=float(np.max(bias[:, j])),
                 near_frac=float(np.mean(near[:, j])),
                 ticks_at_or_beyond=int(np.sum(util[:, j] >= 1.0 - 1e-9)))
        d["press"] = bool(d["util_max"] >= util_thr and d["near_frac"] >= frac_thr)
        per[nm] = d
        if d["press"]:
            press.append(dict(joint=nm, **{k: d[k] for k in ("util_max", "bias_mean", "near_frac", "ticks_at_or_beyond")}))
    press.sort(key=lambda x: (-x["near_frac"], -abs(x["bias_mean"])))
    worst = max(per, key=lambda k: per[k]["util_max"]) if per else None
    return dict(n_ticks=int(n), n_joints=int(J), near_rad=float(near_rad), util_thr=float(util_thr),
                frac_thr=float(frac_thr), per_joint=per, press=press, worst_joint=worst,
                press_any=bool(press))


def summarise(rec: dict, top: int = 3) -> str:
    """one-line-per-pressing-joint text (same style as the metrics12 report lines)."""
    if not rec["press"]:
        return f"limit_press: none (worst {rec['worst_joint']} util {100*rec['per_joint'][rec['worst_joint']]['util_max']:.0f}%)"
    lines = [f"limit_press: {len(rec['press'])} joint(s) pressed during the window"]
    for p in rec["press"][:top]:
        lines.append(f"    {p['joint']:<26} util {100*p['util_max']:5.0f}%  bias {p['bias_mean']:+.3f} rad  "
                     f"near {100*p['near_frac']:3.0f}% of {rec['n_ticks']} ticks  beyond {p['ticks_at_or_beyond']}")
    return "\n".join(lines)


def from_json(path: str) -> dict:
    return json.load(open(path))

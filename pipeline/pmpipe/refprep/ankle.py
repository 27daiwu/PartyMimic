"""refprep.ankle - ankle-roll soft limit.

The retargeting step clips the reference ankle roll at the URDF limit (+-0.2618), so the reference sits ON the limit for many frames (a closed-loop policy that
overshoots by 0.05-0.1 rad - typical on hardware - hits the limit).  We remap the roll smoothly into [lo+margin, hi-margin]:
    |x| <= k           : unchanged                              (k = U - knee)
    |x| >  k           : k + knee * tanh((|x| - k) / knee)       (C1 at the knee, slope <= 1 everywhere, output < U for any input)
with U = limit - margin per side.  Slope <= 1 => joint velocities never increase (no new speed violations, no velocity spikes), the map is monotone (order of poses kept).
Foot-pose side effects are MEASURED, not assumed (`foot_effects`): the sole tilts about the foot's long axis by (original - compressed) roll, which changes sole sample
heights by a few mm; the root-Z grounding step that runs afterwards (refprep.ground / the final no-penetration lift) absorbs the height change.  No compensation is applied
to ankle pitch / hip (a compensating hip roll would shift the planted foot sideways by ~L*d(roll) = 3.5 cm for 0.05 rad -> new foot slip; see report).
"""
from __future__ import annotations

import numpy as np


def soft_limit(x, lo, hi, margin, knee=0.10):
    """smooth saturation of x into (lo+margin, hi-margin); vectorised over arrays; `lo < 0 < hi` assumed (roll)."""
    x = np.asarray(x, float); out = x.copy()
    for sign, lim in ((1.0, hi), (-1.0, -lo)):
        U = lim - margin; w = min(knee, U); k = U - w
        a = sign * x; m = a > k
        out[m] = sign * (k + w * np.tanh((a[m] - k) / w))
    return out


def compress(q, names, lo, hi, margin, knee=0.10, joints=("left_ankle_roll_joint", "right_ankle_roll_joint")):
    """returns (q_new, info).  Only the listed joints change."""
    q = np.asarray(q, float); qn = q.copy(); info = {}
    idx = {str(n): i for i, n in enumerate(names)}
    for j in joints:
        i = idx[j]; qn[:, i] = soft_limit(q[:, i], lo[i], hi[i], margin, knee)
        d = qn[:, i] - q[:, i]
        info[j] = dict(max_abs_change_rad=float(np.abs(d).max()), changed_frames=int((np.abs(d) > 1e-6).sum()), new_range=[float(qn[:, i].min()), float(qn[:, i].max())],
                       min_margin_before=float(min((q[:, i] - lo[i]).min(), (hi[i] - q[:, i]).min())), min_margin_after=float(min((qn[:, i] - lo[i]).min(), (hi[i] - qn[:, i]).min())))
    return qn, info


def margin_stats(q, names, lo, hi, joints=("left_ankle_roll_joint", "right_ankle_roll_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint")):
    idx = {str(n): i for i, n in enumerate(names)}; out = {}
    for j in joints:
        i = idx[j]; m = np.minimum(q[:, i] - lo[i], hi[i] - q[:, i])
        out[j] = dict(range=[float(q[:, i].min()), float(q[:, i].max())], min_margin=float(m.min()), frames_lt_0p05=int((m < 0.05).sum()), frames_lt_0p10=int((m < 0.10).sum()), frames_at_limit=int((m < 0.005).sum()))
    return out


def foot_effects(M_before: dict, M_after: dict) -> dict:
    """sole-orientation / height side effects of a joint change (root fixed): angle between the old and new ankle-roll-link orientation, change of the lowest sole point,
    and (stance = lowest sole point < 25 mm over its own minimum-curve) the change of the stance sole heights."""
    from ..contact_refine import geometry as Gm
    F0 = Gm.fk(M_before["root_p"], M_before["root_q"], M_before["q"]); F1 = Gm.fk(M_after["root_p"], M_after["root_q"], M_after["q"])
    R0, R1 = F0["ank_R"], F1["ank_R"]; rel = np.einsum("tfji,tfjk->tfik", R0, R1)  # R0^T R1
    ang = np.arccos(np.clip((np.trace(rel, axis1=-2, axis2=-1) - 1) / 2, -1, 1))  # (T,2)
    h0 = (F0["sole"][..., 2] - F0["radius"]).min(-1); h1 = (F1["sole"][..., 2] - F1["radius"]).min(-1)  # (T,2) lowest point per foot
    dh = h1 - h0; near = h0 < h0.min(0, keepdims=True) + 0.025
    s0 = F0["sole"][..., 2] - F0["radius"]; s1 = F1["sole"][..., 2] - F1["radius"]  # (T,2,14) sample heights
    n0 = (s0 < s0.min(-1, keepdims=True) + 0.005).sum(-1); n1 = (s1 < s1.min(-1, keepdims=True) + 0.005).sum(-1)  # samples within 5 mm of the lowest one = flatness of the sole on the floor
    return dict(sole_rotation_deg=dict(max=float(np.degrees(ang.max())), p95=float(np.degrees(np.percentile(ang, 95))), mean=float(np.degrees(ang.mean()))),
                lowest_point_change_mm=dict(max=float(dh.max() * 1000), min=float(dh.min() * 1000), p95_abs=float(np.percentile(np.abs(dh), 95) * 1000)),
                stance_flat_samples_within_5mm=dict(before=float(n0[near].mean()) if near.any() else 0.0, after=float(n1[near].mean()) if near.any() else 0.0),
                stance_lowest_point_change_mm=dict(max_abs=float(np.abs(dh[near]).max() * 1000) if near.any() else 0.0, mean=float(dh[near].mean() * 1000) if near.any() else 0.0))

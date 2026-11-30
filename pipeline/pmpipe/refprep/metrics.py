"""refprep.metrics - before / after metrics of one reference clip (all geometry-only, no policy)."""
from __future__ import annotations

import numpy as np

from . import ankle as AN, velocity as VE
from .common import joint_limits

SHOULDERS = ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint")
END_EFFECTORS = ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_elbow_link", "right_elbow_link", "left_ankle_roll_link", "right_ankle_roll_link")


def ref_metrics(npz, vlim, src=None) -> dict:
    """npz: a 50 Hz motion npz.  src: optional original npz for deviation metrics."""
    from .. import repair as RP
    z = np.load(npz, allow_pickle=True); names = [str(n) for n in z["joint_names"]]; fps = float(np.ravel(z["fps"])[0]); q = z["joint_pos"].astype(float); jv = z["joint_vel"].astype(float)
    lo, hi = joint_limits(); T = len(q); idx = {n: i for i, n in enumerate(names)}
    out = dict(frames=T, ankle=AN.margin_stats(q, names, lo, hi))
    sp = VE.speed(q, 1.0 / fps); known = vlim > 0; ratio = np.abs(jv)[:, known] / vlim[known]; ratio_c = sp[:, known] / vlim[known]
    up = known.copy(); up[:12] = False
    out["velocity"] = dict(max_ratio_npz_jv=float(ratio.max()), max_ratio_conservative=float(ratio_c.max()), frames_over_hw=int((ratio_c > 1).any(1).sum()), frames_over_0p9=int((ratio_c > 0.9).any(1).sum()),
                           shoulder_max_ratio={n: float(sp[:, idx[n]].max() / vlim[idx[n]]) for n in SHOULDERS}, shoulder_max_speed_rad_s={n: float(sp[:, idx[n]].max()) for n in SHOULDERS},
                           upper_body_speed_p95_rad_s=float(np.percentile(sp[:, up], 95)), upper_body_speed_mean_rad_s=float(sp[:, up].mean()))
    m = RP.motion_metrics(npz)
    bi = [str(n) for n in z["body_names"]].index("pelvis"); rp = z["body_pos_w"][:, bi]
    out["ground_contact"] = dict(static_stance_clearance_mm=m["static_stance_clearance_mm"], floor_offset_mm=m["floor_offset_mm"], min_clearance_mm=m["min_clearance_mm"], frac_below_minus1mm=m["frac_below_minus1mm"],
                                 floating_window_median_range_mm=m["floating_window_median_range_mm"], contact_point_slip_mean_mps=m["slip_point_mps"]["mean"], contact_point_slip_p95_mps=m["slip_point_mps"]["p95"],
                                 root_path_m=m["root_path_m"], implied_path_m=m["implied_path_m"], root_vs_feet_mismatch_mean_m=m["root_vs_implied"]["mean_m"], root_vs_feet_mismatch_max_m=m["root_vs_implied"]["max_m"],
                                 root_net_travel_m=float(np.linalg.norm(rp[-1, :2] - rp[0, :2])), root_max_dist_from_start_m=float(np.linalg.norm(rp[:, :2] - rp[0, :2], axis=1).max()),
                                 root_z_range_m=[float(rp[:, 2].min()), float(rp[:, 2].max())], label_contact_frac=m["label_contact_frac"])
    if src is not None:
        s = np.load(src, allow_pickle=True); dq = q - s["joint_pos"].astype(float)
        bn = [str(n) for n in z["body_names"]]; ee = [bn.index(n) for n in END_EFFECTORS]
        rel = lambda zz: zz["body_pos_w"][:, ee] - zz["body_pos_w"][:, bi][:, None]  # pelvis-relative world axes (root orientation is unchanged)
        d = np.linalg.norm(rel(z) - rel(s), axis=-1) * 1000
        dr = z["body_pos_w"][:, bi] - s["body_pos_w"][:, bi]
        out["deviation_vs_source"] = dict(joint_max_deg={n: float(np.degrees(np.abs(dq[:, i]).max())) for n, i in idx.items() if np.abs(dq[:, i]).max() > 1e-6}, joint_changed_frames=int((np.abs(dq) > 1e-6).any(1).sum()),
                                          joint_rms_deg_all=float(np.degrees(np.sqrt((dq ** 2).mean()))), end_effector_pelvis_rel_dev_mm={n: dict(max=float(d[:, k].max()), mean=float(d[:, k].mean())) for k, n in enumerate(END_EFFECTORS)},
                                          root_delta_max_m=[float(np.abs(dr[:, a]).max()) for a in range(3)], root_delta_z_mm=dict(mean=float(dr[:, 2].mean() * 1000), min=float(dr[:, 2].min() * 1000), max=float(dr[:, 2].max() * 1000)),
                                          frames_equal=bool(z["joint_pos"].shape == s["joint_pos"].shape), root_quat_max_abs_diff=float(np.abs(z["body_quat_w"][:, bi].astype(float) - s["body_quat_w"][:, bi]).max()))
    return out

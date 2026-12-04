"""pmpipe.metrics12 - V2.12 DIAGNOSTIC / MODEL-SELECTION metrics that unieval lacked (research/v211/real/root + tyt REPORT.md).

DIAGNOSTIC ONLY: nothing here is read by the admission gate, by `survived` / any exit rule or by the deploy template. Pure numpy; every block takes plain arrays so the same
functions serve the CPU Sim2Sim recording (unieval_worker R, 50 Hz) and the real-robot compact trace (10 Hz, see `real_trace`). Blocks:

  global_root_path  reference vs achieved pelvis path (start-aligned, same yaw frame): path_ratio = achieved/ref XY path length, path_log_ratio = ln(achieved/ref) (|.| small = good), net_dir_cos =
                     cos(reference net displacement, achieved net displacement), end XY error, yaw path ratio (|dyaw| integral)
  foot_contact      sole flatness in stance (|sole pitch|,|sole roll| < 10 deg in the pelvis-heading frame), floating height in stance, stance agreement (precision/recall) vs
                    the reference stance mask, swing clearance p50/p95
  foot_slip         contact-point speed while in stance (lowest sole point per foot, two consecutive stance ticks, < 3 m/s) mean / p95 - contact_refine.metrics.slip_series
                    definition collapsed to one point per foot (slip_series needs the per-capsule layout + floor curve and pulls quality/core; not observable on the real trace)
  hf_oscillation    per joint: RMS of the 2nd difference of q_cmd per tick and the fraction of spectral power above 5 Hz (50 Hz sampling); same for the policy target qt
  target_lead       lead = q_cmd - q (PD steady-state offset the policy commands): RMS / max of |lead|, fraction of ticks with any joint lead > 1 rad; |q_policy - ref| RMS

Offline (real robot, no robot connection):  PYTHONPATH=pipeline:src .venv/bin/python -m pmpipe.metrics12 --trace <run_dir> [--ref <padded npz>]
"""
from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path

import numpy as np

DEG = 180.0 / math.pi
STANCE_THR_M = 0.020      # stance label = lowest sole point within 2 cm of the floor (same rule for the robot and the reference; the padded references float up to ~2 cm)
FLAT_DEG = 10.0
LEAD_THR_RAD = 1.0
LOG_RATIO_CLIP = math.log(1000.0)   # root_path_log_ratio is clipped to +-log(1000): bounded score; a motionless robot over a travelling reference reads -clip (worst), never -inf
NET_REF_MIN_M = 0.30                # the reference must travel >= 30 cm NET for its net direction to mean anything (in-place dances -> root_net_dir_cos NaN, not noise)
NET_ACH_MIN_M = 0.05                # achieved net displacement needed to define an achieved direction at all
KEYS = ["root_path_ratio", "root_path_log_ratio", "root_net_dir_cos", "root_end_xy_err_m", "root_yaw_path_ratio", "contact_flat_frac", "contact_floating_p50_mm", "contact_floating_p95_mm",
        "stance_precision", "stance_recall", "swing_clear_p50_mm", "swing_clear_p95_mm", "slip_mean_mps", "slip_p95_mps", "hf_cmd_d2_rms_mean", "hf_cmd_d2_rms_worst", "hf_cmd_frac_mean",
        "hf_cmd_frac_worst", "hf_tgt_d2_rms_mean", "hf_tgt_frac_mean", "lead_rms_rad", "lead_max_rad", "lead_gt1rad_frac", "policy_ref_rms_rad"]
DEFS = {
    "m12.root_path_ratio": "achieved pelvis XY path length / reference path length over the dance span, start-aligned rigidly (yaw + XY of the run start vs reference frame 0); 1 = same distance travelled",
    "m12.root_path_log_ratio": "ln(achieved / reference pelvis XY path length), same span and start alignment as root_path_ratio; DIRECTION-SAFE: 0 = same distance travelled, > 0 over-travel / wandering, < 0 under-travel, "
                               "score |value| (small = good) - the raw ratio is unbounded above and its sign has no intrinsic meaning across references (an in-place reference makes any sway read as > 1); "
                               "clipped to +-log(1000); NaN when the reference travels < 1e-9 m",
    "m12.root_net_dir_cos": "cos of the angle between the reference and the achieved NET pelvis XY displacement (end - start, achieved path start-aligned into the reference yaw frame); "
                            "1 = went the same way, 0 = perpendicular / sideways, -1 = backwards; NaN when the reference net travel < 0.30 m (in-place dance: no direction to agree with) or the achieved net < 0.05 m",
    "m12.root_end_xy_err_m": "XY distance between the start-aligned achieved and reference pelvis at the end of the dance span (global error, NOT removed by anchoring)",
    "m12.root_yaw_path_ratio": "integral of |dyaw| of the achieved pelvis yaw / the same for the reference (start-relative, unwrapped); 1 = same amount of turning",
    "m12.contact_flat_frac": "share of stance ticks (feet pooled) with |sole pitch| and |sole roll| < 10 deg; sole angles = ZYX Euler angles of the sole frame (ankle-roll z axis) in the pelvis-heading frame (world z kept, pelvis yaw removed - yaw-invariant, computable from roll/pitch alone)",
    "m12.contact_floating_p50/p95_mm": "lowest sole point height above the floor during the robot's stance, p50 / p95 (mm); on the real trace the floor is set per tick by the lowest sole point, so a single-support foot reads 0",
    "m12.stance_precision / recall": "precision / recall of the robot's stance mask (lowest sole point < 2 cm) against the reference stance mask (same FK, same threshold), frame-aligned",
    "m12.swing_clear_p50/p95_mm": "robot sole height (lowest point) during the REFERENCE swing of that foot, p50 / p95 (mm)",
    "m12.slip_mean/p95_mps": "speed of the lowest sole point of each foot while in stance on two consecutive ticks (speed < 3 m/s), mean / p95 - not observable on the real compact trace",
    "m12.hf_cmd_d2_rms_mean/worst": "per joint, RMS over ticks of the 2nd difference of the guard-filtered q_cmd per tick (mean over joints / worst joint); hf_tgt_* = same for the policy target qt",
    "m12.hf_cmd_frac_mean/worst": "per joint, fraction of the (Hann-windowed) spectral power of q_cmd above 5 Hz at 50 Hz sampling (mean over joints / worst joint); on a 10 Hz trace the cut is fs/4 = 2.5 Hz and the key is flagged hf_cut_hz",
    "m12.lead_rms/max_rad": "lead = q_cmd - q measured at the same tick (PD steady-state offset the policy commands): RMS over joints and ticks of |lead| / max |lead|",
    "m12.lead_gt1rad_frac": "share of ticks with any joint |q_cmd - q| > 1.0 rad (the NO_RESPONSE margin of the deployed guard is 1.5 rad)",
    "m12.policy_ref_rms_rad": "RMS of |q_policy - reference joint positions of the tick| (policy vs reference lead)",
}


# ----------------------------------------------------------------------------------------------------------------------------- helpers
def yaw_of_quat(quat_wxyz):
    """yaw (T,) of wxyz quaternions (T,4); sign-flip safe."""
    w, x, y, z = [np.asarray(quat_wxyz, float)[..., i] for i in range(4)]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def quat_wxyz_from_rpy(roll, pitch, yaw):
    """(T,4) wxyz from ZYX Euler angles (T,) each: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr, cp, sp, cy, sy = np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2), np.cos(yaw / 2), np.sin(yaw / 2)
    return np.stack([cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr, cy * sp * cr + sy * cp * sr, sy * cp * cr - cy * sp * sr], -1)


def _wrap(a):
    return (np.asarray(a) + math.pi) % (2 * math.pi) - math.pi


def R_from_rpy(roll, pitch, yaw):
    """(T,3,3) rotation matrices from ZYX Euler angles (T,) each: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    n = len(yaw); R = np.zeros((n, 3, 3)); cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    R[:, 0, 0] = cy * cp; R[:, 0, 1] = cy * sp * sr - sy * cr; R[:, 0, 2] = cy * sp * cr + sy * sr
    R[:, 1, 0] = sy * cp; R[:, 1, 1] = sy * sp * sr + cy * cr; R[:, 1, 2] = sy * sp * cr - cy * sr
    R[:, 2, 0] = -sp; R[:, 2, 1] = cp * sr; R[:, 2, 2] = cp * cr
    return R


def path_len(xy):
    xy = np.asarray(xy, float)
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0


def _p(a, q):
    return float(np.percentile(a, q)) if len(a) else float("nan")


# ----------------------------------------------------------------------------------------------------------------------------- blocks (plain arrays)
def global_root_path(ref_xy, ref_yaw, ach_xy, ach_yaw, start=None):
    """ref_*/ach_*: (n,2)/(n,) pelvis XY and yaw over the evaluated span (paired per tick). start = (ach_xy0, ach_yaw0, ref_xy0, ref_yaw0) alignment pose (default: first samples):
    the achieved path is rotated by (ref_yaw0 - ach_yaw0) about ach_xy0 and placed on ref_xy0 (same convention as unieval.fidelity, inverse direction)."""
    ref_xy, ach_xy = np.asarray(ref_xy, float), np.asarray(ach_xy, float); ref_yaw, ach_yaw = np.asarray(ref_yaw, float), np.asarray(ach_yaw, float)
    s = start if start is not None else (ach_xy[0], ach_yaw[0], ref_xy[0], ref_yaw[0])
    psi = float(_wrap(s[3] - s[1])); c, s_ = math.cos(psi), math.sin(psi); R2 = np.array([[c, -s_], [s_, c]])   # rotate the achieved XY path into the reference yaw frame
    al = (ach_xy - np.asarray(s[0])) @ R2.T + np.asarray(s[2])
    rp, ap = path_len(ref_xy), path_len(ach_xy)
    ref_net, ach_net = ref_xy[-1] - ref_xy[0], al[-1] - al[0]; nr, na = float(np.linalg.norm(ref_net)), float(np.linalg.norm(ach_net))   # net displacement, achieved in the reference start frame
    dir_cos = float(np.clip(ref_net @ ach_net / (nr * na), -1.0, 1.0)) if (nr >= NET_REF_MIN_M and na >= NET_ACH_MIN_M) else float("nan")
    log_ratio = float(np.clip(np.log(ap / rp) if ap > 0 else -np.inf, -LOG_RATIO_CLIP, LOG_RATIO_CLIP)) if rp > 1e-9 else float("nan")   # ap = 0 -> -clip (bounded worst), no log(0) warning
    ry, ay = np.unwrap(ref_yaw) - s[3], np.unwrap(ach_yaw) - s[1]
    ryaw, ayaw = float(np.abs(np.diff(ry)).sum()), float(np.abs(np.diff(ay)).sum())
    return dict(ref_path_m=rp, ach_path_m=ap, path_ratio=(ap / rp) if rp > 1e-9 else float("nan"), path_log_ratio=log_ratio, ref_net_m=nr, ach_net_m=na, net_dir_cos=dir_cos,
                end_xy_err_m=float(np.linalg.norm(al[-1] - ref_xy[-1])),
                ref_yaw_path_rad=ryaw, ach_yaw_path_rad=ayaw, yaw_path_ratio=(ayaw / ryaw) if ryaw > 1e-6 else float("nan"), yaw_end_err_rad=float(_wrap(ay[-1] - ry[-1])))


def sole_angles(ank_R, pelvis_yaw):
    """sole pitch / roll / tilt (deg) of each foot (T,2) in the pelvis-heading frame: R_h = Rz(-yaw) @ R_ankle, ZYX Euler (pitch about y = forward/backward tilt, roll about x)."""
    Rz = np.zeros((len(pelvis_yaw), 3, 3)); c, s = np.cos(-pelvis_yaw), np.sin(-pelvis_yaw)
    Rz[:, 0, 0] = Rz[:, 1, 1] = c; Rz[:, 0, 1] = -s; Rz[:, 1, 0] = s; Rz[:, 2, 2] = 1.0
    Rh = Rz[:, None] @ np.asarray(ank_R, float)
    p = np.degrees(np.arctan2(-Rh[..., 2, 0], np.sqrt(Rh[..., 2, 1] ** 2 + Rh[..., 2, 2] ** 2))); r = np.degrees(np.arctan2(Rh[..., 2, 1], Rh[..., 2, 2]))
    return p, r, np.degrees(np.arccos(np.clip(Rh[..., 2, 2], -1, 1)))


def foot_contact(sole_pitch_deg, sole_roll_deg, sole_h, ref_stance, flat_deg=FLAT_DEG, thr=STANCE_THR_M):
    """sole_pitch/roll_deg (n,2), sole_h (n,2) = lowest sole point height above the floor per foot, ref_stance (n,2) bool reference stance mask (same threshold rule)."""
    p, r, h = np.asarray(sole_pitch_deg, float), np.asarray(sole_roll_deg, float), np.asarray(sole_h, float); rs = np.asarray(ref_stance, bool)
    st = h < thr; flat = (np.abs(p) < flat_deg) & (np.abs(r) < flat_deg); m = st & rs; f1 = 2 * m.sum() / max(st.sum() + rs.sum(), 1)
    sw = h[~rs]
    return dict(stance_frac=float(st.mean()), flat_frac=float(flat[st].mean()) if st.any() else float("nan"), sole_pitch_p95_deg=_p(np.abs(p[st]), 95), sole_roll_p95_deg=_p(np.abs(r[st]), 95),
                floating_p50_mm=1000 * _p(h[st], 50), floating_p95_mm=1000 * _p(h[st], 95),
                stance_precision=float(m.sum() / st.sum()) if st.any() else float("nan"), stance_recall=float(m.sum() / rs.sum()) if rs.any() else float("nan"), stance_f1=float(f1),
                stance_precision_L=float((m[:, 0]).sum() / max(st[:, 0].sum(), 1)), stance_recall_L=float((m[:, 0]).sum() / max(rs[:, 0].sum(), 1)),
                stance_precision_R=float((m[:, 1]).sum() / max(st[:, 1].sum(), 1)), stance_recall_R=float((m[:, 1]).sum() / max(rs[:, 1].sum(), 1)),
                swing_clear_p50_mm=1000 * _p(sw, 50), swing_clear_p95_mm=1000 * _p(sw, 95))


def slip_speeds(sole_xy, stance, fs, vmax=3.0):
    """speeds (pooled) of the per-foot lowest sole point: valid between two consecutive ticks with the foot in stance on both, speed < vmax (re-contact jump filter)."""
    xy, st = np.asarray(sole_xy, float), np.asarray(stance, bool)
    v = np.linalg.norm(xy[1:] - xy[:-1], axis=-1) * fs; ok = st[1:] & st[:-1] & (v < vmax)
    return v[ok]


def foot_slip(sole_xy, stance, fs, vmax=3.0):
    """sole_xy (n,2,2) XY of the lowest sole point per foot; stance (n,2). mean / p95 in m/s (0 when no stance pair)."""
    v = slip_speeds(sole_xy, stance, fs, vmax)
    return dict(slip_mean_mps=float(v.mean()) if len(v) else 0.0, slip_p95_mps=_p(v, 95) if len(v) else 0.0, slip_n=int(len(v)))


def hf_oscillation(qcmd, qt, fs, cut_hz=5.0, names=None):
    """qcmd / qt (n,J) per tick. cut_hz: spectral cut; if cut_hz >= fs/2 it is not observable -> fractions are NaN (real 10 Hz trace: pass cut_hz=fs/4 and read hf_cut_hz)."""
    out = dict(fs=float(fs), hf_cut_hz=float(cut_hz), hf_observable=bool(cut_hz < fs / 2))
    f = np.fft.rfftfreq(max(len(qcmd), 2), 1.0 / fs); win = np.hanning(len(qcmd))
    for tag, x in (("cmd", np.asarray(qcmd, float)), ("tgt", np.asarray(qt, float))):
        if x.ndim != 2 or len(x) < 8:
            continue
        d2 = x[2:] - 2 * x[1:-1] + x[:-2]; d2r = np.sqrt((d2 ** 2).mean(0))
        X = np.fft.rfft((x - x.mean(0)) * win[:, None], axis=0); P = np.abs(X) ** 2; hi = f > cut_hz
        frac = P[hi].sum(0) / np.maximum(P.sum(0), 1e-300) if out["hf_observable"] else np.full(x.shape[1], np.nan)
        w = int(np.nanargmax(frac)) if out["hf_observable"] else -1
        out.update({f"hf_{tag}_d2_rms_mean": float(d2r.mean()), f"hf_{tag}_d2_rms_worst": float(d2r.max()), f"hf_{tag}_d2_worst_joint": names[int(d2r.argmax())] if names else int(d2r.argmax()),
                    f"hf_{tag}_frac_mean": float(np.nanmean(frac)), f"hf_{tag}_frac_worst": float(np.nanmax(frac)) if out["hf_observable"] else float("nan"),
                    f"hf_{tag}_frac_worst_joint": (names[w] if names else w) if out["hf_observable"] else None,
                    f"hf_{tag}_frac_per_joint": [None if not np.isfinite(v_) else round(float(v_), 4) for v_ in frac]})
    return out


def target_lead(qcmd, q, qt, qref, thr=LEAD_THR_RAD, names=None):
    """lead = q_cmd - q (measured at the same tick). RMS over joints and ticks of |lead| (RMS of the signed value = RMS of |lead|), max |lead|, share of ticks with any joint > thr."""
    lead = np.asarray(qcmd, float) - np.asarray(q, float)
    out = dict(lead_rms_rad=float(np.sqrt((lead ** 2).mean())), lead_max_rad=float(np.abs(lead).max()), lead_gt1rad_frac=float((np.abs(lead) > thr).any(1).mean()),
               lead_worst_joint=(names[int(np.abs(lead).max(0).argmax())] if names else int(np.abs(lead).max(0).argmax())),
               lead_gt1rad_frac_joints={(names[j] if names else j): round(float((np.abs(lead[:, j]) > thr).mean()), 4) for j in range(lead.shape[1]) if (np.abs(lead[:, j]) > thr).any()})
    if qt is not None and qref is not None:
        d = np.asarray(qt, float) - np.asarray(qref, float); out.update(policy_ref_rms_rad=float(np.sqrt((d ** 2).mean())), policy_ref_max_rad=float(np.abs(d).max()))
    return out


# ----------------------------------------------------------------------------------------------------------------------------- FK wrapper + sim recording
def fk_sole(root_p, root_q, q, floor_z=0.0, want_xy=True):
    """FK of the g1mj legs (contact_refine.geometry.fk, MuJoCo kinematics only) -> dict h (n,2) lowest sole point height above the floor, pitch/roll (deg), xy (n,2,2) of that point."""
    from .contact_refine import geometry as G
    F = G.fk(np.asarray(root_p, float), np.asarray(root_q, float), np.asarray(q, float))
    p, r, _ = sole_angles(F["ank_R"], yaw_of_quat(root_q))
    h = (F["sole"][..., 2] - F["radius"] - floor_z)                 # (n,2,14)
    i = h.argmin(-1); low_h = np.take_along_axis(h, i[..., None], -1)[..., 0]
    xy = np.take_along_axis(F["sole"][..., :2], i[:, :, None, None].repeat(2, -1), -2)[:, :, 0] if want_xy else None
    return dict(h=low_h, pitch=p, roll=r, xy=xy)


def compute(R: dict, ref: dict, idx, f, meta=None, fs=50.0, names=None, start_pose=None):
    """m12 block of ONE Sim2Sim run from the worker's raw arrays R (unieval_worker.simulate): idx = evaluated ticks, f = reference frames of those ticks (f = idx + 1).
    Every block is independent; what cannot be computed is listed in `missing` (never raises)."""
    meta = meta or {}; idx = np.asarray(idx); f = np.asarray(f); out = dict(missing=[])
    floor_z = float(meta.get("floor_z", 0.0))
    try:
        rp, rq = R["root_p"], R["root_q"]; s = np.asarray(meta["start_pose"], float) if meta.get("start_pose") is not None else np.concatenate([rp[0], rq[0]])   # state BEFORE tick 0 (fidelity() convention)
        out["root"] = global_root_path(ref["root_p"][f, :2], yaw_of_quat(ref["root_q"][f]), rp[idx, :2], yaw_of_quat(rq[idx]), start=(s[:2], yaw_of_quat(s[3:7]), ref["root_p"][0, :2], yaw_of_quat(ref["root_q"][0])))
        out["root"]["note"] = "achieved from R['root_p']; alignment = run start pose vs reference frame 0 (same as drift_*)"
    except Exception as e:
        out["missing"].append(f"root: {e!r}")
    try:
        A = fk_sole(R["root_p"][idx], R["root_q"][idx], R["q"][idx], floor_z); Rf = fk_sole(ref["root_p"][f], ref["root_q"][f], ref["q"][f], 0.0)
        z0 = float(np.percentile(Rf["h"].min(1), 5)); Rf["h"] = Rf["h"] - z0                                 # reference floor = its own static floor (padded clips float above z = 0)
        out["ref_floor_m"] = z0
        out["contact"] = foot_contact(A["pitch"], A["roll"], A["h"], Rf["h"] < STANCE_THR_M)
        out["ref_contact"] = foot_contact(Rf["pitch"], Rf["roll"], Rf["h"], Rf["h"] < STANCE_THR_M)
        out["slip"] = foot_slip(A["xy"], A["h"] < STANCE_THR_M, fs)
    except Exception as e:
        out["missing"].append(f"contact/slip: {e!r}")
    try:
        out["hf"] = hf_oscillation(R["qcmd"][idx], R["qt"][idx], fs, 5.0, names)
        out["lead"] = target_lead(R["qcmd"][idx], R["q0"][idx] if "q0" in R else R["q"][idx], R["qt"][idx], ref["q"][f], names=names)
    except Exception as e:
        out["missing"].append(f"hf/lead: {e!r}")
    return out


def flatten(m: dict) -> dict:
    """scalar leaves of the m12 block under their report keys (root_path_ratio, ...); nested per-joint lists are dropped."""
    src = {"root_path_ratio": ("root", "path_ratio"), "root_path_log_ratio": ("root", "path_log_ratio"), "root_net_dir_cos": ("root", "net_dir_cos"),
           "root_end_xy_err_m": ("root", "end_xy_err_m"), "root_yaw_path_ratio": ("root", "yaw_path_ratio"), "root_yaw_end_err_rad": ("root", "yaw_end_err_rad"),
           "contact_flat_frac": ("contact", "flat_frac"), "contact_floating_p50_mm": ("contact", "floating_p50_mm"), "contact_floating_p95_mm": ("contact", "floating_p95_mm"),
           "stance_precision": ("contact", "stance_precision"), "stance_recall": ("contact", "stance_recall"), "swing_clear_p50_mm": ("contact", "swing_clear_p50_mm"), "swing_clear_p95_mm": ("contact", "swing_clear_p95_mm"),
           "slip_mean_mps": ("slip", "slip_mean_mps"), "slip_p95_mps": ("slip", "slip_p95_mps"), "hf_cmd_d2_rms_mean": ("hf", "hf_cmd_d2_rms_mean"), "hf_cmd_d2_rms_worst": ("hf", "hf_cmd_d2_rms_worst"),
           "hf_cmd_frac_mean": ("hf", "hf_cmd_frac_mean"), "hf_cmd_frac_worst": ("hf", "hf_cmd_frac_worst"), "hf_tgt_d2_rms_mean": ("hf", "hf_tgt_d2_rms_mean"), "hf_tgt_frac_mean": ("hf", "hf_tgt_frac_mean"),
           "lead_rms_rad": ("lead", "lead_rms_rad"), "lead_max_rad": ("lead", "lead_max_rad"), "lead_gt1rad_frac": ("lead", "lead_gt1rad_frac"), "policy_ref_rms_rad": ("lead", "policy_ref_rms_rad")}
    out = {}
    for k, (b, kk) in src.items():
        v = (m.get(b) or {}).get(kk)
        if v is not None and np.isfinite(v):
            out[k] = float(v)
    return out


# ----------------------------------------------------------------------------------------------------------------------------- real robot compact trace (10 Hz) - offline, no robot connection
def load_trace_compact(run_dir):
    """trace_compact.csv of deploy/partymimic_cpp (pm-run-log-5, 10 Hz) -> dict of arrays keyed by column group; joint groups ordered by the manifest joint_names."""
    run_dir = Path(run_dir); man = json.load(open(run_dir / "manifest.json")) if (run_dir / "manifest.json").exists() else {}
    with open(run_dir / "trace_compact.csv", newline="") as fh:
        rd = csv.reader(fh); hdr = next(rd); rows = [r for r in rd if len(r) == len(hdr)]
    col = lambda n: np.array([float(r[hdr.index(n)]) for r in rows])
    out = dict(t=col("t"), dance_t=col("dance_t"), seg=col("seg").astype(int), rows=len(rows))
    for c in ("roll", "pitch", "gyro_x", "gyro_y", "gyro_z"):
        out[c] = col(c)
    names = list(man.get("joint_names") or [h.split(":", 1)[1] for h in hdr if h.startswith("q:")])
    for g in ("q", "q_cmd", "q_policy", "ref_jp"):
        if f"{g}:{names[0]}" in hdr:
            out[g] = np.array([[float(r[hdr.index(f"{g}:{n}")]) for n in names] for r in rows])
    out["joint_names"] = names
    return out


def real_trace(run_dir, ref_npz, fs=10.0, stance_thr=STANCE_THR_M):
    """m12 metrics of a real-robot run folder. yaw = bias-corrected gyro-z integration (bias = mean while dance_t < -0.2 s, research/v211/real/root convention), pelvis height =
    lowest FK sole point on the floor at every tick, pelvis XY = stance-foot FK dead reckoning (a planted stance foot does not move in the world) - NO state estimation,
    so slip is not observable (reported None) and the > 5 Hz band is not observable (cut = fs/4). Only seg == 1 (dance) rows are evaluated, frame-aligned by dance_t."""
    tr = load_trace_compact(run_dir); z = np.load(ref_npz, allow_pickle=True)
    jn = [str(n) for n in z["joint_names"]]; perm = [tr["joint_names"].index(n) for n in jn] if all(n in tr["joint_names"] for n in jn) else list(range(len(jn)))
    T = len(z["joint_pos"]); rp, rq, q = z["body_pos_w"][:, 0].astype(float), z["body_quat_w"][:, 0].astype(float), z["joint_pos"].astype(float)
    fr = np.clip(np.round(tr["dance_t"] * 50).astype(int), 0, T - 1); w = np.nonzero(tr["seg"] == 1)[0]
    pre = tr["dance_t"] < -0.2; bias = tr["gyro_z"][pre].mean() if pre.any() else 0.0
    yaw_rate = ((tr["gyro_y"] - (tr["gyro_y"][pre].mean() if pre.any() else 0.0)) * np.sin(tr["roll"]) + (tr["gyro_z"] - bias) * np.cos(tr["roll"])) / np.clip(np.cos(tr["pitch"]), 0.5, None)
    yaw = np.concatenate([[0.0], np.cumsum(0.5 * (yaw_rate[1:] + yaw_rate[:-1]) * np.diff(tr["t"]))]); yaw -= yaw[w[0]]
    Q = tr["q"][:, perm]; yaw_abs = yaw + float(yaw_of_quat(rq[fr[w[0]]]))      # reset: robot heading = reference frame of the first dance row
    quat = quat_wxyz_from_rpy(tr["roll"], tr["pitch"], yaw_abs)
    from .contact_refine import geometry as G
    zero = np.zeros((len(yaw), 3)); F0 = G.fk(zero, quat, Q)                                                  # pelvis at z = 0: lowest sole point fixes the pelvis height
    pz = -F0["sole"][..., 2].min((1, 2)) + F0["radius"]                                                   # pelvis height: lowest sole point on the floor at every tick
    root_p = np.stack([zero[:, 0], zero[:, 1], pz], 1); F = G.fk(root_p, quat, Q)
    h = F["sole"][..., 2] - F["radius"]; i = h.argmin(-1)                                                     # (n,2,14) -> lowest point per foot
    low = np.take_along_axis(F["sole"], i[:, :, None, None].repeat(3, -1), -2)[:, :, 0]; st = np.take_along_axis(h, i[..., None], -1)[..., 0] < stance_thr
    Rw = R_from_rpy(tr["roll"], tr["pitch"], yaw_abs)
    cb = np.einsum("tji,tfj->tfi", Rw, F["ank_p"] - root_p[:, None])                                           # ankle-roll origin in the pelvis frame (identity stable at 10 Hz, unlike the lowest corner)
    xy = np.zeros((len(yaw), 2))
    for k in range(1, len(yaw)):                                                                              # dead reckoning: a planted stance foot does not move in the world
        use = st[k] & st[k - 1]
        xy[k] = xy[k - 1] + ((np.einsum("ij,fj->fi", Rw[k - 1], cb[k - 1]) - np.einsum("ij,fj->fi", Rw[k], cb[k]))[use].mean(0)[:2] if use.any() else 0.0)
    A = dict(h=np.take_along_axis(h, i[..., None], -1)[..., 0], pitch=sole_angles(F["ank_R"], yaw_of_quat(quat))[0], roll=sole_angles(F["ank_R"], yaw_of_quat(quat))[1])
    sel = slice(w[0], w[-1] + 1)
    out = dict(run=str(run_dir), ref=str(ref_npz), fs=fs, rows=int(len(yaw)), dance_rows=int(len(w)), note="10 Hz compact trace: no pelvis XY state -> dead-reckoned (stance-foot FK, ankle origin), yaw = integrated gyro-z; slip n/a; hf cut = fs/4",
               gyro_bias_rad_s=round(float(bias), 5), frame_map_mae_rad={int(s): round(float(np.abs(tr["ref_jp"][:, perm][sel] - q[np.clip(fr + s, 0, T - 1)][sel]).mean()), 4) for s in (-1, 0, 1)} if "ref_jp" in tr else None)
    sel = slice(w[0], w[-1] + 1)
    out["root"] = global_root_path(rp[fr[sel], :2], yaw_of_quat(rq[fr[sel]]), xy[sel], yaw[sel])
    out["root"]["note"] = "achieved XY = stance-foot FK dead reckoning (no state estimation)"
    Rf = fk_sole(rp[fr[sel]], rq[fr[sel]], q[fr[sel]], 0.0)
    z0 = float(np.percentile(Rf["h"].min(1), 5)); Rf["h"] = Rf["h"] - z0                                     # reference floor = its own static floor (padded clips float 1-2 cm above z = 0)
    out["ref_floor_m"] = round(z0, 4)
    out["contact"] = foot_contact(A["pitch"][sel], A["roll"][sel], A["h"][sel], Rf["h"] < stance_thr)
    out["ref_contact"] = foot_contact(Rf["pitch"], Rf["roll"], Rf["h"], Rf["h"] < stance_thr)
    out["slip"] = None
    if "q_cmd" in tr:
        out["hf"] = hf_oscillation(tr["q_cmd"][:, perm][sel], tr["q_policy"][:, perm][sel], fs, fs / 4, jn)
        out["lead"] = target_lead(tr["q_cmd"][:, perm][sel], Q[sel], tr["q_policy"][:, perm][sel], q[fr[sel]], names=jn)
    else:
        out["missing"] = ["q_cmd / q_policy not in the trace"]
    return out


def render_text(m: dict) -> str:
    """human-readable block (offline entry)."""
    g = lambda b, k, d=3: "-" if not m.get(b) or m[b].get(k) is None or not np.isfinite(m[b].get(k, np.nan)) else f"{m[b][k]:.{d}f}"
    L = [f"m12 V2.12 diagnostics  run={m.get('run')}  ref={m.get('ref')}", f"sampling {m.get('fs')} Hz  rows {m.get('rows')} (dance {m.get('dance_rows')})  {m.get('note')}",
         f"gyro bias {m.get('gyro_bias_rad_s')} rad/s  frame-map |ref_jp - npz q| MAE {m.get('frame_map_mae_rad')}"]
    if m.get("root"):
        L += ["[root path]  " + "  ".join(f"{k}={g('root', k, 4)}" for k in ("ref_path_m", "ach_path_m", "path_ratio", "path_log_ratio", "ref_net_m", "ach_net_m", "net_dir_cos", "end_xy_err_m",
                                                                     "ach_yaw_path_rad", "ref_yaw_path_rad", "yaw_path_ratio", "yaw_end_err_rad"))]
    for b, lab in (("contact", "robot"), ("ref_contact", "reference")):
        if m.get(b):
            L += [f"[contact {lab}]  " + "  ".join(f"{k}={g(b, k, 4)}" for k in ("stance_frac", "flat_frac", "sole_pitch_p95_deg", "sole_roll_p95_deg", "floating_p50_mm", "floating_p95_mm", "stance_precision", "stance_recall", "swing_clear_p50_mm", "swing_clear_p95_mm"))]
    L += ["[slip]  " + ("n/a on the compact trace" if not m.get("slip") else "  ".join(f"{k}={g('slip', k, 4)}" for k in ("slip_mean_mps", "slip_p95_mps", "slip_n")))]
    if m.get("hf"):
        h = m["hf"]; L += [f"[hf]  cut {h['hf_cut_hz']} Hz (observable={h['hf_observable']})  " + "  ".join(f"{k}={g('hf', k, 5)}" for k in ("hf_cmd_d2_rms_mean", "hf_cmd_d2_rms_worst", "hf_cmd_frac_mean", "hf_cmd_frac_worst", "hf_tgt_d2_rms_mean", "hf_tgt_frac_mean")),
                          f"       worst-joint hf frac cmd={h.get('hf_cmd_frac_worst_joint')} tgt={h.get('hf_tgt_frac_worst_joint')}  d2 cmd={h.get('hf_cmd_d2_worst_joint')}"]
    if m.get("lead"):
        L += [f"[lead]  " + "  ".join(f"{k}={g('lead', k, 4)}" for k in ("lead_rms_rad", "lead_max_rad", "lead_gt1rad_frac", "policy_ref_rms_rad", "policy_ref_max_rad")) + f"  worst={m['lead'].get('lead_worst_joint')}",
              "       lead>1rad share per joint: " + str(m["lead"].get("lead_gt1rad_frac_joints"))]
    if m.get("missing"):
        L.append(f"[missing] {m['missing']}")
    return "\n".join(L)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="V2.12 diagnostic metrics of a real-robot run folder (offline, CPU, no robot)")
    ap.add_argument("--trace", required=True, help="run dir with trace_compact.csv"); ap.add_argument("--ref", required=True, help="padded reference npz")
    ap.add_argument("--json", action="store_true"); ap.add_argument("--stance-thr", type=float, default=STANCE_THR_M)
    a = ap.parse_args(argv); m = real_trace(a.trace, a.ref, stance_thr=a.stance_thr)
    if a.json:
        print(json.dumps(m, default=lambda x: None if (isinstance(x, float) and not np.isfinite(x)) else (x.tolist() if hasattr(x, "tolist") else str(x)), indent=1))
    else:
        print(render_text(m))


if __name__ == "__main__":
    main()

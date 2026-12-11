"""postprocess.mapcheck - V2.11 joint-mapping anomaly detection and repair (step ``mapcheck``).

Why.  The retargeted references (Video2Robot / GMR from video-estimated SMPL-X) can carry joint-mapping defects: elbows folding beyond straight, shoulders wound to their limits,
left / right or front / back mix-ups, or whole windows where an arm points somewhere else than the human's.  This step measures them automatically (no labels) and repairs what it can:

Detection
  A. model-intrinsic (every clip):  ``elbow_backfold`` (robot elbow > 95 deg: the forearm points down-and-back, beyond straight), ``joint_at_limit`` (an arm joint within 2 deg of
     its limit for >= 3 frames), ``temporal_jump`` (an arm joint moving > 45 deg in one frame).
  B. source consistency (needs the video SMPL-X track ``<dataset dir>/smplx_track_1.npz`` next to the npz ``source`` and the SMPL-X body model, ``PM_SMPLX_MODELS``):
     the human joints are placed in the robot pelvis frame (scaled by the shoulder-width ratio) and compared with the robot FK:  ``lr_swap`` (the human left hand follows the
     robot RIGHT hand better than the left), ``fb_flip`` (mean direction agreement of the limbs < 0, or the feet pointing backwards > 10 % of the frames),
     ``arm_mismatch`` windows (upper-arm / forearm direction cos < 0.6 for >= 5 frames), ``reach_excess`` (hand > 25 cm from the scaled human hand for >= 5 frames).
Repair
  - ``arm_mismatch`` / ``reach_excess`` windows: two-point IK (shoulder pitch / roll / yaw + elbow + wrist, both arms) towards the human's scaled elbow and wrist positions,
    windowed with zero correction at the borders, joint limits / smoothness / self-collision floor kept (L-BFGS, float64, differentiable G1 FK).
  - ``elbow_backfold``: smooth compression of the elbow to <= 90 deg - margin (tanh, like refprep.ankle).
  - ``lr_swap``: the left / right arm joint columns are swapped (structural mapping error); ``fb_flip`` is REPORTED only (it needs a decision on the mapping, not a repair).
Frame count, 50 Hz, the root and every frame outside the windows are unchanged.
"""
from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import selfcol as SC


def _default_smplx_dir() -> str:
    """SMPL-X body model directory when PM_SMPLX_MODELS is not set (inside the user's dataset root)."""
    base = os.environ.get("PM_DATASETS")
    root = os.path.dirname(base) if base else os.path.join(os.path.expanduser("~"), "motion_datasets")
    return os.path.join(root, "models_smplx_v1_1", "models", "smplx")

ARM_L = [15, 16, 17, 18, 19, 20, 21]
ARM_R = [22, 23, 24, 25, 26, 27, 28]
JID = dict(pelvis=0, Lhip=1, Rhip=2, spine1=3, Lknee=4, Rknee=5, spine2=6, Lankle=7, Rankle=8, spine3=9, Lfoot=10, Rfoot=11, neck=12, Lcollar=13, Rcollar=14, head=15, Lsho=16, Rsho=17, Lelbow=18, Relbow=19, Lwrist=20, Rwrist=21)
SMPL_TO_ROBOT = [2, 0, 1]      # SMPL-X body frame: y up / x left / z forward -> robot pelvis frame: x forward / y left / z up


# source retarget envelope (GMR g1_mocap_29dof.xml joint ranges, rad; +0.05 margin): tighter than the URDF on shoulder pitch / yaw and the elbow
_SOURCE_RANGES = {"shoulder_pitch_joint": (-3.0892, 1.149), "shoulder_roll_joint": None, "shoulder_yaw_joint": (-2.0, 2.0), "elbow_joint": (-1.0472, 1.7), "wrist_roll_joint": (-1.97222, 1.97222), "wrist_pitch_joint": (-1.61443, 1.61443), "wrist_yaw_joint": (-1.61443, 1.61443)}
SOURCE_MARGIN = 0.05


def SOURCE_RANGE_ARMS(lo, hi, names=None):
    """clamp the arm entries of an IK envelope to the source model ranges (+margin); other joints untouched. `lo`/`hi` are (29,) tensors in G1_JOINT_NAMES order."""
    from pmpipe import motion_fk as MF
    names = names or MF.G1_JOINT_NAMES; lo = lo.clone(); hi = hi.clone()
    for i, n in enumerate(names):
        key = n.replace("left_", "").replace("right_", "")
        r = _SOURCE_RANGES.get(key)
        if r is None:
            continue
        if key == "shoulder_yaw_joint":                        # left: [-1.4, 2.0], right: [-2.0, 1.4]
            r = (-1.4, 2.0) if n.startswith("left") else (-2.0, 1.4)
        lo[i] = torch.maximum(lo[i], torch.tensor(r[0] - SOURCE_MARGIN)); hi[i] = torch.minimum(hi[i], torch.tensor(r[1] + SOURCE_MARGIN))
    return lo, hi


@dataclass
class MapParams:
    elbow_backfold_deg: float = 95.0       # robot elbow beyond this = folded back (the straight arm is at ~90 deg for the G1 elbow zero convention)
    elbow_repair_deg: float = 80.0         # backfold repair: compress to <= this (V2.12 audit: 88 left 33-387 frames at 85-93 deg in the references; 80 -> 0)
    limit_margin_deg: float = 2.0          # "at limit" band
    limit_min_frames: int = 3
    jump_deg: float = 45.0
    dir_cos_min: float = 0.6               # arm_mismatch: direction agreement of upper arm / forearm with the human below this
    reach_excess_m: float = 0.25
    # ---- V2.12 wide preset (research/v212/diy_repair; NOT the default of the validated profiles): reach 0.15 m + a capsule term
    wide_detect: bool = False              # True: reach threshold = wide_reach_m and frames whose min arm-arm / arm-torso capsule distance < capsule_mm also enter the windows
    wide_reach_m: float = 0.15             # wide preset reach threshold, PER HAND (max of the L / R wrist distance to the scaled human wrist)
    capsule_mm: float = 10.0               # wide_detect: min arm-arm / arm-torso capsule distance below this (mm) = capsule-close frame
    legit_hand_m: float = 0.10             # legit crossing: the human's SCALED hands closer than this (m) on a frame where the robot's hand-hand capsules touch
    legit_frac: float = 0.5                # a window is `legit_crossing` when >= this fraction of its frames are legit (hand-hand pair exempt from the IK collision term)
    min_run: int = 5
    pad_frames: int = 10
    repair: bool = True
    w_pos: float = 2e3                 # elbow (x1) and wrist (x2) position terms (m^2)
    w_dir: float = 2e2                 # upper-arm / forearm DIRECTION agreement with the human (1 - cos): keeps the IK from fixing the elbow at the cost of the forearm
    w_prior: float = 2.0
    w_d1: float = 30.0
    w_d2: float = 3e3
    w_lim: float = 1e4
    lim_margin: float = 0.02
    w_col: float = 1e6
    col_clearance: float = 0.010
    iters: int = 120
    max_window: int = 400

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------------------------------------------------------- SMPL-X FK (numpy)
_M = {}


def _smplx_model(gender="neutral"):
    d = os.environ.get("PM_SMPLX_MODELS") or _default_smplx_dir()
    if gender not in _M:
        m = np.load(f"{d}/SMPLX_{gender.upper()}.npz", allow_pickle=True)
        _M[gender] = dict(v_template=m["v_template"].astype(np.float64), shapedirs=m["shapedirs"][:, :, :10].astype(np.float64), J_regressor=m["J_regressor"].astype(np.float64), kintree=m["kintree_table"].astype(int))
    return _M[gender]


def smplx_fk(path):
    """22 body joints (root + 21) of a WHAM / 4D-Humans style SMPL-X track: dict(pos (T,22,3) world, R_root (T,3,3), fps, betas)."""
    z = np.load(path, allow_pickle=True)
    gender = str(z["gender"]) if "gender" in z.files else "neutral"
    if gender not in ("neutral", "male", "female"):
        gender = ["neutral", "male", "female"][int(gender)]
    M = _smplx_model(gender); betas = np.asarray(z["betas"], np.float64)[:10]
    v = M["v_template"] + np.einsum("vkc,c->vk", M["shapedirs"], betas); J = (M["J_regressor"] @ v)[:22]
    ro = np.asarray(z["root_orient"], np.float64); pb = np.asarray(z["pose_body"], np.float64).reshape(len(ro), 21, 3)
    pose = np.concatenate([ro[:, None], pb], 1); T = len(pose)
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_rotvec(pose.reshape(-1, 3)).as_matrix().reshape(T, 22, 3, 3)
    parent = M["kintree"][0, :22]; parent[0] = -1
    G = np.zeros((T, 22, 4, 4)); G[:, :, 3, 3] = 1
    for i in range(22):
        if parent[i] < 0:
            G[:, i, :3, :3] = R[:, i]; G[:, i, :3, 3] = J[i]
        else:
            A = np.zeros((T, 4, 4)); A[:, :3, :3] = R[:, i]; A[:, :3, 3] = J[i] - J[parent[i]]; A[:, 3, 3] = 1
            G[:, i] = G[:, parent[i]] @ A
    return dict(pos=G[:, :, :3, 3], R_root=G[:, 0, :3, :3], J=J, fps=float(z["mocap_frame_rate"]) if "mocap_frame_rate" in z.files else 30.0, betas=betas)


def find_source_track(src_npz):
    """the SMPL-X track next to the npz ``source`` pkl, or None."""
    try:
        z = np.load(src_npz, allow_pickle=True)
        if "source" not in z.files:
            return None
        d = os.path.dirname(str(np.ravel(z["source"])[0]))
        for n in ("smplx_track_1.npz", "smplx.npz"):
            f = os.path.join(d, n)
            if os.path.exists(f):
                return f
    except Exception:
        return None
    return None


# --------------------------------------------------------------------------------------------------------------------------- human <-> robot comparison
def human_pelvis_frame(H):
    """human joints relative to the pelvis, in the pelvis frame with the robot's axis convention (x fwd, y left, z up); (pos - pelvis) @ R_root is the row-vector form of R_root^T."""
    return ((H["pos"] - H["pos"][:, [0]]) @ H["R_root"])[..., SMPL_TO_ROBOT]


def estimate_time_offset(robot_z, H, fps_r, max_off_s=None):
    """offset (s) of the SMPL-X track relative to the robot clip: maximises the agreement of the ankle heights in the pelvis frame (coarse-to-fine, +-max_off_s)."""
    hp = human_pelvis_frame(H); hz = hp[:, [JID["Lankle"], JID["Rankle"]], 2].min(1); hz = (hz - hz.mean()) / (hz.std() + 1e-9)
    rz = robot_z[:, [0, 1], 2].min(1); rz = (rz - rz.mean()) / (rz.std() + 1e-9)
    T_s = len(hz) / H["fps"]; T_r = len(rz) / fps_r
    # the retarget is frame-locked to the track: the only admissible offset is a crop at the start (track longer than the clip), i.e. off in [min(0, T_s - T_r), max(0, T_s - T_r)]
    lo_o, hi_o = min(0.0, T_s - T_r), max(0.0, T_s - T_r)
    if max_off_s is not None:
        lo_o, hi_o = max(lo_o, -max_off_s), min(hi_o, max_off_s)
    best = (0.0, -2.0)
    offs = np.arange(lo_o, hi_o + 1e-9, 0.25) if hi_o > lo_o else np.array([lo_o])
    for o in offs:          # the human frame time for robot frame t is t * (1/fps_r) + o
        t_h = np.arange(len(rz)) / fps_r + o; ok = (t_h >= 0) & (t_h <= T_s - 1e-6)
        if ok.sum() < 100:
            continue
        z = np.interp(t_h[ok], np.arange(len(hz)) / H["fps"], hz)
        c = float(np.corrcoef(z, rz[ok])[0, 1])
        if c > best[1]:
            best = (float(o), c)
    o0 = best[0]
    for o in np.arange(max(lo_o, o0 - 0.25), min(hi_o, o0 + 0.25) + 1e-9, 0.05):
        t_h = np.arange(len(rz)) / fps_r + o; ok = (t_h >= 0) & (t_h <= T_s - 1e-6)
        if ok.sum() < 100:
            continue
        z = np.interp(t_h[ok], np.arange(len(hz)) / H["fps"], hz); c = float(np.corrcoef(z, rz[ok])[0, 1])
        if c > best[1]:
            best = (float(o), c)
    return best


def _dir_cos(a, b):
    return (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)


def _runs(mask, min_len):
    out = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append([int(i), int(j)])
            i = j
        else:
            i += 1
    return out


def _merge(wins, pad):
    wins = sorted(wins); out = []
    for a, b in wins:
        if out and a - out[-1][1] <= 2 * pad:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def hand_hand_pairs(T_sc):
    """indices (into T_sc['pairs']) of the left hand / wrist <-> right hand / wrist capsule pairs = the choreographed 'crossing' pairs (exempt from the repair collision term on legit frames)."""
    n = T_sc["names"]; out = []
    for k, (i, j) in enumerate(T_sc["pairs"]):
        a, b = str(n[i]), str(n[j])
        if (a.startswith("left") and b.startswith("right") or a.startswith("right") and b.startswith("left")) and all(("hand" in s or "wrist" in s) for s in (a, b)):
            out.append(k)
    return np.array(out, int)


def capsule_term(M: dict, valid, human_hh, p: MapParams):
    """wide preset inputs: per-frame min arm-arm / arm-torso capsule distance (m) of the robot, the capsule-close mask (< p.capsule_mm) and the legit-crossing mask
    (robot hand-hand capsules below the threshold AND the human's scaled hands < p.legit_hand_m apart).  Returns dict(dmin, close, legit, human_hh)."""
    T_sc = SC.tables(); sel = np.isin(T_sc["klass"], ("arm_arm", "arm_torso")); hh_pairs = hand_hand_pairs(T_sc)
    RP, RR = SC.fk_bodies(M["root_p"], M["root_q"], np.asarray(M["q"], float)); D = SC.pair_distances(RP, RR, T_sc)
    dmin = D[:, sel].min(1); dmin_hh = D[:, hh_pairs].min(1); thr = p.capsule_mm * 1e-3
    close = (dmin < thr) & valid
    legit = close & (dmin_hh < thr) & (human_hh < p.legit_hand_m)
    return dict(dmin=dmin, dmin_hh=dmin_hh, close=close, legit=legit, human_hh=human_hh)


def build_windows(mismatch_bad, reach_bad, cap_bad, legit, p: MapParams, T: int):
    """repair windows = merged runs (>= min_run) of direction-mismatch / reach frames, PLUS the capsule-close runs in the wide preset, padded; each window carries the legit-crossing flag."""
    mm = np.asarray(mismatch_bad, bool); reach_bad = np.asarray(reach_bad, bool); legit = np.asarray(legit, bool)
    runs_wide = _runs(np.asarray(cap_bad, bool), p.min_run) if p.wide_detect else []
    wins = _merge(_runs(mm, p.min_run) + _runs(reach_bad, p.min_run) + runs_wide, p.pad_frames)
    return [dict(start=a, end=b, frames=b - a, legit_crossing=bool(legit[a:b].mean() >= p.legit_frac), legit_frames=int(legit[a:b].sum()),
                 reach_frames=int(reach_bad[a:b].sum()), mismatch_frames=int(mm[a:b].sum())) for a, b in [[max(0, a), min(T, b)] for a, b in wins]]
def detect(M: dict, src_npz, p: MapParams | None = None, log=print) -> dict:
    """M: loaded motion; src_npz: the native npz (for ``source`` -> SMPL-X track).  Returns dict(flags, masks, windows, metrics, source)."""
    p = p or MapParams(); fps = M["fps"]; q = np.asarray(M["q"], float); T = len(q); names = M["joint_names"]
    jn = {str(n): i for i, n in enumerate(names)}; arms = ARM_L + ARM_R
    from ..refprep.common import joint_limits
    lo, hi = joint_limits()
    det = dict(params=p.as_dict(), frames=T, flags={}, metrics={}, windows=[], masks={})
    # ---- A. model-intrinsic
    el = [jn["left_elbow_joint"], jn["right_elbow_joint"]]
    back = (q[:, el] > np.radians(p.elbow_backfold_deg)).any(1); det["masks"]["elbow_backfold"] = back
    near = ((q[:, arms] - lo[arms]) < np.radians(p.limit_margin_deg)) | ((hi[arms] - q[:, arms]) < np.radians(p.limit_margin_deg))
    at_lim = near.any(1); det["masks"]["joint_at_limit"] = at_lim
    lim_runs = _runs(at_lim, p.limit_min_frames); lim_joints = sorted({names[arms[k]] for k in range(len(arms)) if near[:, k].any()})
    jump = (np.abs(np.diff(q[:, arms], axis=0)) > np.radians(p.jump_deg)).any(1); jump = np.r_[jump, False]; det["masks"]["temporal_jump"] = jump
    det["metrics"].update(elbow_backfold_frames=int(back.sum()), elbow_backfold_runs=_runs(back, 1)[:20], elbow_min_max_deg=[float(np.degrees(q[:, el].min())), float(np.degrees(q[:, el].max()))],
                          joint_at_limit_frames=int(at_lim.sum()), joint_at_limit_runs=lim_runs[:20], joints_near_limit=lim_joints, temporal_jump_frames=int(jump.sum()))
    det["flags"]["elbow_backfold"] = bool(back.any()); det["flags"]["joint_at_limit"] = bool(len(lim_runs)); det["flags"]["temporal_jump"] = bool(jump.any())
    # ---- B. source consistency
    track = find_source_track(src_npz); det["source_track"] = track
    if track is None or not os.path.exists((os.environ.get("PM_SMPLX_MODELS") or _default_smplx_dir()) + "/SMPLX_NEUTRAL.npz"):
        det["flags"]["source_available"] = False; det["metrics"]["note"] = "no SMPL-X track / model next to the source: only model-intrinsic checks"
        return det
    det["flags"]["source_available"] = True
    H = smplx_fk(track); hp = human_pelvis_frame(H)
    RP, RR = SC.fk_bodies(M["root_p"], M["root_q"], q)
    m = load_model(); bn = [m.body(i).name for i in range(1, m.nbody)]; b = {n: i for i, n in enumerate(bn)}
    Rr = SC.quat_wxyz_to_R(np.asarray(M["root_q"], float)); rp = np.asarray(M["root_p"], float)
    tr = np.einsum("tji,tbj->tbi", Rr, RP - rp[:, None])               # robot bodies in the pelvis frame (x fwd, y left, z up)
    off, corr = estimate_time_offset(tr[:, [b["left_ankle_roll_link"], b["right_ankle_roll_link"]]], H, fps)
    t_h = np.arange(T) / fps + off; valid = (t_h >= 0) & (t_h <= (len(hp) - 1) / H["fps"]); det["metrics"]["time_offset_s"] = off; det["metrics"]["offset_corr"] = corr
    def hs(j):
        return np.stack([np.interp(t_h, np.arange(len(hp)) / H["fps"], hp[:, JID[j], k]) for k in range(3)], 1)
    s = np.linalg.norm(tr[:, b["left_shoulder_pitch_link"]] - tr[:, b["right_shoulder_pitch_link"]], axis=1).mean() / (np.linalg.norm(hp[:, JID["Lsho"]] - hp[:, JID["Rsho"]], axis=1).mean() + 1e-9)
    det["metrics"]["scale"] = float(s)
    pairs = [("Lhip", "left_hip_pitch_link"), ("Rhip", "right_hip_pitch_link"), ("Lsho", "left_shoulder_pitch_link"), ("Rsho", "right_shoulder_pitch_link"), ("Lelbow", "left_elbow_link"), ("Relbow", "right_elbow_link"), ("Lwrist", "left_wrist_yaw_link"), ("Rwrist", "right_wrist_yaw_link"),
             ("Lankle", "left_ankle_roll_link"), ("Rankle", "right_ankle_roll_link"), ("Lknee", "left_knee_link"), ("Rknee", "right_knee_link")]
    hum = {h: hs(h) * s for h, _ in pairs}; rob = {r: tr[:, b[r]] for _, r in pairs}
    v = valid[:, None]
    # L/R swap: the human left hand should follow the robot left hand better than the right one (lateral coordinate y)
    cL = [float(np.corrcoef(hum["Lwrist"][valid, 1], rob[r][valid, 1])[0, 1]) for r in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
    cR = [float(np.corrcoef(hum["Rwrist"][valid, 1], rob[r][valid, 1])[0, 1]) for r in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
    det["metrics"]["lr_corr"] = dict(humanL_vs_robotLR=cL, humanR_vs_robotLR=cR); det["flags"]["lr_swap"] = bool(cL[1] > cL[0] + 0.2 and cR[0] > cR[1] + 0.2)
    # limb direction agreement (front / back distortion shows as negative agreement along the chain)
    agree = {}
    for h0, h1, r0, r1 in [("Lsho", "Lelbow", "left_shoulder_pitch_link", "left_elbow_link"), ("Rsho", "Relbow", "right_shoulder_pitch_link", "right_elbow_link"), ("Lelbow", "Lwrist", "left_elbow_link", "left_wrist_yaw_link"),
                           ("Relbow", "Rwrist", "right_elbow_link", "right_wrist_yaw_link"), ("Lhip", "Lknee", "left_hip_pitch_link", "left_knee_link"), ("Rhip", "Rknee", "right_hip_pitch_link", "right_knee_link"),
                           ("Lknee", "Lankle", "left_knee_link", "left_ankle_roll_link"), ("Rknee", "Rankle", "right_knee_link", "right_ankle_roll_link")]:
        hu, hv = (hs(h0) * s if h0 not in hum else hum[h0]), (hs(h1) * s if h1 not in hum else hum[h1])
        agree[f"{h0}-{h1}"] = _dir_cos(hu - hv, rob[r0] - rob[r1])
    mean_agree = {k: float(np.nanmean(a[valid])) for k, a in agree.items()}; det["metrics"]["direction_agreement"] = mean_agree
    det["flags"]["fb_flip"] = bool(np.mean(list(mean_agree.values())) < 0)
    toe_R = np.stack([RR[:, b["left_ankle_roll_link"]], RR[:, b["right_ankle_roll_link"]]], 1)[:, :, :, 0]      # ankle x-axes (toe direction) of both feet
    feet_back = ((toe_R * Rr[:, None, :, 0]).sum(-1) < 0).all(1); det["metrics"]["feet_pointing_back_frac"] = float(feet_back.mean()); det["flags"]["feet_backwards"] = bool(feet_back.mean() > 0.10)
    # arm mismatch windows
    ua_bad = ((agree["Lsho-Lelbow"] < p.dir_cos_min) | (agree["Rsho-Relbow"] < p.dir_cos_min)) & valid
    fa_bad = ((agree["Lelbow-Lwrist"] < p.dir_cos_min) | (agree["Relbow-Rwrist"] < p.dir_cos_min)) & valid
    reach = np.linalg.norm(hum["Lwrist"] - rob["left_wrist_yaw_link"], axis=1) * valid + np.linalg.norm(hum["Rwrist"] - rob["right_wrist_yaw_link"], axis=1) * valid
    # default preset: SUM of both wrist distances > reach_excess_m (validated profiles, unchanged); wide preset: PER HAND (max of L / R) > wide_reach_m (the armscan criterion;
    # the sum at 0.15 would flag 98 % of diy_full because the retargeted wrists sit 88-135 mm from the scaled human wrists on average)
    reach_thr = p.wide_reach_m if p.wide_detect else p.reach_excess_m
    reach_bad = ((np.maximum(np.linalg.norm(hum["Lwrist"] - rob["left_wrist_yaw_link"], axis=1), np.linalg.norm(hum["Rwrist"] - rob["right_wrist_yaw_link"], axis=1)) > reach_thr) if p.wide_detect else (reach > reach_thr)) & valid
    # capsule term (always measured; enters the windows only in the wide preset) + legit crossing (human's scaled hands < legit_hand_m while the robot's hand-hand capsules touch)
    cap = capsule_term(M, valid, np.linalg.norm(hum["Lwrist"] - hum["Rwrist"], axis=1), p)
    cap_bad = cap["close"] & valid; legit = cap["legit"]
    det["masks"].update(arm_direction_mismatch=ua_bad | fa_bad, upper_arm_mismatch=ua_bad, forearm_mismatch=fa_bad, reach_excess=reach_bad, capsule_close=cap_bad, legit_crossing=legit)
    det["metrics"].update(upper_arm_mismatch_frames=int(ua_bad.sum()), forearm_mismatch_frames=int(fa_bad.sum()), reach_excess_frames=int(reach_bad.sum()), reach_threshold_m=float(reach_thr), reach_definition="per_hand_max" if p.wide_detect else "sum_both_wrists",
                          capsule_close_frames=int(cap_bad.sum()), capsule_min_mm=float(cap["dmin"].min() * 1e3), legit_crossing_frames=int(legit.sum()), human_hand_hand_min_m=float(cap["human_hh"].min()),
                          wrist_rms_m=float(np.sqrt((((hum["Lwrist"] - rob["left_wrist_yaw_link"]) ** 2).sum(1) * valid).sum() / max(valid.sum(), 1))),
                          wrist_rms_R_m=float(np.sqrt((((hum["Rwrist"] - rob["right_wrist_yaw_link"]) ** 2).sum(1) * valid).sum() / max(valid.sum(), 1))))
    det["windows"] = build_windows(ua_bad | fa_bad, reach_bad, cap_bad, legit, p, T); wins = [[w["start"], w["end"]] for w in det["windows"]]
    det["flags"]["arm_mismatch"] = bool(len(wins)); det["_legit"] = legit
    det["_human"] = dict(hum=hum, valid=valid, off=off)
    log(f"[mapcheck] source track {os.path.basename(track)} (offset {off:+.2f} s, corr {corr:.2f}, scale {s:.3f}); backfold {int(back.sum())} f, at-limit {int(at_lim.sum())} f {lim_joints}, jumps {int(jump.sum())}; "
        f"L/R corr L={np.round(cL, 2).tolist()} R={np.round(cR, 2).tolist()}, mean direction agreement {np.mean(list(mean_agree.values())):.2f}, feet back {det['metrics']['feet_pointing_back_frac'] * 100:.1f} %; "
        f"arm mismatch {int((ua_bad | fa_bad).sum())} f, reach {int(reach_bad.sum())} f (> {reach_thr:.2f} m), capsule-close {int(cap_bad.sum())} f (min {cap['dmin'].min() * 1e3:.1f} mm, wide {'on' if p.wide_detect else 'off'}), "
        f"legit crossing {int(legit.sum())} f -> windows {wins}")
    return det


# --------------------------------------------------------------------------------------------------------------------------- repair
def repair(M: dict, det: dict, p: MapParams | None = None, log=print) -> dict:
    """joint corrections: backfold compression everywhere + two-point arm IK on the mismatch windows.  Returns dict(q, info)."""
    p = p or MapParams(); q = np.asarray(M["q"], float).copy(); T = len(q); fps = M["fps"]; names = M["joint_names"]; jn = {str(n): i for i, n in enumerate(names)}
    info = dict(backfold=dict(changed_frames=0), windows=[], changed_frames=0)
    # ---- elbow backfold: tanh compression to <= repair_deg
    for nm in ("left_elbow_joint", "right_elbow_joint"):
        j = jn[nm]; x = q[:, j]; cap = np.radians(p.elbow_repair_deg)
        over = x > cap
        if over.any():
            q[:, j] = np.where(over, cap + 0.08 * np.tanh((x - cap) / 0.08), x); info["backfold"][nm] = dict(frames=int(over.sum()), max_before_deg=float(np.degrees(x.max())), max_after_deg=float(np.degrees(q[:, j].max())))
            info["backfold"]["changed_frames"] += int(over.sum())
    if not p.repair or not det.get("windows"):
        info["changed_frames"] = int((np.abs(q - M["q"]).max(1) > 1e-9).sum()); return dict(q=q, info=info)
    # ---- arm IK on the windows
    from ..motionproc.recon import G1Torch
    from .feasible import seg_dist_t
    g = G1Torch(); m = load_model(); bn = [m.body(i).name for i in range(1, m.nbody)]; b = {n: i for i, n in enumerate(bn)}
    T_sc = SC.tables(); gb = torch.tensor(T_sc["body"]); gp0 = torch.tensor(T_sc["p0"]); gp1 = torch.tensor(T_sc["p1"]); pi_ = torch.tensor(T_sc["pairs"][:, 0]); pj_ = torch.tensor(T_sc["pairs"][:, 1]); rr_ = torch.tensor(T_sc["r"][T_sc["pairs"][:, 0]] + T_sc["r"][T_sc["pairs"][:, 1]])
    hum = det["_human"]["hum"]; rp = np.asarray(M["root_p"], float); Rr = SC.quat_wxyz_to_R(np.asarray(M["root_q"], float))
    arm_idx = np.array(ARM_L + ARM_R); tgt_el = np.stack([hum["Lelbow"], hum["Relbow"]], 1); tgt_wr = np.stack([hum["Lwrist"], hum["Rwrist"]], 1)
    tgt_sh = np.stack([hum["Lsho"], hum["Rsho"]], 1)
    lo = torch.tensor(g.q_lo) + p.lim_margin; hi = torch.tensor(g.q_hi) - p.lim_margin
    for w in det["windows"]:
        s_, e_ = w["start"], w["end"]; W = e_ - s_
        chunks = [(s_, e_)] if W <= p.max_window else [(c, min(e_, c + p.max_window)) for c in range(s_, e_, p.max_window - 40)]
        for ca, cb in chunks:
            Wc = cb - ca; q0 = q[ca:cb].copy(); Q0 = torch.as_tensor(q0); rp_w = torch.as_tensor(rp[ca:cb]); R_w = torch.as_tensor(Rr[ca:cb])
            # human targets -> world (robot pelvis pose); ramped weights (0 at the window borders)
            u = np.minimum(np.arange(Wc), np.arange(Wc)[::-1]) + 1; ramp = np.minimum(u / (p.pad_frames + 1), 1.0)
            to_w = lambda t: torch.as_tensor(rp[ca:cb, None, :] + np.einsum("tij,tkj->tki", Rr[ca:cb], t[ca:cb]))
            Tw, Tw_wr, Tw_sh = to_w(tgt_el), to_w(tgt_wr), to_w(tgt_sh)
            hu_dir = (tgt_el[ca:cb] - tgt_sh[ca:cb]) / (np.linalg.norm(tgt_el[ca:cb] - tgt_sh[ca:cb], axis=2, keepdims=True) + 1e-9); hf_dir = (tgt_wr[ca:cb] - tgt_el[ca:cb]) / (np.linalg.norm(tgt_wr[ca:cb] - tgt_el[ca:cb], axis=2, keepdims=True) + 1e-9)
            hu_dir = torch.as_tensor(np.einsum("tij,tkj->tki", Rr[ca:cb], hu_dir)); hf_dir = torch.as_tensor(np.einsum("tij,tkj->tki", Rr[ca:cb], hf_dir))      # human limb directions in the world frame
            wt = torch.as_tensor(ramp)[:, None]
            # V2.12: hand-hand pair exempt from the collision floor on the legit-crossing frames (the human's scaled hands also < legit_hand_m apart: a choreographed crossing,
            # not a mapping defect); every other pair / frame keeps the floor
            legit = det.get("_legit"); col_w = torch.ones(Wc, len(pi_))
            if legit is not None and np.asarray(legit[ca:cb]).any():
                rows = torch.nonzero(torch.as_tensor(np.asarray(legit[ca:cb], bool))).flatten(); cols = torch.as_tensor(hand_hand_pairs(T_sc))
                ex = torch.zeros(Wc, len(pi_), dtype=torch.bool); ex[rows[:, None], cols[None, :]] = True; col_w = (~ex).float()
            lo_ = torch.minimum(lo, Q0.min(0).values); hi_ = torch.maximum(hi, Q0.max(0).values)
            # V2.12 audit: the IK envelope is also bounded by the SOURCE retarget model (GMR g1_mocap_29dof.xml: shoulder pitch <= +1.149, yaw <= 2.0 / 1.4 rad,
            # elbow <= 1.7): with the URDF limits alone the repair wound the right shoulder pitch to +152 deg on KUN (the source never exceeds +66 deg)
            src_lo, src_hi = SOURCE_RANGE_ARMS(lo_, hi_)
            lo_ = torch.maximum(lo_, src_lo); hi_ = torch.minimum(hi_, src_hi)
            x = torch.zeros(Wc - 2, 14, requires_grad=True)

            def full(d):
                return torch.cat([torch.zeros(1, 14), d, torch.zeros(1, 14)], 0)
            el_b = [b["left_elbow_link"], b["right_elbow_link"]]; wr_b = [b["left_wrist_yaw_link"], b["right_wrist_yaw_link"]]; sh_b = [b["left_shoulder_pitch_link"], b["right_shoulder_pitch_link"]]

            def terms(xv):
                dq = full(xv); qq = Q0.clone(); qq[:, arm_idx] = qq[:, arm_idx] + dq
                xx, RRb = g.fk(rp_w, R_w, qq)
                e_el = (xx[:, el_b] - Tw).pow(2).sum(-1); e_wr = (xx[:, wr_b] - Tw_wr).pow(2).sum(-1)
                pos = (wt * (e_el + 2.0 * e_wr)).sum()
                ua = xx[:, el_b] - xx[:, sh_b]; fa = xx[:, wr_b] - xx[:, el_b]
                cos_d = (ua * hu_dir).sum(-1) / (ua.norm(dim=-1) + 1e-9) + (fa * hf_dir).sum(-1) / (fa.norm(dim=-1) + 1e-9)
                dir_t = (wt * (2.0 - cos_d)).sum()
                d1 = (dq[1:] - dq[:-1]).pow(2).sum(); d2 = (dq[2:] - 2 * dq[1:-1] + dq[:-2]).pow(2).sum()
                lim = (torch.relu(qq[:, arm_idx] - hi_[arm_idx]) ** 2 + torch.relu(lo_[arm_idx] - qq[:, arm_idx]) ** 2).sum()
                A = xx[:, gb] + torch.einsum("tgij,gj->tgi", RRb[:, gb], gp0); B_ = xx[:, gb] + torch.einsum("tgij,gj->tgi", RRb[:, gb], gp1)
                D = seg_dist_t(A[:, pi_], B_[:, pi_], A[:, pj_], B_[:, pj_]) - rr_
                col = (col_w * torch.relu(p.col_clearance - D).pow(2)).sum()
                tot = p.w_pos * pos + p.w_dir * dir_t + p.w_prior * (dq * dq).sum() + p.w_d1 * d1 + p.w_d2 * d2 + p.w_lim * lim + p.w_col * col
                f = lambda t: float(t.detach())
                return tot, dict(pos=f(pos), dir=f(dir_t), d1=f(d1), d2=f(d2), lim=f(lim), col=f(col), el_err=float((xx[:, el_b] - Tw).norm(dim=-1).mean().detach()), wr_err=float((xx[:, wr_b] - Tw_wr).norm(dim=-1).mean().detach()))
            opt = torch.optim.LBFGS([x], lr=1, max_iter=p.iters, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

            def closure():
                opt.zero_grad(); L, _ = terms(x); L.backward(); return L
            opt.step(closure)
            with torch.no_grad():
                L, tm = terms(x)
            dq = full(x.detach()).numpy(); qn = q0.copy(); qn[:, arm_idx] = np.clip(q0[:, arm_idx] + dq, np.minimum(np.array(g.q_lo)[arm_idx], q0[:, arm_idx]), np.maximum(np.array(g.q_hi)[arm_idx], q0[:, arm_idx])); q[ca:cb] = qn
            info["windows"].append(dict(start=ca, end=cb, legit_exempt_frames=int(np.asarray(legit[ca:cb]).sum()) if legit is not None else 0, **tm))
            log(f"[mapcheck] IK window {ca}-{cb}: elbow err {tm['el_err'] * 1e3:.0f} mm, wrist err {tm['wr_err'] * 1e3:.0f} mm, direction deficit {tm['dir']:.2f}, max|dq| {np.degrees(np.abs(qn - q0).max()):.1f} deg, col {tm['col']:.4f}"
                + (f", hand-hand exempt on {int(np.asarray(legit[ca:cb]).sum())} legit frames" if legit is not None and np.asarray(legit[ca:cb]).any() else ""))
    # V2.12: the IK may fold the elbow back past the cap again (diy_full: up to 101 deg inside the source envelope + margin) -> compress once more after the windows
    for nm in ("left_elbow_joint", "right_elbow_joint"):
        j = jn[nm]; x = q[:, j]; cap = np.radians(p.elbow_repair_deg); over = x > cap
        if over.any():
            q[:, j] = np.where(over, cap + 0.08 * np.tanh((x - cap) / 0.08), x); info["backfold"][nm] = dict(info["backfold"].get(nm, {}), post_ik_frames=int(over.sum()), max_after_deg=float(np.degrees(q[:, j].max())))
    info["changed_frames"] = int((np.abs(q - M["q"]).max(1) > 1e-9).sum())
    return dict(q=q, info=info)


def load_model():
    from ..motion_fk import load_g1_model
    return load_g1_model()

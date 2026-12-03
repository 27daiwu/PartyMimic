"""postprocess.rootdyn - root-level physical plausibility of a reference: detection + repair of retargeting / tracking defects (PartyMimic V2.10, step ``rootdyn``).

Detected (per frame, all thresholds in RootParams):
  glitch       isolated pose jumps: a frame (or a run of <= max_glitch frames, incl. the first / last frames) whose transitions to BOTH neighbours are outliers while
               the transition that skips it is normal (e.g. shuo_ai_ni_full frames 0-1: pelvis tilt 0.77 rad, root 37.8 m/s; diy_full frame 0: joints 16.4 rad/s)
  teleport     root linear speed > v_max or root angular speed > w_max between two frames (not explained by a glitch)
  height       pelvis z > z_abs, or > z_hi for longer than hi_max_s (a jump apex lasts far less)
  failure      a lead / tail segment in which teleport / height anomalies are dense (>= fail_frac of a fail_win_s window) and that reaches the clip boundary: the
               source tracker lost the person (shuo_ai_ni_full from frame ~7858: root travels 150 m, pelvis up to 6 m)
Repaired:
  glitch runs  -> interior: linear (root p, joints) / slerp (root q) interpolation between the good neighbours; first / last frames: HOLD of the first / last good frame
                  (the padded lead-in holds frame 0 anyway, so the clip now starts at rest from a consistent pose)
  teleports    -> the same interpolation over the run (+-1 frame) when the run is short (<= max_teleport frames); longer runs are reported (not invented)
  failure      -> CROP of the lead / tail segment (minus crop_margin_s more frames); the ONLY operation that changes the frame count, reported with the original
                  frame range, never applied to the interior of a clip
The CoM / support consistency is handled by the balance term of ``feasible`` (it needs the joint optimiser); this module only measures it (``support_stats``).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from . import selfcol as SC


@dataclass
class RootParams:
    v_max: float = 4.0            # m/s root linear speed (G1 / human dance: < 2.5 m/s; flights included)
    w_max: float = 25.0           # rad/s root angular speed (WBST's real tumbling turn peaks at 15.7 rad/s; shuo_ai_ni_full's frame-0 glitch is 43.5 rad/s)
    glitch_ratio: float = 5.0     # transition magnitude vs the median of the neighbouring transitions
    glitch_abs: float = 1.0       # ... and >= this in normalised units (1 = 1.0 m/s | 5 rad/s root | 8 rad/s joint)
    max_glitch: int = 3
    max_teleport: int = 5
    z_hi: float = 1.25
    hi_max_s: float = 0.6
    z_abs: float = 2.0
    fail_win_s: float = 1.0
    fail_frac: float = 0.3
    crop_margin_s: float = 0.3
    ramp_v_min: float = 1.2       # m/s: the tail crop also drops the ramp into a failure (root speed above max(ramp_v_min, ramp_v_factor * p99 of the clean part))
    ramp_v_factor: float = 1.5
    allow_crop: bool = True

    def as_dict(self):
        return asdict(self)


def _quat_angle(q1, q2):
    d = np.abs((q1 * q2).sum(-1)).clip(0, 1); return 2 * np.arccos(d)


def transitions(root_p, root_q, q, fps):
    """per transition i -> i+1: root speed (m/s), root angular speed (rad/s), max joint speed (rad/s), normalised magnitude."""
    v = np.linalg.norm(np.diff(root_p, axis=0), axis=1) * fps
    w = _quat_angle(root_q[:-1], root_q[1:]) * fps
    j = np.abs(np.diff(q, axis=0)).max(1) * fps
    return v, w, j, np.maximum.reduce([v / 1.0, w / 5.0, j / 8.0])


def _skip_mag(root_p, root_q, q, fps, a, b):
    """normalised magnitude of the transition a -> b (b > a), per frame of time"""
    k = (b - a)
    v = np.linalg.norm(root_p[b] - root_p[a]) * fps / k; w = _quat_angle(root_q[a], root_q[b]) * fps / k; j = np.abs(q[b] - q[a]).max() * fps / k
    return max(v / 1.0, w / 5.0, j / 8.0)


def detect(root_p, root_q, q, fps, p: RootParams | None = None) -> dict:
    p = p or RootParams(); F = len(q)
    v, w, j, m = transitions(root_p, root_q, q, fps)
    med = np.array([np.median(m[max(0, i - 12):i + 13]) for i in range(len(m))]) + 1e-3
    out = dict(glitch=[], teleport=[], height=[], failure=[])
    # ---- glitch runs: start a, length L (frames a..a+L-1 bad); boundary runs only need ONE outlier side
    bad = np.zeros(F, bool); i = 0
    ref = lambda k: max(np.median(m[max(0, k - 12):k + 13]), 1e-3)
    for a in range(F):
        if bad[a]:
            continue
        for L in range(1, p.max_glitch + 1):
            b = a + L  # first good frame after the run
            if a == 0:
                if b >= F - 1:
                    break
                ok = m[b - 1] > max(p.glitch_ratio * ref(b + 1), p.glitch_abs) and m[b] < 0.5 * m[b - 1]
            elif b >= F:
                ok = m[a - 1] > max(p.glitch_ratio * ref(a - 2), p.glitch_abs) and (a < 2 or m[a - 2] < 0.5 * m[a - 1])
            else:
                lo = max(p.glitch_ratio * ref(a), p.glitch_abs)
                ok = m[a - 1] > lo and m[b - 1] > lo and _skip_mag(root_p, root_q, q, fps, a - 1, b) < 0.5 * min(m[a - 1], m[b - 1])
            if ok:
                bad[a:b] = True; out["glitch"].append([int(a), int(min(b, F))]); break
    # ---- teleports (outside glitches)
    tele = ((v > p.v_max) | (w > p.w_max)); tele_f = np.zeros(F, bool); tele_f[1:] |= tele; tele_f[:-1] |= tele; tele_f &= ~bad
    out["teleport"] = SC.events(tele_f, fps, gap=0)
    # ---- abnormal height
    z = root_p[:, 2]; hi = z > p.z_hi; runs = SC.events(hi, fps, gap=0)
    hmask = (z > p.z_abs).copy()
    for a, b, s in runs:
        if s > p.hi_max_s:
            hmask[a:b + 1] = True
    out["height"] = SC.events(hmask, fps, gap=0)
    # ---- failure segments touching the clip boundary (dense anomalies)
    anom = (tele_f | hmask).astype(float); W = max(int(p.fail_win_s * fps), 1)
    dens = np.convolve(anom, np.ones(W) / W, mode="same"); dense = dens >= p.fail_frac
    if dense.any():
        idx = np.where(dense)[0]
        # tail: from the first dense frame of the last dense run that is followed only by anomalies-or-dense
        runs = SC.events(dense, fps, gap=int(2 * fps))
        a, b, _ = runs[-1]
        if b >= F - 1 - W or anom[b:].mean() > 0.5:
            start = a
            # walk back to the last frame before the anomalies began
            k = start
            while k > 0 and anom[max(0, k - W // 2):k].mean() > 0:
                k -= 1
            # ... and further back over the ramp INTO the failure: root speed above the clip's own clean range (shuo_ai_ni_full: 2 m/s steps from ~7813 while the
            # clean part has p99.9 = 1.05 m/s), then the crop margin
            clean = v < p.v_max; clean[max(0, k - 1):] = False
            vthr = max(p.ramp_v_min, p.ramp_v_factor * float(np.percentile(v[clean], 99))) if clean.sum() > 50 else p.ramp_v_min
            while k > 1 and v[max(0, k - 6):k - 1].max() > vthr:
                k -= 1
            k = max(0, k - int(p.crop_margin_s * fps))
            out["failure"].append(dict(kind="tail", start=int(k), end=int(F), seconds=round((F - k) / fps, 2), ramp_speed_thr=round(vthr, 3)))
        a0, b0, _ = runs[0]
        if a0 <= W and not (out["failure"] and out["failure"][0]["start"] <= b0):
            end = min(F, b0 + 1 + int(p.crop_margin_s * fps))
            out["failure"].append(dict(kind="lead", start=0, end=int(end), seconds=round(end / fps, 2)))
    out["stats"] = dict(root_speed_max=float(v.max()), root_speed_max_frame=int(v.argmax()), root_ang_speed_max=float(w.max()), joint_speed_max=float(j.max()),
                        z_max=float(z.max()), z_max_frame=int(z.argmax()), first_transition=dict(root_speed=float(v[0]), root_ang_speed=float(w[0]), joint_speed=float(j[0])))
    return out


def _slerp(q0, q1, u):
    d = float(np.dot(q0, q1))
    if d < 0:
        q1 = -q1; d = -d
    if d > 0.9995:
        r = q0 + u * (q1 - q0); return r / np.linalg.norm(r)
    th = np.arccos(d); return (np.sin((1 - u) * th) * q0 + np.sin(u * th) * q1) / np.sin(th)


def interpolate(root_p, root_q, q, a, b):
    """replace frames [a, b) by interpolation between frames a-1 and b (or hold at the boundaries)."""
    F = len(q)
    if a == 0 and b >= F:
        return
    if a == 0:
        root_p[:b] = root_p[b]; root_q[:b] = root_q[b]; q[:b] = q[b]; return
    if b >= F:
        root_p[a:] = root_p[a - 1]; root_q[a:] = root_q[a - 1]; q[a:] = q[a - 1]; return
    for k in range(a, b):
        u = (k - a + 1) / (b - a + 1)
        root_p[k] = (1 - u) * root_p[a - 1] + u * root_p[b]; q[k] = (1 - u) * q[a - 1] + u * q[b]; root_q[k] = _slerp(root_q[a - 1], root_q[b], u)


def repair(root_p, root_q, q, fps, p: RootParams | None = None, log=print) -> dict:
    """detect + repair.  Returns dict(root_p, root_q, q, crop=[a, b) | None, info).  Inputs are not modified."""
    p = p or RootParams(); rp, rq, qq = (np.array(x, float, copy=True) for x in (root_p, root_q, q)); F = len(qq)
    D0 = detect(rp, rq, qq, fps, p); info = dict(params=p.as_dict(), before={k: v for k, v in D0.items()}, actions=[])
    crop = [0, F]
    if p.allow_crop:
        for f in D0["failure"]:
            if f["kind"] == "tail":
                crop[1] = min(crop[1], f["start"])
            else:
                crop[0] = max(crop[0], f["end"])
        if crop != [0, F]:
            if crop[1] - crop[0] < int(2 * fps):
                raise ValueError(f"rootdyn: the usable part {crop} is shorter than 2 s; the reference is unusable")
            info["actions"].append(dict(action="crop", keep=[int(crop[0]), int(crop[1])], dropped_s=round((F - (crop[1] - crop[0])) / fps, 2)))
            log(f"[rootdyn] tracking-failure segment(s) {D0['failure']}: keep frames [{crop[0]}, {crop[1]}) ({(crop[1] - crop[0]) / fps:.2f} s of {F / fps:.2f} s)")
    rp, rq, qq = rp[crop[0]:crop[1]], rq[crop[0]:crop[1]], qq[crop[0]:crop[1]]
    for _ in range(3):   # a held / interpolated run can expose the next bad frame (shuo_ai_ni_full: frames 0-1, then 2)
        D1 = detect(rp, rq, qq, fps, p)
        if not D1["glitch"]:
            break
        for a, b in D1["glitch"]:
            interpolate(rp, rq, qq, a, b); info["actions"].append(dict(action="glitch", frames=[int(a + crop[0]), int(b + crop[0])]))
    D2 = detect(rp, rq, qq, fps, p)
    for a, b, s in D2["teleport"]:
        if b - a + 1 <= p.max_teleport:
            interpolate(rp, rq, qq, max(a, 1) if a > 0 else 0, min(b + 1, len(qq))); info["actions"].append(dict(action="teleport", frames=[int(a + crop[0]), int(b + 1 + crop[0])]))
        else:
            info["actions"].append(dict(action="teleport_unrepaired", frames=[int(a + crop[0]), int(b + 1 + crop[0])]))
    info["after"] = detect(rp, rq, qq, fps, p)
    for a in info["actions"]:
        if a["action"] != "crop":
            log(f"[rootdyn] {a['action']} frames {a['frames']}")
    return dict(root_p=rp, root_q=rq, q=qq, crop=None if crop == [0, F] else crop, info=info)


def write_repaired(src, dst, R: dict) -> str:
    """intermediate native npz of the repaired (and possibly cropped) reference: every per-frame key sliced to the crop, states recomputed by the converter
    code from (root_p, root_q, q).  Used as the EFFECTIVE source of the remaining post-processing steps (their invariants are checked against it)."""
    import json
    from pathlib import Path
    from ..contact_refine import export
    z = dict(np.load(src, allow_pickle=True)); F = len(z["joint_pos"]); a, b = R["crop"] or (0, F)
    out = {k: (v[a:b] if (np.ndim(v) >= 1 and len(v) == F and k not in ("joint_names", "body_names")) else v) for k, v in z.items()}
    fps = float(np.ravel(z["fps"])[0])
    st = export.recompute_states(np.asarray(R["root_p"], float), np.asarray(R["root_q"], float), np.asarray(R["q"], float), fps)
    st["body_quat_w"] = export.sign_align(st["body_quat_w"], out["body_quat_w"]).astype(np.float32)
    for k, v in st.items():
        out[k] = v.astype(out[k].dtype) if k in out else v
    out["rootdyn_info"] = np.array(json.dumps(dict(source=str(src), crop=R["crop"], actions=R["info"]["actions"]), default=str))
    Path(dst).parent.mkdir(parents=True, exist_ok=True); np.savez(dst, **out); return str(dst)

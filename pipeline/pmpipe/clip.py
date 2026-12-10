#!/usr/bin/env python3
"""V1.9 A line: low-risk CONTIGUOUS CLIP of a dance reference (generic, dance independent; the source files are never modified).

A clip is  [optional blend-in  stance -> clip start]  +  [dance frames start..end]  +  [optional blend-out  clip end -> stance]
where `stance` = the dance's own first frame (the pose the real-robot hold test already proved to be compatible with WalkRun: hold 3/3 PASS, hand-back 3/3 PASS).
Everything is expressed at 50 Hz in the same layout `./pm prepare` writes (npz with joint_pos / joint_vel / body_* from the same converter FK), so the result can be used as a run's
motion (`meta.motion_dir / motion_npz`), as a Sim2Sim reference and as `motion.bin` of a deployment package.

Optional reference conditioning (both default OFF; every step is reported with before/after numbers):
  * ankle-roll soft limit  : smooth tanh knee compression of the ankle-roll reference into  +-(limit - margin)   (no hard clipping -> no velocity spike)
  * joint velocity limit   : local, smooth (gaussian) smoothing only around frames whose finite-difference speed exceeds frac x hardware limit; repeated until satisfied
No change of frame count / fps; the root trajectory and all other joints are bit-identical outside the touched joints.

CLI (main venv):  python -m pmpipe.clip build --src X.npz --out-dir D --name N --start S --end E [--blend-in S] [--blend-out S] [--ankle-margin M] [--vel-frac F]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]

# G1 hardware (deploy policy_params): joint order == dance npz order. (lo, hi, vel_limit) ; vel 0 = unknown (waist roll/pitch)
JOINTS = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
          "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
          "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
          "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
          "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"]
VEL = np.array([32, 32, 32, 20, 37, 37, 32, 32, 32, 20, 37, 37, 32, 0, 0, 37, 37, 37, 37, 37, 22, 22, 37, 37, 37, 37, 37, 22, 22], float)
ANKLE_ROLL = [JOINTS.index("left_ankle_roll_joint"), JOINTS.index("right_ankle_roll_joint")]
ANKLE_LIM = 0.2618
SHOULDER = [JOINTS.index(n) for n in JOINTS if "shoulder" in n]


# ----------------------------------------------------------------------------------------------------------------------------- math
def qmul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0); w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], -1)


def slerp(q0, q1, s):
    q0 = q0 / np.linalg.norm(q0); q1 = q1 / np.linalg.norm(q1)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
    else:
        th = np.arccos(d); q = (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)
    return q / np.linalg.norm(q)


def smoother(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * x * (10 + x * (-15 + 6 * x))   # min-jerk (zero vel/acc at both ends)


def fd_speed(q, fps=50.0):
    v = np.vstack([np.diff(q, axis=0), np.zeros((1, q.shape[1]))]) * fps
    v[-1] = v[-2]
    return v


# ----------------------------------------------------------------------------------------------------------------------------- conditioning
def soft_limit_ankle_roll(jp: np.ndarray, margin: float, knee: float | None = None) -> tuple[np.ndarray, dict]:
    """tanh knee compression of ankle roll into +-(0.2618 - margin). Identity below the knee start (slope 1, C1 continuous)."""
    top = ANKLE_LIM - margin; kn = knee if knee is not None else min(0.08, top * 0.5); k0 = top - kn
    out = jp.copy(); rep = {}
    for i in ANKLE_ROLL:
        x = jp[:, i]; a = np.abs(x); sgn = np.sign(x)
        y = np.where(a > k0, k0 + kn * np.tanh((a - k0) / kn), a) * sgn
        out[:, i] = y
        rep[JOINTS[i]] = dict(before_min_margin=float(ANKLE_LIM - a.max()), after_min_margin=float(ANKLE_LIM - np.abs(y).max()), max_change_rad=float(np.abs(y - x).max()),
                              frames_changed=int((np.abs(y - x) > 1e-4).sum()), frames_margin_lt_0p05_before=int(((ANKLE_LIM - a) < 0.05).sum()), frames_margin_lt_0p05_after=int(((ANKLE_LIM - np.abs(y)) < 0.05).sum()))
    return out, rep


# hard limits (lo, hi) of the G1 joints, deploy policy_params order (same table as results/v18_baseline/C_ankle/ankle_margin_qa.py)
LIM = np.array([(-2.5307, 2.8798), (-0.5236, 2.9671), (-2.7576, 2.7576), (-0.0873, 2.8798), (-0.8727, 0.5236), (-0.2618, 0.2618), (-2.5307, 2.8798), (-2.9671, 0.5236), (-2.7576, 2.7576), (-0.0873, 2.8798), (-0.8727, 0.5236), (-0.2618, 0.2618),
                (-2.618, 2.618), (-0.52, 0.52), (-0.52, 0.52), (-3.0892, 2.6704), (-1.5882, 2.2515), (-2.618, 2.618), (-1.0472, 2.0944), (-1.9722, 1.9722), (-1.6144, 1.6144), (-1.6144, 1.6144),
                (-3.0892, 2.6704), (-2.2515, 1.5882), (-2.618, 2.618), (-1.0472, 2.0944), (-1.9722, 1.9722), (-1.6144, 1.6144), (-1.6144, 1.6144)])


def soft_limit_joints(jp: np.ndarray, joints: list[int], margin: float, knee: float = 0.08) -> tuple[np.ndarray, dict]:
    """Generalised tanh knee compression (V1.9 A2): every listed joint is smoothly kept inside [lo+margin, hi-margin] (each side separately, identity below the knee, C1, no velocity spike)."""
    out = jp.copy(); rep = {}
    for i in joints:
        lo, hi = LIM[i]; x = jp[:, i]; y = x.copy(); kn = min(knee, (hi - lo - 2 * margin) / 4)
        t = hi - margin; k0 = t - kn; m = x > k0; y[m] = k0 + kn * np.tanh((x[m] - k0) / kn)
        t = lo + margin; k0 = t + kn; m = x < k0; y[m] = k0 - kn * np.tanh((k0 - x[m]) / kn)
        out[:, i] = y
        if np.abs(y - x).max() > 1e-4:
            rep[JOINTS[i]] = dict(before_min_margin=float(np.minimum(x - lo, hi - x).min()), after_min_margin=float(np.minimum(y - lo, hi - y).min()), max_change_rad=float(np.abs(y - x).max()), frames_changed=int((np.abs(y - x) > 1e-4).sum()))
    return out, rep


def limit_velocity(jp: np.ndarray, frac: float, fps: float = 50.0, sigma: float = 2.0, grow: int = 6, max_iter: int = 40) -> tuple[np.ndarray, dict]:
    """Locally smooth every joint whose finite-difference speed exceeds frac x hardware limit; only the neighbourhood (+-grow frames, cosine-tapered) of offending frames is touched."""
    out = jp.copy().astype(np.float64); rep = {}
    k = int(np.ceil(4 * sigma)); g = np.exp(-0.5 * (np.arange(-k, k + 1) / sigma) ** 2); g /= g.sum()
    for i in range(jp.shape[1]):
        if VEL[i] <= 0:
            continue
        thr = frac * VEL[i]; before = float(np.abs(fd_speed(out[:, i:i + 1])).max()); it = 0
        for it in range(max_iter):
            v = np.abs(fd_speed(out[:, i:i + 1]))[:, 0]
            bad = v > thr
            if not bad.any():
                break
            w = np.convolve(bad.astype(float), np.ones(2 * grow + 1) / (2 * grow + 1), "same"); w = np.clip(w * 3, 0, 1)
            pad = np.pad(out[:, i], k, mode="edge"); sm = np.convolve(pad, g, "valid")
            out[:, i] = (1 - w) * out[:, i] + w * sm
        after = float(np.abs(fd_speed(out[:, i:i + 1])).max())
        if after < before - 1e-9:
            rep[JOINTS[i]] = dict(before_max_vel=before, after_max_vel=after, limit=float(VEL[i]), iterations=it + 1, max_pos_change_rad=float(np.abs(out[:, i] - jp[:, i]).max()),
                                  frames_changed=int((np.abs(out[:, i] - jp[:, i]) > 1e-4).sum()))
    return out.astype(jp.dtype), rep


# ----------------------------------------------------------------------------------------------------------------------------- clip
def _dance_of(src) -> str | None:
    """results/<dance>/motions/... -> <dance> (the dataset directory of the dance the music comes from)."""
    p = Path(src).resolve()
    for q in p.parents:
        if q.parent.name == "results":
            return q.name
    return None


def load_motion(npz) -> dict:
    z = np.load(npz, allow_pickle=True)
    bi = [str(b) for b in z["body_names"]].index("pelvis")
    assert [str(n) for n in z["joint_names"]] == JOINTS, "joint order differs from the G1 order"
    return dict(fps=float(np.ravel(z["fps"])[0]), jp=np.asarray(z["joint_pos"], np.float64), rp=np.asarray(z["body_pos_w"][:, bi], np.float64), rq=np.asarray(z["body_quat_w"][:, bi], np.float64),
                src_npz=str(npz))


def blend_len(a: np.ndarray, b: np.ndarray, seconds: float | None, fps: float, vmax_peak: float = 2.5, min_s: float = 1.0) -> int:
    """Number of frames of a min-jerk blend a->b: given `seconds`, or the shortest >= min_s whose peak joint speed (1.875 x delta / T) stays <= vmax_peak."""
    if seconds is not None:
        return int(round(seconds * fps))
    d = float(np.abs(b - a).max())
    return int(round(max(min_s, 1.875 * d / vmax_peak) * fps))


def auto_joints(M: dict, margin: float, exclude_ankle_roll: bool = True, start_s: float = 0.0, end_s: float | None = None) -> list[int]:
    """Joints (hard-limit known) whose reference comes closer than `margin`+0.02 to a hard limit anywhere in the dance."""
    fps = M["fps"]; jp = M["jp"][int(round(start_s * fps)):(None if end_s is None else int(round(end_s * fps)))]; mg = np.minimum(jp - LIM[:, 0], LIM[:, 1] - jp).min(0)
    return [i for i in range(29) if mg[i] < margin + 0.02 and not (exclude_ankle_roll and i in ANKLE_ROLL)]


def build_clip(M: dict, start_s: float, end_s: float, blend_in_s: float | None = 0.0, blend_out_s: float | None = None, stance_frame: int = 0,
               ankle_margin: float | None = None, vel_frac: float | None = None, soft_joints: list[int] | None = None, soft_margin: float | None = None) -> tuple[dict, dict]:
    """Returns (motion dict jp/rp/rq at fps, info). blend_in_s 0 = no blend-in (clip must then start at the stance, i.e. start_s 0); None = auto length.
    blend_out_s 0 = no blend-out; None = auto. Conditioning (ankle/vel) is applied to the CLIP FRAMES ONLY, before the blends are built (so the blends meet the conditioned frames)."""
    fps = M["fps"]; T = len(M["jp"])
    a, b = int(round(start_s * fps)), int(round(end_s * fps)); b = min(b, T)
    assert 0 <= a < b <= T, (a, b, T)
    jp = M["jp"][a:b].copy(); rp = M["rp"][a:b].copy(); rq = M["rq"][a:b].copy()
    info = dict(src=M.get("src_npz"), start_frame=a, end_frame=b, start_s=a / fps, end_s=b / fps, clip_frames=b - a, stance_frame=stance_frame)
    if ankle_margin is not None:
        jp, info["ankle_soft_limit"] = soft_limit_ankle_roll(jp, ankle_margin); info["ankle_soft_limit"]["margin_rad"] = ankle_margin
    if soft_joints:
        jp, info["soft_limit_joints"] = soft_limit_joints(jp, soft_joints, soft_margin if soft_margin is not None else (ankle_margin or 0.08)); info["soft_limit_joints_margin_rad"] = soft_margin if soft_margin is not None else (ankle_margin or 0.08)
    if vel_frac is not None:
        jp, info["vel_limit"] = limit_velocity(jp, vel_frac, fps); info["vel_limit_frac"] = vel_frac
    sj, sp, sq = M["jp"][stance_frame], M["rp"][stance_frame], M["rq"][stance_frame]
    parts_j, parts_p, parts_q = [], [], []
    nin = 0
    if a > 0 or bool(blend_in_s):
        n_in = blend_len(sj, jp[0], blend_in_s, fps)
        for k in range(n_in):
            s = float(smoother((k + 1) / (n_in + 1)))   # strictly inside (0,1): frame 0 of the blend continues the stance, the clip's first frame ends it
            parts_j.append((1 - s) * sj + s * jp[0])
            parts_p.append(np.array([sp[0] + s * (rp[0, 0] - sp[0]), sp[1] + s * (rp[0, 1] - sp[1]), (1 - s) * sp[2] + s * rp[0, 2]])); parts_q.append(slerp(sq, rq[0], s))
        parts_j = [sj] + parts_j if n_in else parts_j; parts_p = [sp] + parts_p if n_in else parts_p; parts_q = [sq] + parts_q if n_in else parts_q
        nin = len(parts_j)
    J = np.array(parts_j).reshape(-1, 29); P = np.array(parts_p).reshape(-1, 3); Q = np.array(parts_q).reshape(-1, 4)
    J = np.concatenate([J, jp]); P = np.concatenate([P, rp]); Q = np.concatenate([Q, rq])
    nout = 0
    if blend_out_s != 0:
        n_out = blend_len(jp[-1], sj, blend_out_s, fps)
        ej, ep, eq = jp[-1], rp[-1], rq[-1]
        oj, op, oq = [], [], []
        for k in range(n_out):
            s = float(smoother((k + 1) / n_out))
            oj.append((1 - s) * ej + s * sj); op.append(np.array([ep[0], ep[1], (1 - s) * ep[2] + s * sp[2]])); oq.append(slerp(eq, sq, s))
        J = np.concatenate([J, np.array(oj)]); P = np.concatenate([P, np.array(op)]); Q = np.concatenate([Q, np.array(oq)])
        nout = n_out
    # keep the quaternion hemisphere continuous
    for k in range(1, len(Q)):
        if np.dot(Q[k], Q[k - 1]) < 0:
            Q[k] = -Q[k]
    info.update(blend_in_frames=nin, blend_out_frames=nout, total_frames=len(J), total_s=len(J) / fps)
    fdv = np.abs(fd_speed(J)); known = VEL > 0
    info["peak_vel_ratio"] = float((fdv[:, known] / VEL[known]).max()); info["peak_vel_joint"] = JOINTS[int(np.argmax((fdv / np.where(known, VEL, np.inf)).max(0)))]
    info["peak_blend_vel_ratio"] = float((fdv[:nin][:, known] / VEL[known]).max()) if nin else 0.0
    info["ankle_roll_min_margin"] = float(ANKLE_LIM - np.abs(J[:, ANKLE_ROLL]).max())
    return dict(fps=fps, jp=J, rp=P, rq=Q), info


def build_audio(npz, dance: str | None = None, src=None, enabled: bool = True, log=print) -> dict | None:
    """V2.14: render the clip's own audio next to the npz (`<name>.pcm` + `<name>.audio.json`). The clip's music is the source track cropped to [start_s, end_s) with the blend frames silent,
    so a clip no longer plays the full song. Never fatal: a dance without any audio source keeps building (the clip simply has no music, as before).
    Call it AFTER `<name>.clip.json` is written - that sidecar is what tells the renderer the timeline."""
    if not enabled:
        return None
    from . import audio as AU
    try:
        info = AU.build_for_npz(npz, dance=dance, src=src)
    except (AU.AudioError, FileNotFoundError, OSError, ValueError) as e:
        log(f"[clip] WARNING: no audio for this clip ({e})")
        return None
    s = info["plan_summary"]
    log(f"[clip] audio {info['output']['path']}: {info['output']['seconds']:.2f} s ({s['kind']}), lead silence {s['lead_silence_frames']:g} frames, "
        f"{info['copy']} from {info['source']['kind']} ({Path(info['source']['path']).name}), check {'OK' if info['check']['ok'] else 'FAIL'}")
    return info


def write_npz(clip: dict, path: str | Path) -> Path:
    """Same layout as `./pm prepare`: velocities with the converter's conventions (np.gradient / central SO3 derivative) and body states from the converter's own FK."""
    from .motion_fk import ResampledMotion, forward_kinematics, load_g1_model, so3_derivative as _so3_derivative
    fps = clip["fps"]; dt = 1.0 / fps
    m = ResampledMotion(fps=fps, root_pos=clip["rp"], root_quat=clip["rq"], joint_pos=clip["jp"], root_lin_vel_w=np.gradient(clip["rp"], dt, axis=0),
                        root_ang_vel_w=_so3_derivative(clip["rq"], dt), joint_vel=np.gradient(clip["jp"], dt, axis=0))
    model = load_g1_model(); b = forward_kinematics(model, m)
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, fps=np.array([fps], np.float32), joint_pos=m.joint_pos.astype(np.float32), joint_vel=m.joint_vel.astype(np.float32), body_pos_w=b.pos_w.astype(np.float32),
             body_quat_w=b.quat_w.astype(np.float32), body_lin_vel_w=b.lin_vel_w.astype(np.float32), body_ang_vel_w=b.ang_vel_w.astype(np.float32),
             joint_names=np.array(JOINTS), body_names=np.array(b.body_names), source=np.array("clip"), input_fps=np.array([fps], np.float32), root_z_offset_m=np.array([0.0]))
    return path


def make_padded(npz: str | Path, dst: str | Path, lead: int = 50, tail: int = 25):
    """Sim2Sim / training layout: `lead` frozen copies of frame 0 (the runner's 1 s lead-in) + clip + `tail` frozen copies of the last frame (the runner's 0.5 s end hold). Velocities zero in the holds."""
    z = np.load(npz, allow_pickle=True); out = {k: z[k] for k in z.files}

    def pad(a, zero=False):
        h, t = np.repeat(a[:1], lead, 0), np.repeat(a[-1:], tail, 0)
        if zero:
            h, t = np.zeros_like(h), np.zeros_like(t)
        return np.concatenate([h, a, t], 0)
    for k in ("joint_pos", "body_pos_w", "body_quat_w"):
        out[k] = pad(z[k])
    for k in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
        out[k] = pad(z[k], zero=True)
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    np.savez(dst, **out)
    return out["joint_pos"].shape


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--src", required=True); b.add_argument("--out-dir", required=True); b.add_argument("--name", required=True)
    b.add_argument("--start", type=float, default=0.0); b.add_argument("--end", type=float, required=True)
    b.add_argument("--blend-in", type=float, default=None, help="s (default: 0 when --start is 0, else auto)"); b.add_argument("--blend-out", type=float, default=None, help="s (default auto; 0 = none)")
    b.add_argument("--ankle-margin", type=float, default=None); b.add_argument("--vel-frac", type=float, default=None)
    b.add_argument("--soft-joints", default=None, help="comma list of joint names (or 'auto' = every joint whose reference comes within --soft-margin of a hard limit, ankle roll excluded: use --ankle-margin) soft-limited at --soft-margin"); b.add_argument("--soft-margin", type=float, default=None)
    b.add_argument("--dance", default=None, help="dance whose music the clip crops (default: the results/<dance>/... name of --src)"); b.add_argument("--audio-src", default=None, help="explicit music source (pcm / wav / original.mp4); default: $PM_AUDIO_DIR/<dance>.pcm|wav -> library -> <dataset>/<dance>/original.mp4")
    b.add_argument("--no-audio", action="store_true", help="do not render the clip's audio (the package will then fall back to the full dance track)")
    a = ap.parse_args()
    M = load_motion(a.src)
    bi = a.blend_in if a.blend_in is not None else (0.0 if a.start <= 0 else None)
    sj = auto_joints(M, a.soft_margin or a.ankle_margin or 0.08, True, a.start, a.end) if a.soft_joints == 'auto' else ([JOINTS.index(n) for n in a.soft_joints.split(',')] if a.soft_joints else None)
    clip, info = build_clip(M, a.start, a.end, bi, a.blend_out, 0, a.ankle_margin, a.vel_frac, sj, a.soft_margin)
    out = Path(a.out_dir); npz = write_npz(clip, out / a.name / f"{a.name}.npz"); pad = out / f"{a.name}_padded" / f"{a.name}_padded.npz"
    shp = make_padded(npz, pad); info.update(npz=str(npz), padded=str(pad), padded_frames=int(shp[0]))
    (out / a.name / f"{a.name}.clip.json").write_text(json.dumps(info, indent=1))
    build_audio(npz, a.dance or _dance_of(a.src), a.audio_src, not a.no_audio)
    print(json.dumps({k: v for k, v in info.items() if k not in ("ankle_soft_limit", "vel_limit")}, indent=1))


if __name__ == "__main__":
    main()

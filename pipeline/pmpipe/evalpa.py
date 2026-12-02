"""V2.8 phase-aware evaluation (opt-in; nothing here changes an existing number): relative-to-reference success / fall criteria + per-phase metrics for high-dynamic motions
(flip / jump / spin), plus a stand-alone entry point.

Why (research/v27/E_training/REPORT.md G7/G3, SUMMARY section 5.3): the legacy Sim2Sim success definition (`fell = tilt > 1.0 or pelvis z < 0.45`, `success = no fell and max_tilt < 0.6`,
eval_bench.py / sim2sim_deploy.py / unieval.py) rates a PERFECT replay of the TYT (reference tilt 1.56 rad) and WBST (2.93 rad, reference pelvis z down to 0.352 m) references as a failure.
This module judges against the reference instead, and keeps the real-fall / hardware criteria:

  tilt      geodesic angle between the robot and the reference pelvis z axis (`geo_z`; the full SO(3) geodesic is reported too).  The legacy ABSOLUTE tilt limits (fell > 1.0, success < 0.6)
            only act on frames whose own reference tilt is small (`tilt_free_ref`).  Per-phase geodesic limits: support/takeoff/landing 1.0 (fell) / 0.6 (success), flight 1.5 / 1.2.
  height    support phase: ABSOLUTE floor `min(0.45, ref_z - 0.10)` (== the legacy 0.45 m wherever the reference itself stands above 0.55 m, so a real fall is a fall); take-off / flight /
            landing: RELATIVE, `ref_z - z > 0.30 / 0.40 / 0.30 m` (the robot may not be far below the reference; being above it is not a fall).
  hardware  unchanged (torque saturation, joint-velocity ratio, joint limits, penetration are reported per phase, never relaxed).

Everything below is numpy-only.  Frame convention (same as unieval / evaluator): trace row j is the state at the END of control tick j == reference frame j + 1 (padded clip, PAD = 50 hold
frames on both sides).  Phase sidecar (`X.phase.npz`, V2.8 BRIEF): phase 0 support / 1 take-off / 2 flight / 3 landing; an UNPADDED sidecar is padded here (phase 0 in the hold frames).
CLI: `python -m pmpipe.evalpa --help`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

PAD = 50
PHASES = {0: "support", 1: "takeoff", 2: "flight", 3: "landing"}
PNAME = list(PHASES.values())


# ----------------------------------------------------------------------------------------------------------------------------- criteria
@dataclass
class RelCriteria:
    """Thresholds of the relative-to-reference success definition (proposed values; every one is a parameter, defaults documented in research/v28/T2_eval/REPORT.md)."""
    tilt_free_ref: float = 0.5            # absolute tilt limits act only where the reference tilt is below this [rad]
    abs_fell_tilt: float = 1.0            # legacy fell tilt
    abs_success_tilt: float = 0.6         # legacy success tilt
    abs_fell_z: float = 0.45              # legacy fell height (support phase)
    z_ref_margin: float = 0.10            # support floor = min(abs_fell_z, ref_z - margin)
    fell_geo: dict = field(default_factory=lambda: dict(support=1.0, takeoff=1.0, flight=1.5, landing=1.0))
    succ_geo: dict = field(default_factory=lambda: dict(support=0.6, takeoff=0.6, flight=1.0, landing=0.6))
    fell_dz: dict = field(default_factory=lambda: dict(takeoff=0.30, flight=0.40, landing=0.30))     # ref_z - z below the reference [m]
    air_clear_m: float = 0.01             # robot airborne: both feet's lowest capsule point higher than this above the floor
    air_min_frames: int = 3               # a flight is "performed" when airborne this many consecutive frames inside the reference window
    land_frames: int = 25                 # post-landing stability window [frames] (0.5 s)
    land_geo_max: float = 0.6             # stable: geodesic z error in the window below this
    land_vel_err: float = 0.5             # stable: mean |CoM velocity - reference| over the last 10 frames of the window [m/s]
    time_tol: int = 3                     # timing slack [frames] of the shape comparison on take-off / flight / landing (+-0.06 s)
    track_dz: float = 0.25                # success: |pelvis z - reference z| in take-off / flight / landing (the training termination height)
    rot_min_deg: float = 15.0             # rotation retention only where the reference rotates at least this much in the phase


def _arr(d, k):
    return np.asarray(d[k], float)


def quat_to_R(q):
    q = np.asarray(q, float)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def so3_log(R):
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(ang)
    k = np.where(s > 1e-6, ang / np.where(s > 1e-6, 2 * s, 1), 0.5)
    return v * k[..., None]


def geo_z(R1, R2):
    """angle between the z axes (tilt error, yaw-free) [rad]."""
    return np.arccos(np.clip((R1[..., :, 2] * R2[..., :, 2]).sum(-1), -1, 1))


def geo_full(R1, R2):
    return np.arccos(np.clip((np.trace(np.swapaxes(R1, -1, -2) @ R2, axis1=-2, axis2=-1) - 1) / 2, -1, 1))


def tilt_of(R):
    return np.arccos(np.clip(R[..., 2, 2], -1, 1))


# ----------------------------------------------------------------------------------------------------------------------------- reference + sidecar
def sidecar_path(npz) -> Path:
    """X.npz -> X.phase.npz (same dir); `<d>/X_padded/X_padded.npz` -> `<d>/X_padded.phase.npz` (A1 `motionproc.phase.sidecar_path`, same rule; used when importable)."""
    try:
        from .motionproc.phase import sidecar_path as sp
        return sp(npz)
    except Exception:
        p = Path(npz)
        if p.parent.name == p.stem and p.stem.endswith("_padded"):
            return p.parent.parent / f"{p.stem}.phase.npz"
        return p.with_name(p.stem + ".phase.npz")


def find_sidecar(npz_or_dir) -> Path | None:
    p = Path(npz_or_dir)
    cands = []
    if p.is_dir():
        cands += [sidecar_path(x) for x in sorted(p.glob("*.npz"))] + sorted(p.glob("*.phase.npz")) + sorted(p.parent.glob(f"{p.name}.phase.npz"))
    else:
        cands += [sidecar_path(p), p.with_name(p.stem + ".phase.npz")]
    for c in cands:
        if Path(c).is_file():
            return Path(c)
    return None


def load_side(path, T: int | None = None) -> dict:
    """Phase sidecar -> dict of arrays; padded to `T` frames (hold frames: phase 0, contact/com of the end points) when the sidecar is the UNPADDED one (len == T - 2*PAD)."""
    with np.load(path, allow_pickle=True) as z:
        s = {k: z[k] for k in z.files}
    n = len(s["phase"])
    if T is not None and n == T - 2 * PAD:
        for k, v in list(s.items()):
            if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == n:
                pad_a = np.zeros_like(v[:1]) if k in ("phase", "sub") else (np.full_like(v[:1], -1) if k == "flight_id" else v[:1])
                pad_b = np.zeros_like(v[-1:]) if k in ("phase", "sub") else (np.full_like(v[-1:], -1) if k == "flight_id" else v[-1:])
                s[k] = np.concatenate([np.repeat(pad_a, PAD, 0), v, np.repeat(pad_b, PAD, 0)], 0)
        for k in ("com_vel", "ang_mom", "com_acc"):
            if k in s:
                s[k] = s[k].copy(); s[k][:PAD] = 0; s[k][-PAD:] = 0
    elif T is not None and n != T:
        raise ValueError(f"sidecar has {n} frames, clip has {T} (padded) / {T - 2 * PAD} (unpadded)")
    s["phase"] = s["phase"].astype(np.int8)
    return s


def load_ref_npz(padded_npz, tracked=None) -> dict:
    """reference arrays of a padded clip in the unieval TRACKED order (14 links)."""
    from . import unieval as U
    r = U.load_ref(padded_npz)
    return dict(root_p=r["root_p"], root_q=r["root_q"], body_p=r["body_p"], q=r["q"], T=len(r["q"]))


def convert_c_labels(c_npz, out, source_npz=None, padded=True, label_version="C_v27_7b7115144cb1", trim_start: int = 0) -> Path:
    """Transition helper (A1 writes the real generator): research/v27/C_phase/labels/<S>_phases.npz -> V2.8 sidecar (`X.phase.npz`); optional padding (+-50 hold frames).
    CLI: `python -m pmpipe.evalpa convert-labels --labels C.npz --out X.phase.npz [--padded]`."""
    import hashlib
    with np.load(c_npz, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    if trim_start:  # e.g. DIY: the labels were made on the dataset copy (2272 frames, glitch frame 0); the library version drops frame 0
        d = {k: (v[trim_start:] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(d["phase"]) else v) for k, v in d.items()}
    ph = d["phase"].astype(np.int8); n = len(ph)
    fid = np.full(n, -1, np.int16); k = 0
    a = None
    for i in range(n + 1):
        on = i < n and ph[i] != 0
        if on and a is None:
            a = i
        if not on and a is not None:
            seg = ph[a:i]; has = np.nonzero(seg == 2)[0]
            if len(has):
                fid[a:i] = k; k += 1
            a = None
    out_d = dict(fps=np.float32(d["fps"]), phase=ph, sub=d.get("sub", np.zeros(n, np.int8)).astype(np.int8), flight_id=fid, contact=d["contact"].astype(bool),
                 contact_prob=d["contact_prob"].astype(np.float32), ground=d["ground"].astype(np.float32), com=d["com"].astype(np.float32), com_vel=d["com_vel"].astype(np.float32),
                 ang_mom=d["ang_mom"].astype(np.float32))
    if padded:
        out_d = {key: (np.concatenate([np.repeat(np.zeros_like(v[:1]) if key in ("phase", "sub") else (np.full_like(v[:1], -1) if key == "flight_id" else v[:1]), PAD, 0), v,
                                      np.repeat(np.zeros_like(v[-1:]) if key in ("phase", "sub") else (np.full_like(v[-1:], -1) if key == "flight_id" else v[-1:]), PAD, 0)], 0)
                       if isinstance(v, np.ndarray) and v.ndim >= 1 else v) for key, v in out_d.items()}
        for key in ("com_vel", "ang_mom"):
            out_d[key][:PAD] = 0; out_d[key][-PAD:] = 0
    sha = hashlib.sha256(Path(source_npz).read_bytes()).hexdigest() if source_npz and Path(source_npz).is_file() else None
    out_d["meta"] = json.dumps(dict(label_version=label_version, source_npz_sha256=sha, converted_from=str(c_npz), padded=padded, trim_start=trim_start, note="transition sidecar converted from the V2.7 C-stream labels by pmpipe.evalpa"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **out_d)
    return Path(out)


def segments(phase) -> list[dict]:
    """ref flights of a (padded) phase array: dict(to, start, end, ld) -- take-off window start, flight [start,end), landing window end (half-open)."""
    ph = np.asarray(phase).astype(int); T = len(ph); out = []; i = 0
    while i < T:
        if ph[i] == 2:
            a = i
            while i < T and ph[i] == 2:
                i += 1
            to = a
            while to > 0 and ph[to - 1] == 1:
                to -= 1
            ld = i
            while ld < T and ph[ld] == 3:
                ld += 1
            out.append(dict(to=to, start=a, end=i, ld=ld))
        else:
            i += 1
    return out


def is_dynamic(side: dict, root_q=None, tilt_thr: float = 1.0) -> dict:
    """does the motion contain a high-dynamic window (any flight, or a reference pelvis tilt > tilt_thr)?  Used by the phase-aware gate."""
    segs = segments(side["phase"])
    tmax = float(tilt_of(quat_to_R(root_q)).max()) if root_q is not None else None
    return dict(n_flights=len(segs), flight_frames=int(sum(s["end"] - s["start"] for s in segs)), ref_tilt_max=tmax, dynamic=bool(segs or (tmax is not None and tmax > tilt_thr)))


# ----------------------------------------------------------------------------------------------------------------------------- relative judgement
def _frames(n, T):
    return np.minimum(np.arange(1, n + 1), T - 1)


def _dilate(m, k):
    out = m.copy()
    for s_ in range(1, k + 1):
        out[s_:] |= m[:-s_]; out[:-s_] |= m[s_:]
    return out


def yaw_rot(psi):
    c, s = math.cos(psi), math.sin(psi)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def frame_consts(ref: dict, side: dict, crit: RelCriteria, yaw_off: float = 0.0) -> dict:
    """`yaw_off` [rad]: the robot's world heading relative to the reference's (Sim2Sim starts at an arbitrary heading; `Stack.off`): the reference is rotated by it before every comparison."""
    """per reference frame constants of the relative rules (arrays over frames 0..T-1): phase, dilated dynamic mask, thresholds, upright-reference mask, support floor."""
    T = len(ref["root_p"]); ph = np.asarray(side["phase"]).astype(int)
    dyn = _dilate(ph != 0, crit.time_tol) if crit.time_tol > 0 else (ph != 0)
    pk = np.where(dyn & (ph == 0), 1, ph)
    R_ref = yaw_rot(yaw_off) @ quat_to_R(ref["root_q"]); tref = tilt_of(R_ref); tmax = tref.copy()
    for d in range(-crit.time_tol, crit.time_tol + 1):
        tmax = np.maximum(tmax, tref[np.clip(np.arange(T) + d, 0, T - 1)])
    z_ref = np.asarray(ref["root_p"], float)[:, 2]
    return dict(T=T, ph=ph, dyn=dyn, pk=pk, sup=(ph == 0) & ~dyn, R_ref=R_ref, z_ref=z_ref, free=tmax < crit.tilt_free_ref, floor=np.minimum(crit.abs_fell_z, z_ref - crit.z_ref_margin),
                fthr=np.array([crit.fell_geo[k] for k in PNAME])[pk], sthr=np.array([crit.succ_geo[k] for k in PNAME])[pk],
                fdz=np.array([np.inf] + [crit.fell_dz[k] for k in PNAME[1:]])[pk])


def _tick_errors(R_s, z_s, C, f, crit):
    """geodesic z-axis error and signed z error (sim - ref) of ticks at reference frames `f`: same frame on support frames, best of f-k..f+k on dynamic frames (timing slack k = crit.time_tol;
    timing itself is judged by the rotation / flight retention metrics and the landing window)."""
    T, R_ref, z_ref, dyn = C["T"], C["R_ref"], C["z_ref"], C["dyn"][f]
    gz = geo_z(R_s, R_ref[f]); dz = z_s - z_ref[f]
    for d in range(-crit.time_tol, crit.time_tol + 1):
        if d == 0 or crit.time_tol == 0:
            continue
        fr = np.clip(f + d, 0, T - 1)
        g2 = geo_z(R_s, R_ref[fr]); z2 = z_s - z_ref[fr]
        gz = np.where(dyn & (g2 < gz), g2, gz)
        dz = np.where(dyn & (np.abs(z2) < np.abs(dz)), z2, dz)
    return gz, dz


def _rules(gz, dz, tl, z_s, C, f, crit):
    fell = dict(geo=gz > C["fthr"][f], abs_tilt=C["free"][f] & (tl > crit.abs_fell_tilt), z_abs=C["sup"][f] & (z_s < C["floor"][f]), z_rel=(~C["sup"][f]) & (-dz > C["fdz"][f]))
    succ = dict(geo=gz > C["sthr"][f], abs_tilt=C["free"][f] & (tl > crit.abs_success_tilt), z_track=(~C["sup"][f]) & (np.abs(dz) > crit.track_dz))
    return fell, succ


class RelTick:
    """incremental form of `judge` for the closed-loop workers (Sim2Sim): `step(j, quat_wxyz, z)` after control tick j (reference frame j + 1) -> (fell_reasons, fail_reasons); empty list = ok.
    `fell_reasons` = real instability (stops the run); `fail_reasons` = also the success rules (first violation = the run is not a success, but it may go on)."""
    def __init__(self, ref, side, crit=None, yaw_off=0.0):
        self.crit = crit or RelCriteria(); self.C = frame_consts(ref, side, self.crit, yaw_off); self.first_fail = None; self.first_fell = None

    def step(self, j, quat, z_s):
        f = np.array([min(j + 1, self.C["T"] - 1)]); R_s = quat_to_R(np.asarray(quat, float))[None]
        gz, dz = _tick_errors(R_s, np.array([z_s]), self.C, f, self.crit)
        fell, succ = _rules(gz, dz, tilt_of(R_s), np.array([z_s]), self.C, f, self.crit)
        fe = [k for k, v in fell.items() if bool(v[0])]; fa = fe + ["succ_" + k for k, v in succ.items() if bool(v[0])]
        if fa and self.first_fail is None:
            self.first_fail = (j, fa)
        if fe and self.first_fell is None:
            self.first_fell = (j, fe)
        return fe, fa


def judge(trace: dict, ref: dict, side: dict, crit: RelCriteria | None = None) -> dict:
    """relative-to-reference verdict of one run. trace: root_p (n,3), root_q (n,4 wxyz); ref: root_p/root_q (T,.); side: phase (T,).
    fell     = real instability: geodesic z error above the per-phase fell limit, legacy absolute tilt > 1.0 on reference-upright frames, support-phase height under the absolute floor,
               or (take-off / flight / landing) pelvis lower than the reference by more than `fell_dz`.
    success  = not fell, geodesic error within the per-phase success limit, legacy tilt < 0.6 on reference-upright frames, and |z - z_ref| <= `track_dz` in take-off / flight / landing
               (the training termination height, 0.25 m).  `fail_frame` = first tick violating ANY success rule (what a stand-still policy trips)."""
    crit = crit or RelCriteria()
    n = len(trace["root_p"]); T = len(ref["root_p"]); f = _frames(n, T)
    C = frame_consts(ref, side, crit, float(trace.get("yaw_off", 0.0))); ph = C["ph"][f]
    R_s = quat_to_R(trace["root_q"]); z_s = np.asarray(trace["root_p"], float)[:, 2]
    gz, dz = _tick_errors(R_s, z_s, C, f, crit); tl = tilt_of(R_s)
    m, s_m = _rules(gz, dz, tl, z_s, C, f, crit)
    fell_m = m["geo"] | m["abs_tilt"] | m["z_abs"] | m["z_rel"]
    fail_m = fell_m | s_m["geo"] | s_m["abs_tilt"] | s_m["z_track"]
    fj = np.nonzero(fell_m)[0]; xj = np.nonzero(fail_m)[0]
    fell_j = int(fj[0]) if len(fj) else None; fail_j = int(xj[0]) if len(xj) else None
    reason = None if fell_j is None else [k for k, v in m.items() if v[fell_j]]
    freason = None if fail_j is None else [k for k, v in {**m, **{"succ_" + a_: b_ for a_, b_ in s_m.items()}}.items() if v[fail_j]]
    fr = lambda j: None if j is None else int(f[j])
    free = C["free"][f]
    return dict(success=fail_j is None, fell=fell_j is not None, fell_tick=fell_j, fell_frame=fr(fell_j), fell_dance_frame=None if fell_j is None else int(f[fell_j]) - PAD,
                fell_phase=None if fell_j is None else PHASES[int(ph[fell_j])], fell_reason=reason,
                fail_tick=fail_j, fail_frame=fr(fail_j), fail_dance_frame=None if fail_j is None else int(f[fail_j]) - PAD, fail_phase=None if fail_j is None else PHASES[int(ph[fail_j])], fail_reason=freason,
                max_geo_z=float(gz.max()), max_geo_full=float(geo_full(R_s, C["R_ref"][f]).max()), max_geo_z_by_phase={PHASES[k]: (float(gz[ph == k].max()) if (ph == k).any() else None) for k in range(4)},
                max_abs_tilt_on_upright_ref=float(tl[free].max()) if free.any() else None, max_abs_tilt=float(tl.max()), geo_z=gz, ph=ph, f=f)


def legacy_verdict(trace: dict) -> dict:
    """the legacy absolute definition, for side-by-side tables: fell = tilt > 1 or z < 0.45; success = no fell and max tilt < 0.6."""
    tl = tilt_of(quat_to_R(trace["root_q"])); z = np.asarray(trace["root_p"])[:, 2]
    fell = (tl > 1.0) | (z < 0.45); j = np.nonzero(fell)[0]
    return dict(fell=bool(len(j)), fell_tick=int(j[0]) if len(j) else None, max_tilt=float(tl.max()), success=bool(not len(j) and tl.max() < 0.6))


# ----------------------------------------------------------------------------------------------------------------------------- phase metrics
def _rot_acc(R, lo, hi, avail):
    """accumulated world-frame rotation vector over the transitions f -> f+1, f in [lo, hi) with f >= 1; `R(f)` = rotation at ref frame f; transitions with f + 1 > avail contribute 0."""
    acc = np.zeros(3); path = 0.0
    for f in range(max(lo, 1), hi):
        if f + 1 > avail:
            break
        d = so3_log(R(f + 1) @ R(f).T); acc += d; path += float(np.linalg.norm(d))
    return acc, path


def _ratio(a, b, floor):
    return float(a / b) if b is not None and abs(b) > floor else None


def phase_metrics(trace: dict, ref: dict, side: dict, crit: RelCriteria | None = None, limits: dict | None = None, verdict: dict | None = None) -> dict:
    """per-phase metrics of ONE run (all keys additive; the legacy metrics are not touched).  Hardware statistics (penetration, saturation, torque, velocity, limits) and `*_alive` errors use the frames BEFORE the first relative failure only (a crash that follows is not a hardware margin); `mpjpe_anchored_mm_all` keeps every frame.
    trace (rows j = ref frame j+1): root_p (n,3), root_q (n,4); optional body (n,B,3) [same links as ref['body_p']], q (n,J), com (n,3), foot_clr (n,2) [lowest capsule point height of
    the left/right foot above the floor, m], pen (n,) [foot penetration m], sat (n,J) [share of substeps at >=0.98 torque limit], tau_peak (n,J) [|tau|/limit].
    ref: root_p, root_q, body_p, q (T,.), side: phase, contact, com, com_vel, fps.  limits: optional dict(q_lo, q_hi, vel_lim) in joint order."""
    crit = crit or RelCriteria()
    fps = float(np.asarray(side.get("fps", 50.0)))
    n = len(trace["root_p"]); T = len(ref["root_p"]); f = _frames(n, T)
    v = verdict or judge(trace, ref, side, crit)
    ph_all = np.asarray(side["phase"]).astype(int)
    ph = ph_all[f]
    psi = float(trace.get("yaw_off", 0.0)); Rpsi = yaw_rot(psi)
    R_s = quat_to_R(trace["root_q"]); R_ref = Rpsi @ quat_to_R(ref["root_q"])
    z_s = np.asarray(trace["root_p"], float)[:, 2]
    com_s = np.asarray(trace["com"], float) if trace.get("com") is not None else None
    sig = com_s if com_s is not None else np.asarray(trace["root_p"], float)         # CoM signal (fallback pelvis)
    sig_ref = np.asarray(side["com"], float) @ Rpsi.T if "com" in side else np.asarray(ref["root_p"], float) @ Rpsi.T
    if com_s is None:
        sig_ref = np.asarray(ref["root_p"], float) @ Rpsi.T
    avail = (v["fail_frame"] if not v["success"] else n)                                    # 
    out = dict(n_ticks=n, fell=v["fell"], fell_dance_frame=v["fell_dance_frame"], fell_phase=v["fell_phase"], success=v["success"], fail_dance_frame=v["fail_dance_frame"], fail_phase=v["fail_phase"], fail_reason=v["fail_reason"], com_source="sim CoM" if com_s is not None else "pelvis (no CoM in trace)")
    # ---- reach
    lo, hi = PAD, T - PAD
    reached = {}
    for k in range(4):
        w = np.nonzero(ph_all[lo:hi] == k)[0] + lo
        reached[PHASES[k]] = None if not len(w) else float(np.mean(w <= (avail if not v["success"] else n)))     # share of the phase's dance frames reached before the first failure
    out["reached"] = reached
    stop = (v["fail_frame"] if not v["success"] else min(n, hi)) - lo
    out["farthest_dance_frac"] = float(np.clip(stop / max(hi - lo, 1), 0, 1))
    out["farthest_phase"] = v["fail_phase"] if not v["success"] else "complete"
    # ---- per frame anchored MPJPE (XY/yaw anchored, root height kept = evaluator definition) -> by phase
    anch = None
    if trace.get("body") is not None and ref.get("body_p") is not None:
        rb, rr = ref["body_p"][f], ref["root_p"][f]
        yaw_s = np.arctan2(R_s[:, 1, 0], R_s[:, 0, 0]); R0 = quat_to_R(ref["root_q"][f]); yaw_r = np.arctan2(R0[:, 1, 0], R0[:, 0, 0]); dy = yaw_s - yaw_r
        c, s_ = np.cos(dy), np.sin(dy)
        rel = rb - rr[:, None, :]
        rot = np.stack([c[:, None] * rel[..., 0] - s_[:, None] * rel[..., 1], s_[:, None] * rel[..., 0] + c[:, None] * rel[..., 1], rel[..., 2]], -1)
        rp = np.asarray(trace["root_p"], float)
        anc = np.stack([rp[:, 0:1] + rot[..., 0], rp[:, 1:2] + rot[..., 1], rr[:, 2:3] + rot[..., 2]], -1)
        anch = np.linalg.norm(np.asarray(trace["body"], float) - anc, axis=-1).mean(-1)
    # ---- by phase table (frames inside the dance span and before the first relative fall)
    dm = (f >= lo) & (f < hi)
    live = dm & (f <= avail)
    by = {}
    for k in range(4):
        sel = (ph == k) & dm
        sl = (ph == k) & live
        row = dict(frames=int(sel.sum()), frames_tracked=int(sl.sum()))
        if sel.any():
            row["geo_z_max"] = float(v["geo_z"][sel].max()); row["z_err_mean_mm"] = float(1000 * np.abs(z_s[sel] - np.asarray(ref["root_p"])[f[sel], 2]).mean())
            if anch is not None:
                row["mpjpe_anchored_mm_alive"] = float(1000 * anch[sl].mean()) if sl.any() else None
                row["mpjpe_anchored_mm_all"] = float(1000 * anch[sel].mean())
            if sl.any() and trace.get("pen") is not None:
                row["pen_max_mm"] = float(1000 * np.asarray(trace["pen"], float)[sl].max())
            if sl.any() and trace.get("sat") is not None:
                row["sat_frac_mean"] = float(np.asarray(trace["sat"], float)[sl].mean())
            if sl.any() and trace.get("tau_peak") is not None:
                row["tau_peak_ratio_max"] = float(np.asarray(trace["tau_peak"], float)[sl].max())
            if sl.any() and trace.get("q") is not None and limits is not None:
                q = np.asarray(trace["q"], float)
                if limits.get("vel_lim") is not None:
                    qd = np.gradient(q, 1.0 / fps, axis=0) if n > 2 else np.zeros_like(q)
                    vl = np.asarray(limits["vel_lim"], float); vl = np.where(vl > 0, vl, np.inf)
                    row["joint_vel_ratio_max"] = float((np.abs(qd[sl]) / vl).max())
                if limits.get("q_lo") is not None:
                    lo_, hi_ = np.asarray(limits["q_lo"], float), np.asarray(limits["q_hi"], float)
                    row["limit_hit_frac"] = float(((q[sl] < lo_ + 0.005) | (q[sl] > hi_ - 0.005)).any(-1).mean())
        by[PHASES[k]] = row
    out["by_phase"] = by
    if anch is not None:
        out["mpjpe_alive_mm"] = float(1000 * anch[live].mean()) if live.any() else None
        tl_sel = dm & np.isin(ph, [1, 3])
        out["mpjpe_takeoff_landing_anchored_mm"] = dict(value=float(1000 * anch[tl_sel & live].mean()) if (tl_sel & live).any() else None, definition="XY/yaw-anchored 14-link MPJPE (not a global trajectory error) over take-off + landing frames before the first relative fall")
    # ---- per flight event
    segs = segments(ph_all)
    events = []
    Rr_f = lambda fr: R_ref[fr]
    for si, sg in enumerate(segs):
        a, b, to, ld = sg["start"], sg["end"], sg["to"], sg["ld"]
        ev = dict(id=si, flight_dance=[a - PAD, b - PAD], takeoff_dance=[to - PAD, a - PAD], landing_dance=[b - PAD, ld - PAD], ref_flight_s=(b - a) / fps)
        # airborne duration (robot) inside the reference take-off .. landing window (+-5 frames)
        if trace.get("foot_clr") is not None:
            clr = np.asarray(trace["foot_clr"], float)
            air = (clr > crit.air_clear_m).all(-1)
            w0, w1 = max(to - 5, 1), min(ld + 5, T)
            run = best = 0; tot = 0
            for fr in range(w0, w1):
                j = fr - 1
                ok = j < n and fr <= avail and bool(air[j])
                run = run + 1 if ok else 0; best = max(best, run); tot += int(ok)
            # reference airborne duration by the SAME rule: longest run of frames with neither foot in contact (sidecar `contact`) in the window; falls back to the labelled flight length
            ref_air = b - a
            if "contact" in side:
                cr = np.asarray(side["contact"], bool); rr_ = best_r = 0
                for fr in range(w0, w1):
                    rr_ = rr_ + 1 if not cr[fr].any() else 0; best_r = max(best_r, rr_)
                ref_air = max(best_r, 1)
            ev.update(air_frames=tot, air_longest_s=best / fps, ref_air_s=ref_air / fps, flight_occurred=bool(best >= crit.air_min_frames), flight_retention=best / ref_air)
        else:
            ev.update(flight_occurred=None, flight_retention=None)
        # CoM (or pelvis) rise: apex over the flight window above the mean of the two end values (SUMMARY 2.3 definition)
        def rise(sg_arr, avail_frames):
            idx = [fr for fr in range(a, b) if fr <= avail_frames]
            if not idx or avail_frames < a:
                return None
            zz = [sg_arr(fr) for fr in idx]
            end = 0.5 * (sg_arr(max(a - 1, 1)) + sg_arr(min(b, avail_frames)))
            return float(max(zz) - end)
        r_ref = rise(lambda fr: sig_ref[fr, 2], T - 1)
        r_rob = rise(lambda fr: sig[fr - 1, 2], min(avail, n))
        ev.update(rise_ref_m=r_ref, rise_robot_m=r_rob, rise_retention=_ratio(r_rob, r_ref, 0.02) if r_rob is not None else (0.0 if r_ref and r_ref > 0.02 else None))
        rp_ref = rise(lambda fr: ref["root_p"][fr, 2], T - 1); rp_rob = rise(lambda fr: z_s[fr - 1], min(avail, n))
        ev.update(pelvis_rise_ref_m=rp_ref, pelvis_rise_robot_m=rp_rob, pelvis_rise_retention=_ratio(rp_rob, rp_ref, 0.02) if rp_rob is not None else (0.0 if rp_ref and rp_ref > 0.02 else None))
        # accumulated rotation per phase (pelvis; world-frame SO(3) central-difference increments), retention vs the reference
        rot = {}
        Rs_f = lambda fr: R_s[fr - 1]
        for nm, (s0, s1) in dict(takeoff=(to, a), flight=(a, b), landing=(b, ld), window=(to, ld)).items():
            Aref, pref = _rot_acc(Rr_f, s0, s1, T - 1)
            Arob, prob = _rot_acc(Rs_f, s0, s1, min(avail, n))
            nr = float(np.linalg.norm(Aref))
            proj = float(Arob @ Aref / nr) if nr > 1e-9 else 0.0
            rot[nm] = dict(ref_deg=math.degrees(nr), ref_path_deg=math.degrees(pref), robot_net_along_ref_deg=math.degrees(proj), robot_path_deg=math.degrees(prob),
                           retention=_ratio(proj, nr, math.radians(crit.rot_min_deg)), path_retention=_ratio(prob, pref, math.radians(crit.rot_min_deg)))
        ev["rotation"] = rot
        # landing / post-landing stability
        W0, W1 = b, min(b + crit.land_frames, T - PAD)
        need_end = W1 - 1
        lan = dict(window_dance=[W0 - PAD, W1 - PAD], reached=bool(avail > need_end and n > need_end))
        wj = [fr for fr in range(W0, W1) if fr <= min(avail, n)]
        if wj:
            jj = np.array(wj) - 1
            lan["geo_z_max"] = float(v["geo_z"][jj].max()); lan["tilt_abs_max"] = float(tilt_of(R_s[jj]).max()); lan["tilt_abs_last"] = float(tilt_of(R_s[jj[-1]]))
            lan["tilt_ref_last"] = float(tilt_of(R_ref[wj[-1]]))
            if n > 2:
                vs = np.gradient(sig, 1.0 / fps, axis=0)[jj]
                vr = np.gradient(sig_ref, 1.0 / fps, axis=0)[np.array(wj)] if "com_vel" not in side or com_s is None else np.asarray(side["com_vel"], float)[np.array(wj)] @ Rpsi.T
                last = slice(max(len(wj) - 10, 0), None)
                lan["com_speed_last_mps"] = float(np.linalg.norm(vs[last], axis=-1).mean()); lan["com_speed_ref_last_mps"] = float(np.linalg.norm(vr[last], axis=-1).mean())
                lan["com_vel_err_last_mps"] = float(np.linalg.norm(vs[last] - vr[last], axis=-1).mean())
            if trace.get("q") is not None and ref.get("q") is not None:
                lan["joint_mae_last_rad"] = float(np.abs(np.asarray(trace["q"], float)[jj[-10:]] - np.asarray(ref["q"], float)[np.array(wj)[-10:]]).mean())
        lan["stable"] = bool(lan["reached"] and lan.get("geo_z_max", 9) <= crit.land_geo_max and lan.get("com_vel_err_last_mps", 9) <= crit.land_vel_err)
        ev["landing"] = lan
        events.append(ev)
    out["events"] = events
    # whole-clip rotation retention (pelvis), dance span
    Aref, pref = _rot_acc(Rr_f, lo, hi, T - 1)
    Arob, prob = _rot_acc(lambda fr: R_s[fr - 1], lo, hi, min(avail, n))
    nr = float(np.linalg.norm(Aref))
    out["rotation_total"] = dict(ref_deg=math.degrees(nr), ref_path_deg=math.degrees(pref), robot_net_along_ref_deg=math.degrees(float(Arob @ Aref / nr)) if nr > 1e-9 else 0.0, robot_path_deg=math.degrees(prob),
                                 retention=_ratio(float(Arob @ Aref / nr) if nr > 1e-9 else 0.0, nr, math.radians(crit.rot_min_deg)), path_retention=_ratio(prob, pref, math.radians(crit.rot_min_deg)))
    out["summary"] = summarize(out)
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def summarize(pm: dict) -> dict:
    """flat scalar summary of one run (what `aggregate` averages and what `phase_score` uses)."""
    E = pm["events"]
    s = dict(success=pm["success"], reach_frac=pm["farthest_dance_frac"], n_flights=len(E),
             flight_occurred=_mean([float(e["flight_occurred"]) if e.get("flight_occurred") is not None else None for e in E]),
             flight_duration_retention=_mean([min(e["flight_retention"], 1.5) if e.get("flight_retention") is not None else None for e in E]),
             com_rise_retention=_mean([e.get("rise_retention") for e in E]), pelvis_rise_retention=_mean([e.get("pelvis_rise_retention") for e in E]),
             rot_retention_takeoff=_mean([e["rotation"]["takeoff"]["retention"] for e in E]), rot_retention_flight=_mean([e["rotation"]["flight"]["retention"] for e in E]),
             rot_retention_landing=_mean([e["rotation"]["landing"]["retention"] for e in E]), rot_retention_window=_mean([e["rotation"]["window"]["retention"] for e in E]),
             rot_retention_total=pm["rotation_total"]["retention"],
             landing_stable=_mean([float(e["landing"]["stable"]) for e in E]), landing_geo_z_max=_mean([e["landing"].get("geo_z_max") for e in E]),
             landing_com_vel_err_mps=_mean([e["landing"].get("com_vel_err_last_mps") for e in E]),
             mpjpe_takeoff_landing_anchored_mm=(pm.get("mpjpe_takeoff_landing_anchored_mm") or {}).get("value"), mpjpe_alive_mm=pm.get("mpjpe_alive_mm"))
    for k in PNAME:
        r = pm["by_phase"][k]
        s[f"mpjpe_anchored_mm_{k}"] = r.get("mpjpe_anchored_mm_alive"); s[f"pen_max_mm_{k}"] = r.get("pen_max_mm"); s[f"sat_frac_{k}"] = r.get("sat_frac_mean")
        s[f"tau_peak_ratio_max_{k}"] = r.get("tau_peak_ratio_max"); s[f"joint_vel_ratio_max_{k}"] = r.get("joint_vel_ratio_max"); s[f"limit_hit_frac_{k}"] = r.get("limit_hit_frac")
        s[f"reached_{k}"] = pm["reached"][k]
    return s


SCORE_W = dict(reach_frac=0.25, flight_occurred=0.15, flight_duration_retention=0.15, com_rise_retention=0.10, rot_retention_window=0.15, landing_stable=0.20)


def phase_score(s: dict) -> float | None:
    """0..100 phase score = weighted mean of the available [0,1] components (weights SCORE_W, renormalised over the available ones; retention clipped to [0,1]).  Reported side by side,
    NOT part of balance / fidelity / combined unless the eval config says `phase_aware.include_in_combined: <weight>` (default 0)."""
    num = den = 0.0
    if not s.get("n_flights"):
        return None                                                   # no flight in the clip: the phase score is not defined (reach_frac alone is just "survival")
    for k, w in SCORE_W.items():
        x = s.get(k)
        if x is None:
            continue
        num += w * float(np.clip(x, 0.0, 1.0)); den += w
    return None if den == 0 else 100.0 * num / den


def analyze_envs(arr: dict, ref: dict, side: dict, reps: int, names: list[str], crit: RelCriteria | None = None, limits: dict | None = None, keep_runs: bool = False, n_steps=None) -> dict:
    """arr: per-control-step arrays of an (n_steps, N, ...) batch (evaluator layout: root_p (S,N,3), root_q (S,N,4), body (S,N,B,3), q (S,N,J), com (S,N,3), foot_clr (S,N,2), pen (S,N),
    sat (S,N,J), tau_peak (S,N,J)); env i belongs to condition names[i // reps].  Returns {cond: aggregate + 'runs'}."""
    crit = crit or RelCriteria()
    N = arr["root_p"].shape[1]; out = {}
    for ci, c in enumerate(names):
        runs = []
        for i in range(ci * reps, (ci + 1) * reps):
            tr = {k: v[:, i] for k, v in arr.items() if v is not None}
            if n_steps is not None:
                tr = {k: v[:n_steps] for k, v in tr.items()}
            ok = np.isfinite(tr["root_p"]).all(-1) & np.isfinite(tr["root_q"]).all(-1)
            if not ok.all():                                    # a simulator blow-up: use the finite prefix
                nn = int(np.argmin(ok)); tr = {k: v[:nn] for k, v in tr.items()}
            if len(tr["root_p"]) < 3:
                runs.append(None); continue
            pm = phase_metrics(tr, ref, side, crit, limits)
            runs.append(pm)
        good = [r for r in runs if r is not None]
        a = aggregate([r["summary"] for r in good]) if good else dict(n=0)
        a["success_runs"] = [bool(r["success"]) for r in good]
        a["fail_dance_frames"] = [r["fail_dance_frame"] for r in good]; a["fail_phases"] = [r["fail_phase"] for r in good]; a["fail_reasons"] = [r["fail_reason"] for r in good]
        a["legacy_fell_dance_frames"] = [r["fell_dance_frame"] for r in good]
        if keep_runs:
            a["runs"] = good
        out[c] = a
    return out


def aggregate(summaries: list[dict]) -> dict:
    """mean (None-skipping) of every scalar key over the runs (booleans -> rates), plus n and success rate; per-phase success rates = `reached_<phase>`."""
    out = dict(n=len(summaries))
    keys = sorted({k for s in summaries for k in s})
    for k in keys:
        xs = [float(s[k]) for s in summaries if s.get(k) is not None]
        out[k] = float(np.mean(xs)) if xs else None
    sc = [phase_score(s) for s in summaries]
    out["phase_score"] = _mean(sc)
    return out


# ----------------------------------------------------------------------------------------------------------------------------- synthetic controls
def _with_side(t, side, fr):
    """synthetic traces: CoM and a foot-clearance proxy (0 m when the reference foot is in contact, 0.10 m otherwise) from the sidecar of the replayed frames."""
    if side is not None:
        if "com" in side:
            t["com"] = np.asarray(side["com"], float)[fr].copy()
        if "contact" in side:
            t["foot_clr"] = np.where(np.asarray(side["contact"], bool)[fr], 0.0, 0.10)
    return t


def ref_as_trace(ref: dict, side: dict | None = None, n: int | None = None) -> dict:
    """the reference replayed perfectly (robot == reference at every tick): rows j <-> ref frame j+1."""
    T = len(ref["root_p"]); n = n or T - 1
    t = dict(root_p=ref["root_p"][1:n + 1].copy(), root_q=ref["root_q"][1:n + 1].copy())
    if ref.get("body_p") is not None:
        t["body"] = ref["body_p"][1:n + 1].copy()
    if ref.get("q") is not None:
        t["q"] = ref["q"][1:n + 1].copy()
    return _with_side(t, side, np.arange(1, n + 1))


def standstill_trace(ref: dict, side: dict | None = None, n: int | None = None) -> dict:
    """negative control: a policy that holds the start pose of the clip (frame 0: root pose, joints, CoM) for the whole run."""
    T = len(ref["root_p"]); n = n or T - 1
    t = dict(root_p=np.repeat(ref["root_p"][:1], n, 0), root_q=np.repeat(ref["root_q"][:1], n, 0))
    if ref.get("body_p") is not None:
        t["body"] = np.repeat(ref["body_p"][:1], n, 0)
    if ref.get("q") is not None:
        t["q"] = np.repeat(ref["q"][:1], n, 0)
    return _with_side(t, side, np.zeros(n, int))


def shifted_trace(ref: dict, side: dict | None, k: int) -> dict:
    """reference replayed with a time shift of k frames (k > 0: robot late), clamped at the clip ends -- the timing-slack control."""
    T = len(ref["root_p"]); fr = np.clip(np.arange(1, T) - k, 0, T - 1)
    t = dict(root_p=ref["root_p"][fr].copy(), root_q=ref["root_q"][fr].copy())
    if ref.get("body_p") is not None:
        t["body"] = ref["body_p"][fr].copy()
    if ref.get("q") is not None:
        t["q"] = ref["q"][fr].copy()
    return _with_side(t, side, fr)


# ----------------------------------------------------------------------------------------------------------------------------- report
def render_md(title: str, per_cond: dict, extra: str = "") -> str:
    """per_cond: {cond: {n, success, summary-aggregate}} -> markdown."""
    L = [f"# {title}", "", "相对参考的分相位评价（`pmpipe.evalpa`）。**旧指标未改动；新指标并列输出。** 成功/跌倒判据见模块文档；`reach_frac` = 首次“相对跌倒”前走过的动作帧比例；`MPJPE` 均为 XY/yaw 锚定 14-link（不替代全局轨迹误差）。", ""]
    cols = ["success", "reach_frac", "flight_occurred", "flight_duration_retention", "com_rise_retention", "rot_retention_window", "rot_retention_total", "landing_stable", "landing_geo_z_max",
            "mpjpe_takeoff_landing_anchored_mm", "phase_score"]
    L += ["| 条件 | n | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    f = lambda x: "-" if x is None else f"{x:.3g}"
    for c, a in per_cond.items():
        L.append(f"| {c} | {a['n']} | " + " | ".join(f(a.get(k)) for k in cols) + " |")
    L += ["", "分相位（均值）：", "", "| 条件 | " + " | ".join(f"{k}: reached / MPJPE mm / pen mm / sat" for k in PNAME) + " |", "|---|" + "---|" * 4]
    for c, a in per_cond.items():
        L.append(f"| {c} | " + " | ".join(f"{f(a.get('reached_' + k))} / {f(a.get('mpjpe_anchored_mm_' + k))} / {f(a.get('pen_max_mm_' + k))} / {f(a.get('sat_frac_' + k))}" for k in PNAME) + " |")
    return "\n".join(L) + "\n" + extra


# ----------------------------------------------------------------------------------------------------------------------------- CLI
def _cli_ckpt(a):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    from . import evaluator as E
    side_p = Path(a.sidecar) if a.sidecar else find_sidecar(a.motion_dir)
    if side_p is None:
        sys.exit(f"no phase sidecar next to {a.motion_dir}; pass --sidecar (or convert the C labels: python -m pmpipe.evalpa convert-labels)")
    res = {}
    for c in a.ckpt:
        r = E.evaluate(c, a.motion_dir, a.reps, a.seed, dev=a.device, conds=a.conds.split(","), phase=dict(sidecar=str(side_p), include_in_combined=0.0, keep_runs=True))
        res[c] = r
        pa = r["phase_aware"]["per_cond"]
        print(f"{Path(c).stem} it{r['iteration']} ({r['eval_seconds']:.0f}s): " + " | ".join(f"{k}: success {v['success']:.2f} reach {v['reach_frac']:.2f} phase_score {v['phase_score'] if v['phase_score'] is None else round(v['phase_score'], 1)}" for k, v in pa.items()), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pmpipe.evalpa", description="phase-aware evaluation of a checkpoint (.pt, mjlab CPU/GPU) or a deployed policy (.onnx, Sim2Sim CPU MuJoCo) against a padded reference + phase sidecar")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("ckpt", help="training checkpoint(s), evaluator grid (mjlab); default nominal only, CPU")
    c.add_argument("--ckpt", nargs="+", required=True); c.add_argument("--motion-dir", required=True, help="padded clip directory (one *.npz)")
    c.add_argument("--sidecar", default=None, help="X_padded.phase.npz (default: resolved from the clip via motionproc.sidecar_path)"); c.add_argument("--out", required=True)
    c.add_argument("--conds", default="nominal"); c.add_argument("--reps", type=int, default=2); c.add_argument("--seed", type=int, default=1234); c.add_argument("--device", default="cpu")
    o = sub.add_parser("onnx", help="deployed ONNX policy in the Sim2Sim chain (unieval worker, CPU MuJoCo), relative-to-reference verdict")
    o.add_argument("--onnx", default=None); o.add_argument("--params", default=str(Path(__file__).resolve().parents[2] / "library/kun/policy_params.txt"), help="policy_params.txt of the export (default: library/kun, same PD / limits for every dance)")
    o.add_argument("--policy", default="onnx", choices=["onnx", "stand", "replay"], help="stand = hold-the-start-pose negative control; replay = open-loop PD replay of the reference joint angles (positive-control attempt)")
    o.add_argument("--padded", required=True, help="padded reference NPZ"); o.add_argument("--sidecar", default=None)
    o.add_argument("--out", required=True); o.add_argument("--conds", default="nominal"); o.add_argument("--n-ref", type=int, default=2); o.add_argument("--n-real", type=int, default=0); o.add_argument("--procs", type=int, default=8)
    o.add_argument("--config", default="unified_v1")
    v = sub.add_parser("convert-labels", help="C-stream labels (research/v27/C_phase/labels/<S>_phases.npz) -> V2.8 sidecar (transition helper)")
    v.add_argument("--labels", required=True); v.add_argument("--out", required=True); v.add_argument("--padded", action="store_true"); v.add_argument("--source", default=None)
    a = ap.parse_args(argv)
    if a.cmd == "convert-labels":
        print(convert_c_labels(a.labels, a.out, a.source, a.padded)); return
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.cmd == "ckpt":
        res = _cli_ckpt(a)
        for ck, r in res.items():
            stem = Path(ck).stem
            (out / f"{stem}.json").write_text(json.dumps(r, indent=1, default=float))
            (out / f"{stem}.md").write_text(render_md(f"EVALPA {stem} it{r['iteration']}", r["phase_aware"]["per_cond"], "\n" + json.dumps(r["phase_aware"]["criteria"], ensure_ascii=False) + "\n"))
    else:
        from .evalpa_sim import run_onnx
        run_onnx(a, out)


if __name__ == "__main__":
    main()

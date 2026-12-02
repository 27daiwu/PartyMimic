"""motionproc.phase - multi-cue support / take-off / flight / landing phase detector for G1 reference motions (formal port of V2.7 stream C ``phase_detect.py``).

ALGORITHM AND PARAMETERS ARE UNCHANGED from the frozen V2.7 version (label version 7b7115144cb1); ``tests`` regress it frame by frame against
``research/v27/C_phase/labels/<S>_phases.npz``.  Do not re-tune here: parameter changes must be a new, named ``label_version``.

Cues fused: (1) foot sole height above a LOCAL ground curve g(t) estimated from foot-dwell frames only; (2) foot low-point speed -> soft contact probability, Schmitt
hysteresis + min run; (3) hands / knees / torso height -> hand-support sub-state; (4) CoM sliding quadratic fit -> ballistic evidence; (5) centroidal angular momentum
constancy; (6) pelvis / torso angular velocity -> rotation accounting per phase.  Phase codes: 0 SUPPORT, 1 TAKEOFF, 2 FLIGHT, 3 LANDING.  FLIGHT requires BOTH feet
(and hands / knees / torso) free of contact.  Everything is in seconds -> any fps.

New in the formal module (additive, nothing above changes): ``sidecar`` (``X.phase.npz`` per the V2.8 BRIEF), ``flight_table`` (per-flight statistics incl. per-phase
accumulated rotation), padded-clip sidecars, ``label_version``.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from . import kin as KIN

G = KIN.GRAV
PH_SUPPORT, PH_TAKEOFF, PH_FLIGHT, PH_LANDING = 0, 1, 2, 3
PHASE_NAMES = {0: "support", 1: "takeoff", 2: "flight", 3: "landing"}
SUB_DS, SUB_SS_L, SUB_SS_R, SUB_HAND, SUB_NOCONTACT, SUB_FLIGHT = 0, 1, 2, 3, 4, 5
SUB_NAMES = {0: "double_support", 1: "single_support_L", 2: "single_support_R", 3: "hand_or_body_support", 4: "no_contact_uncertain", 5: "airborne"}
FC_NONE, FC_BALLISTIC, FC_QUASI, FC_NONBALLISTIC = 0, 1, 2, 3
FC_NAMES = {0: "none", 1: "ballistic", 2: "quasi_ballistic", 3: "non_ballistic_airborne"}


@dataclass
class Params:
    # ---- ground / contact (heights in metres, speeds in m/s, times in seconds)
    v_dwell: float = 0.25            # foot low-point speed below which a foot is "dwelling" (ground-curve samples only come from dwelling feet)
    ground_win_s: float = 1.0        # rolling-minimum half window of the ground envelope
    ground_rate: float = 0.03        # max rate [m/s] at which the ground curve may rise away from a low dwell sample (cone / Lipschitz-from-below limiter)
    ground_smooth_s: float = 0.3
    c_h: float = 0.040               # height above ground at which stance probability = 0.5 (data-driven, see calibrate_thresholds.py)
    tau_h: float = 0.010             # logistic width
    v_h_ref: float = 0.80            # horizontal speed scale of the speed gate
    v_z_ref: float = 0.80            # vertical speed scale
    speed_floor: float = 0.50        # p = p_h * (floor + (1-floor) * speed_gate)
    static_s: float = 0.30           # a foot that dwells for this long and is within static_max_h of ground is treated as planted (p >= 0.65)
    static_max_h: float = 0.080
    p_hi: float = 0.60
    p_lo: float = 0.35
    min_run_s: float = 0.06          # minimum contact / non-contact run (hysteresis clean-up)
    other_h: float = 0.040           # hand / knee / torso contact height above ground
    other_v: float = 0.50
    # ---- flight
    flight_min_s: float = 0.08       # shortest both-feet-off run that is considered at all
    flight_rise_min: float = 0.012   # CoM apex rise (above the take-off / landing mean) smaller than this => not a jump (noise)
    clear_min: float = 0.040         # median clearance of the LOWER of both feet in the run has to exceed this
    az_sigma: float = 3.0            # ballistic evidence: tolerance of fitted az + g [m/s^2]
    axy_sigma: float = 3.0           # tolerance of horizontal acceleration [m/s^2]
    rms_rel_sigma: float = 0.12      # fit residual / apex rise tolerance
    rms_abs_floor: float = 0.006     # absolute residual floor [m]
    ballistic_thr: float = 0.55      # evidence >= this: ballistic
    quasi_thr: float = 0.20          # evidence >= this: quasi-ballistic
    fit_margin_s: float = 0.04       # fit window margin around the run
    rise_big: float = 0.08           # a NON-ballistic airborne run must rise at least this much (CoM apex above take-off/landing mean) to be reported as flight
    grf_trim: float = 3.0            # CoM a_z above this [m/s^2] for >=2 frames = ground-reaction evidence: flight edges are trimmed to it (impact / push-off)
    # ---- take-off / landing windows
    to_max_s: float = 0.40
    to_min_frames: int = 2
    to_vz: float = 0.30              # take-off starts where the CoM vertical velocity last was <= to_vz before lift-off
    ld_max_s: float = 0.50
    ld_min_frames: int = 3
    ld_vz: float = -0.10             # landing ends when the CoM vertical velocity first returns above ld_vz (arrested) after touch-down
    # ---- derivative smoothing
    sg_s: float = 0.14

    def as_dict(self):
        return asdict(self)


def _odd(n):
    n = int(round(n))
    return n if n % 2 == 1 else n + 1


def runs(mask, min_len=1):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        if (not v) and s is not None:
            if i - s >= min_len:
                out.append((s, i))
            s = None
    if s is not None and len(mask) - s >= min_len:
        out.append((s, len(mask)))
    return out


def schmitt(p, hi, lo):
    st = np.zeros(len(p), bool); cur = p[0] > hi
    for t in range(len(p)):
        if cur and p[t] < lo:
            cur = False
        elif (not cur) and p[t] > hi:
            cur = True
        st[t] = cur
    return st


def clean_runs(m, min_run):
    """remove runs shorter than min_run of both polarities (closing first)"""
    m = m.copy()
    for a, b in runs(~m, 1):
        if b - a < min_run and a > 0 and b < len(m):
            m[a:b] = True
    for a, b in runs(m, 1):
        if b - a < min_run:
            m[a:b] = False
    return m


def sliding_quad(y, half):
    """sliding-window quadratic fit y(t) ~ c0 + c1 tau + c2 tau^2 over [t-half, t+half] (window shrinks at the edges). returns accel (n,...) = 2 c2 [unit/frame^2], rms (n,...)"""
    n = len(y); yy = y.reshape(n, -1); acc = np.zeros_like(yy); rms = np.zeros_like(yy)
    for t in range(n):
        a, b = max(0, t - half), min(n, t + half + 1)
        if b - a < 5:
            acc[t] = np.nan; rms[t] = np.nan; continue
        tau = np.arange(a, b) - t; A = np.stack([np.ones_like(tau), tau, tau ** 2], 1).astype(float)
        c, *_ = np.linalg.lstsq(A, yy[a:b], rcond=None)
        acc[t] = 2 * c[2]; rms[t] = np.sqrt(((yy[a:b] - A @ c) ** 2).mean(0))
    return acc.reshape(y.shape), rms.reshape(y.shape)


# ------------------------------------------------------------------------------------------------------------------------------ features
def compute_features(P, Q, fps, p: Params):
    T_ = KIN.model_tables()
    kin = KIN.features_from_pose(P, Q, fps, T_)
    geo = KIN.contact_geometry(P, Q, T_)
    n = len(P); dt = 1.0 / fps
    w = _odd(p.sg_s * fps)
    com = kin["com"]
    comS = savgol_filter(com, w, 2, axis=0)
    vcom = savgol_filter(com, w, 2, deriv=1, delta=dt, axis=0)
    acom = savgol_filter(com, _odd(max(w, 2 * round(0.1 * fps) + 1)), 3, deriv=2, delta=dt, axis=0)
    # sole point speeds
    Sp = geo["sole"]; V = np.gradient(Sp, dt, axis=0)
    H = geo["sole_h"]; hl = H.min(-1); low = H <= (hl[..., None] + 0.008)
    vh = (np.linalg.norm(V[..., :2], axis=-1) * low).sum(-1) / low.sum(-1)
    vz = (np.abs(V[..., 2]) * low).sum(-1) / low.sum(-1)
    v3 = (np.linalg.norm(V, axis=-1) * low).sum(-1) / low.sum(-1)
    k5 = np.ones(5) / 5
    sm = lambda x: np.apply_along_axis(lambda c: np.convolve(np.pad(c, 2, mode="edge"), k5, "valid"), 0, x)
    vh, vz, v3 = sm(vh), sm(vz), sm(v3)
    # region lowest heights (heel / mid / toe) per foot
    tag = geo["tag"]; reg = {r: H[:, :, tag == r].min(-1) for r in ("heel", "mid", "toe")}
    # hand speed (wrist_yaw body) for other-contact gating
    names = T_["names"]
    hv = np.stack([np.linalg.norm(np.gradient(P[:, names.index(f"{s}_wrist_yaw_link")], dt, axis=0), axis=-1) for s in ("left", "right")], 1)
    return dict(kin=kin, geo=geo, com=com, comS=comS, vcom=vcom, acom=acom, hl=hl, vh=vh, vz=vz, v3=v3, reg=reg, hand_v=hv, fps=fps, n=n)


# ------------------------------------------------------------------------------------------------------------------------------ ground
def estimate_ground(F, p: Params):
    """local ground curve g(t) (n,) from DWELLING feet only: rolling minimum of the dwelling foot's lowest-sole height over +-ground_win_s, linear fill, light smoothing.
    Never uses the clip-global minimum; flights are bridged because they contain no dwell samples near the apex."""
    fps, n = F["fps"], F["n"]; hl, v3 = F["hl"], F["v3"]
    dw = v3 < p.v_dwell
    y = np.where(dw, hl, np.nan).min(1) if False else np.nanmin(np.where(dw, hl, np.inf), axis=1)
    y = np.where(np.isfinite(y), y, np.nan)
    half = int(round(p.ground_win_s * fps)); g = np.full(n, np.nan)
    for t in range(n):
        a, b = max(0, t - half), min(n, t + half + 1); seg = y[a:b]
        if np.isfinite(seg).any():
            g[t] = np.nanmin(seg)
    idx = np.arange(n); ok = np.isfinite(g)
    if not ok.any():
        g = np.full(n, F["hl"].min())
    else:
        g = np.interp(idx, idx[ok], g[ok])
    k = max(1, int(round(p.ground_smooth_s * fps))); kk = np.ones(k) / k
    gs = np.convolve(np.pad(g, (k, k), mode="edge"), kk, "same")[k:-k]
    # Lipschitz-from-below limiter: g(t) <= min_s ( g(s) + rate |t-s| )  (forward / backward sweeps)
    step = p.ground_rate / fps
    for i in range(1, n):
        gs[i] = min(gs[i], gs[i - 1] + step)
    for i in range(n - 2, -1, -1):
        gs[i] = min(gs[i], gs[i + 1] + step)
    return gs


# ------------------------------------------------------------------------------------------------------------------------------ contact
def foot_contact(F, g, p: Params):
    fps, n = F["fps"], F["n"]
    e = F["hl"] - g[:, None]  # (n,2) lowest sole point above local ground
    ph = 1 / (1 + np.exp(-(p.c_h - e) / p.tau_h))
    gate = np.exp(-0.5 * (F["vh"] / p.v_h_ref) ** 2) * np.exp(-0.5 * (F["vz"] / p.v_z_ref) ** 2)
    pr = ph * (p.speed_floor + (1 - p.speed_floor) * gate)
    # planted-but-floating cue: long dwell near the ground curve (retarget floor offset) -> contact with moderate probability
    dw = F["v3"] < p.v_dwell
    for f in (0, 1):
        for a, b in runs(dw[:, f], int(p.static_s * fps)):
            seg = slice(a, b); near = e[seg, f] < p.static_max_h
            pr[seg, f] = np.where(near, np.maximum(pr[seg, f], 0.65), pr[seg, f])
    st = np.zeros((n, 2), bool); mr = max(2, int(round(p.min_run_s * fps)))
    for f in (0, 1):
        st[:, f] = clean_runs(schmitt(pr[:, f], p.p_hi, p.p_lo), mr)
    return dict(e=e, prob=pr, contact=st)


def other_contact(F, g, p: Params):
    """hands / elbows+shoulders / knees / torso+pelvis support"""
    geo = F["geo"]; n = F["n"]
    hand = (geo["hand_h"] - g[:, None] < p.other_h) & (F["hand_v"] < p.other_v)
    knee = (geo["knee_h"] - g[:, None] < p.other_h)
    torso = (geo["torso_h"] - g < p.other_h)
    return dict(hand=hand, knee=knee, torso=torso, any=hand.any(1) | knee.any(1) | torso)


# ------------------------------------------------------------------------------------------------------------------------------ ballistic evidence
def ballistic_evidence(F, p: Params):
    """per-frame evidence that the CoM follows a free-fall parabola, from a sliding quadratic fit (window = ~0.2 s)"""
    fps = F["fps"]; half = max(3, int(round(0.10 * fps)))
    acc, rms = sliding_quad(F["com"], half)  # per frame^2
    a = acc * fps ** 2
    azg = a[:, 2] + G; axy = np.linalg.norm(a[:, :2], axis=1)
    r = np.linalg.norm(rms, axis=1)
    ev = np.exp(-0.5 * (azg / p.az_sigma) ** 2) * np.exp(-0.5 * (axy / p.axy_sigma) ** 2) * np.exp(-0.5 * (np.maximum(r - p.rms_abs_floor, 0) / 0.008) ** 2)
    return dict(a=a, rms=r, ev=np.nan_to_num(ev))


def fit_run(F, a, b, p: Params):
    """parabola fit over a candidate run (+margin).  returns az (free fit), residuals, apex rise etc."""
    fps = F["fps"]; n = F["n"]; m = int(round(p.fit_margin_s * fps)); lo, hi = max(0, a - m), min(n, b + m)
    t = (np.arange(lo, hi) - lo) / fps; com = F["com"][lo:hi]
    A = np.stack([np.ones_like(t), t, t * t], 1); out = {}
    cz, *_ = np.linalg.lstsq(A, com[:, 2], rcond=None); rz = com[:, 2] - A @ cz
    az = 2 * cz[2]
    # fixed-g fit: z = z0 + v0 t - g t^2 / 2
    A2 = np.stack([np.ones_like(t), t], 1); y2 = com[:, 2] + 0.5 * G * t * t; c2, *_ = np.linalg.lstsq(A2, y2, rcond=None); r2 = y2 - A2 @ c2
    axy = []; rxy = []
    for ax in (0, 1):
        c, *_ = np.linalg.lstsq(A, com[:, ax], rcond=None); axy.append(2 * c[2]); rxy.append(np.sqrt(((com[:, ax] - A @ c) ** 2).mean()))
    ends = 0.5 * (F["com"][max(0, a - 1), 2] + F["com"][min(n - 1, b), 2])
    rise = float(F["com"][a:b, 2].max() - ends)
    return dict(az=float(az), rms_z=float(np.sqrt((rz ** 2).mean())), rms_z_fixed_g=float(np.sqrt((r2 ** 2).mean())), a_xy=float(np.hypot(*axy)), rms_xy=float(np.hypot(*rxy)),
                rise=rise, lo=lo, hi=hi, z_fit=(A @ cz), v0_fixed=float(c2[1]))


def run_evidence(fit, Lseg, p: Params):
    s_az = np.exp(-0.5 * ((fit["az"] + G) / p.az_sigma) ** 2)
    s_xy = np.exp(-0.5 * (fit["a_xy"] / p.axy_sigma) ** 2)
    tol = max(p.rms_abs_floor, p.rms_rel_sigma * max(fit["rise"], 1e-3))
    s_rms = np.exp(-0.5 * (fit["rms_z"] / tol) ** 2)
    nL = np.linalg.norm(Lseg, axis=1); Lm = Lseg.mean(0)
    # angular-momentum constancy (informative only when |L| is non-trivial; weak prior otherwise)
    cv = float(np.linalg.norm(Lseg - Lm, axis=1).mean() / (np.linalg.norm(Lm) + 2.0))
    s_L = float(np.exp(-0.5 * (cv / 0.35) ** 2))
    return dict(s_az=float(s_az), s_xy=float(s_xy), s_rms=float(s_rms), s_L=s_L, L_cv=cv, evidence=float(s_az * s_xy * s_rms), evidence_with_L=float(s_az * s_xy * s_rms * (0.5 + 0.5 * s_L)))


# ------------------------------------------------------------------------------------------------------------------------------ rotation accounting
def rotation_accounting(F, a, b):
    """rotation swept by pelvis (body 0) and torso (body 15) over frames [a,b): path = int |w| dt, net_vec = |int w dt|, yaw = int w_z dt, pitch_body = int w.y_body dt"""
    fps = F["fps"]; dt = 1 / fps; W = F["kin"]["W"]; Rm = F["kin"]["Rm"]; out = {}
    for name, bi in (("pelvis", 0), ("torso", 15)):
        w = W[a:b, bi]; ybody = Rm[a:b, bi][:, :, 1]
        out[name] = dict(path_deg=float(np.degrees(np.linalg.norm(w, axis=1).sum() * dt)), net_vec_deg=float(np.degrees(np.linalg.norm(w.sum(0) * dt))),
                         yaw_int_deg=float(np.degrees(w[:, 2].sum() * dt)), pitch_body_int_deg=float(np.degrees((w * ybody).sum() * dt)),
                         net_geodesic_deg=float(np.degrees(np.linalg.norm(KIN.so3_log(Rm[min(b, F["n"]) - 1, bi] @ Rm[a, bi].T)))) if b - a >= 2 else 0.0)
    wc = F["kin"]["omega_c"][a:b]
    out["centroidal"] = dict(path_deg=float(np.degrees(np.linalg.norm(wc, axis=1).sum() * dt)), net_vec_deg=float(np.degrees(np.linalg.norm(wc.sum(0) * dt))))
    return out


# ------------------------------------------------------------------------------------------------------------------------------ main detector
def detect(P, Q, fps, p: Params | None = None, ground=None):
    """returns dict of per-frame arrays + list of flights/segments.  ground: optional (n,) external ground curve (overrides estimation)."""
    p = p or Params(); F = compute_features(P, Q, fps, p); n = F["n"]
    g = estimate_ground(F, p) if ground is None else np.asarray(ground, float)
    C = foot_contact(F, g, p); O = other_contact(F, g, p); B = ballistic_evidence(F, p)
    contact = C["contact"]; foot_any = contact.any(1)
    airborne = (~foot_any) & (~O["any"])  # no foot, hand, knee, torso contact
    mr = max(2, int(round(p.min_run_s * fps)))
    airborne = clean_runs(airborne, mr) if airborne.any() else airborne
    cand_runs = runs(airborne, max(2, int(round(p.flight_min_s * fps))))
    flights = []; phase = np.zeros(n, np.int8); fclass = np.zeros(n, np.int8); L = F["kin"]["L"]
    az_s = F["acom"][:, 2]
    for (a0, b0) in cand_runs:
        a, b = a0, b0
        # ---- landing-side CoM ground-reaction trim.  The reference feet often still hover 50-100 mm above the (dwell-estimated) ground when the body is already decelerating
        # (retarget foot-height offset), so the foot cue alone declares touch-down late.  Free flight has a_z=-g; the first SUSTAINED a_z > grf_trim after the CoM apex is
        # the impact/arrest -> touch-down.  Only the landing edge is trimmed (the push-off side has no reliable a_z signature: the reference CoM keeps accelerating upward
        # while the feet are already off, see REPORT).
        if p.grf_trim is not None and b - a >= 4:
            apex = a + int(np.argmax(F["comS"][a:b, 2])); hot = az_s > p.grf_trim
            t = apex
            while t < b - 1 and not (hot[t] and hot[t + 1]): t += 1
            if t < b - 1 and (t - a) >= int(round(p.flight_min_s * fps)): b = max(t, apex + 1)
        fit = fit_run(F, a, b, p); ev = run_evidence(fit, L[a:b], p)
        clear = float(np.median(F["hl"][a:b].min(1) - g[a:b]))  # clearance of the LOWER foot (both feet must be off the floor)
        score = ev["evidence"]
        dur = (b - a) / fps
        is_jump = (fit["rise"] >= p.flight_rise_min) and (clear >= p.clear_min)
        reason = "ok"
        if not is_jump:
            cls = FC_NONE; reason = "rise %.0f mm / clearance %.0f mm below minimum (hover, foot-ground offset)" % (fit["rise"] * 1000, clear * 1000)
        elif score >= p.ballistic_thr:
            cls = FC_BALLISTIC
        elif score >= p.quasi_thr:
            cls = FC_QUASI
        elif fit["rise"] >= p.rise_big:
            cls = FC_NONBALLISTIC
        else:
            cls = FC_NONE; reason = "non-ballistic and small rise %.0f mm (< %.0f): hover / short unverified hop" % (fit["rise"] * 1000, p.rise_big * 1000)
        dvz = float(F["vcom"][min(b, n - 1), 2] - F["vcom"][max(a - 1, 0), 2]); deficit = dvz + G * dur  # unexplained vertical impulse per unit mass [m/s]
        flights.append(dict(start=int(a), end=int(b), raw_start=int(a0), raw_end=int(b0), frames=int(b - a), duration_s=float(dur), cls=int(cls), cls_name=FC_NAMES[cls], reject_reason=reason, fit_az=fit["az"], fit_rms_z_mm=fit["rms_z"] * 1000,
                            fit_rms_fixed_g_mm=fit["rms_z_fixed_g"] * 1000, fit_axy=fit["a_xy"], apex_rise_mm=fit["rise"] * 1000, clearance_median_mm=clear * 1000,
                            expected_rise_mm=1000 * G * dur ** 2 / 8, unexplained_vz_impulse_mps=deficit, equiv_mean_grf_bw=float(deficit / (G * dur)) if dur > 0 else 0.0, **{k: v for k, v in ev.items()}))
    candidates = list(flights)  # every both-feet-off run with its statistics (also the rejected ones)
    flights = [f for f in candidates if f["cls"] != FC_NONE]
    rejected = [f for f in candidates if f["cls"] == FC_NONE]
    possible_hops = [dict(start=f["start"], end=f["end"], apex_rise_mm=f["apex_rise_mm"], clearance_median_mm=f["clearance_median_mm"], duration_s=f["duration_s"]) for f in rejected if f["clearance_median_mm"] >= 50 and f["apex_rise_mm"] >= 30 and f["duration_s"] <= 0.8]
    for f in flights:
        phase[f["start"]:f["end"]] = PH_FLIGHT; fclass[f["start"]:f["end"]] = f["cls"]
    # ---- take-off and landing windows (only over non-flight frames; truncated at neighbouring flights)
    vz = F["vcom"][:, 2]; comz = F["comS"][:, 2]
    for i, f in enumerate(flights):
        a, b = f["start"], f["end"]
        lo_lim = flights[i - 1]["end"] if i > 0 else 0; hi_lim = flights[i + 1]["start"] if i + 1 < len(flights) else n
        # take-off: go back from lift-off while the CoM is moving up faster than to_vz (still pushing), at most to_max_s, at least to_min_frames
        t = a - 1; lim = max(lo_lim, a - int(round(p.to_max_s * fps)))
        while t > lim and vz[t] > p.to_vz:
            t -= 1
        s_to = max(lim, min(t + 1, a - p.to_min_frames)) if a - lo_lim >= p.to_min_frames else a
        # landing: from touch-down until the CoM downward velocity is arrested (vz > ld_vz) or the lowest CoM point, at most ld_max_s, at least ld_min_frames
        t = b; lim = min(hi_lim, b + int(round(p.ld_max_s * fps)))
        while t < lim - 1 and (vz[t] < p.ld_vz or t < b + p.ld_min_frames):
            t += 1
        e_ld = max(b + min(p.ld_min_frames, hi_lim - b), min(t, lim)); e_ld = min(e_ld, hi_lim)
        phase[s_to:a] = np.where(phase[s_to:a] == PH_SUPPORT, PH_TAKEOFF, phase[s_to:a])
        phase[b:e_ld] = np.where(phase[b:e_ld] == PH_SUPPORT, PH_LANDING, phase[b:e_ld])
        f["takeoff_start"] = int(s_to); f["landing_end"] = int(e_ld)
        # last foot to leave / first foot to land
        f["takeoff_foot"] = "none" if a == 0 else ["both", "L_last", "R_last"][0 if (contact[a - 1].all()) else (1 if contact[a - 1, 0] else (2 if contact[a - 1, 1] else 0))]
        f["landing_foot"] = "none" if b >= n else ["both", "L_first", "R_first"][0 if (contact[b].all()) else (1 if contact[b, 0] else (2 if contact[b, 1] else 0))]
    # ---- sub-states
    sub = np.full(n, SUB_DS, np.int8)
    sub[contact[:, 0] & ~contact[:, 1]] = SUB_SS_L; sub[~contact[:, 0] & contact[:, 1]] = SUB_SS_R
    sub[(~foot_any) & O["any"]] = SUB_HAND; sub[(~foot_any) & ~O["any"]] = SUB_NOCONTACT
    sub[phase == PH_FLIGHT] = SUB_FLIGHT
    # ---- confidence
    pr = C["prob"]; conf = np.where(foot_any, np.maximum(pr[:, 0] * contact[:, 0], pr[:, 1] * contact[:, 1]), 1 - np.maximum(pr[:, 0], pr[:, 1]))
    cf = np.ones(n)
    for f in flights:
        cf[f["start"]:f["end"]] = {FC_BALLISTIC: 1.0, FC_QUASI: 0.8, FC_NONBALLISTIC: 0.65}[f["cls"]]
    conf = conf * cf
    for f in flights:
        edge = conf[f["start"]:f["end"]].mean() if f["frames"] else 0.5
        conf[f["takeoff_start"]:f["start"]] = 0.8 * edge; conf[f["end"]:f["landing_end"]] = 0.8 * edge
    # rotation accounting per flight
    for f in flights:
        f["rotation_flight"] = rotation_accounting(F, f["start"], f["end"])
        f["rotation_takeoff_to_landing"] = rotation_accounting(F, f["takeoff_start"], f["landing_end"])
        a, b = f["start"], f["end"]
        f["com_z_takeoff_m"] = float(F["comS"][max(a - 1, 0), 2]); f["com_z_apex_m"] = float(F["com"][a:b, 2].max()); f["com_z_landing_m"] = float(F["comS"][min(b, n - 1), 2])
        f["com_vel_liftoff"] = F["vcom"][max(a - 1, 0)].tolist(); f["com_vel_touchdown"] = F["vcom"][min(b, n - 1)].tolist()
        f["L_delta_over_flight"] = float(np.linalg.norm(L[min(b, n - 1)] - L[max(a - 1, 0)])); f["L_delta_ratio"] = float(f["L_delta_over_flight"] / (np.linalg.norm(L[a:b].mean(0)) + 1e-6))
        f["L_liftoff"] = L[max(a - 1, 0)].tolist(); f["L_mean_flight"] = L[a:b].mean(0).tolist(); f["L_flight_std"] = L[a:b].std(0).tolist()
        f["apex_t_s"] = float((a + int(np.argmax(F["com"][a:b, 2]))) / fps)
        pre = F["com"][max(0, f["takeoff_start"] - 5):max(1, f["takeoff_start"] + 1), 2]; f["apex_above_pre_com_mm"] = float((F["com"][a:b, 2].max() - np.median(pre)) * 1000)
    return dict(F=F, g=g, contact=contact, contact_prob=C["prob"], e=C["e"], other=O, ballistic=B, phase=phase, sub=sub, fclass=fclass, conf=conf, flights=flights, rejected=rejected, possible_hops=possible_hops,
                params=p.as_dict(), fps=fps, n=n)



# ============================================================================================================================== formal-module additions
PAD = 50
# The frozen V2.7 label set (algorithm + Params above) is identified by the joint sha-256 prefix of research/v27/C_phase/labels/*_phases.npz.
LABEL_VERSION = "7b7115144cb1"
FLIGHT_ID_NONE = -1


def params_digest(p: Params | None = None) -> str:
    return hashlib.sha256(json.dumps((p or Params()).as_dict(), sort_keys=True).encode()).hexdigest()[:12]


def detect_motion(motion, p: Params | None = None, ground=None) -> dict:
    """``detect`` on a ``motionproc.io.Motion`` (stored body states when the motion is unmodified, MuJoCo FK otherwise).  Padded clips are stripped by ``Motion.load``."""
    P, Q = motion.body_states()
    return detect(P, Q, motion.fps, p, ground)


def sidecar_path(npz) -> Path:
    """``X.npz`` -> ``X.phase.npz`` in the same directory.  A clip that lives alone in its own directory of the same stem (``<d>/X_padded/X_padded.npz``) gets the sidecar
    NEXT TO that directory (``<d>/X_padded.phase.npz``): a second ``*.npz`` inside a motion directory breaks every ``motion_dir/*.npz`` glob (MotionLib.from_dir, finetune, Run)."""
    p = Path(npz)
    if p.parent.name == p.stem and p.stem.endswith("_padded"):
        return p.parent.parent / f"{p.stem}.phase.npz"
    return p.with_name(p.stem + ".phase.npz")


def find_sidecar(npz) -> Path | None:
    p = Path(npz)
    for c in (p.with_name(p.stem + ".phase.npz"), p.parent.parent / f"{p.stem}.phase.npz" if p.parent.name == p.stem else None):
        if c is not None and c.is_file():
            return c
    return None


def flight_ids(R: dict) -> np.ndarray:
    """(T,) int16: index (into R['flights']) of the flight whose take-off / flight / landing window covers the frame, -1 elsewhere (support)."""
    n = R["n"]; fid = np.full(n, FLIGHT_ID_NONE, np.int16)
    for i, f in enumerate(R["flights"]):
        a, b = f["takeoff_start"], f["landing_end"]
        sel = np.where(R["phase"][a:b] != PH_SUPPORT)[0] + a
        fid[sel] = i
    return fid


def labels_from_result(R: dict) -> dict:
    """Per-frame label arrays (the C-stream ``*_phases.npz`` set + ``flight_id``), dtype as in the frozen labels."""
    F = R["F"]
    return dict(fps=np.float32(R["fps"]), phase=R["phase"].astype(np.int8), sub=R["sub"].astype(np.int8), flight_id=flight_ids(R), flight_class=R["fclass"].astype(np.int8),
                conf=R["conf"].astype(np.float32), contact=R["contact"].astype(bool), contact_prob=R["contact_prob"].astype(np.float32),
                foot_height_above_ground=R["e"].astype(np.float32), ground=R["g"].astype(np.float32), hand_contact=R["other"]["hand"], knee_contact=R["other"]["knee"],
                torso_contact=R["other"]["torso"], ballistic_evidence=R["ballistic"]["ev"].astype(np.float32), com=F["com"].astype(np.float32), com_vel=F["vcom"].astype(np.float32),
                com_acc=F["acom"].astype(np.float32), ang_mom=F["kin"]["L"].astype(np.float32), root_w=F["kin"]["W"][:, 0].astype(np.float32), torso_w=F["kin"]["W"][:, 15].astype(np.float32))


def pad_labels(lab: dict, n: int = PAD) -> dict:
    """Labels of the padded clip (n hold frames each side): phase = 0 support, flight_id -1, contact / sub / probabilities / ground / com = end-point values,
    velocities / accelerations / angular momentum = 0 (the padded clip has zero velocities)."""
    T = len(lab["phase"]); out = {}
    hold = ("sub", "contact", "contact_prob", "foot_height_above_ground", "ground", "hand_contact", "knee_contact", "torso_contact", "com", "conf")
    zero = ("com_vel", "com_acc", "ang_mom", "root_w", "torso_w", "ballistic_evidence")
    for k, v in lab.items():
        v = np.asarray(v)
        if k == "fps" or v.ndim == 0 or v.shape[0] != T:
            out[k] = v
        elif k in ("phase", "flight_class"):
            out[k] = np.concatenate([np.zeros((n,) + v.shape[1:], v.dtype), v, np.zeros((n,) + v.shape[1:], v.dtype)])
        elif k == "flight_id":
            out[k] = np.concatenate([np.full(n, FLIGHT_ID_NONE, v.dtype), v, np.full(n, FLIGHT_ID_NONE, v.dtype)])
        elif k in zero:
            out[k] = np.concatenate([np.zeros((n,) + v.shape[1:], v.dtype), v, np.zeros((n,) + v.shape[1:], v.dtype)])
        else:  # hold
            out[k] = np.concatenate([np.repeat(v[:1], n, 0), v, np.repeat(v[-1:], n, 0)])
    return out


def sidecar_meta(motion, p: Params, extra: dict | None = None) -> dict:
    from .io import git_head
    g = git_head()
    m = dict(label_version=LABEL_VERSION, algorithm="pmpipe.motionproc.phase (port of research/v27/C_phase/phase_detect.py)", phase_params=p.as_dict(), params_digest=params_digest(p),
             source_npz=motion.meta.get("source_npz"), source_npz_sha256=motion.meta.get("source_sha256"), pose_sha256=motion.sha256(), frames=motion.num_frames, fps=motion.fps,
             pad_stripped=int(motion.meta.get("pad_stripped", 0)), code_head=g["head"], code_dirty=g["dirty"],
             phase_codes=PHASE_NAMES, sub_codes=SUB_NAMES, flight_id_note="index into the detected flights; covers take-off + flight + landing frames of that flight, -1 = support")
    if extra:
        m.update(extra)
    return json.loads(json.dumps(m, default=str))


def write_sidecar(path, lab: dict, meta: dict) -> Path:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **lab, meta=np.array(json.dumps(meta, ensure_ascii=False, sort_keys=True)))
    os.replace(tmp, path)
    return path


def load_sidecar(path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        d = {k: z[k] for k in z.files}
    d["meta"] = json.loads(str(d["meta"])) if "meta" in d else {}
    return d


def label_motion(motion, p: Params | None = None, ground=None, name: str | None = None) -> dict:
    """Detect phases of a Motion -> dict(R=raw result, labels=per-frame arrays, flights=per-flight table, meta=sidecar meta, params=Params)."""
    p = p or Params()
    R = detect_motion(motion, p, ground)
    lab = labels_from_result(R)
    meta = sidecar_meta(motion, p)
    return dict(R=R, labels=lab, flights=flight_table(R), meta=meta, params=p, name=name)


def write_sidecars(motion, res: dict, npz_path, padded_npz_path=None) -> dict:
    """Write ``X.phase.npz`` (and the padded twin) next to the clip(s) following ``sidecar_path``."""
    out = {}
    out["sidecar"] = write_sidecar(sidecar_path(npz_path), res["labels"], res["meta"])
    if padded_npz_path is not None:
        meta = dict(res["meta"]); meta["padded"] = PAD; meta["frames"] = motion.num_frames + 2 * PAD
        out["sidecar_padded"] = write_sidecar(sidecar_path(padded_npz_path), pad_labels(res["labels"], PAD), meta)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ per-flight statistics
def _az_estimators(com_z: np.ndarray, a: int, b: int, dt: float) -> dict:
    """CoM a_z over [a,b) by the three SUMMARY section 2.3 estimators: quad (window least squares), fd (np.gradient twice), sg9 (Savitzky-Golay 9/3 second derivative)."""
    z = com_z[a:b]
    out = {}
    if b - a >= 4:
        t = (np.arange(len(z)) - (len(z) - 1) / 2) * dt
        out["quad"] = float(2 * np.polyfit(t, z, 2)[0])
        out["fd"] = float(np.mean(np.gradient(np.gradient(z, dt), dt)))
    if len(com_z) >= 9 and b - a >= 1:
        out["sg9"] = float(np.mean(savgol_filter(com_z, 9, 3, deriv=2, delta=dt)[a:b]))
    return out


def flight_table(R: dict) -> list[dict]:
    """One row per detected flight: duration, CoM rise, free-fit a_z (C-stream) + quad/fd/sg9 a_z, take-off vz / |L|, accumulated rotation of every phase (take-off,
    flight, landing, and the whole take-off..landing window): pelvis / torso path, net geodesic, yaw / body-pitch integrals (SO(3) central-difference omega, no yaw wrapping)."""
    F, fps, n = R["F"], R["fps"], R["n"]; dt = 1.0 / fps; com = F["com"]; L = F["kin"]["L"]; rows = []
    for i, f in enumerate(R["flights"]):
        a, b = f["start"], f["end"]; ts, le = f["takeoff_start"], f["landing_end"]
        z = com[:, 2]; ends = 0.5 * (z[max(a - 1, 0)] + z[min(n - 1, b)])
        rise_mean_ends = float(z[a:b].max() - ends)
        rot = {nm: rotation_accounting(F, s, e) if e - s >= 2 else None for nm, (s, e) in dict(takeoff=(ts, a), flight=(a, b), landing=(b, le), whole=(ts, le)).items()}
        row = dict(id=i, start=a, end=b, takeoff_start=ts, landing_end=le, frames=b - a, duration_s=(b - a) * dt, cls=f["cls_name"], takeoff_foot=f["takeoff_foot"], landing_foot=f["landing_foot"],
                   com_rise_mm=rise_mean_ends * 1000, com_rise_first_frame_mm=float((z[a:b].max() - z[a]) * 1000), com_rise_above_pre_mm=f["apex_above_pre_com_mm"], ballistic_T_from_rise_s=float(2 * np.sqrt(2 * max(rise_mean_ends, 1e-6) / G)),
                   az_free_fit=f["fit_az"], az=_az_estimators(z, a, b, dt), fit_rms_z_mm=f["fit_rms_z_mm"], ballistic_evidence=f["evidence"],
                   takeoff_com_vel=f["com_vel_liftoff"], takeoff_vz=f["com_vel_liftoff"][2], takeoff_L=f["L_liftoff"], takeoff_L_norm=float(np.linalg.norm(f["L_liftoff"])),
                   touchdown_com_vel=f["com_vel_touchdown"], L_delta_over_flight=f["L_delta_over_flight"], L_delta_ratio=f["L_delta_ratio"], clearance_median_mm=f["clearance_median_mm"],
                   rotation=rot)
        rows.append(row)
    return rows

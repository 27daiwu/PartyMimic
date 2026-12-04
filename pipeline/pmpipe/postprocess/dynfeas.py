"""postprocess.dynfeas - V2.11 dynamics-FEASIBLE reconstruction of the airborne / high-tilt windows (PartyMimic step ``dynfeas``).

Why.  V2.7-V2.10 located the KUN / TYT closed-loop failures in the jump windows: the retargeted flights are not ballistic (TYT: 0.98 s airborne with a 0.3 m CoM rise,
body tilted to 89 deg; KUN #2: 0.6 s airborne, 0.28 m rise but a 1.4 m/s take-off), so a tracking policy takes off as hard as it can, lands early and is terminated by the
absolute root-height test (|z_ref - z| > 0.25 m) while the reference is still high (V2.7 E: z_track at TYT frame 120 / KUN frame 979).  V2.8 R made the flights ballistic
KEEPING duration or rise, which raised the required take-off speed (2.4-3.0 m/s) - harder, not easier.  This step goes the other way: it gives up fidelity on purpose and
rewrites every airborne / high-tilt window into something a G1 can execute and land stably, at the same frame count and 50 Hz (rhythm elsewhere untouched).

Per window (airborne run [s, e): both soles > ``air_height`` above the calibrated floor, padded by ``pad_s``; tilt-only windows: tilt > ``tilt_cap``):
  mode ``ground``  - no airborne phase: the pelvis follows min(original, stance height), the pre-window support foot stays planted at its take-off spot (pivoting in place
                     with the pelvis yaw), the other leg follows the original scaled towards its stance pose (``swing_scale``), tilt capped.
  mode ``lowjump`` - a ballistic hop with CoM take-off speed <= ``vz_cap`` from the original take-off pose, early landing at the original touchdown height, hold until the
                     original landing frame, then the original landing squat; legs blended from the take-off to the touchdown pose.
Both modes cap the pelvis tilt (rotation of the root towards upright, legs follow), keep the arms / waist, respect joint limits / 0.9x hardware speed (never worse than the
source), keep the feet above the floor, keep the self-collision clearance (floor 10 mm; 30 mm adaptive targets when ``selfcol`` is selected) and ramp every correction to zero at
the window borders.  ``yaw_rate_cap`` (optional, global pre-transform) clips the pelvis yaw rate and rotates the rest of the clip about the window's pivot so the heading
stays consistent (a 720 deg spin can become a slower 500 deg one).

Variables per frame: dq (29), root tilt correction dtheta (2, world-frame rotation vector), root height dz.  Root XY follows the original (after the yaw cap).  Solved per
window with L-BFGS in float64 torch on the differentiable G1 (``motionproc.recon.G1Torch``); the output is verified by exact FK + MuJoCo contact geometry.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from . import selfcol as SC

G = 9.81
LEG_L, LEG_R = list(range(0, 6)), list(range(6, 12))
LEGS = list(range(12))
ARMS = list(range(15, 29))
WAIST = [12, 13, 14]


@dataclass
class DynParams:
    mode: str = "ground"             # ground | lowjump
    vz_cap: float = 1.3              # m, lowjump: CoM take-off vertical speed (ballistic airtime from it)
    tilt_cap_deg: float = 30.0       # pelvis tilt cap (deg)
    swing_scale: float = 0.5         # ground: swing-leg excursion towards its stance pose (1 = original)
    yaw_rate_cap: float = 0.0        # rad/s, 0 = off
    air_height_m: float = 0.03       # both soles above the calibrated floor by this much = airborne
    min_air_frames: int = 6
    min_rise_m: float = 0.05           # the pelvis must rise at least this much above the last support frame: ignores floor-calibration flicker at clip borders
    pad_s: float = 0.20
    merge_s: float = 0.10
    ramp_frames: int = 12            # correction ramp at the air-run edges (swing scale, tilt)
    release_frames: int = 8          # support-foot release AFTER the original landing frame (within the padded window)
    stance_reach_frac: float = 0.98  # ground: stance height cap = this fraction of the clip's highest double-support pelvis
    zmax_default: float = 0.80       # fallback when the clip has no double-support frame
    # ---- weights
    w_foot: float = 1e5              # planted ankle position (+ 0.05 x orientation)
    w_swing: float = 2e1             # swing-leg target (soft: floor / reach / limits may override)
    w_z: float = 2e4
    w_dp: float = 5e4              # root XY prior towards the original trajectory (the pelvis shifts only as far as the planted foot / reach requires)
    w_dp1: float = 1e4             # root XY first-difference (smooth shift)
    w_dp2: float = 1e5
    w_tilt: float = 1e6
    w_dtheta: float = 2e3
    prior_leg: float = 2.0
    prior_waist: float = 20.0
    prior_arm: float = 50.0
    w_d1: float = 30.0
    w_d2: float = 3e3
    w_lim: float = 1e4
    lim_margin: float = 0.02
    w_vel: float = 30.0
    vel_ratio: float = 0.9
    w_floor: float = 1e5
    floor_margin: float = 0.005
    w_col: float = 1e6              # per pair / frame: (clearance target - distance)^2, so a 10 mm violation costs like a 1 mm foot-pin error
    col_clearance: float = 0.010
    iters: int = 120
    max_window: int = 400

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------------------------------------------------------- geometry helpers (numpy)
def tilt_deg(R):
    return np.degrees(np.arccos(np.clip(R[:, 2, 2], -1.0, 1.0)))


def yaw_of(R):
    return np.unwrap(np.arctan2(R[:, 1, 0], R[:, 0, 0]))


def rotz(a):
    c, s = np.cos(a), np.sin(a); o = np.ones_like(a); z = np.zeros_like(a)
    return np.stack([np.stack([c, -s, z], -1), np.stack([s, c, z], -1), np.stack([z, z, o], -1)], -2)


def cap_rotation(R, cap_rad):
    """world-frame rotation vector (T,3) that brings every tilt above ``cap_rad`` down to the cap (0 elsewhere)."""
    u = R[:, :, 2]; tz = np.clip(u[:, 2], -1, 1); tilt = np.arccos(tz)
    h = np.sqrt(u[:, 0] ** 2 + u[:, 1] ** 2) + 1e-12
    k = np.stack([-u[:, 1], u[:, 0], np.zeros_like(u[:, 0])], -1) / h[:, None]
    return -(tilt - cap_rad).clip(min=0)[:, None] * k


def mat_to_quat_wxyz(R):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_matrix(R).as_quat()[..., [3, 0, 1, 2]]


def yaw_cap_transform(root_p, root_q_wxyz, fps, cap):
    """clip the pelvis yaw rate to +-cap; rotate the root about world z by the accumulated offset and the rest of the XY trajectory about the segment pivot.
    Returns (root_p', root_q', info).  cap <= 0 -> unchanged."""
    R0 = SC.quat_wxyz_to_R(np.asarray(root_q_wxyz, float)); p0 = np.asarray(root_p, float)
    yaw = yaw_of(R0); w = np.gradient(yaw, 1.0 / fps); over = np.abs(w) > cap
    info = dict(cap=cap, capped_frames=int(over.sum()), yaw_total_deg=float(np.degrees(yaw[-1] - yaw[0])), yaw_rate_max=float(np.abs(w).max()))
    if cap <= 0 or not over.any():
        return p0.copy(), np.asarray(root_q_wxyz, float).copy(), dict(info, yaw_total_after_deg=info["yaw_total_deg"], offset_final_deg=0.0)
    # scale the rate where it exceeds the cap, integrate, re-anchor to the original yaw at t=0; a 5-frame blend of the scale would let the peak through at the burst
    # edges (rate ~ cap + 10 %), so the scaling is applied per frame and iterated twice on the integrated result (gradient / trapezoid mismatch).  The clipped yaw is C0
    # with a slope change at the burst edges - the original clips change their yaw rate faster than that between frames.
    scale = np.ones_like(w)
    def integ(sc):
        ws = sc * w; return yaw[0] + np.r_[0.0, np.cumsum(ws[1:] + ws[:-1]) / 2.0] / fps      # trapezoid: yaw1[0] == yaw[0], the offset is 0 wherever nothing is capped
    for _ in range(3):
        w1 = np.gradient(integ(scale), 1.0 / fps); o1 = np.abs(w1) > cap * 1.002
        if not o1.any():
            break
        scale = scale * np.where(o1, cap / np.maximum(np.abs(w1), 1e-9), 1.0)
    yaw1 = integ(scale); d = yaw1 - yaw
    Rz = rotz(d)
    R1 = np.einsum("tij,tjk->tik", Rz, R0)
    p1 = p0.copy()
    # XY: every maximal capped segment pivots its own start; after a segment the offset is constant (rigid rotation of the remainder)
    idx = np.where(over)[0]; segs = []; a = idx[0]; prev = idx[0]
    for i in idx[1:]:
        if i - prev > 1:
            segs.append((a, prev + 1)); a = i
        prev = i
    segs.append((a, prev + 1))
    for a, b in segs:   # d is the cumulative yaw offset; p1[a] already carries the earlier segments' rotation, so the displacement from the pivot uses the FULL offset
        piv = p1[a, :2].copy()
        p1[a:, :2] = piv + np.einsum("tij,tj->ti", rotz(d[a:])[:, :2, :2], p0[a:, :2] - p0[a, :2])
    info.update(yaw_total_after_deg=float(np.degrees(yaw1[-1] - yaw1[0])), offset_final_deg=float(np.degrees(d[-1])), segments=[[int(a), int(b)] for a, b in segs])
    return p1, mat_to_quat_wxyz(R1), info


# --------------------------------------------------------------------------------------------------------------------------- windows
def sole_above(F, g):
    return (F["sole"][..., 2] - F["radius"]).min(2) - np.asarray(g)[:, None]      # (T,2)


def runs_of(mask, min_len):
    out = []; i = 0; n = len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append([i, j])
            i = j
        else:
            i += 1
    return out


def find_windows(A, root_q, p: DynParams, fps, root_p=None):
    """airborne runs (both feet above the floor, pelvis rising >= min_rise_m over the last support frame) and tilt runs (tilt > cap) -> padded, merged windows;
    each carries its airborne runs (or None)."""
    T = len(A["ident"]["stance"]); g = A["g"]; hi = sole_above(A["F"], g) > p.air_height_m
    air = runs_of(hi.all(1), p.min_air_frames); st = A["ident"]["stance"]; rp = np.asarray(root_p, float)
    keep = []
    for a, b in air:
        t = a - 1
        while t >= 0 and not st[t].any():
            t -= 1
        if t >= 0 and rp[a:b, 2].max() - rp[t, 2] >= p.min_rise_m:
            keep.append([a, b])
    air = keep
    R = SC.quat_wxyz_to_R(np.asarray(root_q, float)); tilt = tilt_deg(R)
    truns = runs_of(tilt > p.tilt_cap_deg, 1)
    pad = int(round(p.pad_s * fps)); mg = int(round(p.merge_s * fps))
    raw = [(a, b, "air") for a, b in air] + [(a, b, "tilt") for a, b in truns]
    raw.sort()
    wins = []
    for a, b, kind in raw:
        if wins and a - wins[-1]["raw_end"] <= 2 * pad + mg:
            w = wins[-1]; w["raw_end"] = max(w["raw_end"], b); w["kinds"].add(kind)
            if kind == "air":
                w["air"].append([a, b])
        else:
            wins.append(dict(raw_start=a, raw_end=b, kinds={kind}, air=[[a, b]] if kind == "air" else []))
    for w in wins:
        w["start"] = max(0, w["raw_start"] - pad); w["end"] = min(T, w["raw_end"] + pad)
        w["air"] = [[a, b] for a, b in w["air"]] if w["air"] else None
        del w["raw_start"], w["raw_end"]
    return wins, dict(air_runs=[[int(a), int(b)] for a, b in air], tilt_frames_over_cap=int((tilt > p.tilt_cap_deg).sum()), tilt_max_deg=float(tilt.max()))


# --------------------------------------------------------------------------------------------------------------------------- per-window solve
class _Model:
    def __init__(self):
        from ..motionproc.recon import G1Torch, exp_so3
        self.g = G1Torch(); self.exp_so3 = exp_so3; self.T = SC.tables(); T = self.T
        self.gb = torch.tensor(T["body"]); self.gp0 = torch.tensor(T["p0"]); self.gp1 = torch.tensor(T["p1"])
        self.pi = torch.tensor(T["pairs"][:, 0]); self.pj = torch.tensor(T["pairs"][:, 1]); self.rr = torch.tensor(T["r"][T["pairs"][:, 0]] + T["r"][T["pairs"][:, 1]])
        self.ank = torch.tensor(self.g.ank_body)
        self.foot_pts = {k: torch.tensor(v) for k, v in self.g.foot_pts.items()}
        self.torso = self.g.body_names.index("torso_link")

    def dist(self, x, R):
        A = x[:, self.gb] + torch.einsum("tgij,gj->tgi", R[:, self.gb], self.gp0)
        B = x[:, self.gb] + torch.einsum("tgij,gj->tgi", R[:, self.gb], self.gp1)
        from .feasible import seg_dist_t
        return seg_dist_t(A[:, self.pi], B[:, self.pi], A[:, self.pj], B[:, self.pj]) - self.rr

    def foot_floor(self, x, R, side):
        pts = self.g.points(x, R); k = self.foot_pts[side]
        return (pts[:, k, 2] - self.g.cp_rad[k]).min(1).values        # lowest surface point of that foot


def _ramp(W, n):
    r = np.ones(W); n = min(n, W)
    if n > 0:
        u = 0.5 - 0.5 * np.cos(np.linspace(0, np.pi, n, endpoint=False))     # 0 -> 1
        r[:n] = u; r[-n:] = u[::-1]
    return r


def solve_window(Mdl: _Model, p: DynParams, root_p, root_R, q0, fps, tgt, log=print):
    """frames of one padded window.  root_p (W,3), root_R (W,3,3), q0 (W,29) = the ORIGINAL (after the yaw cap) in the window.
    tgt: dict(z (W,) pelvis height target, wz (W,), dth (W,3) tilt-cap rotation, tilt_cap_rad, foot_pos (W,2,3), foot_R (W,2,3,3), wfoot (W,2),
    swing (W,12) leg-joint targets (per leg), wswing (W,12) their weights, vmax (W+1,29), floor (W,), col_C (W,P) | None).  Returns (q, root_p, root_R, info)."""
    g = Mdl.g; W = len(q0); dt = 1.0 / fps; nv = 34
    rp = torch.as_tensor(np.asarray(root_p, float)); RR0 = torch.as_tensor(np.asarray(root_R, float)); Q0 = torch.as_tensor(np.asarray(q0, float))
    # interior borders: rows 0 and W-1 are fixed to zero so the correction vanishes at the window edges
    Vi = W - 2; x = torch.zeros(Vi, nv, requires_grad=True)
    zt = torch.as_tensor(tgt["z"]); wz = torch.as_tensor(tgt["wz"]); dth = torch.as_tensor(tgt["dth"]); cap = float(tgt["tilt_cap_rad"])
    fp = torch.as_tensor(tgt["foot_pos"]); fR = torch.as_tensor(tgt["foot_R"]); wf = torch.as_tensor(tgt["wfoot"]); sq = torch.as_tensor(tgt["swing"]); ws = torch.as_tensor(tgt["wswing"])
    swi = torch.arange(12); vmax = torch.as_tensor(tgt["vmax"]); fl = torch.as_tensor(tgt["floor"]); jlo = torch.tensor(g.q_lo); jhi = torch.tensor(g.q_hi)
    lo = torch.minimum(jlo + p.lim_margin, Q0.min(0).values); hi = torch.maximum(jhi - p.lim_margin, Q0.max(0).values)
    C = None if tgt.get("col_C") is None else torch.as_tensor(tgt["col_C"])
    cmin = p.col_clearance
    prior = torch.full((29,), p.prior_leg); prior[WAIST] = p.prior_waist; prior[ARMS] = p.prior_arm

    def full(dq):  # (W, n) incl. the fixed zero rows
        z = torch.zeros(1, dq.shape[1])
        return torch.cat([z, dq, z], 0)

    def state(xv):
        dqi, dti, dzi = xv[:, :29], xv[:, 29:31], xv[:, 31:32]
        dq, dthW, dz, dxy = full(dqi), full(dti), full(dzi)[:, 0], full(xv[:, 32:34])
        rv = torch.cat([dthW, torch.zeros(W, 1)], 1)
        R = torch.einsum("tij,tjk->tik", Mdl.exp_so3(rv), RR0)
        rpz = rp + torch.cat([dxy, dz[:, None]], 1)
        return dq, dthW, dz, dxy, R, rpz

    def terms(xv):
        dq, dthW, dz, dxy, R, rpz = state(xv); q = Q0 + dq
        x, Rb = g.fk(rpz, R, q)
        ank = x[:, Mdl.ank]; ankR = Rb[:, Mdl.ank]
        e_p = (ank - fp).pow(2).sum(-1); e_R = (ankR - fR).pow(2).sum((-1, -2))
        foot = (wf * (e_p + 0.05 * e_R)).sum()
        sw = (ws * (q[:, swi] - sq).pow(2)).sum()
        zt_ = p.w_z * (wz * (rpz[:, 2] - zt).pow(2)).sum()
        # tilt hinge on the squared sine of the tilt (= |horizontal part of the up-axis|^2): smooth everywhere, unlike acos(Rzz) whose gradient blows up at tilt = 0
        tilt_sin2 = (R[:, 0, 2] ** 2 + R[:, 1, 2] ** 2)
        tilt_t = p.w_tilt * (torch.relu(tilt_sin2 - np.sin(cap) ** 2) ** 2).sum() + p.w_dtheta * (dthW - dth[:, :2]).pow(2).sum()
        tilt = torch.acos(torch.clamp(R[:, 2, 2], -1 + 1e-7, 1 - 1e-7))
        pri = (prior[None] * dq * dq).sum()
        # smoothness of the CORRECTION relative to the swing-leg target: following the (ramped) target is free, deviating jerkily is not
        dqt = torch.zeros_like(dq); dqt[:, :12] = torch.where(ws > 0, sq - Q0[:, :12], torch.zeros_like(sq))
        f = full(xv) ; f = torch.cat([f[:, :29] - dqt, f[:, 29:]], 1); d1 = (f[1:] - f[:-1]).pow(2).sum(); d2 = (f[2:] - 2 * f[1:-1] + f[:-2]).pow(2).sum()
        dpxy = p.w_dp * dxy.pow(2).sum() + p.w_dp1 * (dxy[1:] - dxy[:-1]).pow(2).sum() + p.w_dp2 * (dxy[2:] - 2 * dxy[1:-1] + dxy[:-2]).pow(2).sum()
        lim = (torch.relu(q - hi) ** 2 + torch.relu(lo - q) ** 2).sum()
        v = (q[1:] - q[:-1]) / dt; vel = torch.relu(v.abs() - vmax[1:W]).pow(2).sum()
        flr = torch.relu(fl + p.floor_margin - Mdl.foot_floor(x, Rb, "left")).pow(2).sum() + torch.relu(fl + p.floor_margin - Mdl.foot_floor(x, Rb, "right")).pow(2).sum()
        D = Mdl.dist(x, Rb); Ceff = cmin if C is None else torch.maximum(C, torch.full_like(C, cmin))
        col = torch.relu(Ceff - D).pow(2).sum()
        tot = p.w_foot * foot + p.w_swing * sw + zt_ + tilt_t + pri + p.w_d1 * d1 + p.w_d2 * d2 + dpxy + p.w_lim * lim + p.w_vel * vel + p.w_floor * flr + p.w_col * col
        fl_ = lambda t: float(t.detach())
        return tot, dict(foot=fl_(foot), swing=fl_(sw), z=fl_(zt_), tilt_viol_max_deg=float(np.degrees(torch.relu(tilt - cap).max().detach())), dtheta=fl_(dthW.pow(2).sum()), pri=fl_(pri), d1=fl_(d1), d2=fl_(d2), dpxy=fl_(dpxy), dxy_max=float(dxy.norm(dim=-1).max().detach()), finite=bool(torch.isfinite(tot)),
                         lim=fl_(lim), vel=fl_(vel), floor=fl_(flr), col=fl_(col), dmin_mm=fl_(D.min() * 1e3), tilt_max_deg=float(np.degrees(tilt.max().detach())), zmax=float(rpz[:, 2].max().detach()))

    opt = torch.optim.LBFGS([x], lr=1, max_iter=p.iters, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        opt.zero_grad(); L, _ = terms(x); L.backward(); return L
    opt.step(closure)
    with torch.no_grad():
        L, tm = terms(x)
    dq, dthW, dz, dxy, R, rpz = state(x.detach())
    qn = Q0 + dq; qn = torch.minimum(torch.maximum(qn, torch.minimum(jlo[None], Q0)), torch.maximum(jhi[None], Q0)).numpy()
    return qn, rpz.numpy(), R.numpy(), dict(loss=float(L), **tm)


# --------------------------------------------------------------------------------------------------------------------------- driver
def _stance_height_cap(A, root_p, p: DynParams):
    ds = A["ident"]["stance"].all(1)
    return float(root_p[ds, 2].max() * p.stance_reach_frac) if ds.any() else p.zmax_default


def _support_before(stance, s, hi, max_back=40):
    """support foot index at the last stance frame before s (both -> the lower sole); (None, None) if none within max_back frames."""
    for t in range(s - 1, max(-1, s - max_back), -1):
        st = stance[t]
        if st.any():
            return int(0 if (st[0] and (not st[1] or hi[t, 0] <= hi[t, 1])) else 1), t
    return None, None


def _last_stance_q(stance, f, s, max_back=None):
    """last frame before s with foot f in stance (whole clip by default); None if the foot never touched the floor before."""
    for t in range(s - 1, max(-1, s - max_back) if max_back else -1, -1):
        if stance[t, f]:
            return t
    return None


def _window_targets(p: DynParams, A, Fw, gfloor, q_w, rp_w, R_w, s, e, airs, supports, zcap, dth_all, cap, vmax, stance, fps, ank_h=0.04):
    """targets for the padded window [s, e) (local frame k = t - s).  Fw = FK of the (yaw-capped) window before the solve (+ Fw["q_full"] = the clip's original joints).
    airs = [[as, ae), ...] airborne runs inside the window, supports = [(sf, sf_t), ...] their pre-run support foot / frame; ``stance`` = the clip's full stance mask."""
    W = e - s; ank_p, ank_R = Fw["ank_p"], Fw["ank_R"]; stance_full = np.asarray(stance); stance = stance_full[s:e]
    tgt = dict(z=rp_w[:, 2].copy(), wz=np.full(W, 0.3), dth=dth_all, tilt_cap_rad=cap, foot_pos=ank_p.copy(), foot_R=ank_R.copy(), wfoot=np.zeros((W, 2)),
               swing=np.zeros((W, 12)), wswing=np.zeros((W, 12)), vmax=vmax, floor=gfloor, col_C=None)
    tgt["wz"][np.abs(dth_all).sum(1) > 0] = 1.0
    if not airs:
        tgt["wfoot"] = stance.astype(float)
        return dict(tgt=tgt, info=dict(air=None))
    yaw_w = yaw_of(R_w); info = dict(air=[[int(a), int(b)] for a, b in airs], runs=[])
    st_out = stance.copy()
    for (as_, ae), (sf, sf_t) in zip(airs, supports):
        k0, k1 = as_ - s, ae - s; sw = 1 - sf; ramp = _ramp(k1 - k0, p.ramp_frames); dyaw = yaw_w - yaw_w[k0 - 1]
        idx = np.array(LEG_R if sw == 1 else LEG_L)      # the swing FOOT sw (1 = right) -> its 6 leg joints (several runs in one window may have different support feet: targets are per leg)
        run = dict(air=[int(as_), int(ae)], support_foot=int(sf), support_frame=int(sf_t))
        if p.mode == "ground":
            # pelvis: no higher than the stance line between the last support frame before and the first after the run
            za, zb = min(rp_w[k0 - 1, 2], zcap), min(rp_w[k1, 2], zcap)
            tgt["z"][k0:k1] = np.minimum(rp_w[k0:k1, 2], np.linspace(za, zb, k1 - k0)); tgt["wz"][k0:k1] = 1.0
            # support foot planted at its take-off spot, pivoting in place with the pelvis yaw; released only AFTER the swing foot has landed (original landing frame k1):
            # a release before the landing would leave the robot airborne again (a hop from one foot to the other)
            # plant spot: XY of the support ankle just before the run, height = the clip's stance ankle height above the LOCAL floor curve (the frame before the run may already
            # hover: the retarget's feet often float 2-7 cm above the calibrated floor right before a jump, which would leave the planted foot in the air)
            base_p, base_R = ank_p[k0 - 1, sf].copy(), ank_R[k0 - 1, sf].copy(); base_p[2] = gfloor[k0 - 1] + ank_h
            rel0, rel1 = k1 - 2, min(W - 1, k1 + p.release_frames)
            for k in range(k0, max(k1, rel1)):
                Rz = rotz(np.array(dyaw[min(k, W - 1)])); tgt["foot_pos"][k, sf] = base_p; tgt["foot_pos"][k, sf, 2] = gfloor[min(k, W - 1)] + ank_h; tgt["foot_R"][k, sf] = np.einsum("ij,jk->ik", Rz, base_R)
                tgt["wfoot"][k, sf] = 1.0 if k < rel0 else (1.0 - (k - rel0 + 1) / (rel1 - rel0 + 1)) ** 2
            # swing leg: scaled towards its own last stance pose
            ls = _last_stance_q(stance_full, sw, as_); run["swing_stance_frame"] = ls
            if ls is not None:
                qs = Fw["q_full"][ls, idx]
            else:   # the swing foot never touched the floor before the run: the support leg's stance pose, left-right mirrored (roll / yaw signs flipped)
                other = LEG_R if sw == 1 else LEG_L; qs = Fw["q_full"][sf_t, other] * np.array([1, -1, -1, 1, 1, -1]); run["swing_stance_mirrored"] = True
            for k in range(k0, k1):
                a = 1.0 - (1.0 - p.swing_scale) * ramp[k - k0]; tgt["swing"][k, idx] = qs + a * (q_w[k, idx] - qs); tgt["wswing"][k, idx] = 1.0
        else:  # lowjump: ballistic hop with CoM take-off speed <= vz_cap, early landing at the original touchdown height, hold until the original landing
            z0, zland = rp_w[k0, 2], rp_w[k1, 2]
            disc = p.vz_cap ** 2 + 2 * G * (z0 - zland)
            Tp = (p.vz_cap + np.sqrt(max(disc, 0.0))) / G if zland <= z0 + p.vz_cap ** 2 / (2 * G) else p.vz_cap / G
            nf = int(min(max(1, round(Tp * fps)), k1 - k0 - 2)); tau = np.arange(nf) / fps
            tgt["z"][k0:k0 + nf] = z0 + p.vz_cap * tau - 0.5 * G * tau ** 2; tgt["z"][k0 + nf:k1] = zland
            tgt["wz"][k0:k1] = 1.0            # the parabola IS the target through the hop (wz = 0 left the root free and the leg terms pushed it around)
            # support foot: free in the hop, then planted where it would be at the early touchdown until the original landing (+ release_frames)
            base_p = ank_p[k0 + nf, sf].copy(); base_p[2] = gfloor[k0 + nf] + ank_h; base_R = ank_R[k0 - 1, sf].copy()
            rel0, rel1 = k1 - 2, min(W - 1, k1 + p.release_frames)
            for k in range(k0 + nf, max(k1, rel1)):
                Rz = rotz(np.array(dyaw[min(k, W - 1)])); tgt["foot_pos"][k, sf] = base_p; tgt["foot_R"][k, sf] = np.einsum("ij,jk->ik", Rz, base_R)
                tgt["wfoot"][k, sf] = 1.0 if k < rel0 else (1.0 - (k - rel0 + 1) / (rel1 - rel0 + 1)) ** 2
            run.update(hold_frames=int(k1 - k0 - nf), hop_frames=int(nf), vz=p.vz_cap, z_land=float(zland))
        st_out[k0:k1] = False
        info["runs"].append(run)
    tgt["wfoot"] += st_out.astype(float)          # outside the runs the feet keep their own (current) pose where the original has them in stance
    return dict(tgt=tgt, info=info)


def reconstruct(M: dict, p: DynParams | None = None, col_C=None, log=print) -> dict:
    """M: loaded motion (root_p, root_q, q, jv, fps).  col_C (F,P): self-collision target clearances (e.g. feasible.target_matrix) or None (floor only).
    Returns dict(root_p, root_q, q, info)."""
    from ..contact_refine import geometry as Gm
    p = p or DynParams(); t0 = time.time(); Mdl = _Model(); g = Mdl.g; fps = M["fps"]
    q0 = np.asarray(M["q"], float); T = len(q0)
    rp0, rq0, yinfo = yaw_cap_transform(M["root_p"], M["root_q"], fps, p.yaw_rate_cap)
    R0 = SC.quat_wxyz_to_R(rq0)
    A = CT_analyze(dict(M, root_p=rp0, root_q=rq0))
    wins, winfo = find_windows(A, rq0, p, fps, root_p=rp0)
    stance = A["ident"]["stance"]; gfloor = np.asarray(A["g"]); hi = sole_above(A["F"], gfloor)
    zcap = _stance_height_cap(A, rp0, p)
    st_all = A["ident"]["stance"]; ank_h = float(np.median((A["F"]["ank_p"][:, :, 2] - np.asarray(gfloor)[:, None])[st_all])) if st_all.any() else 0.04   # stance ankle height above the floor
    vmax = np.vstack([np.zeros((1, 29)), np.maximum(p.vel_ratio * g.w_max[None], np.abs(np.diff(q0, axis=0)) * fps)])
    cap = np.radians(p.tilt_cap_deg); dth_all = cap_rotation(R0, cap)
    qn = q0.copy(); rpn = rp0.copy(); Rn = R0.copy(); info = dict(params=p.as_dict(), yaw=yinfo, windows=winfo, zcap=zcap, per_window=[])
    for w in wins:
        s, e = w["start"], w["end"]; air = w["air"]; W = e - s
        supports = []
        if air is not None:
            for a_, b_ in air:
                sf, sf_t = _support_before(stance, a_, hi)
                if sf is None:
                    log(f"[dynfeas] window {s}-{e}: no support foot before the airborne run {a_}-{b_} -> window skipped"); air = None; break
                supports.append((sf, sf_t))
        t1 = time.time()
        rp_w, R_w, q_w = rpn[s:e].copy(), Rn[s:e].copy(), qn[s:e].copy()
        Fw = Gm.fk(rp_w, mat_to_quat_wxyz(R_w), q_w); Fw["q_full"] = q0
        tg = _window_targets(p, A, Fw, gfloor[s:e], q_w, rp_w, R_w, s, e, air, supports, zcap, dth_all[s:e], cap, vmax[s:e + 1], stance, fps, ank_h=ank_h)
        tgt = tg["tgt"]; info_w = dict(frames=[int(s), int(e)], **tg["info"])
        if col_C is not None:
            tgt["col_C"] = col_C[s:e]
        chunks = [(0, W)] if W <= p.max_window else [(c, min(W, c + p.max_window)) for c in range(0, W, p.max_window - 40)]
        tm = dict(note="window too short")
        for ca, cb in chunks:
            sub = {k: (v[ca:cb] if k not in ("vmax", "tilt_cap_rad") and v is not None else v) for k, v in tgt.items()}
            sub["vmax"] = tgt["vmax"][ca:cb + 1]
            if cb - ca >= 4:
                qs_, rps_, Rs_, tm = solve_window(Mdl, p, rp_w[ca:cb], R_w[ca:cb], q_w[ca:cb], fps, sub, log=log)
                q_w[ca:cb], rp_w[ca:cb], R_w[ca:cb] = qs_, rps_, Rs_
        tilt_before = float(tilt_deg(Rn[s:e]).max())
        qn[s:e], rpn[s:e], Rn[s:e] = q_w, rp_w, R_w
        rq_w = mat_to_quat_wxyz(R_w)
        Pv, Rv = SC.fk_bodies(rp_w, rq_w, q_w); Fv = Gm.fk(rp_w, rq_w, q_w); hv = (Fv["sole"][..., 2] - Fv["radius"]).min(2) - gfloor[s:e, None]
        Dv = SC.pair_distances(Pv, Rv, Mdl.T); P0w, R0w = SC.fk_bodies(rp0[s:e], rq0[s:e], q0[s:e]); D0w = SC.pair_distances(P0w, R0w, Mdl.T)
        info_w.update(seconds=round(time.time() - t1, 1), tilt_max_deg=[tilt_before, float(tilt_deg(Rn[s:e]).max())], pelvis_z_max=[float(rp0[s:e, 2].max()), float(rp_w[:, 2].max())],
                      airborne_frames=[int((hi[s:e] > p.air_height_m).all(1).sum()), int((hv > p.air_height_m).all(1).sum())], min_clearance_mm=[float(D0w.min() * 1e3), float(Dv.min() * 1e3)],
                      max_dq_deg=float(np.degrees(np.abs(q_w - q0[s:e]).max())), root_shift_max_mm=float(np.linalg.norm(rp_w - rp0[s:e], axis=1).max() * 1e3), terms=tm)
        info["per_window"].append(info_w)
        log(f"[dynfeas] window {s}-{e} air {info_w.get('air')} ({p.mode}): tilt {info_w['tilt_max_deg'][0]:.1f} -> {info_w['tilt_max_deg'][1]:.1f} deg, pelvis z max {info_w['pelvis_z_max'][0]:.3f} -> {info_w['pelvis_z_max'][1]:.3f} m, "
            f"airborne frames {info_w['airborne_frames'][0]} -> {info_w['airborne_frames'][1]}, max|dq| {info_w['max_dq_deg']:.1f} deg, min clearance {info_w['min_clearance_mm'][0]:.1f} -> {info_w['min_clearance_mm'][1]:.1f} mm, {info_w['seconds']} s")
    # ---- yaw-rate cap, verified on the OUTPUT (V2.11 real-robot loop): the cap is applied to the source orientation before the windows, but un-tilting a leaned
    # pelvis (the tilt cap) changes its apparent heading, so the final pelvis yaw rate can exceed the cap (TYT: cap 6 -> 7.9 rad/s).  Re-apply the cap on the solved
    # root until the output rate is within tolerance (the transform only rotates about world z, so tilt / heights / joints are untouched).
    yaw_after = float(np.abs(np.gradient(yaw_of(Rn), 1.0 / fps)).max()) if T > 2 else 0.0
    if p.yaw_rate_cap > 0 and yaw_after > p.yaw_rate_cap * 1.05 + 0.1:
        rpn, rq_post, ypost = yaw_cap_transform(rpn, mat_to_quat_wxyz(Rn), fps, p.yaw_rate_cap); Rn = SC.quat_wxyz_to_R(rq_post)
        yinfo["post_pass"] = dict(yaw_rate_max_before=yaw_after, yaw_rate_max_after=float(np.abs(np.gradient(yaw_of(Rn), 1.0 / fps)).max()) if T > 2 else 0.0, offset_final_deg=ypost.get("offset_final_deg"))
        yaw_after = yinfo["post_pass"]["yaw_rate_max_after"]
    info["yaw_rate_max"] = [float(np.abs(np.gradient(yaw_of(R0), 1.0 / fps)).max()) if T > 2 else 0.0, yaw_after, p.yaw_rate_cap]
    rq = mat_to_quat_wxyz(Rn)
    info["seconds"] = round(time.time() - t0, 1); info["tilt_max_deg"] = [float(tilt_deg(R0).max()), float(tilt_deg(Rn).max())]
    info["root_orientation_change_deg"] = float(np.degrees(np.arccos(np.clip((np.einsum("tij,tij->ti", Rn, R0).sum(1) - 1) / 2, -1, 1))).max()) if T else 0.0
    info["changed_frames"] = int((np.abs(qn - q0).max(1) > 1e-9).sum())
    return dict(root_p=rpn, root_q=rq, R=Rn, q=qn, info=info)


def CT_analyze(M):
    from . import contact as CT
    from ..contact_refine.config import Params
    return CT.analyze(M, Params())

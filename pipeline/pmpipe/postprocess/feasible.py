"""postprocess.feasible - self-collision-free, kinematically / dynamically conservative motion reconstruction (PartyMimic V2.10, step ``selfcol``).

Problem.  Given the reference (root p_t, R_t, joints q0_t) find joint corrections dq_t on automatically detected windows around self-collision /
near-collision events such that, for q = q0 + dq (root pose unchanged -> global trajectory, heading and rhythm untouched):

    minimise   w_col  sum_t sum_pairs relu(c_k - d_tp(q))^2                    capsule signed distance d (G1 collision model, every monitored pair, so
                                                                                 a fix can never trade one collision for another)
             + sum_t sum_j c_j dq_tj^2                                          joint prior (arms cheap, waist dearer, legs dearest)
             + w_ee sum_t sum_k |R_torso^T (x_k - x_torso) - (same)_0|^2        hands / elbows in the robot's OWN torso frame (fwd / lat / up): small, so the
                                                                                 limb is moved the shortest Cartesian way out of the overlap
             + w_d1 |D dq|^2 + w_d2 |D^2 dq|^2                                   smooth correction (zero at interior window borders -> no jump)
             + w_lim relu(q - hi_m)^2 + relu(lo_m - q)^2                         joint limits (margin; never worse than the source)
             + w_vel relu(|Dq/dt| - max(0.9 w_max, |Dq0/dt|))^2                 joint speed (never worse than the source, <= 0.9 hardware)
             + w_foot (|dx_ankle|^2 + |dR_ankle|^2) on stance frames             planted feet do not move / slip
             + w_com |dc_xy|^2 + w_comh relu(|dc_xy| - 1 cm)^2                   centre of mass (balance / centroidal dynamics barely touched)

solved per window with L-BFGS (float64 torch, exact differentiable FK of ``recon.G1Torch`` checked against MuJoCo) under a penalty continuation on w_col.
Windows: frames whose clearance to ANY monitored pair is below (c_k + band), dilated by ``pad_s`` and merged; everything outside the windows is
bit-identical.  The number of frames, the 50 Hz time base, the root trajectory and every protected airborne window's root are unchanged by construction.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from . import selfcol as SC

ARM_L, ARM_R = list(range(15, 22)), list(range(22, 29))
WAIST = [12, 13, 14]
LEGS = list(range(12))
WRIST = [19, 20, 21, 26, 27, 28]


@dataclass
class FeasParams:
    # V2.10 default = 30 mm on every class (closed-loop sweep on DIY 0-10 s: Sim2Sim self-contact 32.7 % -> 0.4 % of control steps; 45 mm = "safe" profile -> 0 %)
    clearance: dict = field(default_factory=lambda: dict(arm_arm=0.030, leg_leg=0.030, hand_leg=0.030, arm_torso=0.030, leg_torso=0.030))
    # local adaptation of the target per (frame, pair):  c_tp = clip(c_k + k_close * closing_speed_tp, c_k, max(c_k, c_max))
    # (fast approaches get more room: a tracking policy lags the reference by ~k_close seconds), and RELAXATION where the target cannot be reached
    # (joint range / speed / planted feet): the solver then keeps what it can, never below the hard floor c_floor (checked, see `tol`)
    adaptive: bool = True
    k_close: float = 0.04          # s
    c_max: float = 0.045           # m, cap of the adaptive target (the 45 mm "safe" profile sets c_k = 45 mm -> no extra)
    c_floor: float = 0.010         # m, hard floor: a frame below c_floor - tol fails the step's verification
    tol: float = 0.0005            # m, numerical tolerance of "target met" / "floor met" (FK + capsule distance are exact; the penalty solve is not)
    overshoot: float = 0.001       # m, the solver aims at target + overshoot so that a converged solution lands above target - tol
    retries: int = 3               # re-solves (overshoot x2, one more w_col stage each) of a chunk whose verified clearance misses target - tol
    band: float = 0.010            # a frame enters a window when some pair clearance < c_tp + band
    pad_s: float = 0.40            # window dilation (s) on each side: the correction ramps in / out over this
    merge_s: float = 0.30          # merge windows closer than this
    prior_arm: float = 1.0
    prior_wrist: float = 0.5
    prior_waist: float = 20.0
    prior_leg: float = 40.0
    w_ee: float = 20.0
    w_d1: float = 30.0
    w_d2: float = 3000.0
    w_lim: float = 1e4
    lim_margin: float = 0.02
    w_vel: float = 30.0
    vel_ratio: float = 0.9
    w_foot: float = 1e5
    w_com: float = 300.0
    w_comh: float = 1e5
    com_tol: float = 0.01
    w_col: tuple = (1e3, 1e4, 1e5, 1e6)
    iters: int = 60                # L-BFGS iterations per continuation stage
    max_window: int = 600          # long windows are solved in overlapping chunks of this many frames
    # ---- V2.10 balance (opt-in, step `balance`): CoM / ZMP consistent with the foot support.  Extra variables: root horizontal shift dp_xy(t) (legs follow by the planted-foot
    # term = leg IK); ZMP of the cart-table model zmp = c_xy - (c_z - g) * a_xy / (a_z + G) (Savitzky-Golay 9/3 acceleration, angular momentum ignored) must lie inside the convex
    # hull of the supporting feet's sole points (stance label OR sole within 25 mm of the calibrated floor) shrunk by zmp_margin.  Frames without support (flight / airborne) have no
    # ZMP term and a 100x stiffer dp curvature (the root shift is ~rigid there, the flight shape is kept).
    balance: bool = False
    zmp_margin: float = 0.01       # m inside the support hull
    w_zmp: float = 3e4
    w_dp: float = 20.0             # root shift prior (per m^2 per frame)
    w_dp1: float = 3e3
    w_dp2: float = 3e4
    contact_tol: float = 0.025     # m: a foot whose lowest sole point is this close to the floor supports
    w_foot_bal: float = 3e7        # planted-foot weight when the root moves (balance): the legs must absorb the root shift (IK), feet may not slide / lift
    zmp_band: float = 0.02         # a frame enters a window when the original ZMP is outside hull - margin by more than this

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------------------------------------------------------- torch geometry
def seg_dist_t(p1, q1, p2, q2, eps=1e-12):
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1); e = (d2 * d2).sum(-1); f = (d2 * r).sum(-1); c = (d1 * r).sum(-1); b = (d1 * d2).sum(-1)
    den = a * e - b * b
    sa = torch.where(a > eps, a, torch.ones_like(a)); se = torch.where(e > eps, e, torch.ones_like(e)); sd = torch.where(den > eps, den, torch.ones_like(den))
    s = torch.where(den > eps, torch.clamp((b * f - c * e) / sd, 0, 1), torch.zeros_like(den))
    t = torch.where(e > eps, (b * s + f) / se, torch.zeros_like(e))
    s_lo = torch.where(a > eps, torch.clamp(-c / sa, 0, 1), torch.zeros_like(a)); s_hi = torch.where(a > eps, torch.clamp((b - c) / sa, 0, 1), torch.zeros_like(a))
    s = torch.where(t < 0, s_lo, torch.where(t > 1, s_hi, s)); t = torch.clamp(t, 0, 1)
    v = (p1 + s[..., None] * d1) - (p2 + t[..., None] * d2)
    return torch.sqrt((v * v).sum(-1) + 1e-10)


class Model:
    def __init__(self):
        from ..motionproc.recon import G1Torch
        self.g = G1Torch(); self.T = SC.tables()
        T = self.T
        self.gb = torch.tensor(T["body"]); self.gp0 = torch.tensor(T["p0"]); self.gp1 = torch.tensor(T["p1"])
        self.pi = torch.tensor(T["pairs"][:, 0]); self.pj = torch.tensor(T["pairs"][:, 1]); self.rr = torch.tensor(T["r"][T["pairs"][:, 0]] + T["r"][T["pairs"][:, 1]])
        bn = self.g.body_names
        self.torso = bn.index("torso_link"); self.pelvis = 0
        self.ee = [bn.index(n) for n in ("left_wrist_yaw_link", "right_wrist_yaw_link", "left_elbow_link", "right_elbow_link")]
        self.ank = [bn.index("left_ankle_roll_link"), bn.index("right_ankle_roll_link")]

    def dist(self, x, R):
        A = x[:, self.gb] + torch.einsum("tgij,gj->tgi", R[:, self.gb], self.gp0)
        B = x[:, self.gb] + torch.einsum("tgij,gj->tgi", R[:, self.gb], self.gp1)
        return seg_dist_t(A[:, self.pi], B[:, self.pi], A[:, self.pj], B[:, self.pj]) - self.rr


def _quat_to_R(q):
    from ..motionproc.recon import quat_wxyz_to_mat
    return quat_wxyz_to_mat(torch.as_tensor(q, dtype=torch.float64))


# --------------------------------------------------------------------------------------------------------------------------- windows
def clearance_vector(p: FeasParams, T=None):
    T = T or SC.tables(); return np.array([p.clearance[k] for k in T["klass"]])


def target_matrix(D, p: FeasParams, fps, T=None):
    """(F,P) per-frame, per-pair target clearance (m).  Non-adaptive: c_k.  Adaptive: c_k + k_close * closing speed of the pair in the INPUT motion
    (central difference, smoothed over 5 frames), capped at max(c_k, c_max)."""
    T = T or SC.tables(); cv = clearance_vector(p, T)[None]
    if not p.adaptive:
        return np.broadcast_to(cv, D.shape).copy()
    from scipy.ndimage import uniform_filter1d
    closing = np.maximum(-np.gradient(D, 1.0 / fps, axis=0), 0.0); closing = uniform_filter1d(closing, 5, axis=0)
    return np.clip(cv + p.k_close * closing, cv, np.maximum(cv, p.c_max))


def find_windows(D, p: FeasParams, fps, T=None, C=None):
    """D (F,P) pair distances -> list of [a, b) windows (dilated, merged) and the active mask."""
    T = T or SC.tables(); F = len(D); C = target_matrix(D, p, fps, T) if C is None else C
    act = ((D - C) < p.band).any(1)
    pad = int(round(p.pad_s * fps)); mg = int(round(p.merge_s * fps))
    idx = np.where(act)[0]
    if not len(idx):
        return [], act
    runs = [[idx[0], idx[0]]]
    for i in idx[1:]:
        if i - runs[-1][1] <= 1 + 2 * pad + mg:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return [[max(0, a - pad), min(F, b + pad + 1)] for a, b in runs], act


# --------------------------------------------------------------------------------------------------------------------------- per-window solve
def solve_window(Mdl: Model, p: FeasParams, root_p, root_R, q0, stance, fps, a, b, F, vmax0, C, overshoot, x_init=None, w_col=None, bal=None, log=print):
    """optimise dq (and, with ``bal``, a root XY shift) on frames [a, b).  root_p (W,3), root_R (W,3,3), q0 (W,29), stance (W,2), C (W,P) target clearance; the solver aims at
    C + overshoot.  bal = dict(H (W,K,3) support half-planes n.x <= b, gz (W,) floor height, supp (W,) bool, flight (W,) bool).  Returns (x (W, 29 | 31), history)."""
    g = Mdl.g; W = b - a; dt = 1.0 / fps; nv = 31 if bal is not None else 29
    rp = torch.as_tensor(root_p); RR = torch.as_tensor(root_R); Q0 = torch.as_tensor(q0)
    with torch.no_grad():
        x0, R0 = g.fk(rp, RR, Q0)
        com0, _ = g.com(x0, R0)
        Rt0 = R0[:, Mdl.torso]; ee0 = torch.einsum("tji,tkj->tki", Rt0, x0[:, Mdl.ee] - x0[:, Mdl.torso, None])
        ank_x0 = x0[:, Mdl.ank]; ank_R0 = R0[:, Mdl.ank]
    cv = torch.as_tensor(np.asarray(C) + overshoot)
    prior = torch.full((29,), p.prior_arm); prior[WRIST] = p.prior_wrist; prior[WAIST] = p.prior_waist; prior[LEGS] = p.prior_leg
    lo = torch.tensor(g.q_lo) + p.lim_margin; hi = torch.tensor(g.q_hi) - p.lim_margin
    lo = torch.minimum(lo, Q0.min(0).values); hi = torch.maximum(hi, Q0.max(0).values)          # never stricter than the source
    st = torch.as_tensor(stance, dtype=torch.float64)
    fix_a = a > 0; fix_b = b < F                                                                 # interior borders: correction is 0 just outside
    vlim = torch.as_tensor(vmax0)                                                                # (W+1, 29) allowed speed on each frame transition
    x = (torch.zeros(W, nv) if x_init is None else torch.as_tensor(np.asarray(x_init, float)).clone()).requires_grad_(True)
    if bal is not None:
        from ..motionproc.recon import sg_valid
        H = torch.as_tensor(bal["H"]); gz = torch.as_tensor(bal["gz"]); supp = torch.as_tensor(bal["supp"], dtype=torch.float64); flw = 1 + 99 * torch.as_tensor(bal["flight"], dtype=torch.float64)

    def full(dq):
        z = torch.zeros(1, dq.shape[1])
        return torch.cat([z if fix_a else dq[:1], dq, z if fix_b else dq[-1:]], 0)     # (W+2, n) incl. the fixed neighbours

    def terms(xv, wc):
        dq = xv[:, :29]
        q = Q0 + dq
        rpx = rp if bal is None else rp + torch.cat([xv[:, 29:31], torch.zeros(W, 1)], 1)
        xx, RRb = g.fk(rpx, RR, q)
        D = Mdl.dist(xx, RRb)
        col = torch.relu(cv - D).pow(2).sum()
        pri = (prior[None] * dq * dq).sum()
        ee = torch.einsum("tji,tkj->tki", RRb[:, Mdl.torso], xx[:, Mdl.ee] - xx[:, Mdl.torso, None])
        eet = (ee - ee0).pow(2).sum()
        fq = full(dq); d1 = (fq[1:] - fq[:-1]).pow(2).sum(); d2 = (fq[2:] - 2 * fq[1:-1] + fq[:-2]).pow(2).sum()
        lim = (torch.relu(q - hi) ** 2 + torch.relu(lo - q) ** 2).sum()
        v = (q[1:] - q[:-1]) / dt
        vel = torch.relu(v.abs() - vlim[1:W]).pow(2).sum()
        dx = (xx[:, Mdl.ank] - ank_x0).pow(2).sum(-1); dR = (RRb[:, Mdl.ank] - ank_R0).pow(2).sum((-1, -2))
        foot = (st * (dx + 0.05 * dR)).sum()
        com, _ = g.com(xx, RRb); dc = (com - com0)[:, :2].norm(dim=-1)
        extra = {}
        if bal is None:
            comt = p.w_com * dc.pow(2).sum() + p.w_comh * torch.relu(dc - p.com_tol).pow(2).sum()
        else:
            dp = xv[:, 29:31]; fp = full(dp)
            acc = sg_valid(com, 2, dt, 9, 3); k0 = 4                                     # acceleration of frames 4 .. W-5
            cc = com[k0:k0 + len(acc)]; h = (cc[:, 2] - gz[k0:k0 + len(acc)]).clamp(min=0.2)
            zmp = cc[:, :2] - h[:, None] * acc[:, :2] / (acc[:, 2:3] + 9.81).clamp(min=2.0)
            Hk = H[k0:k0 + len(acc)]
            out = (torch.einsum("tkj,tj->tk", Hk[..., :2], zmp) - Hk[..., 2]).max(1).values + p.zmp_margin
            zt = (supp[k0:k0 + len(acc)] * torch.relu(out).pow(2)).sum()
            comt = p.w_zmp * zt + p.w_dp * dp.pow(2).sum() + p.w_dp1 * (fp[1:] - fp[:-1]).pow(2).sum() + p.w_dp2 * (flw[None].T[:len(fp) - 2] * (fp[2:] - 2 * fp[1:-1] + fp[:-2]).pow(2)).sum() \
                + p.w_comh * torch.relu(dc - 0.25).pow(2).sum()
            extra = dict(zmp_viol_max=float(torch.relu(out).max().detach()) if len(out) else 0.0, dp_max=float(dp.norm(dim=-1).max().detach()))
        tot = wc * col + pri + p.w_ee * eet + p.w_d1 * d1 + p.w_d2 * d2 + p.w_lim * lim + p.w_vel * vel + (p.w_foot if bal is None else p.w_foot_bal) * foot + comt
        f = lambda t: float(t.detach())
        return tot, dict(col=f(col), pri=f(pri), ee=f(eet), d1=f(d1), d2=f(d2), lim=f(lim), vel=f(vel), foot=f(foot), com=f(dc.max()), dmin=f(D.min()), **extra)

    hist = []
    for wc in (w_col or p.w_col):
        opt = torch.optim.LBFGS([x], lr=1, max_iter=p.iters, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

        def closure():
            opt.zero_grad(); L, _ = terms(x, wc); L.backward(); return L
        opt.step(closure)
        with torch.no_grad():
            L, tm = terms(x, wc)
        hist.append(dict(w_col=wc, loss=float(L), **tm))
    return x.detach().numpy(), hist


def _vmax(q0, fps, w_max, ratio):
    v0 = np.abs(np.diff(q0, axis=0)) * fps
    return np.maximum(ratio * w_max[None], v0)


# --------------------------------------------------------------------------------------------------------------------------- driver
def _verify(Mdl, root_p, Rr, q, C, tol):
    """exact (float64) clearance of q and the shortfall vs C: returns (D (W,P), worst shortfall (m, >0 = target missed by more than tol))."""
    with torch.no_grad():
        x, R = Mdl.g.fk(torch.as_tensor(root_p), torch.as_tensor(Rr), torch.as_tensor(q)); D = Mdl.dist(x, R).numpy()
    return D, float((C - D).max() - tol)


def reconstruct(root_p, root_q_wxyz, q, fps, stance=None, p: FeasParams | None = None, log=print, frames=None) -> dict:
    """self-collision reconstruction of a whole clip (or of ``frames`` = [a, b) only).  Returns dict(q, info, D0, D1, C, windows).
    Verification (per chunk, exact FK + capsule distance after the joint-range projection): every (frame, pair) must satisfy D >= C - tol; a miss triggers
    up to ``retries`` warm-started re-solves with a doubled overshoot and one more penalty stage.  What is still missed is RELAXED (reported per frame);
    D < c_floor - tol anywhere is a floor violation (``info['floor_violations']`` > 0 -> the postprocess invariant fails)."""
    p = p or FeasParams(); t0 = time.time(); Mdl = Model(); T = Mdl.T
    q = np.asarray(q, float); F = len(q); root_p = np.asarray(root_p, float); root_q = np.asarray(root_q_wxyz, float)
    stance = np.zeros((F, 2), bool) if stance is None else np.asarray(stance, bool)
    P0, R0 = SC.fk_bodies(root_p, root_q, q); D0 = SC.pair_distances(P0, R0, T)
    C = target_matrix(D0, p, fps, T)
    wins, act = find_windows(D0, p, fps, T, C)
    if frames is not None:
        wins = [[max(a, frames[0]), min(b, frames[1])] for a, b in wins if b > frames[0] and a < frames[1]]
    Rr = SC.quat_wxyz_to_R(root_q); jr = SC._model().jnt_range[1:]
    vmax = np.vstack([np.zeros((1, 29)), _vmax(q, fps, Mdl.g.w_max, p.vel_ratio)])      # vmax[i] = allowed |q_i - q_{i-1}| * fps
    qn = q.copy(); info = dict(params=p.as_dict(), windows=[])
    for a, b in wins:
        chunks = [(a, b)] if b - a <= p.max_window else [(s, min(b, s + p.max_window)) for s in range(a, b, p.max_window - 50)]
        for (ca, cb) in chunks:
            tw = time.time(); qin = qn[ca:cb].copy(); ov = p.overshoot; dq = None; stages = list(p.w_col); tries = []
            # the chunk sees the already-corrected neighbours (sequential chunks overlap 50 frames; the overlap is re-solved continuously)
            for k in range(p.retries + 1):
                dq, hist = solve_window(Mdl, p, root_p[ca:cb], Rr[ca:cb], qin, stance[ca:cb], fps, ca, cb, F, vmax[ca:cb + 1], C[ca:cb], ov, x_init=dq, w_col=stages if k == 0 else stages[-1:], log=log)
                # hard projection onto the MJCF joint range (the penalty may leave ~1e-4 rad): never outside [lo, hi] unless the input already was on that frame
                qc = np.clip(qin + dq, np.minimum(jr[:, 0][None], q[ca:cb]), np.maximum(jr[:, 1][None], q[ca:cb]))
                Dv, short = _verify(Mdl, root_p[ca:cb], Rr[ca:cb], qc, C[ca:cb], p.tol); tries.append(dict(overshoot_mm=ov * 1e3, shortfall_mm=round(short * 1e3, 3), stages=hist))
                if short <= 0:
                    break
                ov *= 2; stages = stages + [stages[-1] * 10]
            qn[ca:cb] = qc
            miss = (Dv < C[ca:cb] - p.tol).any(1); floor = (Dv < p.c_floor - p.tol).any(1)
            info["windows"].append(dict(frames=[int(ca), int(cb)], seconds=round(time.time() - tw, 2), dmin_before_mm=float(D0[ca:cb].min() * 1e3), dmin_after_mm=float(Dv.min() * 1e3),
                                        target_max_mm=float(C[ca:cb].max() * 1e3), tries=tries, relaxed_frames=[int(ca + i) for i in np.where(miss)[0]][:200], n_relaxed=int(miss.sum()),
                                        n_floor_violations=int(floor.sum()), worst_shortfall_mm=float(max(0.0, (C[ca:cb] - Dv).max()) * 1e3), max_dq_rad=float(np.abs(qn[ca:cb] - q[ca:cb]).max())))
            log(f"[selfcol] window {ca}-{cb} ({(cb - ca) / fps:.1f}s): dmin {D0[ca:cb].min() * 1e3:.1f} -> {Dv.min() * 1e3:.1f} mm (target <= {C[ca:cb].max() * 1e3:.0f} mm, "
                f"{len(tries)} solve(s), relaxed frames {int(miss.sum())}), max|dq| {np.degrees(np.abs(qn[ca:cb] - q[ca:cb]).max()):.1f} deg, {time.time() - tw:.1f}s")
    P1, R1 = SC.fk_bodies(root_p, root_q, qn); D1 = SC.pair_distances(P1, R1, T)
    miss = (D1 < C - p.tol); info["seconds"] = round(time.time() - t0, 1); info["n_windows"] = len(info["windows"]); info["active_frames_before"] = int(act.sum())
    info["verification"] = dict(tol_mm=p.tol * 1e3, floor_mm=p.c_floor * 1e3, target_base_mm={k: v * 1e3 for k, v in p.clearance.items()}, adaptive=p.adaptive, target_max_mm=float(C.max() * 1e3),
                                frames_target_met_frac=float(1 - miss.any(1).mean()), relaxed_frames=int(miss.any(1).sum()), worst_shortfall_mm=float(max(0.0, (C - D1).max()) * 1e3),
                                floor_violations=int((D1 < p.c_floor - p.tol).any(1).sum()), min_clearance_mm=float(D1.min() * 1e3))
    return dict(q=qn, info=info, D0=D0, D1=D1, C=C, windows=wins, P0=P0, R0=R0, P1=P1, R1=R1)


# --------------------------------------------------------------------------------------------------------------------------- V2.10 balance (CoM / ZMP vs support)
def support_halfplanes(root_p, root_q, q, ground, stance, p: FeasParams, K: int = 16):
    """per frame: convex hull (in XY) of the sole points of the supporting feet -> K half-planes (n_x, n_y, b) with n.x <= b inside (padded by repetition),
    support flag, and the per-foot support mask.  A foot supports when labelled stance or its lowest sole point is within contact_tol of the floor curve."""
    from scipy.spatial import ConvexHull
    from ..contact_refine import geometry as Gm
    Fk = Gm.fk(root_p, root_q, q); sole = Fk["sole"]; h = (sole[..., 2] - Fk["radius"]).min(2) - np.asarray(ground)[:, None]
    foot = np.asarray(stance, bool) | (h < p.contact_tol); T = len(q); H = np.zeros((T, K, 3)); H[..., 2] = 1e3
    for t in range(T):
        if not foot[t].any():
            continue
        pts = np.concatenate([sole[t, f, :, :2] for f in (0, 1) if foot[t, f]])
        try:
            eq = ConvexHull(pts).equations                       # a x + b y + c <= 0 inside
        except Exception:
            continue
        e = np.c_[eq[:, :2], -eq[:, 2]]; idx = np.arange(K) % len(e) if len(e) <= K else np.argsort(-np.abs(e[:, 2]))[:K]
        H[t] = e[idx]
    return H, foot.any(1), foot


def zmp_outside(root_p, root_q, q, fps, ground, H):
    """cart-table ZMP of the motion (numpy, same estimator as the solver) and its signed distance outside the support hull (m, >0 = outside)."""
    from scipy.signal import savgol_filter
    from ..motionproc.recon import G1Torch, quat_wxyz_to_mat
    g = _G1()
    with torch.no_grad():
        x, R = g.fk(torch.as_tensor(root_p), quat_wxyz_to_mat(torch.as_tensor(root_q)), torch.as_tensor(q)); c, _ = g.com(x, R)
    c = c.numpy(); a = savgol_filter(c, 9, 3, deriv=2, delta=1.0 / fps, axis=0); h = np.maximum(c[:, 2] - np.asarray(ground), 0.2)
    z = c[:, :2] - h[:, None] * a[:, :2] / np.maximum(a[:, 2:3] + 9.81, 2.0)
    out = (np.einsum("tkj,tj->tk", H[..., :2], z) - H[..., 2]).max(1)
    return z, out, c


_G = {}


def _G1():
    if "g" not in _G:
        from ..motionproc.recon import G1Torch
        _G["g"] = G1Torch()
    return _G["g"]


def balance_reconstruct(root_p, root_q_wxyz, q, fps, ground, stance, flight_mask=None, p: FeasParams | None = None, log=print) -> dict:
    """joint + root-XY reconstruction where the reference's ZMP leaves the support polygon (and self-collision targets are kept on every frame of those windows).
    Returns dict(root_p, q, info).  Root orientation / height and frame count unchanged; flight / airborne frames get a ~rigid root shift only."""
    p = p or FeasParams(); t0 = time.time(); Mdl = Model(); T = Mdl.T
    q = np.asarray(q, float); F = len(q); root_p = np.asarray(root_p, float); root_q = np.asarray(root_q_wxyz, float); ground = np.asarray(ground, float)
    flight = np.zeros(F, bool) if flight_mask is None else np.asarray(flight_mask, bool)
    H, supp, foot = support_halfplanes(root_p, root_q, q, ground, stance, p)
    _, out0, _ = zmp_outside(root_p, root_q, q, fps, ground, H)
    bad = supp & (out0 > p.zmp_margin + p.zmp_band)
    P0, R0 = SC.fk_bodies(root_p, root_q, q); D0 = SC.pair_distances(P0, R0, T); C = target_matrix(D0, p, fps, T)
    pad = int(round(p.pad_s * fps)); idx = np.where(bad)[0]; wins = []
    for i in idx:
        if wins and i - wins[-1][1] <= 2 * pad + int(p.merge_s * fps):
            wins[-1][1] = i
        else:
            wins.append([i, i])
    wins = [[max(0, a - pad), min(F, b + pad + 1)] for a, b in wins]
    Rr = SC.quat_wxyz_to_R(root_q); jr = SC._model().jnt_range[1:]
    vmax = np.vstack([np.zeros((1, 29)), _vmax(q, fps, Mdl.g.w_max, p.vel_ratio)])
    qn = q.copy(); rpn = root_p.copy(); info = dict(windows=[])
    for a, b in wins:
        chunks = [(a, b)] if b - a <= p.max_window else [(s, min(b, s + p.max_window)) for s in range(a, b, p.max_window - 50)]
        for ca, cb in chunks:
            if cb - ca < 12:
                continue
            tw = time.time()
            bal = dict(H=H[ca:cb], gz=ground[ca:cb], supp=supp[ca:cb], flight=(flight | ~supp)[ca:cb])
            xv, hist = solve_window(Mdl, p, rpn[ca:cb], Rr[ca:cb], qn[ca:cb], foot[ca:cb], fps, ca, cb, F, vmax[ca:cb + 1], C[ca:cb], p.overshoot, bal=bal, log=log)
            qn[ca:cb] = np.clip(qn[ca:cb] + xv[:, :29], np.minimum(jr[:, 0][None], q[ca:cb]), np.maximum(jr[:, 1][None], q[ca:cb])); rpn[ca:cb, :2] += xv[:, 29:31]
            info["windows"].append(dict(frames=[int(ca), int(cb)], seconds=round(time.time() - tw, 2), zmp_out_before_mm=float(out0[ca:cb][supp[ca:cb]].max() * 1e3) if supp[ca:cb].any() else None,
                                        stage=hist[-1], root_shift_max_mm=float(np.linalg.norm(xv[:, 29:31], axis=1).max() * 1e3)))
            log(f"[balance] window {ca}-{cb} ({(cb - ca) / fps:.1f}s): ZMP outside {info['windows'][-1]['zmp_out_before_mm']:.0f} -> {hist[-1]['zmp_viol_max'] * 1e3:.0f} mm (incl. margin), root shift <= {info['windows'][-1]['root_shift_max_mm']:.0f} mm, "
                f"dmin {hist[-1]['dmin'] * 1e3:.1f} mm, {time.time() - tw:.1f}s")
    _, out1, _ = zmp_outside(rpn, root_q, qn, fps, ground, H)
    P1, R1 = SC.fk_bodies(rpn, root_q, qn); D1 = SC.pair_distances(P1, R1, T)
    s = lambda o: dict(frac_out_2cm=float((o[supp] > 0.02).mean()), frac_out_5cm=float((o[supp] > 0.05).mean()), p95_cm=float(np.percentile(o[supp], 95) * 100), median_cm=float(np.median(o[supp]) * 100))
    info.update(seconds=round(time.time() - t0, 1), n_windows=len(info["windows"]), support_frames=int(supp.sum()), zmp_before=s(out0), zmp_after=s(out1),
                min_clearance_mm=[float(D0.min() * 1e3), float(D1.min() * 1e3)], root_shift_max_mm=float(np.linalg.norm(rpn[:, :2] - root_p[:, :2], axis=1).max() * 1e3))
    return dict(root_p=rpn, q=qn, info=info, D1=D1, H=H, supp=supp)

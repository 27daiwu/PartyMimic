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
    clearance: dict = field(default_factory=lambda: dict(arm_arm=0.015, leg_leg=0.010, hand_leg=0.010, arm_torso=0.010, leg_torso=0.010))
    band: float = 0.010            # a frame enters a window when some pair clearance < c_k + band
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


def find_windows(D, p: FeasParams, fps, T=None):
    """D (F,P) pair distances -> list of [a, b) windows (dilated, merged) and the active mask."""
    T = T or SC.tables(); F = len(D); cv = clearance_vector(p, T)
    act = ((D - cv[None]) < p.band).any(1)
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
def solve_window(Mdl: Model, p: FeasParams, root_p, root_R, q0, stance, fps, a, b, F, vmax0, log=print):
    """optimise dq on frames [a, b).  root_p (W,3), root_R (W,3,3), q0 (W,29), stance (W,2) torch / numpy views of the window."""
    g = Mdl.g; W = b - a; dt = 1.0 / fps
    rp = torch.as_tensor(root_p); RR = torch.as_tensor(root_R); Q0 = torch.as_tensor(q0)
    with torch.no_grad():
        x0, R0 = g.fk(rp, RR, Q0)
        com0, _ = g.com(x0, R0)
        Rt0 = R0[:, Mdl.torso]; ee0 = torch.einsum("tji,tkj->tki", Rt0, x0[:, Mdl.ee] - x0[:, Mdl.torso, None])
        ank_x0 = x0[:, Mdl.ank]; ank_R0 = R0[:, Mdl.ank]
    cv = torch.tensor(clearance_vector(p, Mdl.T))
    prior = torch.full((29,), p.prior_arm); prior[WRIST] = p.prior_wrist; prior[WAIST] = p.prior_waist; prior[LEGS] = p.prior_leg
    lo = torch.tensor(g.q_lo) + p.lim_margin; hi = torch.tensor(g.q_hi) - p.lim_margin
    lo = torch.minimum(lo, Q0.min(0).values); hi = torch.maximum(hi, Q0.max(0).values)          # never stricter than the source
    st = torch.as_tensor(stance, dtype=torch.float64)
    fix_a = a > 0; fix_b = b < F                                                                 # interior borders: correction is 0 just outside
    vlim = torch.as_tensor(vmax0)                                                                # (W+1, 29) allowed speed on each frame transition
    x = torch.zeros(W, 29, requires_grad=True)

    def full(dq):
        z = torch.zeros(1, 29)
        return torch.cat([z if fix_a else dq[:1], dq, z if fix_b else dq[-1:]], 0)     # (W+2, 29) incl. the fixed neighbours

    def terms(dq, wc):
        q = Q0 + dq
        xx, RRb = g.fk(rp, RR, q)
        D = Mdl.dist(xx, RRb)
        col = torch.relu(cv[None] - D).pow(2).sum()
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
        comt = p.w_com * dc.pow(2).sum() + p.w_comh * torch.relu(dc - p.com_tol).pow(2).sum()
        tot = wc * col + pri + p.w_ee * eet + p.w_d1 * d1 + p.w_d2 * d2 + p.w_lim * lim + p.w_vel * vel + p.w_foot * foot + comt
        f = lambda t: float(t.detach())
        return tot, dict(col=f(col), pri=f(pri), ee=f(eet), d1=f(d1), d2=f(d2), lim=f(lim), vel=f(vel), foot=f(foot), com=f(dc.max()), dmin=f(D.min()))

    hist = []
    for wc in p.w_col:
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
def reconstruct(root_p, root_q_wxyz, q, fps, stance=None, p: FeasParams | None = None, log=print, frames=None) -> dict:
    """self-collision reconstruction of a whole clip (or of ``frames`` = [a, b) only).  Returns dict(q, info, D0, D1, windows)."""
    p = p or FeasParams(); t0 = time.time(); Mdl = Model(); T = Mdl.T
    q = np.asarray(q, float); F = len(q); root_p = np.asarray(root_p, float); root_q = np.asarray(root_q_wxyz, float)
    stance = np.zeros((F, 2), bool) if stance is None else np.asarray(stance, bool)
    P0, R0 = SC.fk_bodies(root_p, root_q, q); D0 = SC.pair_distances(P0, R0, T)
    wins, act = find_windows(D0, p, fps, T)
    if frames is not None:
        wins = [[max(a, frames[0]), min(b, frames[1])] for a, b in wins if b > frames[0] and a < frames[1]]
    Rr = SC.quat_wxyz_to_R(root_q)
    vmax = np.vstack([np.zeros((1, 29)), _vmax(q, fps, Mdl.g.w_max, p.vel_ratio)])      # vmax[i] = allowed |q_i - q_{i-1}| * fps
    qn = q.copy(); info = dict(params=p.as_dict(), windows=[])
    for a, b in wins:
        chunks = [(a, b)] if b - a <= p.max_window else [(s, min(b, s + p.max_window)) for s in range(a, b, p.max_window - 50)]
        for (ca, cb) in chunks:
            tw = time.time()
            # the chunk sees the already-corrected neighbours (sequential chunks overlap 50 frames; the overlap is re-solved continuously)
            dq, hist = solve_window(Mdl, p, root_p[ca:cb], Rr[ca:cb], qn[ca:cb], stance[ca:cb], fps, ca, cb, F, vmax[ca:cb + 1], log=log)
            qn[ca:cb] = qn[ca:cb] + dq
            # hard projection onto the MJCF joint range (the penalty may leave ~1e-4 rad): never outside [lo, hi] unless the input already was on that frame
            jr = SC._model().jnt_range[1:]
            qn[ca:cb] = np.clip(qn[ca:cb], np.minimum(jr[:, 0][None], q[ca:cb]), np.maximum(jr[:, 1][None], q[ca:cb]))
            info["windows"].append(dict(frames=[int(ca), int(cb)], seconds=round(time.time() - tw, 2), dmin_before_mm=float(D0[ca:cb].min() * 1e3), stages=hist,
                                        max_dq_rad=float(np.abs(qn[ca:cb] - q[ca:cb]).max())))
            log(f"[selfcol] window {ca}-{cb} ({(cb - ca) / fps:.1f}s): dmin {D0[ca:cb].min() * 1e3:.1f} -> {hist[-1]['dmin'] * 1e3:.1f} mm, max|dq| {np.degrees(np.abs(qn[ca:cb] - q[ca:cb]).max()):.1f} deg, {time.time() - tw:.1f}s")
    P1, R1 = SC.fk_bodies(root_p, root_q, qn); D1 = SC.pair_distances(P1, R1, T)
    info["seconds"] = round(time.time() - t0, 1); info["n_windows"] = len(info["windows"]); info["active_frames_before"] = int(act.sum())
    return dict(q=qn, info=info, D0=D0, D1=D1, windows=wins, P0=P0, R0=R0, P1=P1, R1=R1)

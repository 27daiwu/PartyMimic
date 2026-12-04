"""postprocess.contactret - V2.12 CONTACT-CONSISTENT retargeting (step ``contactret``).

Why.  The retargeted references carry a root path that their own legs do not realise (research/v211/real/root/REPORT.md): tym_1's pelvis translates 5.1 m
while the feet are "planted" in only 8-9 % of frames (they glide at pelvis speed, soles never below +6 mm), so the real robot - whose stance foot cannot
slide - dances in place (0.107 m) and lands on tilted floating soles.  This step keeps the reference root path (XY + yaw exactly) and re-solves the legs so
that the path is realised by real steps: stance feet are pinned where they touch down (no slip) with the sole flat on the floor (or the toe points pinned for
a toe stand, heel free to rise), swing feet follow the human's steps (SMPL-X ankle path scaled to the robot, when the video track is available), flight
windows stay untouched (jumps), spins become pivots about the pinned point (the foot yaw follows the pelvis yaw).

Per frame: contact state per foot FLAT / TOE / SWING / FLIGHT from the sole sample heights (contact_refine identification + heel / toe split, 3-frame
hysteresis).  Stance phases = maximal FLAT|TOE runs; the ankle XY target is fixed at the phase's touchdown target (human target, else the original) so the
foot never slides; FLAT: all 14 sole samples on the floor, ankle yaw = pelvis yaw; TOE: the 6 toe samples on the floor, heel >= 0.
Joint optimisation per window (pad 5, zero correction at the borders, <= 400 frames per chunk): variables = 12 leg joints + pelvis height + pelvis tilt (2);
root XY / yaw fixed to the reference; terms: stance pins (hard), flat sole / toe pins (hard), swing ankle -> human target (soft), pelvis height -> reference
(soft, reachable band), dq prior, first / second difference smoothness, joint limits, 0.9x hardware speed (never worse than the source), self-collision
floor 10 mm (capsule distances).  L-BFGS in float64 on the differentiable G1 (motionproc.recon.G1Torch).  Frame count / 50 Hz unchanged.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import selfcol as SC

FLAT, TOE, SWING, FLIGHT = 0, 1, 2, 3
HEEL = np.array([2, 4, 6, 8, 10])        # x < 0 samples of the sole layout
TOE_S = np.array([3, 5, 7, 9, 11])       # x > 0.08 samples
MID = np.array([0, 1, 12, 13])


@dataclass
class CParams:
    flat_mm: float = 12.0            # heel and toe both below this = FLAT
    toe_heel_mm: float = 25.0        # toe low, heel above this = TOE
    swing_mm: float = 30.0           # lowest sample above this = SWING (certain)
    min_run: int = 3
    pad: int = 5
    swing_w: float = 2e3             # swing ankle -> human target (m^2)
    yaw_w: float = 2e2               # ankle yaw follows the pelvis yaw (stance)
    z_w: float = 2e3                 # pelvis height -> reference
    tilt_w: float = 5e2              # pelvis tilt -> reference (soft; keeps the upper body as retargeted)
    prior: float = 1.0
    d1_w: float = 30.0
    d2_w: float = 3e3
    lim_w: float = 1e4
    lim_margin: float = 0.02
    vel_w: float = 30.0
    vel_ratio: float = 0.9
    col_w: float = 1e8
    col_clearance: float = 0.012
    iters: int = 160
    max_window: int = 400
    human_scale: str = "leg"         # leg | shoulder: ratio robot / human for the swing targets
    root_mode: str = "feet"          # feet: the pelvis stays where the human's feet are (in place; the SMPL-X world-root glide is removed) | reference: keep the reference root path (steps synthesised, reach-limited)
    reach_m: float = 0.26            # stance / swing ankle targets are clipped to this horizontal distance from the pelvis (G1 leg reach at a normal pelvis height)
    reach_lp_hz: float = 1.0         # root_mode feet: the pelvis follows the low-passed human feet centroid

    def as_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------------------------------------------------------- contacts
def classify(H: np.ndarray, flight: np.ndarray, p: CParams):
    """H (T,2,14) sole sample heights above the floor; flight (T,) validated flight mask -> state (T,2) int8 + per-foot heel / toe heights."""
    hh = H[:, :, HEEL].min(-1); ht = H[:, :, TOE_S].min(-1); hmin = H.min(-1)
    flat, toe_heel, swing = p.flat_mm / 1000.0, p.toe_heel_mm / 1000.0, p.swing_mm / 1000.0          # H is in metres
    st = np.where(flight[:, None], FLIGHT, np.where(hmin > swing, SWING, np.where((hh > toe_heel) & (ht < flat), TOE, np.where(hmin > flat, SWING, FLAT)))).astype(np.int8)
    # hysteresis: runs shorter than min_run take the state of their neighbours (a 1-2 frame flicker is not a contact change)
    for f in range(2):
        s = st[:, f].copy(); i = 0
        while i < len(s):
            j = i
            while j < len(s) and s[j] == s[i]:
                j += 1
            if j - i < p.min_run and i > 0 and j < len(s) and s[i - 1] == s[j]:
                s[i:j] = s[i - 1]
            i = j
        st[:, f] = s
    return st, dict(heel=hh, toe=ht, hmin=hmin)


def runs_of_state(st_f: np.ndarray, states):
    m = np.isin(st_f, states); out = []; i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            out.append((i, j)); i = j
        else:
            i += 1
    return out


# --------------------------------------------------------------------------------------------------------------------------- targets
def human_ankle_targets(src_npz: str, M: dict, root_p: np.ndarray, R: np.ndarray, p: CParams, log=print):
    """world ankle XY targets (T,2,2) from the SMPL-X track next to the npz source (human ankles in the human pelvis frame, scaled, placed at the reference
    pelvis with the reference yaw); None when no track is available."""
    from . import mapcheck as MC
    track = MC.find_source_track(src_npz)
    if track is None:
        return None, None
    try:
        Hh = MC.smplx_fk(track)
    except Exception as ex:  # model file missing
        log(f"[contactret] SMPL-X track unreadable ({ex}); swing targets fall back to the original ankles")
        return None, None
    hp = MC.human_pelvis_frame(Hh); T = len(root_p)
    # time offset = crop at the start only; aligned on the ankle-height signal of the robot reference (lowest sole point z relative to the pelvis)
    robot_z = np.zeros((T, 2, 3))
    robot_z[:, 0, 2] = -(root_p[:, 2] - np.percentile(root_p[:, 2], 1))        # pelvis height above its low percentile as the "ankle" proxy (the function takes (T,2,3) ankle positions)
    robot_z[:, 1, 2] = robot_z[:, 0, 2]
    off, corr = MC.estimate_time_offset(robot_z, Hh, M["fps"])
    t_h = np.arange(T) / M["fps"] + off
    hs = lambda j, k: np.interp(t_h, np.arange(len(hp)) / Hh["fps"], hp[:, MC.JID[j], k])
    ank = np.stack([np.stack([hs("Lankle", 0), hs("Lankle", 1)], 1), np.stack([hs("Rankle", 0), hs("Rankle", 1)], 1)], 1)   # (T,2,2) human ankles, pelvis frame (x fwd, y left)
    ank_z = np.stack([hs("Lankle", 2), hs("Rankle", 2)], 1); toe_z = np.stack([hs("Lfoot", 2), hs("Rfoot", 2)], 1)
    # human contact state from the SMPL-X heights: floor = the low percentile of the lower foot; FLAT ankle < 3 cm, TOE ankle > 4 cm & toe < 2 cm, else SWING
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    floor_h = uniform_filter1d(minimum_filter1d(np.minimum(ank_z.min(1), toe_z.min(1)), 25), 25)
    ha, ht = ank_z - floor_h[:, None], toe_z - floor_h[:, None]
    hst = np.where(ha < 0.03, FLAT, np.where((ht < 0.02) & (ha > 0.04), TOE, np.where(ha > 0.06, SWING, FLAT))).astype(np.int8)
    for f in range(2):
        c = hst[:, f].copy(); i = 0
        while i < len(c):
            j = i
            while j < len(c) and c[j] == c[i]:
                j += 1
            if j - i < p.min_run and i > 0 and j < len(c) and c[i - 1] == c[j]:
                c[i:j] = c[i - 1]
            i = j
        hst[:, f] = c
    # scale: robot leg (hip pitch -> ankle) vs human (hip -> ankle) at the rest pose
    robot_leg = 0.60; human_leg = float(np.linalg.norm(Hh["J"][MC.JID["Lankle"]] - Hh["J"][MC.JID["Lhip"]]))
    s = robot_leg / human_leg
    yaw = np.arctan2(R[:, 1, 0], R[:, 0, 0])
    c, s_ = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    # anchor of the human ankle targets: the reference pelvis (root_mode reference) or the clip's FIRST pelvis position with the reference yaw
    # (root_mode feet: the SMPL-X world root glides ~5 m in tym_1 while the human's ankles never leave a +-13 cm envelope around the pelvis -> the
    #  human stepped in place and the "translation" is a root-estimation glide; the consistent reference is the in-place dance)
    anchor = root_p[:, :2] if p.root_mode == "reference" else np.repeat(root_p[:1, :2], T, 0)
    world = np.empty_like(ank); world[:, :, 0] = anchor[:, None, 0] + s * (c * ank[:, :, 0] - s_ * ank[:, :, 1]); world[:, :, 1] = anchor[:, None, 1] + s * (s_ * ank[:, :, 0] + c * ank[:, :, 1])
    return world, dict(track=track, offset_s=off, offset_corr=corr, scale=s, human_leg_m=human_leg, state=hst, human_floor=floor_h, anchor=p.root_mode, ankle_envelope_m=float(np.abs(ank).max()))


# --------------------------------------------------------------------------------------------------------------------------- solver
class _Mdl:
    def __init__(self):
        from ..motionproc.recon import G1Torch
        self.g = G1Torch(); T = SC.tables(); self.T = T
        self.gb = torch.tensor(T["body"]); self.gp0 = torch.tensor(T["p0"]); self.gp1 = torch.tensor(T["p1"]); self.pi = torch.tensor(T["pairs"][:, 0]); self.pj = torch.tensor(T["pairs"][:, 1])
        self.rr = torch.tensor(T["r"][T["pairs"][:, 0]] + T["r"][T["pairs"][:, 1]])
        self.ank = torch.tensor(self.g.ank_body); from ..contact_refine import geometry as Gm
        self.loc = torch.as_tensor(Gm.model()["loc"].astype(np.float64)); self.rad = float(Gm.model()["radius"])
        from .feasible import seg_dist_t
        self.seg = seg_dist_t

    def soles(self, x, R):
        """sole sphere centres (T,2,14,3) and lowest-surface heights per sample."""
        S = x[:, self.ank][:, :, None, :] + torch.einsum("tfij,fkj->tfki", R[:, self.ank], self.loc)
        return S


def solve_window(Mdl: _Mdl, p: CParams, rp, R0, q0, fps, T, log=print):
    """rp (W,3), R0 (W,3,3), q0 (W,29) original in the window; T: dict of targets (see reconstruct)."""
    g = Mdl.g; W = len(q0); dt = 1.0 / fps; nv = 15
    RP = torch.as_tensor(rp); RR0 = torch.as_tensor(R0); Q0 = torch.as_tensor(q0)
    z_ref = torch.as_tensor(T["z_ref"]); yaw_ref = torch.as_tensor(T["yaw_ref"])
    pin_w = torch.as_tensor(T["pin_w"]); pin_xy = torch.as_tensor(T["pin_xy"])                  # (W,2), (W,2,2)
    flat_w = torch.as_tensor(T["flat_w"]); toe_w = torch.as_tensor(T["toe_w"])                   # (W,2)
    yaw_w = torch.as_tensor(T["yaw_w"])                                                           # (W,2)
    sw_w = torch.as_tensor(T["sw_w"]); sw_xy = torch.as_tensor(T["sw_xy"]); sw_z = torch.as_tensor(T["sw_z"])  # (W,2),(W,2,2),(W,2)
    toe_xy = torch.as_tensor(T["toe_xy"])                                                           # (W,2,5,2) toe sample XY pins during a toe stand (pivot about the toe points)
    floor = torch.as_tensor(T["floor"]); tilt_ref = torch.as_tensor(T["tilt_ref"])               # (W,), (W,2)
    jlo = torch.tensor(g.q_lo) + p.lim_margin; jhi = torch.tensor(g.q_hi) - p.lim_margin
    lo = torch.minimum(jlo, Q0.min(0).values); hi = torch.maximum(jhi, Q0.max(0).values)
    vmax = torch.as_tensor(T["vmax"])
    leg = torch.arange(12); heel = torch.as_tensor(HEEL); toe = torch.as_tensor(TOE_S); alls = torch.arange(14)
    C = None if T.get("col_C") is None else torch.as_tensor(T["col_C"]); cmin = p.col_clearance

    mask = torch.as_tensor(T.get("free_mask", np.ones(W)), dtype=torch.float64)[:, None]   # 0 = frozen frame (keeps q0 = the solution of an earlier window / the source)
    def full(v):
        return torch.cat([torch.zeros(1, v.shape[1]), v, torch.zeros(1, v.shape[1])], 0) * mask

    from ..motionproc.recon import exp_so3
    x = torch.zeros(max(W - 2, 1), nv, requires_grad=True)

    def state2(xv):
        dq, dt, dz = full(xv[:, :12]), full(xv[:, 12:14]), full(xv[:, 14:15])[:, 0]
        q = Q0.clone(); q[:, leg] = q[:, leg] + dq
        R = torch.einsum("tij,tjk->tik", exp_so3(torch.cat([dt, torch.zeros(W, 1)], 1)), RR0)
        rpp = RP + torch.cat([torch.zeros(W, 2), dz[:, None]], 1)
        return q, R, dt, rpp, None

    def terms(xv):
        q, R, dtilt, rpp, dxy = state2(xv)
        xb, Rb = g.fk(rpp, R, q)
        S = Mdl.soles(xb, Rb); Sx = S.index_select(2, torch.as_tensor(list(TOE_S))); Hz = S[..., 2] - Mdl.rad - floor[:, None, None]                 # (W,2,14) sample heights above the floor
        ank = xb[:, Mdl.ank]; ankR = Rb[:, Mdl.ank]
        pin = (pin_w * (ank[..., :2] - pin_xy).pow(2).sum(-1)).sum()
        flat = (flat_w * (Hz ** 2).sum(-1)).sum()
        toe = (toe_w * ((Hz[:, :, TOE_S] ** 2).sum(-1) + (Sx[..., :2] - toe_xy).pow(2).sum(-1).sum(-1) * 100.0)).sum() + (toe_w * torch.relu(-Hz[:, :, HEEL]).pow(2).sum(-1)).sum()
        yawf = torch.atan2(ankR[:, :, 1, 0], ankR[:, :, 0, 0])
        yaw_t = (yaw_w * (torch.sin(yawf - yaw_ref[:, None]) ** 2)).sum()
        sw = (sw_w * ((ank[..., :2] - sw_xy).pow(2).sum(-1) + (ank[..., 2] - sw_z).pow(2))).sum()
        zt = p.z_w * ((rpp[:, 2] - z_ref) ** 2).sum()
        tilt_t = p.tilt_w * ((dtilt - tilt_ref) ** 2).sum() + 1e6 * torch.relu(dtilt.norm(dim=-1) - 0.10).pow(2).sum()      # the solver may lean <= 5.7 deg beyond the input; never more
        dq_full = torch.cat([q[:, leg] - Q0[:, leg], dtilt, (rpp[:, 2:3] - RP[:, 2:3])], 1)
        xyt = torch.zeros(())
        pri = p.prior * (dq_full ** 2).sum()
        d1 = (dq_full[1:] - dq_full[:-1]).pow(2).sum(); d2 = (dq_full[2:] - 2 * dq_full[1:-1] + dq_full[:-2]).pow(2).sum()
        lim = (torch.relu(q - hi) ** 2 + torch.relu(lo - q) ** 2).sum()
        v = (q[1:] - q[:-1]) / dt; vel = torch.relu(v.abs() - vmax[1:W]).pow(2).sum()
        nonpen = torch.relu(-Hz + 0.0).pow(2).sum() * 1e7                                       # no sample below the floor
        A = xb[:, Mdl.gb] + torch.einsum("tgij,gj->tgi", Rb[:, Mdl.gb], Mdl.gp0); B = xb[:, Mdl.gb] + torch.einsum("tgij,gj->tgi", Rb[:, Mdl.gb], Mdl.gp1)
        D = Mdl.seg(A[:, Mdl.pi], B[:, Mdl.pi], A[:, Mdl.pj], B[:, Mdl.pj]) - Mdl.rr
        Ceff = cmin if C is None else torch.maximum(C, torch.full_like(C, cmin))
        col = torch.relu(Ceff - D).pow(2).sum()
        tot = 1e5 * pin + 1e5 * flat + 1e5 * toe + p.yaw_w * yaw_t + p.swing_w * sw + zt + xyt + tilt_t + pri + p.d1_w * d1 + p.d2_w * d2 + p.lim_w * lim + p.vel_w * vel + nonpen + p.col_w * col
        f = lambda t: float(t.detach())
        return tot, dict(pin=f(pin), flat=f(flat), toe=f(toe), yaw=f(yaw_t), swing=f(sw), z=f(zt), xy=f(xyt), tilt=f(tilt_t), pri=f(pri), d1=f(d1), d2=f(d2), lim=f(lim), vel=f(vel), nonpen=f(nonpen), col=f(col),
                         pin_err_mm=f((ank[..., :2] - pin_xy).norm(dim=-1)[pin_w > 0.5].mean() * 1e3) if (pin_w > 0.5).any() else 0.0,
                         flat_err_mm=f(Hz.abs()[flat_w > 0.5].mean() * 1e3) if (flat_w > 0.5).any() else 0.0, min_clear_mm=f(D.min() * 1e3))
    opt = torch.optim.LBFGS([x], lr=1, max_iter=p.iters, history_size=20, line_search_fn="strong_wolfe", tolerance_grad=1e-9, tolerance_change=1e-12)

    def closure():
        opt.zero_grad(); L, _ = terms(x); L.backward(); return L
    opt.step(closure)
    with torch.no_grad():
        L, tm = terms(x)
    q, R, dtilt, rpp, dxy = state2(x.detach())
    qn = q.numpy(); qn[:, leg] = np.clip(qn[:, leg], np.minimum(np.array(g.q_lo)[leg], q0[:, leg]), np.maximum(np.array(g.q_hi)[leg], q0[:, leg]))
    return qn, rpp.numpy(), R.numpy(), tm


# --------------------------------------------------------------------------------------------------------------------------- driver
def reconstruct(M: dict, src_npz: str | None, p: CParams | None = None, col_C=None, log=print) -> dict:
    from ..contact_refine import geometry as Gm
    from ..contact_refine.geometry import fk as _fk
    from ..contact_refine.config import Params
    from . import contact as CT
    p = p or CParams(); t0 = time.time(); Mdl = _Mdl(); g = Mdl.g; fps = M["fps"]
    q0 = np.asarray(M["q"], float).copy(); T = len(q0); rp0 = np.asarray(M["root_p"], float).copy(); R0 = SC.quat_wxyz_to_R(np.asarray(M["root_q"], float))
    A = CT.analyze(M, Params()); gfloor = np.asarray(A["g"]); flight = A["ident"]["flight"]["mask"]
    F = A["F"]; H = (F["sole"][..., 2] - F["radius"]) - gfloor[:, None, None]
    st, hh = classify(H, flight, p)
    # ---- human targets + contact phases (the retargeted reference glides with both feet on the floor: who is in contact comes from the human track)
    human, hinfo = (None, None)
    if src_npz:
        human, hinfo = human_ankle_targets(src_npz, M, rp0, R0, p, log=log)
        if human is not None:
            st_robot = st.copy(); st = hinfo["state"].copy()
            st[flight] = FLIGHT
            # the robot feet that glide (> 0.3 m/s) while the human stands are still "stance" for the pinning: they must be stopped, not lifted
            info_glide = int(((st_robot == FLAT) & (st == SWING)).sum())
    ank_p = F["ank_p"]
    yaw_ref = np.arctan2(R0[:, 1, 0], R0[:, 0, 0])
    info = dict(params=p.as_dict(), frames=T, flight_frames=int(flight.sum()), state_counts={n: int((st == k).sum()) for k, n in ((FLAT, "FLAT"), (TOE, "TOE"), (SWING, "SWING"), (FLIGHT, "FLIGHT"))},
                human_targets=None if human is None else dict(scale=hinfo["scale"], offset_s=hinfo["offset_s"], offset_corr=hinfo["offset_corr"], track=hinfo["track"], glide_frames=info_glide))
    feet_mode = (p.root_mode == "feet")
    if feet_mode:
        # the pelvis lives where the human's feet are (centroids of the two ankle targets, 1 Hz low-pass): the glide of the SMPL-X world root is removed,
        # the yaw is still the reference's; the pelvis height is solved by the legs
        from scipy.ndimage import gaussian_filter1d
        cen = 0.5 * (human[:, 0] + human[:, 1]) if human is not None else np.repeat(rp0[:1, :2], T, 0)
        sig = M["fps"] / (2 * np.pi * p.reach_lp_hz)
        rp_feet = rp0.copy(); rp_feet[:, :2] = gaussian_filter1d(cen, sig, axis=0, mode="nearest")
    else:
        rp_feet = rp0
    info["state_counts_robot_ref"] = {n: int((st_robot == k).sum()) for k, n in ((FLAT, "FLAT"), (TOE, "TOE"), (SWING, "SWING"), (FLIGHT, "FLIGHT"))} if human is not None else None
    log(f"[contactret] contacts (human track): {info['state_counts']} (reference FK alone: {info['state_counts_robot_ref']}); human swing targets {'yes (scale %.2f, offset %+.2f s)' % (hinfo['scale'], hinfo['offset_s']) if human is not None else 'NO (fallback: original ankles)'}")
    # ---- per-foot targets (clipped to the robot's reach around the pelvis the feet define)
    def clip_reach(xy, k):
        d = xy - rp_feet[k, :2]; r = np.linalg.norm(d); return xy if r <= p.reach_m else rp_feet[k, :2] + d * (p.reach_m / r)
    pin_xy = ank_p[:, :, :2].copy(); pin_w = np.zeros((T, 2)); flat_w = np.zeros((T, 2)); toe_w = np.zeros((T, 2)); yaw_w = np.zeros((T, 2)); sw_w = np.zeros((T, 2)); sw_z = np.zeros((T, 2)); sw_xy = ank_p[:, :, :2].copy()
    # swing: follow the human (or the original) ankle xy; z: 3.5 cm above the floor + a clearance arc is left to the original joint motion (soft)
    for f in range(2):
        for a, b in runs_of_state(st[:, f], (FLAT, TOE)):
            tgt = clip_reach(human[a, f] if human is not None else rp_feet[a, :2] + (ank_p[a, f, :2] - rp0[a, :2]), a)   # no track: the original foot, relative to the start
            pin_xy[a:b, f] = tgt; pin_w[a:b, f] = 1.0
            flat_w[a:b, f] = (st[a:b, f] == FLAT).astype(float); toe_w[a:b, f] = (st[a:b, f] == TOE).astype(float); yaw_w[a:b, f] = 1.0
        for a, b in runs_of_state(st[:, f], (SWING,)):
            for k in range(a, b):
                u = (k - a + 1) / (b - a + 1)
                base = clip_reach(human[k, f] if human is not None else rp_feet[k, :2] + (ank_p[k, f, :2] - rp0[k, :2]), k)
                sw_xy[k, f] = base; sw_z[k, f] = gfloor[k] + 0.035 + 0.06 * np.sin(np.pi * u); sw_w[k, f] = 1.0
            # the last 5 swing frames: the foot must BE at the next stance pin (touchdown) -> strong target, no landing slip
            if b < T and pin_w[b, f] > 0:
                for k in range(max(a, b - 5), b):
                    sw_xy[k, f] = pin_xy[b, f]; sw_z[k, f] = gfloor[b] + 0.035; sw_w[k, f] = 1.0 + 30.0 * (k - (b - 5)) / 5.0
    sw_xy[sw_w == 0] = ank_p[sw_w == 0][:, :2]
    loc = Gm.model()["loc"]; toe_xy = np.zeros((T, 2, len(TOE_S), 2))
    for k in range(T):
        c, s_ = np.cos(yaw_ref[k]), np.sin(yaw_ref[k])
        for f in range(2):
            d = loc[f][TOE_S, :2]; toe_xy[k, f, :, 0] = pin_xy[k, f, 0] + c * d[:, 0] - s_ * d[:, 1]; toe_xy[k, f, :, 1] = pin_xy[k, f, 1] + s_ * d[:, 0] + c * d[:, 1]
    # ---- windows = everything except flights (padded)
    fl_runs = CT._edges(flight)[0], CT._edges(flight)[1]
    qn = q0.copy(); rpn = rp_feet.copy(); Rn = R0.copy(); info["windows"] = []
    zlo = max(0.58, float(np.percentile(rp0[:, 2], 1)) - 0.10); zhi = min(0.80, float(np.percentile(rp0[:, 2], 99)) + 0.05)
    z_ref = np.clip(rp0[:, 2], zlo, zhi)
    tilt_ref = np.zeros((T, 2))
    vmax = np.vstack([np.zeros((1, 29)), np.maximum(p.vel_ratio * g.w_max[None], np.abs(np.diff(q0, axis=0)) * fps)])
    # windows: one per stance phase of each foot (+- context), flights excluded; frames already solved by an earlier window are frozen in later ones
    wins = []
    for f in range(2):
        for a_, b_ in runs_of_state(st[:, f], (FLAT, TOE)):
            wins.append((max(0, a_ - 8), min(T, b_ + 8)))
    covered = np.zeros(T, bool)
    for a_, b_ in wins:
        covered[a_:b_] = True
    i = 0
    while i < T:
        if flight[i] or covered[i]:
            i += 1; continue
        j = i
        while j < T and not flight[j] and not covered[j]:
            j += 1
        if j - i > 10:   # long swing-only stretch: its own window (swing targets), in chunks
            for c0 in range(i, j, p.max_window):
                wins.append((max(0, c0 - 8), min(j, c0 + p.max_window + 8)))
        i = j
    solved = np.zeros(T, bool)
    for s_, e_ in sorted(wins):
        free = ~solved[s_:e_]; free[:2] = False; free[-2:] = False      # the two border frames of a window anchor to the current solution
        if s_ == 0: free[:2] = True
        if e_ == T: free[-2:] = True
        if free.sum() < 3:
            continue
        W = e_ - s_
        Td = dict(z_ref=z_ref[s_:e_], yaw_ref=yaw_ref[s_:e_], pin_w=pin_w[s_:e_], pin_xy=pin_xy[s_:e_], flat_w=flat_w[s_:e_], toe_w=toe_w[s_:e_], yaw_w=yaw_w[s_:e_], sw_w=sw_w[s_:e_], sw_xy=sw_xy[s_:e_], sw_z=sw_z[s_:e_],
                  floor=gfloor[s_:e_], tilt_ref=tilt_ref[s_:e_], vmax=vmax[s_:e_ + 1], col_C=None if col_C is None else col_C[s_:e_], free_mask=free, toe_xy=toe_xy[s_:e_])
        t1 = time.time(); qs_, rps_, Rs_, tm = solve_window(Mdl, p, rpn[s_:e_], Rn[s_:e_], qn[s_:e_], fps, Td, log=log)
        qn[s_:e_] = qs_; rpn[s_:e_] = rps_; Rn[s_:e_] = Rs_; solved[s_:e_] |= free
        info["windows"].append(dict(frames=[s_, e_], free=int(free.sum()), seconds=round(time.time() - t1, 1), **tm))
        log(f"[contactret] window {s_}-{e_} ({int(free.sum())} free): pin err {tm['pin_err_mm']:.1f} mm, flat err {tm['flat_err_mm']:.1f} mm, min clearance {tm['min_clear_mm']:.1f} mm, max|dq| {np.degrees(np.abs((qs_ - q0[s_:e_]) * free[:, None]).max()) if free.any() else 0:.1f} deg, {time.time() - t1:.1f}s")
    # ---- verification (exact FK): slip, flatness, floating, root path
    from scipy.spatial.transform import Rotation as Rot
    rq_out = Rot.from_matrix(Rn).as_quat()[:, [3, 0, 1, 2]]
    Fv = _fk(rpn, rq_out, qn); Hv = (Fv["sole"][..., 2] - Fv["radius"]) - gfloor[:, None, None]
    stance = np.isin(st, (FLAT, TOE))
    toe_ok = (np.abs(Hv[:, :, TOE_S]) < 0.010).all(-1) & (st == TOE)          # a toe stand counts as "on the floor" when its toe samples are
    flat_ok_new = (np.abs(Hv) < 0.010).all(-1) | toe_ok
    interior = stance.copy()
    for f in range(2):
        for a, b in runs_of_state(st[:, f], (FLAT, TOE)):
            interior[a, f] = False; interior[b - 1, f] = False          # touchdown / lift-off frames carry the transition by definition
    def slip_stats(F_):
        S = F_["sole"]; dt = 1.0 / fps; V = np.gradient(S[..., :2], dt, axis=0); low = (S[..., 2] - F_["radius"]).argmin(-1)
        v = np.take_along_axis(V, low[:, :, None, None].repeat(2, -1), axis=2)[:, :, 0, :]; sp = np.linalg.norm(v, axis=-1)
        m = interior if interior.sum() > 10 else stance
        return float(sp[m].mean()), float(np.percentile(sp[m], 95))
    s0, s95_0 = slip_stats(F); s1, s95_1 = slip_stats(Fv)
    Pv, Rv = SC.fk_bodies(rpn, rq_out, qn); P0, R0_ = SC.fk_bodies(rp0, M["root_q"], q0); Dv = SC.pair_distances(Pv, Rv, Mdl.T); D0 = SC.pair_distances(P0, R0_, Mdl.T)
    info.update(seconds=round(time.time() - t0, 1),
                slip_mean_mps=[s0, s1], slip_p95_mps=[s95_0, s95_1],
                flat_frac=[float((np.abs(H[stance]) < 0.010).mean()), float(flat_ok_new[stance].mean())],
                floating_min_mm=[float(H[stance].min() * 1e3), float(Hv[stance].min() * 1e3)],
                toe_frames=int((st == TOE).sum()), root_xy_max_dev_mm=float(np.abs(rpn[:, :2] - rp0[:, :2]).max() * 1e3), root_yaw_max_dev_deg=float(np.degrees(np.abs(np.arctan2(Rn[:, 1, 0], Rn[:, 0, 0]) - yaw_ref)).max()),
                min_clearance_mm=[float(D0.min() * 1e3), float(Dv.min() * 1e3)], max_dq_deg=float(np.degrees(np.abs(qn - q0).max())), changed_frames=int((np.abs(qn - q0).max(1) > 1e-9).sum()),
                root_z_change_max_mm=float(np.abs(rpn[:, 2] - rp0[:, 2]).max() * 1e3),
                root_path_m=[float(np.linalg.norm(np.diff(rp0[:, :2], axis=0), axis=1).sum()), float(np.linalg.norm(np.diff(rpn[:, :2], axis=0), axis=1).sum())])
    log(f"[contactret] slip {s0:.2f} -> {s1:.2f} m/s (p95 {s95_0:.2f} -> {s95_1:.2f}), flat {info['flat_frac'][0] * 100:.0f} -> {info['flat_frac'][1] * 100:.0f} %, floating min {info['floating_min_mm'][0]:.0f} -> {info['floating_min_mm'][1]:.0f} mm, "
        f"root path {info['root_path_m'][0]:.2f} -> {info['root_path_m'][1]:.2f} m (mode {p.root_mode}), max|dq| {info['max_dq_deg']:.1f} deg, clearance {info['min_clearance_mm'][0]:.0f} -> {info['min_clearance_mm'][1]:.0f} mm, {info['seconds']} s")
    return dict(root_p=rpn, root_q=rq_out, q=qn, info=info, state=st)

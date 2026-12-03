"""postprocess.selfcol - G1 self-collision geometry, detection and classification (PartyMimic V2.10).

Geometry = the group-3 collision capsules / spheres of the training & Sim2Sim MJCF (mjlab G1, the same collision model the policy is trained and
admitted in: contype = conaffinity = 1, self-collision ON).  Each geom is a segment (sphere = zero-length segment) + radius, fixed in its body frame.
Signed distance of a geom pair = closest segment-segment distance - r1 - r2  (exact for capsule/sphere pairs; < 0 = penetration depth).

Monitored pairs: every geom pair of DIFFERENT, NON-ADJACENT bodies that MuJoCo itself would collide (parent/child and the model's <exclude> pairs are
skipped, as in the simulator), minus "structural" pairs that already overlap / nearly touch in the zero pose (built-in mechanical neighbours, e.g. the
shoulder capsule vs the torso capsule).  Every pair carries a class:

    arm_arm     left arm  <-> right arm           (shoulder-yaw / elbow / wrist / hand capsules)
    leg_leg     left leg  <-> right leg           (hip / thigh / shin / knee brace / foot)
    hand_leg    arm (any side) <-> leg (any side)
    arm_torso   arm <-> pelvis / torso / head
    leg_torso   leg <-> pelvis / torso / head    (thigh / shin vs torso in deep crouches)

Pure numpy here (detection / metrics); the differentiable torch version used by the reconstruction lives in ``feasible.py`` and shares the tables.
"""
from __future__ import annotations

import numpy as np

CLASSES = ("arm_arm", "leg_leg", "hand_leg", "arm_torso", "leg_torso")
NEAR_M = 0.02            # near-collision band (m): 0 <= d < NEAR_M
STRUCT_M = 0.005         # zero-pose distance below which a pair is a built-in mechanical neighbour and is not monitored
_CACHE: dict = {}


def _part(body: str) -> str:
    if "shoulder" in body or "elbow" in body or "wrist" in body:
        return ("l" if body.startswith("left") else "r") + "arm"
    if "hip" in body or "knee" in body or "ankle" in body:
        return ("l" if body.startswith("left") else "r") + "leg"
    return "trunk"


def _klass(pa: str, pb: str) -> str | None:
    s = {pa, pb}
    if s == {"larm", "rarm"}:
        return "arm_arm"
    if s == {"lleg", "rleg"}:
        return "leg_leg"
    arm = any(p.endswith("arm") for p in s); leg = any(p.endswith("leg") for p in s); trunk = "trunk" in s
    if arm and leg:
        return "hand_leg"
    if arm and trunk:
        return "arm_torso"
    if leg and trunk:
        return "leg_torso"
    return None  # same limb chain (handled by MuJoCo adjacency / not a cross-limb event)


def tables(xml: str | None = None) -> dict:
    """capsule table of the G1 collision model + monitored pair list.  Body indices refer to the 30 tracked bodies (pelvis = 0), i.e. the order of
    ``body_pos_w`` in a native PartyMimic NPZ and of ``recon.G1Torch``."""
    key = xml or "default"
    if key in _CACHE:
        return _CACHE[key]
    import mujoco
    from .. import motion_fk as MF
    from ..motionproc.kin import quat_to_mat
    m = MF.load_g1_model(xml)
    bn = [m.body(i).name for i in range(1, m.nbody)]
    G = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_bodyid[g] == 0:
            continue
        t = int(m.geom_type[g]); R = quat_to_mat(m.geom_quat[g]); c = m.geom_pos[g].copy(); r = float(m.geom_size[g, 0])
        if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            a = R[:, 2] * m.geom_size[g, 1]; p0, p1 = c + a, c - a
        elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
            p0 = p1 = c
        else:
            continue
        b = int(m.geom_bodyid[g]) - 1
        G.append(dict(gid=g, name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), body=b, body_name=bn[b], part=_part(bn[b]), p0=p0, p1=p1, r=r))
    par = (m.body_parentid[1:] - 1).tolist()
    excl = set()
    for i in range(m.nexclude):
        s = int(m.exclude_signature[i]); excl.add(frozenset(((s >> 16) - 1, (s & 0xFFFF) - 1)))
    # zero pose (standing, arms down) for the structural-neighbour filter
    d = mujoco.MjData(m); d.qpos[:] = 0; d.qpos[3] = 1; d.qpos[2] = 0.8; mujoco.mj_kinematics(m, d)
    xp, xR = d.xpos[1:].copy(), d.xmat[1:].reshape(-1, 3, 3).copy()
    pairs, klass, skipped = [], [], []
    for i in range(len(G)):
        for j in range(i + 1, len(G)):
            a, b = G[i], G[j]
            if a["body"] == b["body"] or par[a["body"]] == b["body"] or par[b["body"]] == a["body"] or frozenset((a["body"], b["body"])) in excl:
                continue
            k = _klass(a["part"], b["part"])
            if k is None:
                continue
            P = [xp[g["body"]] + xR[g["body"]] @ g[e] for g in (a, b) for e in ("p0", "p1")]
            d0 = float(seg_dist(P[0], P[1], P[2], P[3])[0] - a["r"] - b["r"])
            if d0 < STRUCT_M:
                skipped.append((a["name"], b["name"], round(d0, 4)))
                continue
            pairs.append((i, j)); klass.append(k)
    pairs = np.array(pairs, int)
    T = dict(geoms=G, body=np.array([g["body"] for g in G]), p0=np.array([g["p0"] for g in G]), p1=np.array([g["p1"] for g in G]), r=np.array([g["r"] for g in G]),
             names=[g["name"] for g in G], part=[g["part"] for g in G], pairs=pairs, klass=np.array(klass), skipped_structural=skipped, body_names=bn)
    _CACHE[key] = T
    return T


# ------------------------------------------------------------------------------------------------------------------------------ segment distance
def seg_dist(p1, q1, p2, q2, eps=1e-12):
    """closest distance between segments [p1,q1] and [p2,q2] (broadcast over leading dims) -> (dist, s, t).  Ericson, Real-Time Collision Detection 5.1.9."""
    p1, q1, p2, q2 = (np.asarray(x, float) for x in (p1, q1, p2, q2))
    d1, d2, r = q1 - p1, q2 - p2, p1 - p2
    a = (d1 * d1).sum(-1); e = (d2 * d2).sum(-1); f = (d2 * r).sum(-1); c = (d1 * r).sum(-1); b = (d1 * d2).sum(-1)
    den = a * e - b * b
    s = np.where(den > eps, np.clip((b * f - c * e) / np.where(den > eps, den, 1), 0, 1), 0.0)
    t = np.where(e > eps, (b * s + f) / np.where(e > eps, e, 1), 0.0)
    s = np.where(t < 0, np.where(a > eps, np.clip(-c / np.where(a > eps, a, 1), 0, 1), 0), np.where(t > 1, np.where(a > eps, np.clip((b - c) / np.where(a > eps, a, 1), 0, 1), 0), s))
    t = np.clip(t, 0, 1)
    c1 = p1 + s[..., None] * d1; c2 = p2 + t[..., None] * d2
    return np.linalg.norm(c1 - c2, axis=-1), s, t


def geom_world(body_p, body_R, T=None):
    """body_p (F,30,3), body_R (F,30,3,3) -> segment end points (F,G,3) x2"""
    T = T or tables()
    Rb = body_R[:, T["body"]]; pb = body_p[:, T["body"]]
    return pb + np.einsum("fgij,gj->fgi", Rb, T["p0"]), pb + np.einsum("fgij,gj->fgi", Rb, T["p1"])


def pair_distances(body_p, body_R, T=None, chunk=2000):
    """signed distance (F,P) of every monitored pair (m)."""
    T = T or tables(); out = np.empty((len(body_p), len(T["pairs"])))
    i, j = T["pairs"][:, 0], T["pairs"][:, 1]; rr = T["r"][i] + T["r"][j]
    for a in range(0, len(body_p), chunk):
        A, B = geom_world(body_p[a:a + chunk], body_R[a:a + chunk], T)
        out[a:a + chunk] = seg_dist(A[:, i], B[:, i], A[:, j], B[:, j])[0] - rr
    return out


def quat_wxyz_to_R(q):
    q = np.asarray(q, float); q = q / np.linalg.norm(q, axis=-1, keepdims=True); w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1), np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def fk_bodies(root_p, root_q_wxyz, q):
    """MuJoCo FK of the 30 tracked bodies (F,30,3), (F,30,3,3)."""
    import mujoco
    from .. import motion_fk as MF
    m = _model(); d = mujoco.MjData(m); F = len(q); P = np.empty((F, m.nbody - 1, 3)); R = np.empty((F, m.nbody - 1, 3, 3))
    for k in range(F):
        d.qpos[:3] = root_p[k]; d.qpos[3:7] = root_q_wxyz[k]; d.qpos[7:] = q[k]; mujoco.mj_kinematics(m, d)
        P[k] = d.xpos[1:]; R[k] = d.xmat[1:].reshape(-1, 3, 3)
    return P, R


def _model():
    if "m" not in _CACHE:
        from .. import motion_fk as MF
        _CACHE["m"] = MF.load_g1_model()
    return _CACHE["m"]


# ------------------------------------------------------------------------------------------------------------------------------ analysis
def analyze(root_p, root_q_wxyz, q, fps=50.0, near=NEAR_M, D=None) -> dict:
    """per-frame / per-class self-collision analysis of a motion.  Returns arrays + a JSON-able summary."""
    T = tables()
    if D is None:
        P, R = fk_bodies(root_p, root_q_wxyz, q); D = pair_distances(P, R, T)
    F = len(D); out = dict(D=D, fps=fps)
    s = dict(frames=F, near_m=near, n_pairs=int(len(T["pairs"])), classes={})
    dmin = D.min(1); out["dmin"] = dmin
    s["min_dist_mm"] = float(dmin.min() * 1e3); s["min_dist_frame"] = int(dmin.argmin())
    w = T["pairs"][D.min(0).argmin()]; s["min_dist_pair"] = [T["names"][w[0]], T["names"][w[1]]]
    s["collision_frac"] = float((dmin < 0).mean()); s["near_frac"] = float((dmin < near).mean())
    s["max_pen_mm"] = float(max(0.0, -dmin.min()) * 1e3)
    for k in CLASSES:
        sel = T["klass"] == k
        if not sel.any():
            continue
        dk = D[:, sel].min(1); out[f"dmin_{k}"] = dk
        ev = events(dk < 0, fps)
        s["classes"][k] = dict(n_pairs=int(sel.sum()), collision_frac=float((dk < 0).mean()), near_frac=float((dk < near).mean()), min_dist_mm=float(dk.min() * 1e3),
                               min_frame=int(dk.argmin()), n_events=len(ev), events=ev[:40],
                               worst_pairs=worst_pairs(D[:, sel], T["pairs"][sel], T, 5))
    out["summary"] = s
    return out


def events(mask, fps, gap=3):
    """runs of True (merging gaps <= gap frames) -> [[start, end_inclusive, seconds]]"""
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    runs = [[idx[0], idx[0]]]
    for i in idx[1:]:
        if i - runs[-1][1] <= gap + 1:
            runs[-1][1] = i
        else:
            runs.append([i, i])
    return [[int(a), int(b), round((b - a + 1) / fps, 3)] for a, b in runs]


def worst_pairs(D, pairs, T, n=5):
    mn = D.min(0); o = np.argsort(mn)[:n]
    return [dict(pair=[T["names"][pairs[k, 0]], T["names"][pairs[k, 1]]], min_dist_mm=float(mn[k] * 1e3), frame=int(D[:, k].argmin()), collision_frames=int((D[:, k] < 0).sum())) for k in o]

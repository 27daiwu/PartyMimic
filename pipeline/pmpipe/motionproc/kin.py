"""motionproc.kin - kinematic features of a G1 motion: forward kinematics, mass-weighted CoM, centroidal angular momentum, foot sole points, other-contact heights.

Formal port of ``research/v27/C_phase/phase_kin.py`` (V2.7 stream C): same formulas, same numbers, no dependency on research scripts.
The MuJoCo model is used as a *static parameter table* (geom local poses, body masses / CoM offsets / inertias) plus plain ``mj_kinematics`` for FK; no contact solver.

All outputs are world frame (z up), SI units.  Body order = the 30 tracked links (pelvis first) of the PartyMimic NPZ.  Foot sole points follow
``contact_refine.geometry`` (14 capsule end points of the 7 foot collision capsules, sphere radius = capsule radius); heel / mid / toe tags use x in the ankle frame.
"""
from __future__ import annotations

import numpy as np
import mujoco

GRAV = 9.81
_TABLES: dict = {}
_FK: dict = {}


def g1_xml() -> str:
    from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
    return str(G1_XML)


# ------------------------------------------------------------------------------------------------------------------------------ rotations
def quat_to_mat(q):
    """wxyz (...,4) -> (...,3,3); sign-invariant."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z); R[..., 0, 1] = 2 * (x * y - z * w); R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w); R[..., 1, 1] = 1 - 2 * (x * x + z * z); R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w); R[..., 2, 1] = 2 * (y * z + x * w); R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def so3_log(R):
    """(...,3,3) -> (...,3) rotation vector (geodesic)."""
    c = np.clip((np.trace(R, axis1=-2, axis2=-1) - 1) / 2, -1, 1)
    ang = np.arccos(c)
    v = np.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1)
    s = np.sin(ang)
    k = np.where(s > 1e-6, ang / np.where(s > 1e-6, 2 * s, 1), 0.5)
    return v * k[..., None]


# ------------------------------------------------------------------------------------------------------------------------------ model tables
def model_tables(xml: str | None = None) -> dict:
    """masses / CoM offsets / body-frame inertias of the 30 tracked bodies, collision geoms (group 3).  Cached."""
    xml = xml or g1_xml()
    if xml in _TABLES:
        return _TABLES[xml]
    m = mujoco.MjModel.from_xml_path(xml)
    names = [m.body(i).name for i in range(1, m.nbody)]  # 30 tracked bodies, pelvis = 0
    mass = m.body_mass[1:].copy(); ipos = m.body_ipos[1:].copy(); iquat = m.body_iquat[1:].copy(); iner = m.body_inertia[1:].copy()
    Rb_i = quat_to_mat(iquat)  # inertial frame -> body frame
    Ibody = np.einsum("bij,bj,bkj->bik", Rb_i, iner, Rb_i)  # (30,3,3) inertia about body CoM in body axes
    geoms = []
    for g in range(m.ngeom):
        if m.geom_group[g] != 3:
            continue
        b = int(m.geom_bodyid[g]) - 1
        Rg = quat_to_mat(m.geom_quat[g]); pos = m.geom_pos[g].copy(); typ = int(m.geom_type[g]); size = m.geom_size[g].copy()
        if typ == mujoco.mjtGeom.mjGEOM_CAPSULE:
            ax = Rg[:, 2]; pts = np.stack([pos + size[1] * ax, pos - size[1] * ax]); r = size[0]
        elif typ == mujoco.mjtGeom.mjGEOM_SPHERE:
            pts = pos[None]; r = size[0]
        else:
            pts = pos[None]; r = float(size[0])
        geoms.append(dict(name=mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), body=b, pts=pts, r=float(r), type=typ))
    T = dict(names=names, mass=mass, ipos=ipos, Ibody=Ibody, geoms=geoms, total_mass=float(mass.sum()))
    _TABLES[xml] = T
    return T


def _pts_world(P, Rm, body, local):
    return P[:, body, :][:, None, :] + np.einsum("tij,nj->tni", Rm[:, body], local)


def sole_tags(T):
    """(2,14,3) local points in the ankle frame, capsule radius, tag per point (heel / mid / toe)."""
    names = T["names"]; loc = []; rad = None
    for side in ("left", "right"):
        b = names.index(f"{side}_ankle_roll_link"); pts = []
        for g in T["geoms"]:
            if g["body"] == b and "foot" in g["name"]:
                pts += list(g["pts"]); rad = g["r"]
        loc.append(np.array(pts))
    loc = np.array(loc)
    x = loc[0, :, 0]; order = np.argsort(x); tag = np.array(["mid"] * len(x), dtype="<U4"); tag[order[:4]] = "heel"; tag[order[-4:]] = "toe"
    return loc, rad, tag


# ------------------------------------------------------------------------------------------------------------------------------ features
def features_from_pose(P, Q, fps, T=None):
    """core kinematic features from body poses P (T,30,3), Q (T,30,4 wxyz).  CoM, CoM velocity / acceleration (np.gradient), body angular velocity (SO(3) central
    difference), centroidal angular momentum L about the CoM (orbital + spin), whole-body inertia and centroidal average angular velocity omega_c."""
    T_ = T or model_tables(); n = len(P); dt = 1.0 / fps
    Rm = quat_to_mat(Q)  # (n,30,3,3)
    xipos = P + np.einsum("tbij,bj->tbi", Rm, T_["ipos"])  # body CoM positions
    m = T_["mass"]; M = T_["total_mass"]
    com = np.einsum("b,tbi->ti", m, xipos) / M
    vb = np.gradient(xipos, dt, axis=0)
    vcom = np.einsum("b,tbi->ti", m, vb) / M
    acom = np.gradient(vcom, dt, axis=0)
    W = np.zeros((n, P.shape[1], 3))
    Rrel = np.einsum("tbij,tbkj->tbik", Rm[2:], Rm[:-2])  # R(t+1) R(t-1)^T
    W[1:-1] = so3_log(Rrel) / (2 * dt); W[0] = W[1]; W[-1] = W[-2]
    r = xipos - com[:, None, :]; v = vb - vcom[:, None, :]
    Lorb = np.einsum("b,tbi->ti", m, np.cross(r, v))
    Iw = np.einsum("tbij,bjk,tblk->tbil", Rm, T_["Ibody"], Rm)
    Lspin = np.einsum("tbij,tbj->tbi", Iw, W).sum(1)
    L = Lorb + Lspin
    I_tot = Iw.sum(1) + np.einsum("b,tbij->tij", m, (r ** 2).sum(-1)[..., None, None] * np.eye(3) - r[..., :, None] * r[..., None, :])
    omega_c = np.linalg.solve(I_tot, L[..., None])[..., 0]
    return dict(Rm=Rm, xipos=xipos, com=com, vcom=vcom, acom=acom, W=W, L=L, Lorb=Lorb, Lspin=Lspin, I_tot=I_tot, omega_c=omega_c)


def contact_geometry(P, Q, T=None):
    """lowest heights per region: sole (n,2,14,3) centres, sole_h (n,2,14), tag (14,), hand_h / elbow_h / knee_h (n,2), torso_h (n,), all_h (n,)."""
    T_ = T or model_tables(); Rm = quat_to_mat(Q); names = T_["names"]
    loc, rad, tag = sole_tags(T_)
    sole = np.stack([_pts_world(P, Rm, names.index(f"{s}_ankle_roll_link"), loc[i]) for i, s in enumerate(("left", "right"))], 1)
    out = dict(sole=sole, sole_h=sole[..., 2] - rad, tag=tag, sole_r=rad)

    def low(sel):
        hs = []
        for g in T_["geoms"]:
            if sel(g):
                pw = _pts_world(P, Rm, g["body"], g["pts"]); hs.append((pw[..., 2] - g["r"]).min(1))
        return np.min(hs, 0)
    out["hand_h"] = np.stack([low(lambda g, s=s: g["body"] in (names.index(f"{s}_wrist_pitch_link"), names.index(f"{s}_wrist_yaw_link"))) for s in ("left", "right")], 1)
    out["elbow_h"] = np.stack([low(lambda g, s=s: g["body"] in (names.index(f"{s}_elbow_link"), names.index(f"{s}_shoulder_yaw_link"))) for s in ("left", "right")], 1)
    out["knee_h"] = np.stack([low(lambda g, s=s: g["body"] == names.index(f"{s}_knee_link")) for s in ("left", "right")], 1)
    out["torso_h"] = low(lambda g: g["body"] in (names.index("torso_link"), names.index("pelvis")))
    out["all_h"] = low(lambda g: True)
    return out


# ------------------------------------------------------------------------------------------------------------------------------ FK
def _fk_model(xml=None):
    xml = xml or g1_xml()
    if xml not in _FK:
        m = mujoco.MjModel.from_xml_path(xml)
        _FK[xml] = (m, mujoco.MjData(m))
    return _FK[xml]


def fk_poses(root_pos, root_quat_wxyz, q, xml=None):
    """MuJoCo kinematics only -> body_pos_w (n,30,3), body_quat_w (n,30,4 wxyz), 30-body NPZ order (pelvis first), float64."""
    m, d = _fk_model(xml); n = len(q)
    P = np.empty((n, m.nbody - 1, 3)); Q = np.empty((n, m.nbody - 1, 4))
    for t in range(n):
        d.qpos[:3] = root_pos[t]; d.qpos[3:7] = root_quat_wxyz[t]; d.qpos[7:] = q[t]
        mujoco.mj_kinematics(m, d); P[t] = d.xpos[1:]; Q[t] = d.xquat[1:]
    return P, Q


def body_names(xml=None):
    return list(model_tables(xml)["names"])

"""motionproc.dyn - read-only dynamics / kinematic-feasibility diagnostics of a G1 reference motion (formal port of V2.7 stream B ``bdyn_lib.py`` / ``analyze.py`` /
``capacity.py`` / ``landing.py`` and of the SUMMARY section 2.3 reconciliation ``reconcile.py``).  NEVER modifies the motion.

Numbers are the same as stream B at the same口径 (regression: tests / REPORT): derivatives = Savitzky-Golay window 9, order 3 (``sg9``, default) or np.gradient (``fd``);
contact tolerance 0.025 m; inverse dynamics by ``mujoco.mj_inverse`` (no contacts / constraints, reflected armature added).

Caveats that every consumer must keep (SUMMARY section 1.3 / 4):
  * joint-torque ratios are very sensitive to the derivative operator (sg9 -> sg15 often -40..50 %); the NOISE FLOOR is ~1.2x: exceedances below 1.2x are not conclusions.
  * the flight (zero external wrench) torque solution is reliable; support-phase torques depend on the contact set (NNLS friction-pyramid distribution, mu 0.6).
  * jump capability is an UPPER-BOUND quasi-static virtual-work model (eta 0.6..1.0, linear torque-speed envelope), +-30 % uncertain, not validated in simulation.
  * CoM a_z of a flight depends on window and estimator -> always reported as a RANGE over 3 windows x 3 estimators.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache

import mujoco
import numpy as np
import yaml
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as R

G = 9.81
MODES = {"fd": ("fd", 9), "sg7": ("sg", 7), "sg9": ("sg", 9), "sg15": ("sg", 15)}
CTOL = 0.025          # contact-point tolerance above the frame's lowest collision point
TOL_CONTACT = 0.03    # m above the effective ground
TOL_FLIGHT_HI = 0.10  # an airborne run is a "true flight" when some frame is >= this high above the effective ground
LEG_L, LEG_R = list(range(6)), list(range(6, 12))
NOISE_FLOOR_RATIO = 1.2


# ------------------------------------------------------------------------------------------------------------------------------ hardware / model
class HW:
    """G1 29-DoF Rev 1.0 limits (pipeline/configs/hardware/g1_29dof_rev1_0.yaml, the single source of truth) + reflected armature (src/partymimic/g1/g1_constants.py numbers)."""
    A5020, A7520_14, A7520_22, A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425

    def __init__(self):
        from ..core import CONFIGS
        hw = yaml.safe_load(open(CONFIGS / "hardware" / "g1_29dof_rev1_0.yaml"))
        self.JN = [j["name"] for j in hw["joints"]]
        self.TAU_MAX = np.array([j["effort_nm"] for j in hw["joints"]]); self.W_MAX = np.array([j["velocity_rad_s"] for j in hw["joints"]])
        self.Q_LO = np.array([j["lower_rad"] for j in hw["joints"]]); self.Q_HI = np.array([j["upper_rad"] for j in hw["joints"]])
        a = {"hip_pitch": self.A7520_14, "hip_roll": self.A7520_22, "hip_yaw": self.A7520_14, "knee": self.A7520_22, "ankle_pitch": 2 * self.A5020, "ankle_roll": 2 * self.A5020,
             "waist_yaw": self.A7520_14, "waist_roll": 2 * self.A5020, "waist_pitch": 2 * self.A5020, "shoulder_pitch": self.A5020, "shoulder_roll": self.A5020,
             "shoulder_yaw": self.A5020, "elbow": self.A5020, "wrist_roll": self.A5020, "wrist_pitch": self.A4010, "wrist_yaw": self.A4010}
        self.ARMATURE = np.array([a[n.replace("left_", "").replace("right_", "").replace("_joint", "")] for n in self.JN])


@lru_cache(maxsize=1)
def hw() -> HW:
    return HW()


def load_model(with_armature: bool = True):
    from ..motion_fk import load_g1_model
    m = load_g1_model()
    if with_armature:
        m.dof_armature[6:] = hw().ARMATURE
    m.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)  # pure inverse dynamics
    return m


# ------------------------------------------------------------------------------------------------------------------------------ state / derivatives
def qpos_of(motion) -> np.ndarray:
    """(T,36) free-joint qpos (wxyz) with a sign-continuous root quaternion (does not change the rotation)."""
    T = motion.num_frames
    q = np.zeros((T, 36)); q[:, :3] = motion.root_pos; q[:, 3:7] = motion.root_quat_wxyz; q[:, 7:] = motion.joint_pos
    for i in range(1, T):
        if np.dot(q[i, 3:7], q[i - 1, 3:7]) < 0:
            q[i, 3:7] *= -1
    return q


def so3_vel_world(quat_wxyz, dt):
    r = R.from_quat(quat_wxyz[:, [1, 2, 3, 0]]); T = len(r); w = np.zeros((T, 3))
    w[1:-1] = (r[2:] * r[:-2].inv()).as_rotvec() / (2 * dt)
    w[0] = (r[1] * r[0].inv()).as_rotvec() / dt
    w[-1] = (r[-1] * r[-2].inv()).as_rotvec() / dt
    return w


def derivatives(q: np.ndarray, fps: float, mode: str = "fd", win: int = 9, order: int = 3) -> dict:
    """qvel (MuJoCo convention: world linear, BODY-frame angular), qacc, jerk.  'fd' = central differences (np.gradient, what the pipeline does), 'sg' = Savitzky-Golay."""
    dt = 1.0 / fps; quat = q[:, 3:7]; Rm = R.from_quat(quat[:, [1, 2, 3, 0]])
    if mode == "fd":
        v_lin = np.gradient(q[:, :3], dt, axis=0); a_lin = np.gradient(v_lin, dt, axis=0)
        w_w = so3_vel_world(quat, dt); al_w = np.gradient(w_w, dt, axis=0)
        jv = np.gradient(q[:, 7:], dt, axis=0); ja = np.gradient(jv, dt, axis=0); jerk = np.gradient(ja, dt, axis=0)
    else:
        sg = lambda x, d: savgol_filter(x, win, order, deriv=d, delta=dt, axis=0, mode="interp")
        v_lin, a_lin = sg(q[:, :3], 1), sg(q[:, :3], 2)
        w_raw = so3_vel_world(quat, dt); w_w, al_w = sg(w_raw, 0), sg(w_raw, 1)
        jv, ja = sg(q[:, 7:], 1), sg(q[:, 7:], 2)
        jerk = sg(q[:, 7:], 3) if order >= 3 else np.gradient(ja, dt, axis=0)
    qvel = np.concatenate([v_lin, Rm.inv().apply(w_w), jv], 1); qacc = np.concatenate([a_lin, Rm.inv().apply(al_w), ja], 1)
    return dict(qvel=qvel, qacc=qacc, jerk=jerk, w_world=w_w, alpha_world=al_w)


# ------------------------------------------------------------------------------------------------------------------------------ MuJoCo helpers
def foot_geom_ids(m):
    nm = lambda g: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    return [g for g in range(m.ngeom) if nm(g).startswith("left_foot")], [g for g in range(m.ngeom) if nm(g).startswith("right_foot")]


def collision_points(m, d):
    """capsule end centres / sphere centres of the group-3 collision geoms with radius -> pos(N,3), radius(N), geom id(N)."""
    P, Rad, Gid = [], [], []
    for g in range(m.ngeom):
        if m.geom_group[g] != 3:
            continue
        gt, r = m.geom_type[g], m.geom_size[g, 0]
        if gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
            ax = d.geom_xmat[g].reshape(3, 3)[:, 2]; hl = m.geom_size[g, 1]
            for s in (+1, -1):
                P.append(d.geom_xpos[g] + s * hl * ax); Rad.append(r); Gid.append(g)
        elif gt == mujoco.mjtGeom.mjGEOM_SPHERE:
            P.append(d.geom_xpos[g].copy()); Rad.append(r); Gid.append(g)
    return np.array(P), np.array(Rad), np.array(Gid)


def analyse_frames(m, q, qv, qa) -> dict:
    """per-frame inverse dynamics + CoM / angular momentum / collision points / ankle velocities."""
    T = len(q); d = mujoco.MjData(m); mass = m.body_mass.sum()
    keys = ["com", "vcom", "L", "tau_id", "pts_h", "ankleL", "ankleR", "vankleL", "vankleR", "pel_pos"]
    out = {k: [] for k in keys}; pts_all = []
    bL, bR = m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
    jac = np.zeros((3, m.nv))
    for t in range(T):
        d.qpos[:] = q[t]; d.qvel[:] = qv[t]; d.qacc[:] = qa[t]
        mujoco.mj_inverse(m, d); mujoco.mj_subtreeVel(m, d)
        out["com"].append(d.subtree_com[1].copy()); out["vcom"].append(d.subtree_linvel[1].copy()); out["L"].append(d.subtree_angmom[1].copy()); out["tau_id"].append(d.qfrc_inverse.copy())
        P, Rad, Gid = collision_points(m, d); pts_all.append((P, Rad, Gid)); out["pts_h"].append(P[:, 2] - Rad)
        out["ankleL"].append(d.xpos[bL].copy()); out["ankleR"].append(d.xpos[bR].copy()); out["pel_pos"].append(d.xpos[1].copy())
        for b, key in ((bL, "vankleL"), (bR, "vankleR")):
            mujoco.mj_jacBody(m, d, jac, None, b); out[key].append(jac @ qv[t])
    res = {k: np.array(v) for k, v in out.items()}
    res["pts"] = pts_all; res["mass"] = mass
    return res


def rows_to_wrench_com(tau_id, pel_pos, com, quat_wxyz):
    """free-joint generalised force -> (force world, torque about CoM world)."""
    F = tau_id[:, :3]; Rm = R.from_quat(quat_wxyz[:, [1, 2, 3, 0]]); Mp = Rm.apply(tau_id[:, 3:6])
    return F, Mp + np.cross(pel_pos - com, F)


def ground_estimate(A, com_speed, quiet_speed=0.15):
    """effective ground height of the reference: median lowest collision-point height over quiet frames (CoM speed < quiet_speed) -- the reference does NOT touch z=0 exactly."""
    h = A["pts_h"].min(1); quiet = com_speed < quiet_speed
    if quiet.sum() < 5:
        quiet = h <= np.percentile(h, 30)
    return float(np.median(h[quiet])), h


def runs_of(mask, min_len=1, gap=0):
    idx = np.where(mask)[0]
    if not len(idx):
        return []
    br = np.where(np.diff(idx) > gap + 1)[0] + 1
    return [(int(r[0]), int(r[-1])) for r in np.split(idx, br) if len(r) >= min_len]


def fit_parabola(t, c, g=G, free_g=False):
    """c(t) (T,3): x,y linear, z parabola with fixed g (or free a) -> fitted(T,3), params, residual(T,3)."""
    t0 = t - t.mean(); fit = np.zeros_like(c); par = {}
    for i in range(3):
        if i == 2 and not free_g:
            y = c[:, 2] + 0.5 * g * t0 ** 2; p = np.polyfit(t0, y, 1)
            fit[:, 2] = np.polyval(p, t0) - 0.5 * g * t0 ** 2; par["z"] = (p, -g)
        else:
            deg = 2 if (i == 2 and free_g) else 1; p = np.polyfit(t0, c[:, i], deg); fit[:, i] = np.polyval(p, t0)
            par["xyz"[i]] = (p, 2 * p[0] if deg == 2 else 0.0)
    return fit, par, c - fit


def contact_points_of(P, Rad, Gid, ground, tol, m):
    h = P[:, 2] - Rad; sel = np.where(h < ground + tol)[0]
    pts = P[sel].copy(); pts[:, 2] = P[sel, 2] - Rad[sel]
    return pts, m.geom_bodyid[Gid[sel]], sel


def convex_hull_dist(pts_xy, p):
    """signed distance (m) of p to the convex hull of pts_xy (negative = inside); handles < 3 points."""
    from scipy.spatial import ConvexHull
    pts_xy = np.unique(np.round(pts_xy, 6), axis=0)
    if len(pts_xy) == 1:
        return float(np.linalg.norm(p - pts_xy[0]))
    if len(pts_xy) == 2 or np.linalg.matrix_rank(pts_xy - pts_xy.mean(0), tol=1e-7) < 2:
        a = pts_xy[np.argmin(pts_xy @ (pts_xy.max(0) - pts_xy.min(0)))]; b = pts_xy[np.argmax(pts_xy @ (pts_xy.max(0) - pts_xy.min(0)))]
        ab = b - a; s = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        return float(np.linalg.norm(p - (a + s * ab)))
    hull = ConvexHull(pts_xy); sd = hull.equations[:, :2] @ p + hull.equations[:, 2]
    if np.all(sd <= 0):
        return float(sd.max())
    V = pts_xy[hull.vertices]; best = 1e9
    for i in range(len(V)):
        a, b = V[i], V[(i + 1) % len(V)]; ab = b - a; s = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
        best = min(best, np.linalg.norm(p - (a + s * ab)))
    return float(best)


def wrench_feasibility(pts, com, F, Mc, mu, mass, n_edges=8):
    """Does a unilateral friction-pyramid force distribution on ``pts`` exist producing the net wrench (F, Mc about CoM)?  NNLS over pyramid edges.
    -> (contact forces f(N,3), residual force (3), residual moment (3))."""
    from scipy.optimize import nnls
    N = len(pts); ang = np.linspace(0, 2 * np.pi, n_edges, endpoint=False); cols = []
    for i in range(N):
        r = pts[i] - com
        for a in ang:
            e = np.array([mu * np.cos(a), mu * np.sin(a), 1.0]); cols.append(np.concatenate([e, np.cross(r, e)]))
    A = np.array(cols).T
    w = np.concatenate([np.ones(3) / (mass * G), np.ones(3) / (mass * G * 0.1)]); b = np.concatenate([F, Mc])
    lam, _ = nnls(A * w[:, None], b * w, maxiter=2000); res = A @ lam - b; f = np.zeros((N, 3))
    for i in range(N):
        for k, a in enumerate(ang):
            f[i] += lam[i * n_edges + k] * np.array([mu * np.cos(a), mu * np.sin(a), 1.0])
    return f, res[:3], res[3:]


def mdiag_and_M(m, d):
    M = np.zeros((m.nv, m.nv)); mujoco.mj_fullM(m, d, M); return M


def zero_wrench_joint_torque(m, d, q, qv, qa):
    """joint torques when the root acceleration is solved so that the net external wrench is zero (true free flight)."""
    d.qpos[:] = q; d.qvel[:] = qv; qa = qa.copy(); qa[:6] = 0; d.qacc[:] = qa
    mujoco.mj_inverse(m, d); res = d.qfrc_inverse.copy(); M = mdiag_and_M(m, d)
    qa[:6] = -np.linalg.solve(M[:6, :6], res[:6]); d.qacc[:] = qa; mujoco.mj_inverse(m, d)
    return d.qfrc_inverse.copy(), qa[:6]


def ballistic_replay(m, q, qv, qa, fps, a, b, sub=10):
    """From frame a integrate the pelvis free joint under zero external wrench while the 29 joints follow the reference -> root pos, root quat, CoM for a..b."""
    dt = 1.0 / fps; hs = dt / sub; d = mujoco.MjData(m); qs = q[a].copy(); vs = qv[a].copy()
    P, Qt, C = [qs[:3].copy()], [qs[3:7].copy()], []
    d.qpos[:] = qs; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); C.append(d.subtree_com[1].copy())
    for t in range(a, b):
        for s in range(sub):
            f = s / sub
            qs[7:] = q[t, 7:] + f * (q[t + 1, 7:] - q[t, 7:]); vs[6:] = qv[t, 6:] + f * (qv[t + 1, 6:] - qv[t, 6:])
            aj = qa[t, 6:] + f * (qa[t + 1, 6:] - qa[t, 6:])
            d.qpos[:] = qs; d.qvel[:] = vs; d.qacc[:] = np.concatenate([np.zeros(6), aj])
            mujoco.mj_inverse(m, d); M = mdiag_and_M(m, d)
            vs[:6] += -np.linalg.solve(M[:6, :6], d.qfrc_inverse[:6]) * hs
            mujoco.mj_integratePos(m, qs, vs, hs)
        qs[7:] = q[t + 1, 7:]; d.qpos[:] = qs; d.qvel[:] = vs
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_comVel(m, d); mujoco.mj_subtreeVel(m, d)
        P.append(qs[:3].copy()); Qt.append(qs[3:7].copy()); C.append(d.subtree_com[1].copy())
    return np.array(P), np.array(Qt), np.array(C)


def geodesic_deg(q1, q2):
    r1 = R.from_quat(q1[:, [1, 2, 3, 0]]); r2 = R.from_quat(q2[:, [1, 2, 3, 0]])
    return np.degrees((r1.inv() * r2).magnitude())


def fcap_vertical(m, d, q, stance_pts_by_foot, tau_avail):
    """static upper bound of the total vertical GRF the stance legs can push with (joint-torque limited, pelvis as base)."""
    d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); tot = 0.0; jac = np.zeros((3, m.nv))
    for foot, pts in stance_pts_by_foot.items():
        if len(pts) == 0:
            continue
        body = m.body("left_ankle_roll_link" if foot == "L" else "right_ankle_roll_link").id
        mujoco.mj_jac(m, d, jac, None, pts.mean(0), body)
        idx = LEG_L if foot == "L" else LEG_R
        jz = np.abs(jac[2, [6 + j for j in idx]]); ta = tau_avail[idx]; ratios = ta[jz > 1e-3] / jz[jz > 1e-3]
        tot += ratios.min() if len(ratios) else 0.0
    return tot


# ------------------------------------------------------------------------------------------------------------------------------ kinematic feasibility
def kin_feasibility(q: np.ndarray, qv: np.ndarray, qa: np.ndarray, jerk: np.ndarray, ankle_speed=None) -> dict:
    """joint-limit / velocity / acceleration / jerk statistics of one derivative operator (B ``kin`` block)."""
    H = hw(); dj = q[:, 7:]; over = np.maximum(H.Q_LO - dj, 0) + np.maximum(dj - H.Q_HI, 0)
    jv, ja = qv[:, 6:], qa[:, 6:]; vr = np.abs(jv) / H.W_MAX
    out = dict(limit_viol_frames_frac=float((over.max(1) > 1e-6).mean()), limit_viol_max_rad=float(over.max()), limit_viol_worst=[H.JN[int(np.argmax(over.max(0)))], int(np.argmax(over.max(1)))],
               limit_viol_joint_frac={H.JN[j]: float((over[:, j] > 1e-6).mean()) for j in range(29) if (over[:, j] > 1e-6).any()},
               vel_over_frames_frac=float((vr.max(1) > 1).mean()), vel_over_jointframes_frac=float((vr > 1).mean()), vel_ratio_max=float(vr.max()),
               vel_ratio_worst=[H.JN[int(np.argmax(vr.max(0)))], int(np.argmax(vr.max(1)))], vel_ratio_p99=float(np.percentile(vr.max(1), 99)),
               vel_over_joint_frac={H.JN[j]: float((vr[:, j] > 1).mean()) for j in range(29) if (vr[:, j] > 1).any()},
               root_lin_speed_max=float(np.linalg.norm(qv[:, :3], axis=1).max()), root_lin_speed_p99=float(np.percentile(np.linalg.norm(qv[:, :3], axis=1), 99)),
               root_ang_speed_max=float(np.linalg.norm(qv[:, 3:6], axis=1).max()), root_ang_speed_p99=float(np.percentile(np.linalg.norm(qv[:, 3:6], axis=1), 99)),
               root_ang_worst_frame=int(np.linalg.norm(qv[:, 3:6], axis=1).argmax()),
               joint_acc_max=float(np.abs(ja).max()), joint_acc_p99=float(np.percentile(np.abs(ja), 99)), joint_jerk_p99=float(np.percentile(np.abs(jerk), 99)), joint_jerk_max=float(np.abs(jerk).max()))
    if ankle_speed is not None:
        out["ankle_speed_max"] = float(ankle_speed.max()); out["ankle_speed_p99"] = float(np.percentile(ankle_speed, 99))
    return out


def kin_both_operators(motion) -> dict:
    """SUMMARY 1.3: over-speed statistics with BOTH sg9 and np.gradient (and the archived NPZ ``joint_vel`` when the motion was loaded from an NPZ)."""
    q = qpos_of(motion); out = {}
    for mode in ("sg9", "fd"):
        mn, w = MODES[mode]; d = derivatives(q, motion.fps, mn, w); out[mode] = kin_feasibility(q, d["qvel"], d["qacc"], d["jerk"])
    L = getattr(motion, "_loaded", None)
    if L is not None and L.get("joint_vel") is not None:
        vr = np.abs(L["joint_vel"].astype(float)) / hw().W_MAX
        out["archived_npz_joint_vel"] = dict(vel_over_frames_frac=float((vr.max(1) > 1).mean()), vel_ratio_max=float(vr.max()), vel_ratio_p99=float(np.percentile(vr.max(1), 99)),
                                             vel_ratio_worst=[hw().JN[int(np.argmax(vr.max(0)))], int(np.argmax(vr.max(1)))])
    return out


# ============================================================================================================================== analysis (stream-B ``analyze.py``)
def analyse(motion, mode="sg9", flights_override=None):
    """Stream-B analysis of a Motion at one derivative operator -> (metrics dict, per-frame series dict).  ``flights_override``: list of [start, end) frame windows
    (e.g. the C-stream phase windows) replacing the B 3-cm / 10-cm airborne classification (default None = B definition, used for the B regression)."""
    mname, win = MODES[mode]
    H = hw(); JN, TAU_MAX, W_MAX, Q_LO, Q_HI = H.JN, H.TAU_MAX, H.W_MAX, H.Q_LO, H.Q_HI
    m = load_model()
    q = qpos_of(motion); fps = motion.fps
    der = derivatives(q, fps, mname, win)
    qv, qa = der["qvel"], der["qacc"]
    T = len(q); dt = 1 / fps; t = np.arange(T) / fps
    A = analyse_frames(m, q, qv, qa)
    mass = A["mass"]; com = A["com"]; vcom = A["vcom"]; mg = mass * G
    F, Mc = rows_to_wrench_com(A["tau_id"], A["pel_pos"], com, q[:, 3:7])
    ground, hmin = ground_estimate(A, np.linalg.norm(np.gradient(com, dt, axis=0), axis=1))  # mode-independent CoM speed for the quiet-frame selection
    h_rel = hmin - ground
    airborne = h_rel > TOL_CONTACT
    # classify
    phase = np.zeros(T, int)  # 0 support/contact, 1 flight, 2 hover(low airborne)
    flights = []
    for (a, b) in runs_of(airborne, 1):
        kind = 1 if h_rel[a:b + 1].max() >= TOL_FLIGHT_HI and (b - a + 1) >= 3 else 2
        phase[a:b + 1] = kind
        if kind == 1:
            flights.append((a, b))
    if flights_override is not None:  # e.g. the C-stream phase windows [start, end) -> inclusive (a, b)
        flights = [(int(a), int(b) - 1) for a, b in flights_override]; phase[:] = 0
        for a, b in flights:
            phase[a:b + 1] = 1
    out = dict(mode=mode, T=T, fps=fps, mass=mass, ground_est_m=ground, flights=flights)

    # ---------------------------------------------------------------- kinematic feasibility (this derivative mode)
    dj = q[:, 7:]
    over = np.maximum(Q_LO - dj, 0) + np.maximum(dj - Q_HI, 0)
    jv, ja = qv[:, 6:], qa[:, 6:]
    vr = np.abs(jv) / W_MAX
    out["kin"] = dict(
        limit_viol_frames_frac=float((over.max(1) > 1e-6).mean()), limit_viol_max_rad=float(over.max()),
        limit_viol_worst=[JN[int(np.argmax(over.max(0)))], int(np.argmax(over.max(1)))],
        limit_viol_joint_frac={JN[j]: float((over[:, j] > 1e-6).mean()) for j in range(29) if (over[:, j] > 1e-6).any()},
        vel_over_frames_frac=float((vr.max(1) > 1).mean()), vel_over_jointframes_frac=float((vr > 1).mean()),
        vel_ratio_max=float(vr.max()), vel_ratio_worst=[JN[int(np.argmax(vr.max(0)))], int(np.argmax(vr.max(1)))],
        vel_ratio_p99=float(np.percentile(vr.max(1), 99)),
        vel_over_joint_frac={JN[j]: float((vr[:, j] > 1).mean()) for j in range(29) if (vr[:, j] > 1).any()},
        root_lin_speed_max=float(np.linalg.norm(qv[:, :3], axis=1).max()), root_lin_speed_p99=float(np.percentile(np.linalg.norm(qv[:, :3], axis=1), 99)),
        root_ang_speed_max=float(np.linalg.norm(qv[:, 3:6], axis=1).max()), root_ang_speed_p99=float(np.percentile(np.linalg.norm(qv[:, 3:6], axis=1), 99)),
        root_ang_worst_frame=int(np.linalg.norm(qv[:, 3:6], axis=1).argmax()),
        ankle_speed_max=float(max(np.linalg.norm(A["vankleL"], axis=1).max(), np.linalg.norm(A["vankleR"], axis=1).max())),
        ankle_speed_p99=float(np.percentile(np.concatenate([np.linalg.norm(A["vankleL"], axis=1), np.linalg.norm(A["vankleR"], axis=1)]), 99)),
        joint_acc_max=float(np.abs(ja).max()), joint_acc_p99=float(np.percentile(np.abs(ja), 99)),
        joint_jerk_p99=float(np.percentile(np.abs(der["jerk"]), 99)), joint_jerk_max=float(np.abs(der["jerk"]).max()),
    )
    # ---------------------------------------------------------------- flight self-consistency
    fl_out = []
    d = mujoco.MjData(m)
    tau_zw = np.full((T, 29), np.nan)  # zero-wrench-consistent joint torques (airborne frames only)
    for k, (a, b) in enumerate(flights):
        sl = slice(a, b + 1); tt = t[sl]
        fit, par, res = fit_parabola(tt, com[sl], G, False)
        fit_f, par_f, res_f = fit_parabola(tt, com[sl], G, True)
        # angular momentum drift in flight
        Lf = A["L"][sl]; Lm = np.linalg.norm(Lf, axis=1)
        dL = np.linalg.norm(Lf - Lf[0], axis=1)
        # net wrench needed in flight
        Ff = F[sl] / mg
        # ballistic replay of the root (joints follow the reference)
        rep = {}
        for off in (0, 2, 4):
            aa = a + off
            if b - aa < 3:
                continue
            Pp, Qq, Cc = ballistic_replay(m, q, qv, qa, fps, aa, b)
            rep[off] = dict(rot_err_end_deg=float(geodesic_deg(Qq[-1:], q[b:b + 1, 3:7])[0]),
                            rot_err_max_deg=float(geodesic_deg(Qq, q[aa:b + 1, 3:7]).max()),
                            com_err_end_m=float(np.linalg.norm(Cc[-1] - com[b])), com_err_max_m=float(np.linalg.norm(Cc - com[aa:b + 1], axis=1).max()),
                            root_err_end_m=float(np.linalg.norm(Pp[-1] - q[b, :3])))
            if off == 0:
                rep0 = (Pp, Qq, Cc)
        # tilt of pelvis rotation: total reference rotation in flight vs predicted (about each world axis)
        ang_ref = R.from_quat(q[b, 3:7][[1, 2, 3, 0]]) * R.from_quat(q[a, 3:7][[1, 2, 3, 0]]).inv()
        ang_pred = R.from_quat(rep0[1][-1][[1, 2, 3, 0]]) * R.from_quat(rep0[1][0][[1, 2, 3, 0]]).inv() if 0 in rep else None
        # integrated reference rotation (ω integral) to count turns
        wint = (der["w_world"][sl] * dt).sum(0)
        for i in range(a, b + 1):
            tz, _ = zero_wrench_joint_torque(m, d, q[i], qv[i], qa[i]); tau_zw[i] = tz[6:]
        tr = np.abs(tau_zw[sl]) / TAU_MAX
        pw = np.abs(tau_zw[sl] * jv[sl])
        fl_out.append(dict(
            frames=[a, b], t=[float(t[a]), float(t[b])], duration_s=float((b - a + 1) * dt), apex_com_rise_m=float(com[sl, 2].max() - com[a, 2]),
            min_foot_clear_m=float(h_rel[sl].max()), vz_takeoff=float(vcom[a, 2]), vz_landing=float(vcom[b, 2]),
            parabola_fixed_g_rms_m=[float(np.sqrt((res[:, i] ** 2).mean())) for i in range(3)], parabola_fixed_g_max_m=float(np.abs(res).max()),
            parabola_free_a_z=float(par_f["z"][1]), parabola_free_a_rms_z=float(np.sqrt((res_f[:, 2] ** 2).mean())),
            Fz_over_mg_rms=float(np.sqrt((Ff[:, 2] ** 2).mean())), F_over_mg_max=float(np.linalg.norm(Ff, axis=1).max()),
            F_over_mg_mean=float(np.linalg.norm(Ff, axis=1).mean()), F_over_mg_max_frame=int(a + np.linalg.norm(Ff, axis=1).argmax()),
            Fz_over_mg_min=float(Ff[:, 2].min()), Fz_over_mg_max=float(Ff[:, 2].max()),
            Mc_rms_Nm=float(np.sqrt((np.linalg.norm(Mc[sl], axis=1) ** 2).mean())),
            L_mean=float(Lm.mean()), L_vec_start=[float(x) for x in Lf[0]], L_vec_end=[float(x) for x in Lf[-1]],
            L_drift_max=float(dL.max()), L_drift_over_Lmean=float(dL.max() / max(Lm.mean(), 1e-9)),
            replay=rep, pelvis_rot_ref_deg=float(np.degrees(ang_ref.magnitude())), omega_world_integral_deg=[float(x) for x in np.degrees(wint)],
            zw_torque_ratio_max=float(tr.max()), zw_torque_worst=[JN[int(np.unravel_index(tr.argmax(), tr.shape)[1])], int(a + np.unravel_index(tr.argmax(), tr.shape)[0])],
            zw_torque_over1_frac=float((tr.max(1) > 1).mean()),
            zw_torque_peak_by_joint={JN[j]: float(np.abs(tau_zw[sl, j]).max()) for j in range(29)},
        ))
    out["flight_detail"] = fl_out

    # ---------------------------------------------------------------- support phase: CoP / friction / wrench feasibility
    com_out = np.full(T, np.nan)
    cop = np.full((T, 2), np.nan); cop_out = np.full(T, np.nan); fric = np.full(T, np.nan)
    res_f = {mu: np.full((T, 2), np.nan) for mu in (0.6, 1.0)}
    tau_sup = np.full((T, 29), np.nan)
    nct = np.zeros(T, int)
    fcap = np.full(T, np.nan)
    wrench_sol = {0.6: np.full((T, 6), np.nan), 1.0: np.full((T, 6), np.nan)}
    jacp = np.zeros((3, m.nv))
    tau_avail_env = lambda w: np.maximum(TAU_MAX * (1 - np.abs(w) / W_MAX), 0.05 * TAU_MAX)
    for i in range(T):
        P, Rad, Gid = A["pts"][i]
        if phase[i] == 1:   # true flight: no ground contact by definition
            continue
        gi = hmin[i]        # local ground = lowest collision point of this frame (the reference floats 1-7 cm above z=0, see REPORT)
        pts, bodies, sel = contact_points_of(P, Rad, Gid, gi, CTOL, m)
        nct[i] = len(pts)
        # feet stance points for capacity
        bl, br = m.body("left_ankle_roll_link").id, m.body("right_ankle_roll_link").id
        st = {"L": pts[bodies == bl], "R": pts[bodies == br]}
        if len(pts) == 0:
            continue
        fcap[i] = fcap_vertical(m, d, q[i], st, tau_avail_env(jv[i]))
        c = com[i]; Fi, Mi = F[i], Mc[i]
        com_out[i] = convex_hull_dist(pts[:, :2], c[:2])
        if Fi[2] > 0.05 * mg:
            rz = gi - c[2]
            px = c[0] + (rz * Fi[0] - Mi[1]) / Fi[2] * 1.0 - 0  # derived below (kept explicit)
            # torque about CoM: Mc = (p-c) x F  ->  Mcx = ry Fz - rz Fy ; Mcy = rz Fx - rx Fz
            ry = (Mi[0] + rz * Fi[1]) / Fi[2]; rx = (rz * Fi[0] - Mi[1]) / Fi[2]
            p = np.array([c[0] + rx, c[1] + ry])
            cop[i] = p
            cop_out[i] = convex_hull_dist(pts[:, :2], p)
            fric[i] = np.linalg.norm(Fi[:2]) / Fi[2]
        for mu in (0.6, 1.0):
            f, rF, rM = wrench_feasibility(pts, c, Fi, Mi, mu, mass)
            res_f[mu][i] = [np.linalg.norm(rF) / mg, np.linalg.norm(rM)]
            wrench_sol[mu][i] = np.concatenate([f.sum(0), np.cross(pts - c, f).sum(0)])
            if mu == 0.6 or True:
                # joint torque with the NNLS contact forces removed
                d.qpos[:] = q[i]; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
                tau = A["tau_id"][i].copy()
                for pj, bj, fj in zip(pts, bodies, f):
                    mujoco.mj_jac(m, d, jacp, None, pj, int(bj))
                    tau = tau - jacp.T @ fj
                if mu == 0.6:
                    tau_sup[i] = tau[6:]
    out["support"] = dict(
        n_support_frames=int((nct > 0).sum()),
        Fz_neg_frac=float((F[(nct > 0), 2] < 0).mean()) if (nct > 0).any() else None,
        com_out_gt3cm_frac=float((com_out[np.isfinite(com_out)] > 0.03).mean()), com_out_p95_cm=float(np.nanpercentile(com_out, 95) * 100), com_out_max_cm=float(np.nanmax(com_out) * 100),
        cop_eval_frames=int(np.isfinite(cop_out).sum()),
        cop_out_gt1cm_frac=float((cop_out[np.isfinite(cop_out)] > 0.01).mean()), cop_out_gt3cm_frac=float((cop_out[np.isfinite(cop_out)] > 0.03).mean()),
        cop_out_max_cm=float(np.nanmax(cop_out) * 100) if np.isfinite(cop_out).any() else None,
        cop_out_p95_cm=float(np.nanpercentile(cop_out, 95) * 100) if np.isfinite(cop_out).any() else None,
        fric_gt06_frac=float((fric[np.isfinite(fric)] > 0.6).mean()), fric_gt10_frac=float((fric[np.isfinite(fric)] > 1.0).mean()),
        fric_max=float(np.nanmax(fric)) if np.isfinite(fric).any() else None,
    )
    for mu in (0.6, 1.0):
        rr = res_f[mu]; ok = np.isfinite(rr[:, 0])
        bad = ok & ((rr[:, 0] > 0.1) | (rr[:, 1] > 3.3))
        out["support"][f"wrench_infeasible_frac_mu{mu}"] = float(bad.sum() / max(ok.sum(), 1))
        out["support"][f"wrench_res_F_over_mg_p95_mu{mu}"] = float(np.nanpercentile(rr[:, 0], 95)) if ok.any() else None
        out["support"][f"wrench_res_M_Nm_p95_mu{mu}"] = float(np.nanpercentile(rr[:, 1], 95)) if ok.any() else None
        out["support"][f"wrench_res_F_over_mg_max_mu{mu}"] = float(np.nanmax(rr[:, 0])) if ok.any() else None

    # combined joint torque estimate: flight -> zero wrench; support -> NNLS(mu=0.6) assisted; hover -> zero-wrench (no contact points)
    tau_all = np.where(np.isfinite(tau_zw), tau_zw, tau_sup)
    # hover/no-contact frames that are not flights: zero-wrench torque
    for i in range(T):
        if not np.isfinite(tau_all[i, 0]):
            tz, _ = zero_wrench_joint_torque(m, d, q[i], qv[i], qa[i]); tau_all[i] = tz[6:]
    tr = np.abs(tau_all) / TAU_MAX
    # torque-speed envelope (assumption: tau <= tau_max (1-|w|/w_max))
    env = np.abs(tau_all) / np.maximum(TAU_MAX * (1 - np.abs(jv) / W_MAX), 1e-3)
    infeas_sup = np.zeros(T, bool)
    ok = np.isfinite(res_f[0.6][:, 0])
    infeas_sup[ok] = (res_f[0.6][ok, 0] > 0.1) | (res_f[0.6][ok, 1] > 3.3)
    out["torque"] = dict(
        peak_by_joint_Nm={JN[j]: float(np.abs(tau_all[:, j]).max()) for j in range(29)},
        peak_ratio_by_joint={JN[j]: float(tr[:, j].max()) for j in range(29)},
        ratio_max=float(tr.max()), ratio_worst=[JN[int(np.unravel_index(tr.argmax(), tr.shape)[1])], int(np.unravel_index(tr.argmax(), tr.shape)[0])],
        over1_frames_frac=float((tr.max(1) > 1).mean()), over1_jointframes_frac=float((tr > 1).mean()),
        over1_joint_frac={JN[j]: float((tr[:, j] > 1).mean()) for j in range(29) if (tr[:, j] > 1).any()},
        env_over1_frames_frac=float((env.max(1) > 1).mean()),
        ratio_p99=float(np.percentile(tr.max(1), 99)),
        ratio_max_flight=float(np.nanmax(np.abs(tau_zw) / TAU_MAX)) if np.isfinite(tau_zw).any() else None,
        ratio_max_support=float(np.nanmax(np.abs(tau_sup) / TAU_MAX)) if np.isfinite(tau_sup).any() else None,
    )
    # ---------------------------------------------------------------- take-off / landing
    ev = []
    ankleL, ankleR = A["vankleL"], A["vankleR"]
    for k, (a, b) in enumerate(flights):
        lo = max(0, a - int(0.7 * fps))
        p0 = lo + int(np.argmin(com[lo:a + 1, 2]))
        push = slice(p0, a + 1)
        Fz = F[push, 2]; vz = vcom[push, 2]
        J = np.trapezoid(F[push, 2] - mg, dx=dt)
        Wcom = np.trapezoid(F[push, 2] * vz, dx=dt)
        Pcom = F[push, 2] * vz
        # joint power in push-off: leg joints, positive part, support-assisted torque
        pw = tau_all[push, :12] * jv[push, :12]
        Pleg = np.clip(pw, 0, None).sum(1)
        P_rated = np.sum(TAU_MAX[:12] * W_MAX[:12]) / 4.0
        capF = fcap[push]
        # dynamic capability (energy): sum (Fcap - mg) vz dt over push-off vs reference (Fz - mg) vz dt
        vzp = np.clip(vz, 0, None)
        Wref = np.sum((F[push, 2] - mg) * vzp) * dt
        Wcap = np.nansum((np.nan_to_num(capF, nan=0.0) - mg) * vzp) * dt
        KE = 0.5 * mass * vcom[a, 2] ** 2
        # rotation: angular momentum gained in push-off & ground-torque feasibility
        dLv = A["L"][a] - A["L"][p0]
        Mf = wrench_sol[0.6][push, 3:6]; Mf1 = wrench_sol[1.0][push, 3:6]
        dL_ach = np.nansum(Mf, axis=0) * dt; dL_ach1 = np.nansum(Mf1, axis=0) * dt
        dL_need = np.nansum(Mc[push], axis=0) * dt
        # inertia about L direction at takeoff: I = |L|/|omega_cm| not available -> use pelvis w; report |L| and root w
        landing = slice(b + 1, min(T, b + 1 + int(0.5 * fps)))
        lz = np.arange(landing.start, landing.stop)
        cz_min_idx = landing.start + int(np.argmin(com[landing, 2])) if landing.stop > landing.start else b + 1
        d_drop = float(com[b + 1, 2] - com[cz_min_idx, 2]) if b + 1 < T else np.nan
        vtd = float(vcom[b + 1, 2]) if b + 1 < T else np.nan
        vtd_best = float(min(vcom[b:min(T, b + 3), 2]))
        Fz_land = F[landing, 2] / mg
        Favg_ref = mass * (vtd ** 2 / (2 * max(d_drop, 1e-3)) + G) if np.isfinite(d_drop) else np.nan
        cap_land = np.nanmean(fcap[landing][:5]) if np.isfinite(fcap[landing]).any() else np.nan
        dmin = vtd ** 2 / (2 * max(cap_land / mass - G, 1e-3)) if np.isfinite(cap_land) else np.nan
        fv_td = float(max(np.linalg.norm(ankleL[min(b + 1, T - 1)]), np.linalg.norm(ankleR[min(b + 1, T - 1)])))
        ev.append(dict(
            flight=[a, b], pushoff_frames=[p0, a], pushoff_dur_s=float((a - p0) * dt), pushoff_com_stroke_m=float(com[a, 2] - com[p0, 2]),
            vz_takeoff=float(vcom[a, 2]), vz_takeoff_ballistic=float(G * (b - a + 1) * dt / 2), horiz_speed_takeoff=float(np.linalg.norm(vcom[a, :2])),
            impulse_Jz_Ns=float(J), impulse_over_mass_ms=float(J / mass), Fz_over_mg_peak=float(Fz.max() / mg), Fz_over_mg_mean=float(Fz.mean() / mg),
            P_com_peak_W=float(Pcom.max()), W_com_J=float(Wcom), KE_vertical_takeoff_J=float(KE),
            P_leg_joint_peak_W=float(Pleg.max()), P_leg_rated_total_W=float(P_rated), P_leg_ratio=float(Pleg.max() / P_rated),
            Fcap_static_over_mg_min=float(np.nanmin(capF) / mg) if np.isfinite(capF).any() else None,
            Fcap_static_over_mg_mean=float(np.nanmean(capF) / mg) if np.isfinite(capF).any() else None,
            Fz_ref_over_Fcap_max=float(np.nanmax(F[push, 2] / np.where(capF > 0, capF, np.nan))) if np.isfinite(capF).any() else None,
            W_ref_J=float(Wref), W_cap_J=float(Wcap), vz_cap_scale=float(np.sqrt(max(Wcap, 0) / max(Wref, 1e-9))) if Wref > 0 else None,
            L_takeoff=[float(x) for x in A["L"][a]], L_takeoff_norm=float(np.linalg.norm(A["L"][a])), L_pushoff_start=[float(x) for x in A["L"][p0]],
            dL_needed_Nms=[float(x) for x in dL_need], dL_needed_norm=float(np.linalg.norm(dL_need)),
            dL_achievable_mu06=[float(x) for x in dL_ach], dL_achievable_mu10=[float(x) for x in dL_ach1],
            root_omega_takeoff_world=[float(x) for x in der["w_world"][a]],
            landing_frame=int(b + 1), vz_touchdown=vtd, vz_touchdown_min3=vtd_best, ankle_speed_touchdown=fv_td,
            landing_com_drop_m=d_drop, landing_Fz_over_mg_peak=float(Fz_land.max()) if len(Fz_land) else None,
            landing_Favg_ref_over_mg=float(Favg_ref / mg) if np.isfinite(Favg_ref) else None,
            landing_Fcap_static_over_mg=float(cap_land / mg) if np.isfinite(cap_land) else None,
            landing_min_drop_for_cap_m=float(dmin) if np.isfinite(dmin) else None,
            landing_KE_J=float(0.5 * mass * vtd ** 2) if np.isfinite(vtd) else None,
        ))
    out["events"] = ev

    # ---------------------------------------------------------------- worst windows
    def window_list(mask, score, min_len=2, gap=1, top=6):
        rr = runs_of(mask, min_len, gap)
        L = [dict(frames=[a_, b_], t=[float(t[a_]), float(t[b_])], peak=float(score[a_:b_ + 1].max()), peak_frame=int(a_ + score[a_:b_ + 1].argmax())) for a_, b_ in rr]
        return sorted(L, key=lambda x: -x["peak"])[:top]
    s_vel = vr.max(1); s_tau = tr.max(1)
    s_flt = np.where(phase == 1, np.linalg.norm(F, axis=1) / mg, 0.0)
    s_wr = np.where(np.isfinite(res_f[0.6][:, 0]), np.maximum(res_f[0.6][:, 0] / 0.1, res_f[0.6][:, 1] / 3.3), 0.0)
    out["windows"] = dict(
        a_joint_vel_over_limit=window_list(s_vel > 1.0, s_vel),
        b_torque_over_limit=window_list(s_tau > 1.0, s_tau),
        b2_support_wrench_infeasible=window_list(s_wr > 1.0, s_wr),
        c_flight_inconsistent=window_list(s_flt > 0.3, s_flt, 2, 1),
        hover_low_airborne=window_list(phase == 2, np.where(phase == 2, np.linalg.norm(F, axis=1) / mg, 0), 3, 1),
    )
    series = dict(t=t, com=com, vcom=vcom, L=A["L"], F=F, Mc=Mc, hmin=hmin, ground=ground, phase_b=phase, tau_all=tau_all, tau_zw=tau_zw, tau_sup=tau_sup, jv=jv, ja=ja, vr=vr, qpos=q, cop=cop,
                  cop_out=cop_out, com_out=com_out, fric=fric, res06=res_f[0.6], res10=res_f[1.0], fcap=fcap, nct=nct, w_world=der["w_world"], tau_id=A["tau_id"], vankleL=A["vankleL"], vankleR=A["vankleR"],
                  ankleL=A["ankleL"], ankleR=A["ankleR"], env=env, h_rel=h_rel)
    return out, series


# ============================================================================================================================== jump capability (stream-B ``capacity.py``)
@lru_cache(maxsize=1)
def jump_capacity() -> dict:
    """G1 vertical-jump capability, UPPER-BOUND quasi-static virtual-work model (pose family: feet flat, torso upright, knee k in [0.05, 2.1], hip pitch chosen so that the CoM sits above
    the ankle).  dE/dk = sum_j tau_j(w_j) dq_j/dk - M g dz/dk, tau_j(w) = tau_max (1 - |w|/w_max) * eta (linear torque-speed envelope = ASSUMPTION; eta = transmission / thermal / safety
    derate), CoM vertical speed from the energy, segment rotational KE neglected (optimistic), no arm swing / toe-off bonus.  +-30 % uncertainty, NOT validated in simulation.
    -> {'eta{e}_k0{k}': {vz_takeoff, apex_rise_m, flight_time_s, ...}, '_pose': ..., '_crude_bound': ...}"""
    from scipy.optimize import brentq
    H = hw(); TAU_MAX, W_MAX, JN = H.TAU_MAX, H.W_MAX, H.JN
    m = load_model(); d = mujoco.MjData(m); M = m.body_mass.sum(); mg = M * G; jn = {n: i for i, n in enumerate(JN)}
    DEF = {"left_shoulder_pitch_joint": 0.2, "right_shoulder_pitch_joint": 0.2, "left_shoulder_roll_joint": 0.2, "right_shoulder_roll_joint": -0.2, "left_elbow_joint": 0.6, "right_elbow_joint": 0.6}

    def pose(k, hip):
        q = np.zeros(36); q[3] = 1
        for n, v in DEF.items():
            q[7 + jn[n]] = v
        for s in ("left", "right"):
            q[7 + jn[f"{s}_knee_joint"]] = k; q[7 + jn[f"{s}_hip_pitch_joint"]] = hip; q[7 + jn[f"{s}_ankle_pitch_joint"]] = -(k + hip)
        q[2] = 0.8; d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); zs = []
        for g in range(m.ngeom):
            nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith("left_foot") or nm.startswith("right_foot"):
                P = d.geom_xpos[g]; ax = d.geom_xmat[g].reshape(3, 3)[:, 2]; hl = m.geom_size[g, 1]; r = m.geom_size[g, 0]
                zs += [(P + hl * ax)[2] - r, (P - hl * ax)[2] - r]
        q[2] -= min(zs); d.qpos[:] = q; mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        return q, d.subtree_com[1][0] - d.xpos[m.body("left_ankle_roll_link").id][0], d.subtree_com[1][2]

    def balanced_hip(k):
        try:
            return brentq(lambda h: pose(k, h)[1], -1.6, 0.5)
        except ValueError:
            return float(np.clip(-0.5 * k, -1.6, 0.5))
    ks = np.linspace(0.05, 2.1, 80); hips = np.array([balanced_hip(k) for k in ks])
    qs = np.array([pose(k, h)[0][7:] for k, h in zip(ks, hips)]); zc = np.array([pose(k, h)[2] for k, h in zip(ks, hips)])
    dq = np.gradient(qs, ks, axis=0); dz = np.gradient(zc, ks)

    def run(k0, eta=0.8):
        idx = np.where(ks <= k0)[0]; kk = ks[idx][::-1]; E = 0.0; hist = []
        for a in range(len(kk) - 1):
            i = np.argmin(np.abs(ks - kk[a])); step = kk[a] - kk[a + 1]; dzdk = dz[i]
            kdot = (np.sqrt(2 * max(E, 1e-6) / M) if E > 0 else 0.3) / max(abs(dzdk), 1e-3); w = np.abs(dq[i]) * kdot
            tau = TAU_MAX * np.clip(1 - w / W_MAX, 0.0, 1) * eta; leg = np.arange(12)
            dW = np.sum(tau[leg] * np.abs(dq[i][leg])) * step; dW_g = mg * (-dzdk) * step
            E = max(E + dW - dW_g, 0.0); Fv = np.sum(tau[leg] * np.abs(dq[i][leg])) / max(-dzdk, 1e-3)
            hist.append((kk[a], zc[i], E, Fv / mg, kdot))
        return np.sqrt(2 * E / M), E, np.array(hist)
    res = {}
    for eta in (1.0, 0.8, 0.6):
        for k0 in (1.6, 1.9, 2.1):
            vz, E, h = run(k0, eta)
            res[f"eta{eta}_k0{k0}"] = dict(vz_takeoff=float(vz), apex_rise_m=float(vz ** 2 / 2 / G), flight_time_s=float(2 * vz / G), com_z_start=float(zc[np.argmin(np.abs(ks - k0))]), com_z_end=float(zc[0]),
                                           F_over_mg_start=float(h[0, 3]) if len(h) else None, F_over_mg_mean=float(h[:, 3].mean()))
    res["_pose"] = dict(stroke_k1_9_to_0_m=float(zc[0] - zc[np.argmin(np.abs(ks - 1.9))]), com_z_at_k0_05=float(zc[0]), com_z_at_k1_9=float(zc[np.argmin(np.abs(ks - 1.9))]), mass=float(M))
    E_crude = 2 * (139 * 1.9 + 88 * 1.2 + 50 * 0.6)
    res["_crude_bound"] = dict(note="E<=2*(139*1.9+88*1.2+50*0.6) minus m g stroke; no speed derating", E_J=float(E_crude),
                               vz_takeoff=float(np.sqrt(2 * max(E_crude - mg * (zc[0] - zc[np.argmin(np.abs(ks - 1.9))]), 0) / M)))
    return res


def jump_requirement(duration_s: float, rise_m: float | None = None, cap: dict | None = None) -> dict:
    """take-off speed the flight needs (ballistic: g T / 2; from the CoM rise: sqrt(2 g rise)) vs the capability upper bound (eta 1.0 ... 0.6).  verdict:
    feasible (need <= 0.7 x upper bound) / uncertain (within the +-30 % model uncertainty) / infeasible (need > 1.3 x upper bound).  UPPER-BOUND MODEL, not simulated."""
    cap = cap or jump_capacity(); vals = {k: v["vz_takeoff"] for k, v in cap.items() if k.startswith("eta")}
    ub, mid, lo = max(vals.values()), vals["eta0.8_k02.1"], min(v for k, v in vals.items() if k.startswith("eta0.6"))
    out = dict(vz_ballistic_for_duration=0.5 * G * duration_s, cap_vz_upper_bound=ub, cap_vz_eta08_k2_1=mid, cap_vz_eta06_min=lo, max_duration_upper_bound_s=2 * ub / G, max_rise_upper_bound_m=ub ** 2 / 2 / G)
    need = out["vz_ballistic_for_duration"]
    if rise_m is not None:
        out["vz_from_rise"] = float(np.sqrt(2 * G * max(rise_m, 0.0)))
    out["ratio_need_over_upper_bound"] = need / ub
    out["verdict"] = "feasible" if need <= 0.7 * ub else ("uncertain" if need <= 1.3 * ub else "infeasible")
    out["note"] = "upper-bound quasi-static virtual-work model, +-30 % uncertain, not simulation-validated (SUMMARY section 4.6)"
    return out


# ============================================================================================================================== landing (stream-B ``landing.py``)
def landing_stats(S: dict, flights, fps: float, mass: float) -> list:
    """per flight (inclusive (a, b) frames): landing frame b+1, landing foot, foot / CoM velocity at touch-down, CoM stroke to the minimum within 20 frames, decelerating force needed."""
    out = []; dt = 1.0 / fps; mg = mass * G; T = len(S["com"])
    for (a, b) in flights:
        li = b + 1
        if li >= T:
            out.append(dict(flight=[a, b], landing_frame=None, note="clip ends in flight")); continue
        zL, zR = S["ankleL"][li][2], S["ankleR"][li][2]; foot = "L" if zL < zR else "R"; v = S["vankleL"][li] if foot == "L" else S["vankleR"][li]
        vc = S["vcom"][li]; w = slice(li, min(T, li + 20)); zc = S["com"][w, 2]; k = int(np.argmin(zc))
        stroke = float(S["com"][li, 2] - zc[k]); vzd = float(vc[2]); Fz = S["tau_id"][w, 2]
        out.append(dict(flight=[int(a), int(b)], landing_frame=int(li), landing_foot=foot, foot_vz=float(v[2]), foot_vxy=float(np.linalg.norm(v[:2])), foot_speed=float(np.linalg.norm(v)), com_vz=vzd,
                        com_speed=float(np.linalg.norm(vc)), com_stroke_to_min_m=stroke, time_to_com_min_s=float(k * dt), Fz_over_mg_peak_after=float(Fz.max() / mg),
                        mean_force_for_stroke_over_mg=float(1 + vzd ** 2 / (2 * max(stroke, 1e-3)) / G) if vzd < 0 else None,
                        stroke_needed_for_F3mg_m=float(vzd ** 2 / (2 * G * 2.0)), stroke_needed_for_F2mg_m=float(vzd ** 2 / (2 * G * 1.0))))
    return out


# ============================================================================================================================== flight reconciliation (SUMMARY_data/reconcile.py)
def flight_reconcile(com_z: np.ndarray, foot_clear: np.ndarray, phase: np.ndarray, flights: list, dt: float) -> list:
    """CoM a_z of every flight under 3 windows x 3 estimators (SUMMARY section 2.3): windows = C flight [s,e), core (both feet >= 10 cm, +-5 frames), 3-cm rule (+-15 frames);
    estimators = quad (window quadratic least squares), fd (np.gradient twice), sg9 (Savitzky-Golay 9/3 second derivative).  Also the rise variants and the ballistic duration from rise.
    ``flights``: list of (start, end) half-open; ``foot_clear``: min over both feet of the lowest sole point above the local ground."""
    com = np.asarray(com_z, float); clr = np.asarray(foot_clear, float); n = len(com); idx = np.arange(n); out = []
    az_q = lambda z: float(2 * np.polyfit((np.arange(len(z)) - (len(z) - 1) / 2) * dt, z, 2)[0])
    az_fd = lambda z: float(np.mean(np.gradient(np.gradient(z, dt), dt)))
    az_sg = lambda a, b: float(np.mean(savgol_filter(com, 9, 3, deriv=2, delta=dt)[a:b]))
    for a, b in flights:
        wins = {"C_flight[s,e)": (a, b)}
        core = np.where((clr >= 0.10) & (idx >= a - 5) & (idx < b + 5))[0]
        if len(core) >= 4:
            wins["core(both-feet>=10cm)"] = (int(core[0]), int(core[-1] + 1))
        c3 = np.where((clr >= 0.03) & (idx >= a - 15) & (idx < b + 15))[0]
        if len(c3) >= 4:
            wins["3cm_rule"] = (int(c3[0]), int(c3[-1] + 1))
        apex = a + int(np.argmax(com[a:b])); stand = np.median(com[phase == 0]) if (phase == 0).any() else np.nan
        row = dict(flight=[int(a), int(b)], dur_s=(b - a) * dt, apex_frame=int(apex), vz_takeoff_fd=float(np.gradient(com, dt)[a]), vz_land_fd=float(np.gradient(com, dt)[b - 1]),
                   rise_apex_minus_first_flight_frame_m=float(com[apex] - com[a]), rise_apex_minus_mean_ends_m=float(com[apex] - 0.5 * (com[a] + com[b - 1])),
                   rise_apex_minus_min_pm10_m=float(com[apex] - com[max(0, a - 10):min(n, b + 10)].min()), rise_apex_minus_standing_com_m=float(com[apex] - stand), az={})
        row["ballistic_T_from_rise_s"] = float(2 * np.sqrt(2 * max(row["rise_apex_minus_mean_ends_m"], 1e-6) / G))
        for nm, (aa, bb) in wins.items():
            row["az"][nm] = dict(frames=[aa, bb], dur_s=(bb - aa) * dt, quad=az_q(com[aa:bb]), fd=az_fd(com[aa:bb]), sg9=az_sg(aa, bb))
        vals = [v[e] for v in row["az"].values() for e in ("quad", "fd", "sg9")]
        row["az_range"] = [float(min(vals)), float(max(vals))]
        row["ballistic_consistent"] = bool(min(vals) <= -0.6 * G and max(vals) >= -1.4 * G) if vals else None  # range overlaps [-1.4 g, -0.6 g]
        row["window_dependent"] = bool(max(vals) - min(vals) > 5.0) if vals else None  # estimates spread > 5 m/s^2: the verdict depends on window / estimator (SUMMARY X1)
        out.append(row)
    return out


# ============================================================================================================================== per-phase summary
PHASE_NAMES = {0: "support", 1: "takeoff", 2: "flight", 3: "landing"}


def _stat(x, f, default=None):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return float(f(x)) if len(x) else default


def phase_summary(S: dict, out: dict, phase: np.ndarray, flight_id: np.ndarray | None = None, kin_sg9: dict | None = None, mass: float | None = None) -> list:
    """one row per phase code (support / take-off / flight / landing) over the whole clip, plus one row per flight (take-off..landing window).
    Torque rows use the zero-external-wrench torque inside the flight phase and the NNLS-assisted torque elsewhere (B ``tau_all``); support-contact rows (CoP in support polygon,
    friction cone mu 0.6, wrench feasibility, CoM outside polygon) are only defined outside the flight phase."""
    H = hw(); T = len(phase); mass = mass or out["mass"]; mg = mass * G
    q = S["qpos"]; dj = q[:, 7:]; over = (np.maximum(H.Q_LO - dj, 0) + np.maximum(dj - H.Q_HI, 0)).max(1)
    vr = S["vr"].max(1); ja = np.abs(S["ja"]).max(1); tr = np.abs(S["tau_all"]) / H.TAU_MAX; trm = tr.max(1)
    Fn = np.linalg.norm(S["F"], axis=1) / mg; Fz = S["F"][:, 2] / mg; res06 = S["res06"]
    bad06 = np.isfinite(res06[:, 0]) & ((res06[:, 0] > 0.1) | (res06[:, 1] > 3.3)); okw = np.isfinite(res06[:, 0])
    rows = []
    sets = [(f"phase:{PHASE_NAMES[c]}", phase == c) for c in range(4)]
    if flight_id is not None:
        for i in sorted(set(flight_id[flight_id >= 0].tolist())):
            sets.append((f"flight#{i}", flight_id == i))
    for name, mk in sets:
        n = int(mk.sum())
        if n == 0:
            rows.append(dict(name=name, frames=0)); continue
        sup = mk & ~(phase == 2); cop = S["cop_out"]; fric = S["fric"]; co = S["com_out"]
        rows.append(dict(
            name=name, frames=n, frac=n / T, frame_range=[int(np.where(mk)[0][0]), int(np.where(mk)[0][-1] + 1)] if name.startswith("flight#") else None,
            limit_viol_frac=float((over[mk] > 1e-6).mean()), limit_viol_max_rad=float(over[mk].max()),
            vel_ratio_max=float(vr[mk].max()), vel_ratio_p99=_stat(vr[mk], lambda x: np.percentile(x, 99)), vel_over_frac=float((vr[mk] > 1).mean()),
            joint_acc_max=float(ja[mk].max()), torque_ratio_max=float(trm[mk].max()), torque_ratio_p99=_stat(trm[mk], lambda x: np.percentile(x, 99)),
            torque_over1_frac=float((trm[mk] > 1).mean()), torque_over_noise_floor_frac=float((trm[mk] > NOISE_FLOOR_RATIO).mean()),
            torque_worst_joint=H.JN[int(np.argmax(tr[mk].max(0)))] if n else None,
            root_wrench_F_over_mg_mean=float(Fn[mk].mean()), root_wrench_F_over_mg_max=float(Fn[mk].max()), Fz_over_mg_mean=float(Fz[mk].mean()),
            L_norm_mean=float(np.linalg.norm(S["L"][mk], axis=1).mean()),
            support=dict(frames=int(sup.sum()), cop_out_gt1cm_frac=_stat(np.where(sup & np.isfinite(cop), cop > 0.01, np.nan)[sup & np.isfinite(cop)], np.mean), cop_out_gt3cm_frac=_stat(np.where(sup & np.isfinite(cop), cop > 0.03, np.nan)[sup & np.isfinite(cop)], np.mean),
                         cop_out_max_cm=_stat(cop[sup] * 100, np.max), friction_gt06_frac=_stat((fric[sup & np.isfinite(fric)] > 0.6), np.mean), friction_max=_stat(fric[sup], np.max),
                         com_out_gt3cm_frac=_stat((co[sup & np.isfinite(co)] > 0.03), np.mean), wrench_infeasible_frac_mu06=_stat(bad06[sup & okw], np.mean)) if sup.any() else None))
    return rows


# ============================================================================================================================== top level
def diagnose(motion, labels: dict | None = None, cfg: dict | None = None, flights_table: list | None = None, stash: dict | None = None) -> dict:
    """Full read-only diagnostic of a Motion.  ``labels``: phase-sidecar arrays (``phase.label_motion(...)['labels']``); without them only the phase-independent parts run
    (kinematic limits, B-definition flights).  Returns a JSON-serialisable dict:
      kin            joint limit / velocity / acceleration / jerk statistics for sg9 AND np.gradient (+ archived NPZ joint_vel)
      b_compat       the stream-B analysis in B's own flight definition (regression target, ``data/<S>_sg9_npz.json``)
      flights_c      per C-phase flight: root-wrench self-consistency, zero-wrench torque ratio, replay, a_z reconciliation (3 windows x 3 estimators), take-off need vs G1 capability, landing
      phase_table    per-phase summary (see phase_summary)
      warnings       list of human-readable alerts"""
    cfg = dict(cfg or {}); mode = cfg.get("mode", "sg9")
    res = dict(mode=mode, fps=motion.fps, frames=motion.num_frames, noise_floor_torque_ratio=NOISE_FLOOR_RATIO)
    res["kin"] = kin_both_operators(motion)
    b_out, b_ser = analyse(motion, mode)
    res["b_compat"] = b_out
    warn = []
    kk = res["kin"]["sg9"]; kf = res["kin"]["fd"]
    if kk["limit_viol_frames_frac"] > 0:
        warn.append(f"关节超限位：{kk['limit_viol_frames_frac']*100:.1f}% 帧，最大越界 {kk['limit_viol_max_rad']:.3f} rad（{kk['limit_viol_worst'][0]}）")
    if max(kk["vel_over_frames_frac"], kf["vel_over_frames_frac"]) > 0:
        warn.append(f"关节超速：sg9 {kk['vel_over_frames_frac']*100:.1f}% 帧 / np.gradient {kf['vel_over_frames_frac']*100:.1f}% 帧（峰值比 {kk['vel_ratio_max']:.2f}/{kf['vel_ratio_max']:.2f}，两种口径都须报告）")
    if labels is None:
        res["flights_c"] = []; res["phase_table"] = []; res["warnings"] = warn
        return res
    ph = labels["phase"]; fid = labels.get("flight_id")
    fl = []
    if fid is not None:
        fl = [(int(np.where(ph[fid == i] == 2)[0][0] + np.where(fid == i)[0][0]), int(np.where(ph[fid == i] == 2)[0][-1] + np.where(fid == i)[0][0] + 1)) for i in sorted(set(fid[fid >= 0].tolist())) if (ph[fid == i] == 2).any()]
    else:
        from .phase import runs
        fl = [(a, b) for a, b in runs(ph == 2)]
    c_out, c_ser = analyse(motion, mode, flights_override=fl)
    if stash is not None:
        stash["series"] = c_ser; stash["out"] = c_out; stash["b_series"] = b_ser
    res["c_phase_analysis"] = dict(torque=c_out["torque"], support=c_out["support"], kin=c_out["kin"])
    res["phase_table"] = phase_summary(c_ser, c_out, ph, fid, mass=c_out["mass"])
    clr = np.minimum(labels["foot_height_above_ground"][:, 0], labels["foot_height_above_ground"][:, 1]) if "foot_height_above_ground" in labels else np.zeros(len(ph))
    rec = flight_reconcile(labels["com"][:, 2].astype(float), clr, ph, fl, 1.0 / motion.fps) if fl else []
    cap = jump_capacity() if fl else None
    land = landing_stats(c_ser, c_out["flights"], motion.fps, c_out["mass"]) if fl else []
    fd_c = c_out["flight_detail"]; ev_c = c_out["events"]; fc = []
    for i, (a, b) in enumerate(fl):
        d = dict(window=[a, b], root_wrench=fd_c[i] if i < len(fd_c) else None, reconcile=rec[i], events=ev_c[i] if i < len(ev_c) else None, landing=land[i] if i < len(land) else None)
        d["requirement"] = jump_requirement((b - a) / motion.fps, rec[i]["rise_apex_minus_mean_ends_m"], cap)
        if flights_table and i < len(flights_table):
            d["phase_stats"] = flights_table[i]
        fc.append(d)
        r = rec[i]; rd = d["requirement"]
        if r["window_dependent"]:
            warn.append(f"腾空#{i} [{a},{b}) CoM a_z 随窗口/估计器 {r['az_range'][0]:.1f}…{r['az_range'][1]:.1f} m/s² 摆动：是否弹道取决于窗口（未决，SUMMARY X1），不作结论")
        elif r["az_range"][0] > -0.6 * G or r["az_range"][1] < -1.4 * G:
            warn.append(f"腾空#{i} [{a},{b}) CoM a_z 范围 {r['az_range'][0]:.1f}…{r['az_range'][1]:.1f} m/s²（3 窗口×3 估计器），不是自由落体 −9.81；弹道所需时长 {r['ballistic_T_from_rise_s']:.2f}s vs 实际 {(b-a)/motion.fps:.2f}s")
        if rd["verdict"] != "feasible":
            warn.append(f"腾空#{i} 起跳需求/G1 能力上界：{rd['verdict']}（需 vz≥{rd['vz_ballistic_for_duration']:.2f} m/s，上界 {rd['cap_vz_upper_bound']:.2f} m/s，±30%，未经仿真）")
        wd = fd_c[i] if i < len(fd_c) else None
        if wd and wd["zw_torque_ratio_max"] > NOISE_FLOOR_RATIO:
            warn.append(f"腾空#{i} 零外力力矩比最大 {wd['zw_torque_ratio_max']:.2f}×（{wd['zw_torque_worst'][0]}），高于噪声底 {NOISE_FLOOR_RATIO}×")
    res["flights_c"] = fc
    t = c_out["torque"]
    if t["ratio_max"] > NOISE_FLOOR_RATIO:
        warn.append(f"关节力矩比最大 {t['ratio_max']:.2f}×（{t['ratio_worst'][0]}，帧 {t['ratio_worst'][1]}），高于噪声底 {NOISE_FLOOR_RATIO}×（支撑相依赖接触集）")
    s = c_out["support"]
    if s.get("cop_eval_frames", 0) and s.get("cop_out_gt3cm_frac", 0) and s["cop_out_gt3cm_frac"] > 0.3:
        warn.append(f"支撑相 {s['cop_out_gt3cm_frac']*100:.0f}% 帧 CoP 在支撑多边形外 >3 cm（最大 {s['cop_out_max_cm']:.0f} cm）：参考的支撑脚常悬停/接触集不可靠，不能直接当作动力学不可行")
    res["warnings"] = warn
    return res


def to_jsonable(o):
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else (x.item() if hasattr(x, "item") else str(x))))

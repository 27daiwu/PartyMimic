"""motionproc.recon - dynamics-constrained trajectory reconstruction around a flight (V2.8, agent R).  Registered as step ``recon``.

Problem (see research/v28/recon/REPORT.md section 1 for the formulation):  anchored at the original motion x0(tau) inside a local window
[take-off window start - margin, landing window end + margin], solve for the corrections

    p(t) = p0(tau(t)) + dp(t)                 root position
    R(t) = Exp(dth(t)) R0(tau(t))             root orientation (SO(3) perturbation, rotation vector, world frame)
    q(t) = q0(tau(t)) + dq(t)                 joint angles
    tau(t)                                    monotone local time re-parameterisation (flight duration T_f is a choice of the target variant)

minimising  deviation-from-original  +  phase-wise accumulated-rotation preservation  +  (non-flight) smoothness of the corrections
subject to (soft, tolerances configurable)  ballistic CoM / conserved centroidal angular momentum in flight, consistent take-off state, joint torque (inverse dynamics, zero
external force in flight; min-norm friction-pyramid contact distribution in support), limits, contact conditions, boundary continuity.

Implementation: float64 torch autograd.  A differentiable G1 model (forward kinematics, velocity / acceleration recursion, Newton-Euler inverse dynamics) is built from the
MuJoCo model constants; it is checked against ``mj_kinematics`` / ``mj_inverse`` (``verify_model``).  Optimiser: L-BFGS with penalty continuation.
Nothing here modifies a source file; outputs carry provenance (source sha256, parameters, git HEAD).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

import mujoco
import numpy as np
import torch
from scipy.signal import savgol_coeffs

from .. import motion_fk as MF

torch.set_default_dtype(torch.float64)
G = 9.81
STEP_NAME = "recon"
TARGETS = ("keep_duration", "keep_rise", "g1_feasible")

# --------------------------------------------------------------------------------------------------------------------------- hardware (pipeline/configs/hardware)
_REPO = Path(__file__).resolve().parents[3]
_HW_YAML = _REPO / "pipeline/configs/hardware/g1_29dof_rev1_0.yaml"

_A5020, _A7520_14, _A7520_22, _A4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
_ARM = {"hip_pitch": _A7520_14, "hip_roll": _A7520_22, "hip_yaw": _A7520_14, "knee": _A7520_22, "ankle_pitch": 2 * _A5020, "ankle_roll": 2 * _A5020, "waist_yaw": _A7520_14,
        "waist_roll": 2 * _A5020, "waist_pitch": 2 * _A5020, "shoulder_pitch": _A5020, "shoulder_roll": _A5020, "shoulder_yaw": _A5020, "elbow": _A5020, "wrist_roll": _A5020,
        "wrist_pitch": _A4010, "wrist_yaw": _A4010}


def hardware():
    """(tau_max, w_max, q_lo, q_hi, armature) per joint (G1 SDK order)."""
    import yaml
    hw = yaml.safe_load(open(_HW_YAML))
    names = [j["name"] for j in hw["joints"]]
    assert tuple(names) == MF.G1_JOINT_NAMES
    tau = np.array([j["effort_nm"] for j in hw["joints"]], float)
    w = np.array([j["velocity_rad_s"] for j in hw["joints"]], float)
    lo = np.array([j["lower_rad"] for j in hw["joints"]], float)
    hi = np.array([j["upper_rad"] for j in hw["joints"]], float)
    arm = np.array([_ARM[n.replace("left_", "").replace("right_", "").replace("_joint", "")] for n in names], float)
    return tau, w, lo, hi, arm


# --------------------------------------------------------------------------------------------------------------------------- SO(3) helpers (torch, batched)
def skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1), torch.stack([v[..., 2], z, -v[..., 0]], -1), torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def rodrigues(axis, ang):
    """axis (...,3) unit, ang (...) -> (...,3,3)"""
    K = skew(axis)
    s, c = torch.sin(ang)[..., None, None], torch.cos(ang)[..., None, None]
    I = torch.eye(3, dtype=ang.dtype).expand(K.shape)
    return I + s * K + (1 - c) * (K @ K)


def exp_so3(w):
    """rotation vector (...,3) -> (...,3,3), stable near 0"""
    th2 = (w * w).sum(-1)
    th = torch.sqrt(th2 + 1e-30)
    small = th2 < 1e-12
    a = torch.where(small, 1 - th2 / 6, torch.sin(th) / th)
    b = torch.where(small, 0.5 - th2 / 24, (1 - torch.cos(th)) / (th2 + 1e-30))
    K = skew(w)
    I = torch.eye(3, dtype=w.dtype).expand(K.shape)
    return I + a[..., None, None] * K + b[..., None, None] * (K @ K)


def log_so3(R):
    """(...,3,3) -> rotation vector (...,3); valid away from angle=pi"""
    v = torch.stack([R[..., 2, 1] - R[..., 1, 2], R[..., 0, 2] - R[..., 2, 0], R[..., 1, 0] - R[..., 0, 1]], -1) * 0.5
    s = torch.sqrt((v * v).sum(-1) + 1e-30)
    c = ((R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]) - 1) * 0.5
    ang = torch.atan2(s, c)
    k = torch.where(s < 1e-7, 1 + ang ** 2 / 6, ang / s)
    return v * k[..., None]


def quat_wxyz_to_mat(q):
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r0 = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1)
    r1 = torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1)
    r2 = torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)
    return torch.stack([r0, r1, r2], -2)


def mat_to_quat_wxyz_np(R):
    from scipy.spatial.transform import Rotation as Rot
    q = Rot.from_matrix(R).as_quat()[..., [3, 0, 1, 2]]
    return q


# --------------------------------------------------------------------------------------------------------------------------- Savitzky-Golay (linear, differentiable)
def sg_kernel(deriv, dt, win=9, order=3):
    return torch.tensor(savgol_coeffs(win, order, deriv=deriv, delta=dt, use='dot'))


def sg_valid(x, deriv, dt, win=9, order=3):
    """valid (no padding) Savitzky-Golay derivative along dim 0: out[i] corresponds to x frame i + win//2.  x (T,...)"""
    k = sg_kernel(deriv, dt, win, order)
    T = x.shape[0]
    n = T - win + 1
    idx = torch.arange(n)[:, None] + torch.arange(win)[None, :]
    return torch.einsum("nw,nw...->n...", k[None, :].expand(n, win), x[idx])


# --------------------------------------------------------------------------------------------------------------------------- differentiable G1 model
class G1Torch:
    """Differentiable G1: FK, point kinematics, velocity / acceleration recursion, Newton-Euler inverse dynamics, collision points.  Constants come from MuJoCo."""

    def __init__(self, armature: bool = True):
        m = MF.load_g1_model()
        self.m = m
        self.tau_max, self.w_max, self.q_lo, self.q_hi, arm = hardware()
        self.armature = arm if armature else np.zeros(29)
        nb = m.nbody - 1  # 30 tracked bodies
        self.nb = nb
        par = m.body_parentid[1:] - 1
        par[0] = -1
        self.parent = par.tolist()
        self.pos_off = torch.tensor(m.body_pos[1:])
        from .kin import quat_to_mat
        self.R_off = torch.tensor(quat_to_mat(m.body_quat[1:]))
        ax = np.zeros((nb, 3))
        for j in range(1, m.njnt):
            ax[m.jnt_bodyid[j] - 1] = m.jnt_axis[j]
        self.axis = torch.tensor(ax)
        self.mass = torch.tensor(m.body_mass[1:])
        self.M = float(m.body_mass[1:].sum())
        self.ipos = torch.tensor(m.body_ipos[1:])
        Rb_i = quat_to_mat(m.body_iquat[1:])
        self.Ibody = torch.tensor(np.einsum("bij,bj,bkj->bik", Rb_i, m.body_inertia[1:], Rb_i))
        self.arm_t = torch.tensor(self.armature)
        # subtree matrix S[j,b]=1 if body b is in the subtree of body j (j,b tracked indices)
        S = np.zeros((nb, nb))
        for b in range(nb):
            a = b
            while a >= 0:
                S[a, b] = 1
                a = par[a]
        self.S = torch.tensor(S)
        # collision points (group 3 capsules / spheres): body index, local point, radius
        pts, rad, bod, tag = [], [], [], []
        foot_idx = {"left": [], "right": []}
        for g in range(m.ngeom):
            if m.geom_group[g] != 3:
                continue
            gt = int(m.geom_type[g]); b = int(m.geom_bodyid[g]) - 1
            Rg = quat_to_mat(m.geom_quat[g]); pos = m.geom_pos[g]; r = float(m.geom_size[g, 0])
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)
            if gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
                a = Rg[:, 2]; hl = m.geom_size[g, 1]
                loc = [pos + hl * a, pos - hl * a]
            else:
                loc = [pos]
            for p_ in loc:
                if "foot" in name:
                    side = "left" if name.startswith("left") else "right"
                    foot_idx[side].append(len(pts))
                pts.append(p_); rad.append(r); bod.append(b)
        self.cp_local = torch.tensor(np.array(pts)); self.cp_rad = torch.tensor(rad); self.cp_body = torch.tensor(bod)
        self.foot_pts = {k: torch.tensor(v) for k, v in foot_idx.items()}
        self.ank_body = (m.body("left_ankle_roll_link").id - 1, m.body("right_ankle_roll_link").id - 1)
        names = [m.body(i).name for i in range(1, m.nbody)]
        self.body_names = names
        self.ee_bodies = [names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_elbow_link", "right_elbow_link",
                                                    "left_knee_link", "right_knee_link", "torso_link")]

    # ------------------------------------------------------------------------------------------------ FK
    def fk(self, p0, R0, q):
        """p0 (T,3), R0 (T,3,3), q (T,29) -> x (T,30,3) body origins, R (T,30,3,3)."""
        T = q.shape[0]
        Rj = rodrigues(self.axis[1:][None].expand(T, -1, -1), q)  # (T,29,3,3)
        xs = [p0]; Rs = [R0]
        for b in range(1, self.nb):
            pa = self.parent[b]
            xs.append(xs[pa] + torch.einsum("tij,j->ti", Rs[pa], self.pos_off[b]))
            Rs.append(Rs[pa] @ self.R_off[b] @ Rj[:, b - 1])
        return torch.stack(xs, 1), torch.stack(Rs, 1)

    def com(self, x, R):
        xc = x + torch.einsum("tbij,bj->tbi", R, self.ipos)
        return torch.einsum("b,tbi->ti", self.mass, xc) / self.M, xc

    def points(self, x, R):
        """all collision points (T,N,3) (centre) ; surface lowest height = z - radius"""
        return x[:, self.cp_body] + torch.einsum("tnij,nj->tni", R[:, self.cp_body], self.cp_local)

    # ------------------------------------------------------------------------------------------------ velocities / accelerations
    def kinematics_d(self, x, R, q, qd, qdd, v0, a0, w0, al0):
        """Velocity / acceleration recursion (world frame).  v0,a0: root origin linear vel/acc; w0, al0: root angular vel/acc (world).
        returns dict: w (T,30,3), al, v (origin), a, vc (CoM vel), ac (CoM acc), xc."""
        T = q.shape[0]
        ws = [w0]; als = [al0]; vs = [v0]; as_ = [a0]
        for b in range(1, self.nb):
            pa = self.parent[b]
            u = torch.einsum("tij,j->ti", R[:, b], self.axis[b])
            qd_b = qd[:, b - 1:b]; qdd_b = qdd[:, b - 1:b]
            wp, alp = ws[pa], als[pa]
            ws.append(wp + u * qd_b)
            als.append(alp + u * qdd_b + torch.cross(wp, u * qd_b, dim=-1))
            r = x[:, b] - x[:, pa]
            vs.append(vs[pa] + torch.cross(wp, r, dim=-1))
            as_.append(as_[pa] + torch.cross(alp, r, dim=-1) + torch.cross(wp, torch.cross(wp, r, dim=-1), dim=-1))
        w = torch.stack(ws, 1); al = torch.stack(als, 1); v = torch.stack(vs, 1); a = torch.stack(as_, 1)
        rc = torch.einsum("tbij,bj->tbi", R, self.ipos)
        xc = x + rc
        vc = v + torch.cross(w, rc, dim=-1)
        ac = a + torch.cross(al, rc, dim=-1) + torch.cross(w, torch.cross(w, rc, dim=-1), dim=-1)
        return dict(w=w, al=al, v=v, a=a, vc=vc, ac=ac, xc=xc, rc=rc)

    @staticmethod
    def _Rb(R, b):
        return R[:, b]

    def inertia_world(self, R):
        return torch.einsum("tbij,bjk,tblk->tbil", R, self.Ibody, R)

    def wrench_bodies(self, R, kd):
        """per-body Newton-Euler: force F_b = m (ac - g), torque about the body CoM N_b = I alpha + w x I w  (world frame)."""
        g = torch.tensor([0.0, 0.0, -G])
        F = self.mass[None, :, None] * (kd["ac"] - g)
        Iw = self.inertia_world(R)
        Iwv = torch.einsum("tbij,tbj->tbi", Iw, kd["w"])
        N = torch.einsum("tbij,tbj->tbi", Iw, kd["al"]) + torch.cross(kd["w"], Iwv, dim=-1)
        return F, N

    def total_wrench(self, kd, F, N):
        """total force and moment about the system CoM, world frame (what the environment must supply)"""
        c = torch.einsum("b,tbi->ti", self.mass, kd["xc"]) / self.M
        Ft = F.sum(1)
        Mt = (torch.cross(kd["xc"] - c[:, None], F, dim=-1) + N).sum(1)
        return Ft, Mt, c

    def joint_torques(self, x, R, kd, F, N, ext=None, include_armature=True, qd=None, qdd=None):
        """inverse-dynamics torque of the 29 hinge joints.  ext: optional (force (T,B,3) at point (T,B,3) applied on tracked body b) list of (body_idx (T,P), pts (T,P,3), f (T,P,3))."""
        # moment about the joint origin o_j of each subtree: sum_b S[j,b] ( (xc_b - o_j) x F_b + N_b )
        o = x[:, 1:]  # joint origin of body j = body origin (jnt_pos = 0), (T,29,3)
        # sum_b S[j,b] (xc_b x F_b + N_b)  - o_j x sum_b S[j,b] F_b
        A = torch.cross(kd["xc"], F, dim=-1) + N  # (T,30,3)
        SA = torch.einsum("jb,tbi->tji", self.S, A)[:, 1:]
        SF = torch.einsum("jb,tbi->tji", self.S, F)[:, 1:]
        Mj = SA - torch.cross(o, SF, dim=-1)
        if ext is not None:
            bidx, pts, f = ext  # bidx (T,P) tracked body ids
            # external force f at pts acting on body bidx: contributes to joint j if bidx in subtree(j): moment (pts - o_j) x f
            Sm = self.S[1:][:, bidx]  # (29,T,P)
            Sm = Sm.permute(1, 0, 2)  # (T,29,P)
            Mext = torch.einsum("tjp,tpi->tji", Sm, torch.cross(pts, f, dim=-1)) - torch.cross(o, torch.einsum("tjp,tpi->tji", Sm, f), dim=-1)
            Mj = Mj - Mext
        u = torch.einsum("tbij,bj->tbi", R, self.axis)[:, 1:]
        tau = (Mj * u).sum(-1)
        if include_armature and qdd is not None:
            tau = tau + self.arm_t[None] * qdd
        return tau


# --------------------------------------------------------------------------------------------------------------------------- derivative front end (sg9)
def root_derivs(p, R, dt, win=9, order=3):
    """p (T,3), R (T,3,3) -> frames i in [win//2+1, T-win//2-2] valid.  returns dict with v, a, w, al, offset index of first valid frame (B's 'sg' mode)."""
    h = win // 2
    w_raw = log_so3(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * dt)  # frames 1..T-2
    # w_raw[i] corresponds to frame i+1
    v = sg_valid(p, 1, dt, win, order); a = sg_valid(p, 2, dt, win, order)   # frame i+h
    w = sg_valid(w_raw, 0, dt, win, order); al = sg_valid(w_raw, 1, dt, win, order)  # frame i+h+1
    # align on common frames: v,a start at h; w, al start at h+1 -> drop first of v,a and last of w,al
    n = min(v.shape[0] - 1, w.shape[0])
    return dict(v=v[1:1 + n], a=a[1:1 + n], w=w[:n], al=al[:n], first=h + 1, n=n)


def joint_derivs(q, dt, n, first, win=9, order=3):
    h = win // 2
    qd = sg_valid(q, 1, dt, win, order); qdd = sg_valid(q, 2, dt, win, order)  # frame i+h
    s = first - h
    return qd[s:s + n], qdd[s:s + n]


# ---------------------------------------------------------------------------------------------------------------------------
# interpolation of the original motion at fractional time tau (differentiable w.r.t. tau)
# ---------------------------------------------------------------------------------------------------------------------------
def catmull_rom(Y, tau):
    """Y (T0,...) tensor (constant), tau (n,) tensor -> (n,...).  Passes exactly through Y[i] at integer tau."""
    T0 = Y.shape[0]
    i = torch.floor(tau.detach()).long().clamp(0, T0 - 1)
    u = (tau - i.to(tau.dtype)).reshape((-1,) + (1,) * (Y.dim() - 1))
    g = lambda k: Y[(i + k).clamp(0, T0 - 1)]
    P0, P1, P2, P3 = g(-1), g(0), g(1), g(2)
    return 0.5 * (2 * P1 + (-P0 + P2) * u + (2 * P0 - 5 * P1 + 4 * P2 - P3) * u ** 2 + (-P0 + 3 * P1 - 3 * P2 + P3) * u ** 3)


def sign_continuous(q):
    q = q.copy()
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0:
            q[i] = -q[i]
    return q


def smoothstep(x):
    x = torch.clamp(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


@dataclass
class ReconCfg:
    target: str = "keep_duration"            # keep_duration | keep_rise | g1_feasible
    flight: int = 0                          # which flight of the label table
    margin_pre_s: float = 0.30               # window = [takeoff window start - margin_pre, landing window end + margin_post]
    margin_post_s: float = 0.30
    edge_ramp: int = 6                       # frames over which the corrections fade in / out at the window edges
    warp: bool = True                        # free monotone time re-parameterisation inside the three segments
    warp_knot_spacing: int = 4
    # ---- tolerances (soft constraints)
    ballistic_tol: float = 0.5               # m/s^2, |a_com - g| per component in the flight interior (dead zone)
    L_tol: float = 1.0                       # N m s, centroidal angular momentum drift over the flight interior (dead zone)
    torque_margin: float = 0.05              # allowed overshoot of the torque limit (ratio <= 1 + margin), sg9 operator
    vel_ratio: float = 0.95                  # |qd| <= vel_ratio * w_max
    q_margin: float = 0.02                   # rad inside the joint limits
    M_tol: float = 2.0                       # N m, |net moment about the CoM| allowed in the flight (dead zone)
    clearance_min: float = 0.045             # m, both feet above the local ground in the flight interior
    pen_tol: float = 0.0005                  # m allowed penetration of any collision point
    mu: float = 0.6                          # friction coefficient for the (relative) friction-cone check
    cop_tol: float = 0.02                    # m, CoP outside the support polygon allowed
    # ---- G1 capability (B, +-30 % unverified)
    vz_cap: float = 2.72                     # m/s take-off CoM velocity upper bound (B: 2.38 / 2.72 / 3.00 for eta 0.6 / 0.8 / 1.0)
    L_cap: float = 20.5                      # N m s, maximum angular momentum the ground can give about the vertical axis (B yaw LP bound); pitch 50.8
    cap_vz_margin: float = 0.95
    w_T: float = 1.0                         # g1_feasible: weight of the log flight-duration distance
    w_R: float = 0.35                        # g1_feasible: weight of the log CoM-rise distance (rise is the less reliable video estimate)
    rot_air_scale: float | None = None       # g1_feasible: in-air rotation scale (None = keep every phase rotation)
    rise_override: float | None = None
    nf_override: int | None = None
    # ---- optimiser
    stages: tuple = (1.0, 10.0, 100.0)       # penalty multipliers of the constraint terms
    iters: int = 150
    seed_ballistic: bool = True
    verbose: bool = True
    # ---- objective weights (see Problem.loss)
    w: dict = field(default_factory=lambda: dict(
        q=1.0, q_flight=0.3, ee_stance=5.0, ee_air=0.05, root_rot=1.0, root_rot_air=0.1, rot_phase=3.0, key=2.0, smooth=0.3, foot_pin=20.0, warp=0.5,
        ballistic=1.0, L=1.0, torque=1.0, limits=300.0, clearance=10.0, penetration=100.0, cop=0.3, friction=0.3, vel=400.0))



def choose_feasible(nf0, rise0, dz0, dt, cfg):
    """g1_feasible: among flight lengths nf <= nf0 whose ballistic take-off vz (vz = g T/2 - dz/T for the CoM height change dz between the flight end points) stays below the B capability bound times
    cap_vz_margin, take the one closest to the original in the weighted log distance  w_T |ln T/T0| + w_R |ln rise_b/rise0|  (rise_b = apex above the mean of the end points; w_T > w_R because
    the video-estimated rise is the less reliable quantity, SUMMARY X3).  Returns (nf, info)."""
    T0 = (nf0 - 1) * dt; vzc = cfg.vz_cap * cfg.cap_vz_margin
    best, rows = None, []
    for nf in range(max(4, int(nf0 * 0.3)), nf0 + 1):
        T = (nf - 1) * dt
        vz = 0.5 * G * T + dz0 / T            # ballistic: z(T) = vz T - g T^2/2 = dz0
        t_apex = vz / G; rise_b = vz * t_apex - 0.5 * G * t_apex ** 2 - 0.5 * dz0     # apex above the mean of the two end-point heights (same definition as rise0)
        ok = vz <= vzc
        cost = cfg.w_T * abs(math.log(T / T0)) + cfg.w_R * abs(math.log(max(rise_b, 1e-3) / max(rise0, 1e-3)))
        rows.append(dict(nf=nf, T=T, vz=vz, rise=rise_b, feasible=ok, cost=cost))
        if ok and (best is None or cost < best["cost"] - 1e-12):
            best = rows[-1]
    if best is None:
        best = rows[0]
    return best["nf"], dict(chosen=best, vz_cap_used=vzc, w_T=cfg.w_T, w_R=cfg.w_R, table=rows[::3])

# ---------------------------------------------------------------------------------------------------------------------------
# the optimisation problem
# ---------------------------------------------------------------------------------------------------------------------------
BUF = 6
SIG_Q, SIG_EE, SIG_R, SIG_ROT, SIG_PIN_P, SIG_PIN_R = 0.05, 0.05, 0.1, 0.05, 0.005, 0.02
SC_P, SC_TH, SC_Q = 0.1, 0.1, 0.1   # variable scales (u = delta / scale)


def _runs_true(mask):
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        if (not v) and s is not None:
            out.append((s, i)); s = None
    if s is not None:
        out.append((s, len(mask)))
    return out


class Problem:
    """One flight window.  Build once (anchors, flags, targets); ``loss(u, mult)`` is differentiable in the variable vector u."""

    def __init__(self, motion, labels, cfg: ReconCfg, M: G1Torch | None = None):
        from .guards import flights_from_phases
        self.cfg, self.M = cfg, M or G1Torch()
        M = self.M
        self._qlo = torch.tensor(M.q_lo); self._qhi = torch.tensor(M.q_hi)
        self.fps = motion.fps; self.dt = 1.0 / motion.fps
        self.T0 = motion.num_frames
        self.phase0 = np.asarray(labels["phase"]).astype(int)
        self.contact0 = np.asarray(labels["contact"]).astype(bool)
        self.ground0 = np.asarray(labels["ground"], float)
        fl = flights_from_phases(labels, major_rise_m=0.0)
        if not fl:
            raise ValueError("no flight in the phase labels: nothing to reconstruct")
        f = fl[cfg.flight]
        self.fl = f
        s, e, to, ld = f["start"], f["end"], f["to"], f["ld"]
        self.s, self.e, self.to, self.ld = s, e, to, ld
        # original arrays
        self.p0 = torch.tensor(motion.root_pos)
        quat0 = sign_continuous(motion.root_quat_wxyz / np.linalg.norm(motion.root_quat_wxyz, axis=1, keepdims=True))
        self.quat0 = torch.tensor(quat0)
        self.R0 = quat_wxyz_to_mat(self.quat0)
        self.q0 = torch.tensor(motion.joint_pos)
        x0, Rb0 = M.fk(self.p0, self.R0, self.q0)
        self.com0, _ = M.com(x0, Rb0)
        com0 = self.com0.numpy()
        cz = com0[:, 2]
        self.apex0 = s + int(np.argmax(cz[s:e]))
        self.rise0 = float(cz[self.apex0] - 0.5 * (cz[s] + cz[e - 1]))
        self.dz0 = float(cz[e - 1] - cz[s])
        # ---- target flight length
        nf0 = e - s
        info = dict(nf0=nf0, T_b0=(nf0 - 1) * self.dt, rise0=self.rise0, dz0=self.dz0)
        if cfg.nf_override is not None:
            nf = int(cfg.nf_override)
        elif cfg.target == "keep_duration":
            nf = nf0
        elif cfg.target == "keep_rise":
            rise = cfg.rise_override if cfg.rise_override is not None else self.rise0
            nf = int(round(math.sqrt(8 * rise / G) / self.dt)) + 1
        elif cfg.target == "g1_feasible":
            nf, ch = choose_feasible(nf0, self.rise0, self.dz0, self.dt, cfg)
            info["g1_feasible_choice"] = ch
        else:
            raise ValueError(cfg.target)
        self.nf = nf; self.delta = nf - nf0; self.nf0_ = nf0
        info["nf"] = nf
        self.info = info
        # ---- window / local frames
        self.w0 = max(BUF, to - int(round(cfg.margin_pre_s * self.fps)))
        self.w1 = min(self.T0 - BUF, ld + int(round(cfg.margin_post_s * self.fps)))
        self.w1n = self.w1 + self.delta
        self.nF = self.w1n - self.w0             # free frames (output)
        self.L = self.nF + 2 * BUF
        self.t_first = self.w0 - BUF             # output frame of local index 0
        self.T_out = self.T0 + self.delta
        li = lambda t: int(t - self.t_first)
        self.li = li
        self.fs, self.fe = li(s), li(s) + nf       # flight frames (local, half-open)
        self.free = slice(BUF, self.L - BUF)
        # ---- time map: segments A [w0,s) B [s, s+nf) C [s+nf, w1n)
        self.nA, self.nB, self.nC = s - self.w0, nf, self.w1n - s - nf
        assert self.nC == self.w1 - e
        sp = max(2, cfg.warp_knot_spacing)
        def knots(n):
            k = max(2, int(math.ceil(n / sp)) + 1)
            Wm = torch.zeros(n, k)
            for j in range(n):
                x = j * (k - 1) / max(n - 1, 1); a = min(int(x), k - 2); Wm[j, a] = 1 - (x - a); Wm[j, a + 1] = x - a
            return k, Wm
        self.kA, self.WA = knots(self.nA); self.kB, self.WB = knots(self.nB); self.kC, self.WC = knots(self.nC)
        self.n_c = self.kA + self.kB + self.kC if cfg.warp else 0
        self.n_u = self.nF * (3 + 3 + 29)
        # edge mask of the corrections (smoothstep over edge_ramp frames at both window ends)
        i = torch.arange(self.nF, dtype=torch.float64)
        r = float(cfg.edge_ramp)
        self.mask = (smoothstep((i + 1) / r) * smoothstep((self.nF - i) / r))[:, None]
        # ---- output-time flags (local)
        t_loc = np.arange(self.L) + self.t_first
        tau_int = t_loc.copy(); tau_int[li(self.w1n):] = t_loc[li(self.w1n):] - self.delta
        # free frames: nearest-original index through a uniform map for flags
        seg_tau = np.zeros(self.L)
        for k, t in enumerate(t_loc):
            if t < self.w0: seg_tau[k] = t
            elif t >= self.w1n: seg_tau[k] = t - self.delta
            elif t < s: seg_tau[k] = t
            elif t < s + nf: seg_tau[k] = s + (t - s) * (e - s) / nf
            else: seg_tau[k] = t - self.delta
        self.tau_nominal = torch.tensor(seg_tau)
        idx = np.clip(np.round(seg_tau).astype(int), 0, self.T0 - 1)
        ph = self.phase0[idx].copy(); ct = self.contact0[idx].copy(); gr = self.ground0[idx].copy()
        inflight = np.zeros(self.L, bool); inflight[self.fs:self.fe] = True
        ph[inflight] = 2; ph[(~inflight) & (ph == 2)] = 0
        ct[inflight] = False
        self.ph, self.ct, self.gr_np = ph, ct, gr
        self.ground = torch.tensor(gr)
        self.inflight = inflight
        interior = np.zeros(self.L, bool); interior[self.fs + 1:self.fe - 1] = True
        self.interior = interior
        # phase segment boundaries (local) for rotation accounting: A1 [w0,to) A2 [to,s) B [s,s+nf) C1 [s+nf, ld+delta) C2 [ld+delta, w1n)
        self.seg_b = [li(self.w0), li(to), li(s), li(s) + nf, li(ld + self.delta), li(self.w1n)]
        self.seg_names = ["pre", "takeoff", "flight", "landing", "post"]
        # key frames
        apex_out = s + int(round((self.apex0 - s) / (e - s) * nf))
        self.key_frames = sorted({li(s) - 1, li(s), li(apex_out), li(s) + nf - 1, li(s) + nf})
        # weights per frame
        smoothw = np.ones(self.L); smoothw[:BUF] = 0; smoothw[-BUF:] = 0
        smoothw[li(to):self.fe + 2] = 0                     # no smoothing of the corrections through take-off + flight (take-off impulse must survive)
        self.smoothw = torch.tensor(smoothw)
        # anchors (no-warp initial) and rotation targets
        self._init_targets()
        self._baseline_done = False

    # ---------------------------------------------------------------------------------------------------- targets
    def _seg_rot_orig(self, a, b):
        """sum of incremental world rotation vectors of the ORIGINAL over frames [a,b)"""
        if b <= a:
            return torch.zeros(3)
        inc = log_so3(self.R0[a + 1:b + 1] @ self.R0[a:b].transpose(-1, -2))
        return inc.sum(0)

    def _init_targets(self):
        s, e, to, ld, delta = self.s, self.e, self.to, self.ld, self.delta
        w0, w1 = self.w0, self.w1
        orig = [self._seg_rot_orig(w0, to), self._seg_rot_orig(to, s), self._seg_rot_orig(s, e), self._seg_rot_orig(e, ld), self._seg_rot_orig(ld, w1)]
        self.rot_orig = torch.stack(orig)           # (5,3) world rotation vectors per phase segment
        self.rot_target = self.rot_orig.clone()
        self.alloc = dict(orig_deg=[float(np.degrees(r.norm())) for r in orig])

    def set_rotation_allocation(self, air_target_scale: float):
        """g1_feasible: scale the in-air rotation (about the dominant axis) and move the difference into the take-off / landing segments proportionally to their rotation."""
        u = self.rot_orig[2] / self.rot_orig[2].norm()
        air_o = float((self.rot_orig[2] * u).sum())
        air_n = air_o * air_target_scale
        diff = air_o - air_n
        pk, pl = float((self.rot_orig[1] * u).sum()), float((self.rot_orig[3] * u).sum())
        tot = max(abs(pk) + abs(pl), 1e-9)
        self.rot_target = self.rot_orig.clone()
        self.rot_target[2] = u * air_n
        self.rot_target[1] = self.rot_orig[1] + u * diff * abs(pk) / tot
        self.rot_target[3] = self.rot_orig[3] + u * diff * abs(pl) / tot
        self.alloc.update(axis=u.tolist(), air_scale=air_target_scale, target_deg=[float(np.degrees(float((r * u).sum()))) for r in self.rot_target])

    # ---------------------------------------------------------------------------------------------------- variables -> state
    def zeros(self):
        return torch.zeros(self.n_u + self.n_c)

    def tau_of(self, c):
        """(L,) fractional original time of each local frame"""
        if not self.cfg.warp:
            return self.tau_nominal, None
        s, e = self.s, self.e
        cA, cB, cC = c[:self.kA], c[self.kA:self.kA + self.kB], c[self.kA + self.kB:]
        out = []
        for Wm, cc, d_tau in ((self.WA, cA, float(s - self.w0)), (self.WB, cB, float(e - s)), (self.WC, cC, float(self.w1 - e))):
            wgt = torch.softmax(Wm @ cc, 0)
            out.append(d_tau * wgt)
        rho = torch.cat(out)                                       # (nF,) step sizes tau(t+1)-tau(t) for t = w0 .. w1n-1
        tau_free = self.w0 + torch.cat([torch.zeros(1), torch.cumsum(rho, 0)[:-1]])
        tau = torch.cat([self.tau_nominal[:BUF], tau_free, self.tau_nominal[-BUF:]])
        return tau, rho

    def state(self, u):
        n = self.nF
        tau, rho = self.tau_of(u[self.n_u:] if self.cfg.warp else None)
        p_a = catmull_rom(self.p0, tau)
        quat_a = catmull_rom(self.quat0, tau)
        R_a = quat_wxyz_to_mat(quat_a)
        q_a = catmull_rom(self.q0, tau)
        d = u[:self.n_u].reshape(n, 35)
        z = torch.zeros(BUF, 35)
        dfull = torch.cat([z, d * self.mask, z], 0)
        dp = dfull[:, 0:3] * SC_P; dth = dfull[:, 3:6] * SC_TH; dq = dfull[:, 6:] * SC_Q
        p = p_a + dp
        R = exp_so3(dth) @ R_a
        q = q_a + dq
        q = torch.minimum(torch.maximum(q, self._qlo), self._qhi)      # hard joint limits (the soft margin term in the loss keeps the solution off the clamp)
        return dict(p=p, R=R, q=q, tau=tau, rho=rho, p_a=p_a, R_a=R_a, q_a=q_a, dp=dp, dth=dth, dq=dq)


# ---------------------------------------------------------------------------------------------------------------------------
# derivatives, dynamics passes, loss
# ---------------------------------------------------------------------------------------------------------------------------
def derivs_fd(p, R, q, dt):
    """3-point central differences on frames 1..L-2 (the np.gradient / pipeline operator): v, a (root origin), w, al (world), qd, qdd."""
    inc = log_so3(R[1:] @ R[:-1].transpose(-1, -2)) / dt
    w = 0.5 * (inc[1:] + inc[:-1]); al = (inc[1:] - inc[:-1]) / dt
    v = (p[2:] - p[:-2]) / (2 * dt); a = (p[2:] - 2 * p[1:-1] + p[:-2]) / dt ** 2
    qd = (q[2:] - q[:-2]) / (2 * dt); qdd = (q[2:] - 2 * q[1:-1] + q[:-2]) / dt ** 2
    return dict(v=v, a=a, w=w, al=al, qd=qd, qdd=qdd, first=1, n=p.shape[0] - 2)


def derivs_sg(p, R, q, dt):
    rd = root_derivs(p, R, dt)
    qd, qdd = joint_derivs(q, dt, rd["n"], rd["first"])
    return dict(v=rd["v"], a=rd["a"], w=rd["w"], al=rd["al"], qd=qd, qdd=qdd, first=rd["first"], n=rd["n"])


def dyn_pass(M, x, Rb, q, D):
    """Newton-Euler pass on the frames D['first'] .. D['first']+D['n']-1.  Returns the net external wrench about the CoM (Ft, Mt), CoM c / vc, centroidal angular momentum Lc."""
    sl = slice(D["first"], D["first"] + D["n"])
    kd = M.kinematics_d(x[sl], Rb[sl], q[sl], D["qd"], D["qdd"], D["v"], D["a"], D["w"], D["al"])
    F, N = M.wrench_bodies(Rb[sl], kd)
    Ft, Mt, c = M.total_wrench(kd, F, N)
    vcom = torch.einsum("b,tbi->ti", M.mass, kd["vc"]) / M.M
    r = kd["xc"] - c[:, None]
    Iw = M.inertia_world(Rb[sl])
    Lc = (M.mass[None, :, None] * torch.cross(r, kd["vc"] - vcom[:, None], dim=-1)).sum(1) + torch.einsum("tbij,tbj->ti", Iw, kd["w"])
    return dict(sl=sl, kd=kd, F=F, N=N, Ft=Ft, Mt=Mt, c=c, vcom=vcom, Lc=Lc)


def contact_distribution(M, Ft, Mt, c, pts, mask, mu, eps=1e-3):
    """Per-frame force distribution on the masked contact points: weighted min-norm solution of  sum f = Ft,  sum (p-c) x f = Mt  (friction-pyramid-weighted norm, regularised).
    Returns f (T,N,3) and the wrench-matching residual (T,6) in units (mg, 0.1 m mg).  A differentiable surrogate of the NNLS distribution used for the final report."""
    T, N = mask.shape
    mg = M.M * G
    r = pts - c[:, None]
    A = torch.cat([torch.eye(3).expand(T, N, 3, 3), skew(r)], 2) * mask[:, :, None, None]    # (T,N,6,3)
    A = A.permute(0, 2, 1, 3).reshape(T, 6, 3 * N)
    D = torch.tensor([1 / mg] * 3 + [1 / (0.1 * mg)] * 3)
    A = A * D[None, :, None]
    wv = torch.cat([Ft, Mt], 1) * D[None]
    Wi = torch.tensor([mu * mu, mu * mu, 1.0]).repeat(N)
    AW = A * Wi[None, None]
    Gm = AW @ A.transpose(1, 2) + eps * torch.eye(6)[None]
    lam = torch.linalg.solve(Gm, wv[..., None])
    f = (AW.transpose(1, 2) @ lam)[..., 0].reshape(T, N, 3)
    res = wv - (A @ f.reshape(T, 3 * N, 1))[..., 0]
    return f, res


def hinge2(x, thr):
    return torch.relu(x - thr) ** 2


class _nullctx:
    def __enter__(self): return self
    def __exit__(self, *a): return False


def _prepare(self):
    """lazy anchor-dependent constants"""
    if getattr(self, "_prepared", False):
        return
    M, cfg = self.M, self.cfg
    with torch.no_grad():
        S = self.state(self.zeros())
        xa, Rba = M.fk(S["p_a"], S["R_a"], S["q_a"])
        ca, _ = M.com(xa, Rba)
        self.anchor = dict(x=xa, Rb=Rba, com=ca, q=S["q_a"], p=S["p_a"], R=S["R_a"])
        pts = M.points(xa, Rba); h = pts[..., 2] - M.cp_rad[None]
        hf = torch.stack([h[:, M.foot_pts["left"]].min(1).values, h[:, M.foot_pts["right"]].min(1).values], 1) - self.ground[:, None]
        self.foot_h_anchor = hf
        qd = (self.q0[2:] - self.q0[:-2]) / (2 * self.dt)          # velocity cap = max(0.95 hardware, ORIGINAL peak): time compression must not push a joint beyond what the source already had
        self.qd_anchor_max = qd.abs().max(0).values.numpy() * 1.0
        # nominal step sizes of tau on the free frames
        tn = self.tau_nominal[BUF:self.L - BUF]
        rho = torch.cat([tn[1:] - tn[:-1], torch.tensor([float(self.w1) - float(tn[-1])])])
        self.rho_nom = rho
        # force set: contact-labelled OR foot within 6 cm of the ground (unresolved frames), never in flight
        near = (hf < 0.06).numpy()
        fs = (self.ct | near) & (~self.inflight)[:, None]
        self.force_set = fs
        ev = np.zeros(self.L, bool); ev[BUF:self.L - BUF] = True
        trusted = fs.any(1) | self.interior
        trusted[self.fs:self.fs + 2] = False; trusted[self.fe - 2:self.fe] = False       # smeared flight edges
        self.eval_mask = ev & trusted
        bal = np.zeros(self.L, bool); bal[self.fs + 1:self.fe - 1] = True
        self.bal_idx = torch.tensor(np.nonzero(bal[1:-1])[0])
    self._prepared = True
    # baselines of the ANCHOR (support-phase dynamics inherited from the video estimate are NOT the reconstruction's job: the penalties are 'do not get worse than the anchor')
    with torch.no_grad():
        sup_a = self.support_pass(self.anchor["p"], self.anchor["R"], self.anchor["q"], self.anchor["x"], self.anchor["Rb"])
    self.base = dict(ratio=sup_a["ratio"].clone(), res=sup_a["res"].abs().clone(), fviol=sup_a["fviol"].clone(), unil=sup_a["unil"].clone(),
                     lim=(torch.relu(torch.tensor(M.q_lo + cfg.q_margin) - self.anchor["q"]) + torch.relu(self.anchor["q"] - torch.tensor(M.q_hi - cfg.q_margin))))


def _contact_mask(self):
    """(L,28) mask of sole points that carry force: force-set foot, point within 25 mm of the foot's lowest anchor point."""
    M = self.M
    pts_a = M.points(self.anchor["x"], self.anchor["Rb"]); h_a = pts_a[..., 2] - M.cp_rad[None]
    cols = []
    for j, side in enumerate(("left", "right")):
        idx = M.foot_pts[side]; hh = h_a[:, idx]
        m = (hh < hh.min(1, keepdim=True).values + 0.025).double() * torch.tensor(self.force_set[:, j], dtype=torch.float64)[:, None]
        cols.append(m)
    return torch.cat(cols, 1)


def _support_pass(self, p, R, q, x, Rb):
    """sg9-operator inverse dynamics (B convention) with the min-norm friction-pyramid contact distribution on the force set.  Returns dict(Dsg, Ps, tau, f, res, mask, ratio, fviol, unil)."""
    cfg, M = self.cfg, self.M
    Dsg = derivs_sg(p, R, q, self.dt)
    Ps = dyn_pass(M, x, Rb, q, Dsg)
    sl = Ps["sl"]
    pts_all = M.points(x[sl], Rb[sl])
    foot_all = torch.cat([M.foot_pts["left"], M.foot_pts["right"]])
    sole = pts_all[:, foot_all].clone(); sole[..., 2] = sole[..., 2] - 0.01
    mask = self.contact_mask()[sl]
    f, res = contact_distribution(M, Ps["Ft"], Ps["Mt"], Ps["c"], sole, mask, cfg.mu)
    bidx = torch.cat([torch.full((len(M.foot_pts["left"]),), M.ank_body[0]), torch.full((len(M.foot_pts["right"]),), M.ank_body[1])])[None].expand(f.shape[0], -1)
    tau = M.joint_torques(x[sl], Rb[sl], Ps["kd"], Ps["F"], Ps["N"], ext=(bidx, sole, f), qdd=Dsg["qdd"])
    ratio = tau.abs() / torch.tensor(M.tau_max)[None]
    fn = f[..., 2]; ft = torch.linalg.norm(f[..., :2] + 1e-12, dim=-1)
    fviol = torch.relu(ft - cfg.mu * fn.clamp(min=0)).sum(-1); unil = torch.relu(-fn).sum(-1)
    return dict(Dsg=Dsg, Ps=Ps, tau=tau, f=f, res=res, mask=mask, ratio=ratio, fviol=fviol, unil=unil)


def _loss(self, u, mult=1.0, detail=False):
    self.prepare()
    cfg, M, w = self.cfg, self.M, self.cfg.w
    L, dt, nF = self.L, self.dt, self.nF
    S = self.state(u)
    p, R, q = S["p"], S["R"], S["q"]
    x, Rb = M.fk(p, R, q)
    xa, Rba = self.anchor["x"], self.anchor["Rb"]
    fr = slice(BUF, L - BUF)
    infl = torch.tensor(self.inflight)
    T_ = {}
    # ---------------------------------------------------------------- deviation from the anchor
    wq = torch.where(infl, torch.tensor(w["q_flight"]), torch.tensor(1.0))
    for k in self.key_frames:
        if 0 <= k < L:
            wq[k] = wq[k] + w["key"]
    T_["q"] = w["q"] * (((q - S["q_a"]) / SIG_Q) ** 2 * wq[:, None])[fr].mean()
    ee = M.ee_bodies
    ct = torch.tensor(self.ct, dtype=torch.float64)
    com, _ = M.com(x, Rb)
    comA = self.anchor["com"]
    wee = torch.where(infl, torch.tensor(w["ee_air"]), torch.tensor(0.5))[:, None].repeat(1, len(ee))
    for j in (0, 1):
        f = ee.index(M.ank_body[j])
        wee[:, f] = torch.where(infl, torch.tensor(w["ee_air"]), torch.tensor(w["ee_stance"]) * ct[:, j] + 0.5 * (1 - ct[:, j]))
    # end-effector trajectories relative to the CoM (world axes): the CoM is allowed to move (that is the point of the reconstruction)
    rel = (x[:, ee] - com[:, None]) - (xa[:, ee] - comA[:, None])
    T_["ee"] = ((rel / SIG_EE) ** 2).sum(-1).mul(wee)[fr].mean()
    wr = torch.where(infl, torch.tensor(w["root_rot_air"]), torch.tensor(w["root_rot"]))
    T_["root_rot"] = ((S["dth"] / SIG_ROT) ** 2).sum(-1).mul(wr)[fr].mean()
    inc = log_so3(R[1:] @ R[:-1].transpose(-1, -2))
    rs = torch.stack([inc[self.seg_b[i]:self.seg_b[i + 1]].sum(0) for i in range(5)])
    T_["rot_phase"] = w["rot_phase"] * (((rs - self.rot_target) / SIG_ROT) ** 2).sum(-1).mean()
    d2 = lambda a: a[2:] - 2 * a[1:-1] + a[:-2]
    sw = self.smoothw[1:-1]
    sm = ((d2(S["dp"]) / 0.01) ** 2 + (d2(S["dth"]) / 0.02) ** 2).sum(-1) / 6 + ((d2(S["dq"]) / 0.02) ** 2).mean(-1)
    T_["smooth"] = w["smooth"] * (sm * sw).sum() / max(float(sw.sum()), 1.0)
    cpin = torch.tensor(self.ct & (~self.inflight)[:, None], dtype=torch.float64)
    pin = 0.0
    for j in (0, 1):
        b = M.ank_body[j]
        pe = ((x[:, b] - xa[:, b]) / SIG_PIN_P) ** 2
        re = (log_so3(Rb[:, b] @ Rba[:, b].transpose(-1, -2)) / SIG_PIN_R) ** 2
        pin = pin + ((pe.sum(-1) + re.sum(-1)) * cpin[:, j])[fr].sum()
    T_["foot_pin"] = w["foot_pin"] * pin / max(float(cpin[fr].sum()), 1.0)
    if cfg.warp:
        T_["warp"] = w["warp"] * (((S["rho"] - self.rho_nom) / self.rho_nom) ** 2).mean()
    # ---------------------------------------------------------------- flight: ballistic CoM, zero net moment, take-off state (fd operator = pipeline velocities)
    Dfd = derivs_fd(p, R, q, dt)
    Pf = dyn_pass(M, x, Rb, q, Dfd)                      # frames 1..L-2
    bi = self.bal_idx
    if len(bi):
        T_["ballistic"] = mult * w["ballistic"] * (hinge2((Pf["Ft"][bi] / M.M).abs(), cfg.ballistic_tol) / 1.0).sum(-1).mean()
        T_["moment"] = mult * w["L"] * (hinge2(Pf["Mt"][bi].abs(), cfg.M_tol) / 25.0).sum(-1).mean()
        a, b = self.fs, self.fe - 1
        n = b - a; T = n * dt
        ts = torch.arange(n + 1, dtype=torch.float64) * dt
        c0, c1 = com[a], com[b]
        vv = (c1 - c0) / T; vv = vv.clone(); vv[2] = vv[2] + 0.5 * G * T
        par = c0[None] + vv[None] * ts[:, None]; par = par.clone(); par[:, 2] = par[:, 2] - 0.5 * G * ts ** 2
        T_["parabola"] = mult * w["ballistic"] * (((com[a:b + 1] - par) / 0.02) ** 2).sum(-1).mean()
        vcom_a = (com[a + 1] - com[a - 1]) / (2 * dt); vpar_a = vv
        vcom_b = (com[b + 1] - com[b - 1]) / (2 * dt); vpar_b = vv - torch.tensor([0, 0, G * T])
        T_["takeoff_vel"] = mult * w["ballistic"] * ((((vcom_a - vpar_a) / 0.2) ** 2).sum() + (((vcom_b - vpar_b) / 0.2) ** 2).sum())
        Lc = Pf["Lc"]                                    # index k <-> frame k+1
        T_["L_end"] = mult * w["L"] * (hinge2((Lc[b - 1] - Lc[a - 1]).abs(), cfg.L_tol) / 4.0).sum()
        self._aux = dict(vz_takeoff=vcom_a[2], vz_par=vpar_a[2])
    # ---------------------------------------------------------------- joint torques (sg9 operator, B口径), contact forces
    sp = self.support_pass(p, R, q, x, Rb)
    Dsg, Ps, tau, f, res, mask, ratio = sp["Dsg"], sp["Ps"], sp["tau"], sp["f"], sp["res"], sp["mask"], sp["ratio"]
    sl = Ps["sl"]
    ev = torch.tensor(self.eval_mask)[sl]
    sup = ev & (mask.sum(-1) > 0)
    B = self.base
    tcap = torch.maximum(torch.full_like(B["ratio"], 1 + cfg.torque_margin), B["ratio"] * 1.03)   # never above the (1+margin) hardware cap unless the anchor already is
    T_["torque"] = mult * w["torque"] * (torch.relu(ratio - tcap) ** 2)[ev].mean() * 10
    mg = M.M * G
    if sup.any():
        T_["friction"] = mult * w["friction"] * ((torch.relu(sp["fviol"] - B["fviol"] * 1.05) / mg * 10) ** 2)[sup].mean()
        T_["unilateral"] = mult * w["friction"] * ((torch.relu(sp["unil"] - B["unil"] * 1.05) / mg * 10) ** 2)[sup].mean()
        T_["wrench_res"] = mult * w["cop"] * (hinge2(res.abs(), torch.clamp(B["res"] * 1.05, min=0.05))[sup]).sum(-1).mean() * 10
    # ---------------------------------------------------------------- limits
    ql = torch.tensor(M.q_lo + cfg.q_margin); qh = torch.tensor(M.q_hi - cfg.q_margin)
    T_["limits"] = mult * w["limits"] * (torch.relu(torch.relu(ql - q) + torch.relu(q - qh) - B["lim"] * 1.05) / 0.05)[fr].pow(2).mean()
    vcap = torch.maximum(cfg.vel_ratio * torch.tensor(M.w_max), torch.tensor(self.qd_anchor_max))[None]
    T_["vel"] = mult * w["vel"] * (hinge2(Dfd["qd"].abs(), vcap) / 4.0)[BUF - 1:L - BUF - 1].mean()
    # ---------------------------------------------------------------- penetration / clearance
    ptsw = M.points(x, Rb); h = ptsw[..., 2] - M.cp_rad[None]
    h_a = (M.points(xa, Rba)[..., 2] - M.cp_rad[None])
    allow = torch.minimum(h_a.min(1).values, torch.zeros(1)) - cfg.pen_tol
    T_["penetration"] = mult * w["penetration"] * ((torch.relu(allow - h.min(1).values) / 0.005) ** 2)[fr].mean()
    if len(bi):
        hl = h[:, M.foot_pts["left"]].min(1).values; hr = h[:, M.foot_pts["right"]].min(1).values
        ftz = torch.minimum(hl, hr) - self.ground
        ii = torch.tensor(self.interior)
        T_["clearance"] = mult * w["clearance"] * ((torch.relu(cfg.clearance_min - ftz) / 0.02) ** 2)[ii].mean()
    if cfg.target == "g1_feasible" and len(bi):
        T_["vz_cap"] = mult * 10.0 * (torch.relu(vcom_a[2] - cfg.vz_cap * cfg.cap_vz_margin) / 0.2) ** 2
    total = sum(T_.values())
    if detail:
        return total, {k: float(v) for k, v in T_.items()}, dict(S=S, x=x, Rb=Rb, com=com, Pf=Pf, Ps=Ps, tau=tau, f=f, res=res, mask=mask, Dfd=Dfd, Dsg=Dsg, ratio=ratio, rs=rs)
    return total


Problem.prepare = _prepare
Problem.contact_mask = _contact_mask
Problem.support_pass = _support_pass
Problem.loss = _loss


# ---------------------------------------------------------------------------------------------------------------------------
# seeding + solver
# ---------------------------------------------------------------------------------------------------------------------------
def _seed(self):
    """u0: root translation that moves the anchor CoM onto the ballistic parabola through the (anchor) end-point CoMs of the flight, faded in over the take-off / out over the landing."""
    self.prepare()
    u = self.zeros()
    cA = self.anchor["com"]
    a, b = self.fs, self.fe - 1
    T = (b - a) * self.dt
    ts = torch.arange(b - a + 1, dtype=torch.float64) * self.dt
    c0, c1 = cA[a], cA[b]
    vv = (c1 - c0) / T; vv = vv.clone(); vv[2] = vv[2] + 0.5 * G * T
    par = c0[None] + vv[None] * ts[:, None]; par = par.clone(); par[:, 2] = par[:, 2] - 0.5 * G * ts ** 2
    dcom = torch.zeros(self.L, 3)
    dcom[a:b + 1] = par - cA[a:b + 1]
    # fade-in / fade-out of the translation correction (not at the flight edge frames themselves): linear ramp over `ramp` frames before / after
    ramp = 8
    for k in range(1, ramp + 1):
        wgt = float(smoothstep(torch.tensor(1 - k / (ramp + 1))))
        if a - k >= BUF: dcom[a - k] = dcom[a] * wgt
        if b + k < self.L - BUF: dcom[b + k] = dcom[b] * wgt
    d = (dcom[BUF:self.L - BUF] / SC_P) / self.mask.clamp(min=0.3)
    U = u[:self.n_u].reshape(self.nF, 35).clone(); U[:, 0:3] = d
    u = u.clone(); u[:self.n_u] = U.reshape(-1)
    return u


def _solve(self, u0=None, stages=None, iters=None, log=print):
    cfg = self.cfg
    stages = stages or cfg.stages; iters = iters or cfg.iters
    u = (u0 if u0 is not None else (self._seed() if cfg.seed_ballistic else self.zeros())).clone().requires_grad_(True)
    hist = []
    t0 = time.time()
    for mult in stages:
        opt = torch.optim.LBFGS([u], lr=1.0, max_iter=iters, max_eval=int(iters * 1.5), history_size=40, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            l = self.loss(u, mult)
            l.backward()
            return l
        try:
            opt.step(closure)
        except Exception as e:  # noqa: BLE001
            log(f"[recon] L-BFGS stage x{mult} aborted: {e!r}")
        with torch.no_grad():
            tot, terms, _ = self.loss(u, mult, detail=True)
        hist.append(dict(mult=mult, total=float(tot), terms=terms, seconds=round(time.time() - t0, 1)))
        if cfg.verbose:
            log(f"[recon] stage x{mult:g}: total {float(tot):.4g}  " + " ".join(f"{k}={v:.3g}" for k, v in terms.items() if v > 1e-3 * max(float(tot), 1e-9)) + f"  ({time.time() - t0:.0f}s)")
    return u.detach(), hist


Problem._seed = _seed
Problem.solve = _solve


# ---------------------------------------------------------------------------------------------------------------------------
# solution -> arrays, physical (unit-ful) diagnostics of a solution
# ---------------------------------------------------------------------------------------------------------------------------
def _assemble(self, u, orig=None):
    """Full output arrays for variable vector u: dict(root_pos (T0+delta,3), root_quat (T0+delta,4 wxyz), q (T0+delta,29)).  Frames outside the window are the original frames (shifted by delta after
    the window).  ``orig`` = dict(root_pos, root_quat, q) of the ORIGINAL arrays (default: those the Problem was built from)."""
    with torch.no_grad():
        S = self.state(u)
    orig = orig or dict(root_pos=self.p0.numpy(), root_quat=self.quat0.numpy(), q=self.q0.numpy())
    t0, d = self.t_first, self.delta
    tail = self.t_first + self.L - d
    quat = mat_to_quat_wxyz_np(S["R"].numpy())
    # sign continuity with the preceding original frame, and the tail follows the local chunk
    ref = orig["root_quat"][t0 - 1] if t0 > 0 else quat[0]
    if np.dot(quat[0], ref) < 0:
        quat[0] = -quat[0]
    quat = sign_continuous(quat)
    tailq = orig["root_quat"][tail:].copy()
    if len(tailq) and np.dot(tailq[0], quat[-1]) < 0:
        tailq = -tailq
    out = dict(root_pos=np.concatenate([orig["root_pos"][:t0], S["p"].numpy(), orig["root_pos"][tail:]]),
               root_quat=np.concatenate([orig["root_quat"][:t0], quat, tailq]),
               q=np.concatenate([orig["q"][:t0], S["q"].numpy(), orig["q"][tail:]]))
    return out


def _physical(self, u):
    """Unit-ful diagnostics of a solution in the model's own (differentiable, fd / sg9 operator) terms; ``u = zeros`` gives the anchor (time-aligned original)."""
    self.prepare()
    M, dt = self.M, self.dt
    with torch.no_grad():
        tot, terms, aux = self.loss(u, 1.0, detail=True)
    S, com, Pf = aux["S"], aux["com"], aux["Pf"]
    bi = self.bal_idx
    a, b = self.fs, self.fe - 1
    out = dict(terms={k: float(v) for k, v in terms.items()})
    if len(bi):
        exc = Pf["Ft"][bi] / M.M
        out["flight_az_resid_max"] = float(exc.abs().max())           # |a_com - g| per component (m/s^2), flight interior
        out["flight_Mt_max_Nm"] = float(Pf["Mt"][bi].abs().max())
        Lc = Pf["Lc"]
        out["flight_L_drift"] = float((Lc[b - 1] - Lc[a - 1]).norm())
        vcom_a = (com[a + 1] - com[a - 1]) / (2 * dt)
        out["takeoff_vcom"] = vcom_a.tolist()
        out["flight_frames"] = int(self.fe - self.fs)
        zc = com[a:b + 1, 2]
        out["com_rise_m"] = float(zc.max() - 0.5 * (zc[0] + zc[-1]))
        out["com_apex_z"] = float(zc.max())
        n = b - a; ts = torch.arange(n + 1, dtype=torch.float64) * dt
        vv = (com[b] - com[a]) / (n * dt); vv = vv.clone(); vv[2] = vv[2] + 0.5 * G * n * dt
        par = com[a][None] + vv[None] * ts[:, None]; par = par.clone(); par[:, 2] = par[:, 2] - 0.5 * G * ts ** 2
        out["flight_parabola_rms_mm"] = float(((com[a:b + 1] - par) ** 2).sum(-1).mean().sqrt() * 1000)
    ev = torch.tensor(self.eval_mask)[aux["Ps"]["sl"]]
    out["torque_ratio_max"] = float(aux["ratio"][ev].max()) if ev.any() else 0.0
    out["torque_ratio_p95"] = float(torch.quantile(aux["ratio"][ev].flatten(), 0.95)) if ev.any() else 0.0
    xa, Rba = self.anchor["x"], self.anchor["Rb"]
    fr = slice(BUF, self.L - BUF)
    pin = []
    for j in (0, 1):
        bb = M.ank_body[j]
        m = torch.tensor(self.ct[:, j] & ~self.inflight)
        if m.any():
            dpos = (aux["x"][:, bb] - xa[:, bb]).norm(dim=-1)[m]
            pin.append(float(dpos.max()))
    out["planted_foot_dev_max_mm"] = float(max(pin) * 1000) if pin else 0.0
    out["dp_max_mm"] = float(S["dp"].abs().max() * 1000)
    out["dth_max_deg"] = float(np.degrees(S["dth"].norm(dim=-1).max()))
    out["dq_max_deg"] = float(np.degrees(S["dq"].abs().max()))
    out["dq_rms_deg"] = float(np.degrees((S["dq"][fr] ** 2).mean().sqrt()))
    out["rot_phase_deg"] = [float(np.degrees(float(r.norm()))) for r in aux["rs"]]
    out["rot_phase_vec_deg"] = [np.degrees(r.numpy()).round(2).tolist() for r in aux["rs"]]
    h = M.points(aux["x"], aux["Rb"])[..., 2] - M.cp_rad[None]
    out["min_geom_height_mm"] = float(h.min() * 1000)
    out["tau_of"] = S["tau"].numpy()
    return out


Problem.assemble = _assemble
Problem.physical = _physical


# ---------------------------------------------------------------------------------------------------------------------------
# registered step
# ---------------------------------------------------------------------------------------------------------------------------
DEFAULT_STEP_CFG = dict(target="keep_duration", flights="all", guard=True, spec="recon", skip_consistent=True, consistent_parabola_rms_mm=30.0, consistent_az_resid=50.0,
                        save_rejected=True, verbose=False, overrides={}, declared_v_tol=0.40, dur_tol_frames=3, rise_tol=0.15, rise_hard=1.6, L_frac_declared=1.5, L_abs_declared=4.0, land_acc_hi_declared=7.0)


def design_for_nf(nf, dz0, dt):
    """Ballistic take-off vz and apex rise (above the mean of the end points) of a flight of ``nf`` frames whose CoM height changes by dz0 between the end points."""
    T = (nf - 1) * dt
    vz = 0.5 * G * T + dz0 / T
    ta = vz / G
    return dict(T=T, vz=vz, rise=vz * ta - 0.5 * G * ta ** 2 - 0.5 * dz0)


def _cfg_from(d, target=None, **kw):
    fields = {f for f in ReconCfg.__dataclass_fields__}
    c = {k: v for k, v in dict(d).items() if k in fields}
    if target:
        c["target"] = target
    c.update(kw)
    w = dict(ReconCfg().w); w.update(c.pop("w", {}) or {})
    return ReconCfg(w=w, **c)


def _q_dev_stats(q_new, q_ref, names=None):
    d = np.degrees(np.abs(q_new - q_ref)); rms = np.sqrt((d ** 2).mean(0))
    names = names or list(MF.G1_JOINT_NAMES)
    order = np.argsort(-d.max(0))[:6]
    return dict(max_deg=float(d.max()), rms_deg_all=float(np.sqrt((d ** 2).mean())), per_joint_max_deg={names[i]: round(float(d[:, i].max()), 2) for i in range(29)},
                per_joint_rms_deg={names[i]: round(float(rms[i]), 3) for i in range(29)}, worst=[(names[i], round(float(d[:, i].max()), 2)) for i in order])


def _ee_dev(M, p_new, R_new, q_new, p_ref, R_ref, q_ref):
    """end-effector position deviation (mm) of ankles / wrists / elbows / knees / torso: world and CoM-relative"""
    with torch.no_grad():
        xn, Rn = M.fk(torch.tensor(p_new), torch.tensor(R_new), torch.tensor(q_new)); xr, Rr = M.fk(torch.tensor(p_ref), torch.tensor(R_ref), torch.tensor(q_ref))
        cn, _ = M.com(xn, Rn); cr, _ = M.com(xr, Rr)
        ee = M.ee_bodies; nm = [M.body_names[i] for i in ee]
        dw = (xn[:, ee] - xr[:, ee]).norm(dim=-1) * 1000
        dr = ((xn[:, ee] - cn[:, None]) - (xr[:, ee] - cr[:, None])).norm(dim=-1) * 1000
    return dict(names=nm, world_max_mm={n: round(float(dw[:, i].max()), 1) for i, n in enumerate(nm)}, world_rms_mm={n: round(float((dw[:, i] ** 2).mean().sqrt()), 1) for i, n in enumerate(nm)},
                com_relative_max_mm={n: round(float(dr[:, i].max()), 1) for i, n in enumerate(nm)}, com_relative_rms_mm={n: round(float((dr[:, i] ** 2).mean().sqrt()), 1) for i, n in enumerate(nm)})


def _quat_arrays(m):
    q = m.root_quat_wxyz / np.linalg.norm(m.root_quat_wxyz, axis=1, keepdims=True)
    return sign_continuous(q)


def recon(motion, labels, cfg=None, ctx=None):
    """Reconstruct the flight(s) of ``motion`` (see module docstring).  Returns (Motion, info).  The input motion is not modified.  ``labels`` = phase sidecar arrays of ``motion``."""
    from . import guards as GD
    from . import phase as PH
    from . import dyn
    t_all = time.time(); ctx = ctx or {}; log = ctx.get("log") or (lambda *_: None)
    C = dict(DEFAULT_STEP_CFG); C.update({k: v for k, v in (cfg or {}).items() if k in DEFAULT_STEP_CFG or k in ReconCfg.__dataclass_fields__}); ov = dict(C.get("overrides") or {})
    cfg0 = _cfg_from({**{k: v for k, v in C.items() if k in ReconCfg.__dataclass_fields__}, **ov})
    lab0 = GD.as_phase_dict(labels); fl0 = GD.flights_from_phases(lab0, major_rise_m=0.0)
    if not fl0:
        return motion, dict(step=STEP_NAME, target=C["target"], delta_frames=[], declared=dict(flight_duration_frames=[], com_rise_frac=[], rotation_scale=[]), status="UNCHANGED(no flight)", flights=[], note="no flight in the phase labels: nothing to reconstruct (the step is a no-op, the motion is bit-identical)")
    fidx = list(range(len(fl0))) if C["flights"] in ("all", None) else [int(i) for i in (C["flights"] if isinstance(C["flights"], (list, tuple)) else [C["flights"]])]
    src = dict(root_pos=motion.root_pos.copy(), root_quat=motion.root_quat_wxyz.copy(), q=motion.joint_pos.copy())
    spec = GD.guard_spec(C["spec"]) if C["guard"] else None
    M = G1Torch()
    cur = motion; cur_lab = lab0
    spec_over = {}
    cum_delta = [0] * len(fl0)          # frames added to flight i's duration
    rise_decl = [0.0] * len(fl0); rot_decl = [0.0] * len(fl0)
    flights_designed = [dict(f) for f in fl0]
    per = []; accepted_any = False
    map_phase = np.asarray(lab0["phase"]).astype(int).copy(); map_contact = np.asarray(lab0["contact"]).astype(bool).copy()
    shift_so_far = 0
    m0 = None; Kg = None
    if spec is not None:
        guard0 = GD.Guard(spec, dict(src, fps=motion.fps), fl0, contact=map_contact, phase=map_phase)
        m0 = guard0.m0
    for i in fidx:
        t0 = time.time(); rec = dict(flight=i, window_source=[fl0[i]["start"], fl0[i]["end"]])
        flc = GD.flights_from_phases(cur_lab, major_rise_m=0.0)
        if len(flc) != len(fl0):
            rec.update(status="SKIPPED", reason=f"re-detected {len(flc)} flights after the previous reconstruction (expected {len(fl0)})"); per.append(rec); continue
        cf = _cfg_from(C, flight=i, verbose=bool(C["verbose"]), **ov)
        try:
            P = Problem(cur, cur_lab, cf, M)
        except Exception as e:  # noqa: BLE001
            rec.update(status="SKIPPED", reason=repr(e)); per.append(rec); continue
        P.prepare()
        rec["design"] = dict(P.info); rec["design"]["target"] = cf.target
        pa = P.physical(P.zeros()); rec["anchor"] = {k: v for k, v in pa.items() if k not in ("tau_of", "terms")}
        dsg = design_for_nf(P.nf, P.dz0, P.dt)
        rec["design"].update(vz_design=dsg["vz"], rise_design=dsg["rise"], T_design=dsg["T"], vz_cap=cf.vz_cap)
        rec["capability"] = dyn.to_jsonable(dyn.jump_requirement(dsg["T"], dsg["rise"]))
        rec["capability"]["vz_design_over_cap_param"] = dsg["vz"] / cf.vz_cap
        # self-consistent flights are left alone (not asked to be re-shaped)
        if C["skip_consistent"] and abs(P.delta) <= 1 and pa["flight_parabola_rms_mm"] <= C["consistent_parabola_rms_mm"] and pa["flight_az_resid_max"] <= C["consistent_az_resid"]:
            rec.update(status="SKIPPED_CONSISTENT", reason=f"flight is already self-consistent in the model's terms (parabola RMS {pa['flight_parabola_rms_mm']:.1f} mm <= {C['consistent_parabola_rms_mm']}, max |a-g| {pa['flight_az_resid_max']:.2f} <= {C['consistent_az_resid']} m/s^2): not touched")
            per.append(rec); log(f"[recon] flight {i}: {rec['reason']}"); continue
        if cf.target == "g1_feasible" and cf.rot_air_scale is not None:
            P.set_rotation_allocation(cf.rot_air_scale)
        # DECLARED take-off velocity change: the design (ballistic through the anchor end-point CoMs for nf frames) implies take-off vz and vxy; the guard's take-off velocity thresholds are opened to
        # exactly |design - source| + tol for the flights reconstructed so far (explicit, reported), everything else stays at the recon-spec default
        cA = P.anchor["com"]; a_, b_ = P.fs, P.fe - 1; Td = (b_ - a_) * P.dt
        vxy_d = ((cA[b_] - cA[a_]) / Td)[:2]
        v0_src = (cA[a_ + 1] - cA[a_ - 1]) / (2 * P.dt)
        dec_v = dict(vz_src=float(v0_src[2]), vz_design=float(dsg["vz"]), vxy_src=v0_src[:2].tolist(), vxy_design=vxy_d.tolist(), tol=C["declared_v_tol"])
        rec["declared_takeoff_velocity"] = dec_v
        spec_over["vz_abs"] = max(spec_over.get("vz_abs", 0.0), abs(dsg["vz"] - float(v0_src[2])) + C["declared_v_tol"])
        spec_over["vxy_abs"] = max(spec_over.get("vxy_abs", 0.0), float((vxy_d - v0_src[:2]).norm()) + C["declared_v_tol"])
        spec_over["vz_frac"] = 0.0
        # shortening the flight at the same accumulated rotation / joint motion implies proportionally larger angular momentum and joint speeds (time compression): declared via the compression ratio
        comp = max(1.0, (P.nf0_ - 1) / max(P.nf - 1, 1)) if hasattr(P, "nf0_") else 1.0
        spec_over["L_frac"] = max(spec_over.get("L_frac", 0.0), C["L_frac_declared"], 2.0 * (comp - 1.0) + 0.3)
        spec_over["jv_frac"] = max(spec_over.get("jv_frac", 0.0), 1.0, comp * 1.05 if comp > 1.0 else 1.0)
        spec_over["L_abs"] = max(spec_over.get("L_abs", 0.0), C["L_abs_declared"])
        spec_over["rise_frac"] = max(spec_over.get("rise_frac", 0.0), C["rise_tol"])
        rec["declared_compression"] = comp
        # landing: a higher / faster flight lands faster; the landing-impact budget follows the design (peak deceleration ~ vz_land^2 for an unchanged stroke), and is REPORTED
        vl_src = float(((cA[b_ + 1] - cA[b_ - 1]) / (2 * P.dt))[2]); vl_des = float(dsg["vz"] - G * dsg["T"])
        ratio_l = (vl_des / vl_src) ** 2 if abs(vl_src) > 0.3 else 1.0
        spec_over["land_acc_hi"] = max(spec_over.get("land_acc_hi", 0.0), C["land_acc_hi_declared"], 2.0 * ratio_l)
        spec_over["declared_rise_hard_frac"] = C["rise_hard"]
        rec["declared_landing"] = dict(vz_land_src=vl_src, vz_land_design=vl_des, impact_ratio_design=ratio_l)
        spec_over["dur_frames"] = C["dur_tol_frames"]
        spec = GD.guard_spec(C["spec"], **spec_over) if C["guard"] else None
        u, hist = P.solve(log=log)
        ps = P.physical(u)
        rec["solution"] = {k: v for k, v in ps.items() if k not in ("tau_of", "terms")}; rec["terms"] = ps["terms"]; rec["solve"] = dict(stages=hist, seconds=round(time.time() - t0, 1))
        out = P.assemble(u)
        # time-aligned anchor (for deviation statistics)
        with torch.no_grad():
            S = P.state(u)
        t_lo, t_hi = P.t_first, P.t_first + P.L
        q_al = out["q"].copy(); q_al[t_lo:t_hi] = S["q_a"].numpy()
        p_al = out["root_pos"].copy(); p_al[t_lo:t_hi] = S["p_a"].numpy()
        R_al = quat_wxyz_to_mat(torch.tensor(out["root_quat"])).numpy(); R_al[t_lo:t_hi] = S["R_a"].numpy()
        R_new = quat_wxyz_to_mat(torch.tensor(out["root_quat"])).numpy()
        sl = slice(t_lo, t_hi)
        rec["joint_dev_vs_time_aligned_anchor"] = _q_dev_stats(out["q"][sl], q_al[sl])
        rec["ee_dev_vs_time_aligned_anchor"] = _ee_dev(M, out["root_pos"][sl], R_new[sl], out["q"][sl], p_al[sl], R_al[sl], q_al[sl])
        rho = S["rho"]
        rec["time_warp"] = dict(rho_min=float(rho.min()), rho_max=float(rho.max()), nominal_flight_step=float((P.e - P.s) / P.nf)) if rho is not None else None
        # candidate = cumulative result
        new_motion = cur.replace(joint_pos=out["q"], root_pos=out["root_pos"], root_quat_wxyz=out["root_quat"]) if P.delta != 0 else cur.replace(joint_pos=out["q"], root_pos=out["root_pos"], root_quat_wxyz=out["root_quat"])
        if P.delta != 0:
            ef = new_motion.meta.get("extra_fields", {}); T_old = cur.num_frames
            for k in [k for k, v in ef.items() if np.asarray(v).ndim >= 1 and np.asarray(v).shape[0] == T_old]:
                ef.pop(k)
        # phase / contact mapped through the design
        local_ph, local_ct = P.ph, P.ct
        t0_, tail = P.t_first, P.t_first + P.L - P.delta
        n_phase = np.concatenate([map_phase[:t0_], local_ph, map_phase[tail:]]); n_contact = np.concatenate([map_contact[:t0_], local_ct, map_contact[tail:]])
        shift_new = shift_so_far + P.delta
        fl_d = []
        for j, f in enumerate(fl0):
            g = dict(f)
            sh_before = sum(cum_delta[k] for k in range(len(fl0)) if k < j) + (P.delta if (j > i) else 0) + (cum_delta[j] if j > i else 0)
            fl_d.append(g)
        # designed windows of the cumulative candidate
        cd = list(cum_delta); cd[i] += P.delta
        fl_d = []
        for j, f in enumerate(fl0):
            sh = sum(cd[k] for k in range(j))             # frames inserted before flight j
            fl_d.append(dict(f, start=f["start"] + sh, end=f["end"] + sh + cd[j], to=f["to"] + sh, ld=f["ld"] + sh + cd[j]))
        rec["rotation_allocation"] = dict(P.alloc)
        gres = None
        if spec is not None:
            declared = dict(flight_duration_frames=cd, com_rise_frac=list(rise_decl), rotation_scale=list(rot_decl))
            r0g = m0["flights"][i]["com_rise_m"]
            rise_decl_i = (r0g + (dsg["rise"] - P.rise0)) / r0g - 1.0 if r0g else 0.0
            rise_decl_i = 0.0 if abs(rise_decl_i) <= spec.thresholds["rise_frac"] else rise_decl_i      # an intended change within the keep tolerance needs no declaration
            declared["com_rise_frac"][i] = rise_decl_i
            if cf.target == "g1_feasible" and cf.rot_air_scale is not None:
                declared["rotation_scale"][i] = cf.rot_air_scale - 1.0
            # the guard's output measure uses the designed windows of the cumulative candidate
            m1, K1 = GD.measure(out["root_pos"], out["root_quat"], out["q"], motion.fps, fl_d, n_contact, n_phase)
            q0_al = q_al
            G_ = GD.evaluate(spec, m0, m1, src["root_pos"], out["root_pos"], src["root_quat"], out["root_quat"], None, None, declared=declared)
            # joint deviation vs the time-aligned anchor (shapes differ when frames were added)
            dqmax = float(np.degrees(np.abs(out["q"][sl] - q_al[sl]).max()))
            if spec.thresholds.get("joint_dev_deg") is not None:
                G_.append(dict(name="joint position deviation bounded (vs time-aligned anchor)", passed=dqmax <= spec.thresholds["joint_dev_deg"], detail=f"{dqmax:.1f} deg"))
            gres = dict(passed=all(g["passed"] for g in G_), checks=G_, declared=declared, metrics=m1)
            rec["guard"] = dict(passed=gres["passed"], declared=declared, checks=G_, failed=[f"{g['name']}: {g['detail']}" for g in G_ if not g["passed"]])
            rec["measure_after"] = m1["flights"][i]
        accept = gres is None or gres["passed"]
        rec["seconds"] = round(time.time() - t0, 1)
        if accept:
            rec["status"] = "RECONSTRUCTED"; cur = new_motion; accepted_any = True
            cum_delta = cd; rise_decl = list(declared["com_rise_frac"]) if spec is not None else rise_decl; rot_decl = list(declared["rotation_scale"]) if spec is not None else rot_decl
            map_phase, map_contact = n_phase, n_contact
            cur_lab = PH.label_motion(cur)["labels"]
            log(f"[recon] flight {i}: reconstructed ({rec['seconds']} s)")
        else:
            rec["status"] = "REJECTED_BY_GUARD"; rec["reasons"] = rec["guard"]["failed"]
            if C.get("save_rejected") and ctx.get("out_dir") is not None:
                try:
                    rej = ctx["out_dir"] / "rejected"; rej.mkdir(parents=True, exist_ok=True)
                    np.savez(rej / f"flight{i}_candidate.npz", root_pos=out["root_pos"], root_quat=out["root_quat"], q=out["q"], fps=motion.fps)
                    rec["rejected_candidate"] = str(rej / f"flight{i}_candidate.npz")
                except Exception as e:  # noqa: BLE001
                    rec["rejected_candidate"] = repr(e)
            log(f"[recon] flight {i}: REJECTED by the guard: {rec['reasons']}")
        per.append(rec)
    # ------------------------------------------------------------------ final
    out_motion = cur
    if accepted_any:
        out_motion.meta["steps"] = list(motion.meta.get("steps", [])) + [STEP_NAME]
        prm = dict(motion.meta.get("params", {})); prm[STEP_NAME] = dict(target=C["target"], flights=C["flights"], cfg=asdict(cfg0), delta_frames=cum_delta, declared=dict(flight_duration_frames=cum_delta, com_rise_frac=rise_decl, rotation_scale=rot_decl),
                                                                            spec=C["spec"])
        out_motion.meta["params"] = json.loads(json.dumps(prm, default=str))
    info = dict(step=STEP_NAME, target=C["target"], status="RECONSTRUCTED" if accepted_any else ("UNCHANGED" if per else "UNCHANGED(no flight)"), flights=per, delta_frames=cum_delta,
                declared=dict(flight_duration_frames=cum_delta, com_rise_frac=rise_decl, rotation_scale=rot_decl), cfg=json.loads(json.dumps(asdict(cfg0), default=str)),
                guard_spec=spec.to_dict() if spec is not None else None, seconds=round(time.time() - t_all, 1))
    return out_motion, info


def _jsonable(o):
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else (x.item() if hasattr(x, "item") else str(x))))


def step_recon(motion, phases, cfg, ctx):
    """Registry entry (``api.STEPS['recon']``): ``fn(motion, phases, cfg, ctx) -> (motion, info)``; options in ``cfg['recon']`` (target keep_duration | keep_rise | g1_feasible, flights, ...)."""
    sub = dict((cfg or {}).get("recon") or {}); ctx = dict(ctx or {})
    lab = phases["labels"] if isinstance(phases, dict) and "labels" in phases else phases
    out, info = recon(motion, lab, sub, ctx)
    info = _jsonable(info)
    info["accepted"] = info["status"] == "RECONSTRUCTED"; info["verdict"] = info["status"]
    w = []
    for r in info["flights"]:
        if r.get("status") == "REJECTED_BY_GUARD":
            w.append(f"flight {r['flight']}: reconstruction rejected by the recon guard: " + "; ".join(x.split(":")[0] for x in r["reasons"]))
        if r.get("status") == "RECONSTRUCTED":
            cap = r.get("capability", {})
            w.append(f"flight {r['flight']}: reconstructed ({info['target']}): flight {r['design']['nf0']} -> {r['design']['nf']} frames, take-off vz {r['anchor']['takeoff_vcom'][2]:.2f} -> {r['solution']['takeoff_vcom'][2]:.2f} m/s; "
                     f"G1 capability verdict (B upper bound, +-30%, unverified): {cap.get('verdict')}")
    info["warnings"] = w
    rows = []
    for r in info["flights"]:
        row = dict(flight=r["flight"], status=r.get("status"))
        if "solution" in r:
            row.update(nf=[r["design"]["nf0"], r["design"]["nf"]], rise_m=[r["anchor"]["com_rise_m"], r["solution"]["com_rise_m"]], takeoff_vz=[r["anchor"]["takeoff_vcom"][2], r["solution"]["takeoff_vcom"][2]],
                       flight_az_resid=[r["anchor"]["flight_az_resid_max"], r["solution"]["flight_az_resid_max"]], L_drift=[r["anchor"]["flight_L_drift"], r["solution"]["flight_L_drift"]],
                       capability=r["capability"].get("verdict"), dq_max_deg=r["solution"]["dq_max_deg"], guard_passed=(r.get("guard") or {}).get("passed"))
        rows.append(row)
    info = dict(summary=dict(target=info["target"], status=info["status"], delta_frames=info["delta_frames"], flights=rows), **info)
    return out, info


from .api import register_step  # noqa: E402

register_step(STEP_NAME, step_recon)

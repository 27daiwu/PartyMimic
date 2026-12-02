"""motionproc.guards - invariant guard for motion-processing steps (V2.8 A2; thresholds and metrics are those of V2.7 stream D, ``research/v27/D_refine``).

What a guard does
  * ``measure(root_pos, root_quat, q, fps, flights)``  -> one dict of invariants of a candidate (flight duration / CoM rise / rotation per phase / take-off CoM velocity + angular
    momentum / landing impact / max joint velocity / penetration / foot slip / support-phase float).  The flight windows are the LABEL windows of the SOURCE (same frames before / after).
  * ``guard_spec(name)``   -> a ``GuardSpec``: thresholds + the explicit list of quantities that the step may change.  ``"refine"`` = the strict "keep" spec (nothing about the
    flight may change); ``"recon"`` = spec for the deliberate flight-geometry reconstruction (R): lists every quantity that MAY change, with an upper bound, and requires every
    change beyond the "keep" tolerance to be DECLARED (``declared=``) - a silent shortening of a flight / reduction of a rotation fails.
  * ``Guard(spec, source_state, flights)``  -> ``.check(state)`` returns per-check pass / fail + reasons; ``.try_step(name, prev, new)`` returns the NEW state when every check passes,
    otherwise the PREVIOUS state (automatic roll-back) plus the reasons.
States are ``dict(root_pos (T,3), root_quat (T,4 wxyz), q (T,29))``.  Everything is computed with the pipeline MuJoCo G1 model (``pmpipe.motion_fk.load_g1_model``);
CoM / velocities / angular momentum are re-derived from the pose (np.gradient + SO(3) central difference = video2robot convention), not read from stored velocity fields.
Phase definitions follow the V2.7 C-stream labels (0 support, 1 take-off, 2 flight, 3 landing; windows are half-open ``[start, end)``).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from .. import motion_fk as MF

G = 9.81
PH_SUPPORT, PH_TAKEOFF, PH_FLIGHT, PH_LANDING = 0, 1, 2, 3
# G1 hardware joint velocity limits (rad/s), deploy policy_params order; 0 = no limit known (waist roll / pitch)
HW_VEL = np.array([32, 32, 32, 20, 37, 37, 32, 32, 32, 20, 37, 37, 32, 0, 0, 37, 37, 37, 37, 37, 22, 22, 37, 37, 37, 37, 37, 22, 22], float)
_C: dict = {}


# ============================================================================================================================== phase info
def runs(mask, min_len: int = 1):
    """[(start, end)) of True runs of length >= min_len."""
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


def dilate(m, k):
    out = m.copy()
    for s in range(1, k + 1):
        out[s:] |= m[:-s]; out[:-s] |= m[s:]
    return out


def as_phase_dict(phases) -> dict:
    """Normalise a phase sidecar: dict / NpzFile / path / object with attributes -> dict of numpy arrays (keys of the V2.8 sidecar contract: fps, phase, sub, flight_id, contact,
    contact_prob, ground, com, com_vel, ang_mom, meta)."""
    if phases is None:
        raise ValueError("phase labels required")
    if isinstance(phases, (str, bytes)) or hasattr(phases, "__fspath__"):
        with np.load(phases, allow_pickle=True) as z:
            return {k: z[k] for k in z.files}
    if hasattr(phases, "files"):
        return {k: phases[k] for k in phases.files}
    if isinstance(phases, dict):
        return dict(phases)
    keys = ("fps", "phase", "sub", "flight_id", "contact", "contact_prob", "ground", "com", "com_vel", "ang_mom", "meta")
    return {k: getattr(phases, k) for k in keys if hasattr(phases, k)}


def flights_from_phases(ph: dict, com=None, major_rise_m: float = 0.10):
    """list of flight dicts from the phase array: start / end (flight, half-open), to (take-off window start), ld (landing window end), rise_m (CoM apex above the mean of the two end
    CoM heights; needs ``com`` or ph['com']), major.  Take-off / landing windows = the phase-1 / phase-3 run directly before / after the flight."""
    phase = np.asarray(ph["phase"]).astype(int); T = len(phase)
    com = com if com is not None else (np.asarray(ph["com"], float) if "com" in ph else None)
    out = []
    for a, b in runs(phase == PH_FLIGHT):
        to = a
        while to > 0 and phase[to - 1] == PH_TAKEOFF:
            to -= 1
        ld = b
        while ld < T and phase[ld] == PH_LANDING:
            ld += 1
        rise = float("nan")
        if com is not None:
            z = com[a:b, 2]; rise = float(z.max() - 0.5 * (com[max(a - 1, 0), 2] + com[min(b, T - 1), 2]))
        fid = int(np.asarray(ph["flight_id"])[a]) if "flight_id" in ph else len(out)
        out.append(dict(start=int(a), end=int(b), to=int(to), ld=int(ld), rise_m=rise, major=bool(rise >= major_rise_m), id=fid))
    return out


def derive_masks(ph: dict, margin_s: float = 0.06, gate_margin_s: float = 0.10) -> dict:
    """Refinement-protection masks from a phase sidecar (port of ``research/v27/C_phase/protect_masks.derive_masks``; True = the operation is FORBIDDEN unless named allow_*).
    edit_level (0 free / 1 rigid-shift only: take-off + landing windows +- margin / 2 frozen: flight), forbid_root_z_edit, forbid_root_rot_edit, forbid_ground_snap (T,2),
    forbid_smoothing (T,29), forbid_body_z_shift (T,30), allow_slip_fix (T,2), allow_penetration_fix (T,2), unresolved, reward_flight_gate, phase."""
    phase = np.asarray(ph["phase"]).astype(int); fps = float(np.asarray(ph["fps"]).reshape(-1)[0]); T = len(phase); contact = np.asarray(ph["contact"]).astype(bool)
    fl = phase == PH_FLIGHT; win = (phase == PH_TAKEOFF) | (phase == PH_LANDING)
    k = max(1, int(round(margin_s * fps))); kg = max(1, int(round(gate_margin_s * fps)))
    win_m = dilate(fl | win, k) & ~fl
    level = np.zeros(T, np.int8); level[win_m] = 1; level[fl] = 2
    unresolved = (~fl) & (~contact.any(1))
    forbid_snap = np.zeros((T, 2), bool)
    for f in (0, 1):
        forbid_snap[:, f] = fl | ~contact[:, f]
    forbid_snap |= unresolved[:, None]
    forbid_smooth = np.repeat(dilate(fl | win, k)[:, None], 29, 1)
    forbid_body = np.zeros((T, 30), bool); forbid_body[fl] = True
    for f, b in ((0, 6), (1, 12)):
        forbid_body[(phase == PH_LANDING) & contact[:, f], b] = True
    allow_slip = np.zeros((T, 2), bool); allow_pen = np.zeros((T, 2), bool)
    for f in (0, 1):
        allow_slip[:, f] = (phase == PH_SUPPORT) & contact[:, f] & ~win_m
        allow_pen[:, f] = contact[:, f] & ~fl
    return dict(edit_level=level, forbid_root_z_edit=level >= 1, forbid_root_rot_edit=level >= 1, forbid_ground_snap=forbid_snap, forbid_smoothing=forbid_smooth, forbid_body_z_shift=forbid_body,
                allow_slip_fix=allow_slip, allow_penetration_fix=allow_pen, unresolved=unresolved, reward_flight_gate=dilate(fl, kg), phase=phase.astype(np.int8))


def check_edit_masks(masks: dict, root_p_old, root_p_new, tol_z: float = 1e-3, win_slope_per_frame: float = 0.01):
    """masks-respected check (C's ``check_edit``): in a frozen (level 2) run the root z may only change by a constant; in level-1 windows by a smooth ramp.  -> list of violations."""
    dz = np.asarray(root_p_new)[:, 2] - np.asarray(root_p_old)[:, 2]; lvl = masks["edit_level"]; bad = []
    sl = np.gradient(dz)
    for lo in (2, 1):
        for a, b in runs(lvl == lo):
            ok = (dz[a:b].max() - dz[a:b].min()) <= tol_z if lo == 2 else np.abs(sl[a:b]).max() <= win_slope_per_frame
            if not ok:
                bad.append(dict(level=lo, start=int(a), end=int(b), dz_range_mm=float((dz[a:b].max() - dz[a:b].min()) * 1000)))
    return bad


# ============================================================================================================================== kinematics (MuJoCo)
def _model():
    if "m" not in _C:
        m = MF.load_g1_model(); d = mujoco.MjData(m)
        geoms = [g for g in range(m.ngeom) if m.geom_group[g] == 3 and int(m.geom_type[g]) in (2, 3)]
        foot = {s: [g for g in geoms if m.body(m.geom_bodyid[g]).name == f"{s}_ankle_roll_link"] for s in ("left", "right")}
        _C.update(m=m, d=d, geoms=geoms, gname=[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in geoms], foot=foot)
    return _C


def kinematics(root_p, root_q, q, fps):
    """Per-frame kinematics of a candidate (port of D ``dyn_lib.kin``).  Returns dict: com, vcom (CoM velocity from gradient qvel), L (angular momentum about the CoM, world),
    gclr (T,G) lowest z of every group-3 collision capsule / sphere (hands, knees, torso included), gname, sole (T,2,n,3) foot sample points, solez (T,2,n) sample lowest-point height,
    lin / ang_w (root velocities), jv (joint velocity np.gradient)."""
    C = _model(); m, d = C["m"], C["d"]; T = len(q); dt = 1.0 / fps
    rq = np.asarray(root_q, float); rq = rq / np.linalg.norm(rq, axis=1, keepdims=True)
    lin = np.gradient(root_p, dt, axis=0); ang_w = MF.so3_derivative(rq, dt); jv = np.gradient(q, dt, axis=0); ang_b = MF.quat_rotate_inverse(rq, ang_w)
    gl = C["geoms"]; nG = len(gl)
    com = np.zeros((T, 3)); vcom = np.zeros((T, 3)); L = np.zeros((T, 3)); gclr = np.zeros((T, nG))
    nfp = 2 * len(C["foot"]["left"]); sole = np.zeros((T, 2, nfp, 3))
    rad = {g: m.geom_size[g, 0] for g in gl}
    for t in range(T):
        d.qpos[:3] = root_p[t]; d.qpos[3:7] = rq[t]; d.qpos[7:] = q[t]
        d.qvel[:3] = lin[t]; d.qvel[3:6] = ang_b[t]; d.qvel[6:] = jv[t]
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d); mujoco.mj_comVel(m, d); mujoco.mj_subtreeVel(m, d)
        vcom[t] = d.subtree_linvel[1]; L[t] = d.subtree_angmom[1]; com[t] = d.subtree_com[1]
        for k, g in enumerate(gl):
            c = d.geom_xpos[g]
            if int(m.geom_type[g]) == 3:
                ax = d.geom_xmat[g].reshape(3, 3)[:, 2]; h = m.geom_size[g, 1]
                gclr[t, k] = min((c + h * ax)[2], (c - h * ax)[2]) - rad[g]
            else:
                gclr[t, k] = c[2] - rad[g]
        for f, s in enumerate(("left", "right")):
            pts = []
            for g in C["foot"][s]:
                c = d.geom_xpos[g]; ax = d.geom_xmat[g].reshape(3, 3)[:, 2]; h = m.geom_size[g, 1]
                pts += [c + h * ax, c - h * ax]
            sole[t, f] = np.array(pts)
    return dict(com=com, vcom=vcom, L=L, gclr=gclr, gname=C["gname"], sole=sole, solez=sole[..., 2] - 0.01, lin=lin, ang_w=ang_w, jv=jv)


def foot_heights(K):
    """(T,2) lowest sole-point height of each foot over z=0."""
    return K["solez"].min(-1)


def patch_xy(K, f, tau: float = 0.008):
    """(T,2) soft-min weighted xy of the foot's sole points (the planted patch)."""
    s = K["sole"][:, f]; h = K["solez"][:, f]; w = np.exp(-(h - h.min(1, keepdims=True)) / tau)
    return (s[..., :2] * w[..., None]).sum(1) / w.sum(1, keepdims=True)


def rotation_accounting(root_q, fps=None):
    """Cumulative rotation (deg), robust to quaternion sign flips: world-z / body-x,y,z sums of incremental rotation vectors, geodesic path length."""
    R = Rot.from_quat(np.asarray(root_q)[:, [1, 2, 3, 0]])
    dw = (R[1:] * R[:-1].inv()).as_rotvec(); db = (R[:-1].inv() * R[1:]).as_rotvec()
    return dict(cum_world_z_deg=float(np.degrees(dw[:, 2].sum())), cum_body_x_deg=float(np.degrees(db[:, 0].sum())), cum_body_y_deg=float(np.degrees(db[:, 1].sum())),
                cum_body_z_deg=float(np.degrees(db[:, 2].sum())), path_deg=float(np.degrees(np.linalg.norm(db, axis=1).sum())))


def window_rotation(root_q, a, b):
    """body-frame cumulative rotation (deg) per axis + geodesic path over frames [a, b] inclusive."""
    R = Rot.from_quat(np.asarray(root_q)[a:b + 1][:, [1, 2, 3, 0]]); db = (R[:-1].inv() * R[1:]).as_rotvec()
    if len(db) == 0:
        return dict(body_deg=[0.0, 0.0, 0.0], path_deg=0.0)
    return dict(body_deg=np.degrees(db.sum(0)).tolist(), path_deg=float(np.degrees(np.linalg.norm(db, axis=1).sum())))


# ============================================================================================================================== measure
def measure(root_p, root_q, q, fps, flights, contact=None, phase=None, K=None, air_thr_m: float = 0.030, major_rise_m: float = 0.10, support_min_run: int = 8):
    """Invariant report of one candidate.  ``flights`` = list from ``flights_from_phases`` of the SOURCE labels (fixed windows).  ``contact`` (T,2) bool and ``phase`` (T,) enable the
    foot-slip and support-float metrics.  Returns (metrics dict, K)."""
    K = K or kinematics(root_p, root_q, q, fps); T = len(q); dt = 1 / fps
    jv = np.gradient(q, dt, axis=0); known = HW_VEL > 0
    gmin = K["gclr"].min(1); fh = foot_heights(K); acc = np.gradient(K["vcom"], dt, axis=0)
    rot = rotation_accounting(root_q, fps)
    sl = []
    if contact is not None and phase is not None:
        C = np.asarray(contact).astype(bool) & (np.asarray(phase)[:, None] == 0)
        for f in (0, 1):
            P = patch_xy(K, f); v = np.zeros(T); v[1:-1] = np.linalg.norm(P[2:] - P[:-2], axis=1) / (2 * dt)
            for a, b in runs(C[:, f], 6):
                if b - a > 4:
                    sl.append(v[a + 2:b - 2])
    sl = np.concatenate(sl) if sl else np.zeros(1)
    m = dict(max_joint_vel=float(np.abs(jv).max()), max_joint_vel_ratio_hw=float((np.abs(jv)[:, known] / HW_VEL[known]).max()), frames_over_hw=int((np.abs(jv)[:, known] / HW_VEL[known] > 1).any(1).sum()),
             penetration_all_geoms_mm=float(max(0.0, -gmin.min()) * 1000), penetration_feet_mm=float(max(0.0, -fh.min()) * 1000), min_clearance_mm=float(gmin.min() * 1000),
             max_foot_slip_mps=float(sl.max()), foot_slip_p95_mps=float(np.percentile(sl, 95)),
             rot_cum_world_z_deg=rot["cum_world_z_deg"], rot_cum_body_x_deg=rot["cum_body_x_deg"], rot_cum_body_y_deg=rot["cum_body_y_deg"], rot_cum_body_z_deg=rot["cum_body_z_deg"], rot_path_deg=rot["path_deg"],
             com_z_max=float(K["com"][:, 2].max()), root_z_range=[float(root_p[:, 2].min()), float(root_p[:, 2].max())], n_flights=len(flights), flights=[])
    if phase is not None:
        m["support_float_mm"] = [float(gmin[a:b].min() * 1000) for a, b in runs(np.asarray(phase) == 0, support_min_run)]
    for f in flights:
        a, b, to, ld = f["start"], f["end"], f["to"], f["ld"]; ld_ = min(ld, T - 1)
        ref = float(gmin[max(to - 20, 0):to + 1].min()); air = gmin > ref + air_thr_m; mid = (a + b) // 2; n_air = 0   # clearance relative to the planted-foot float just before take-off
        if air[mid]:
            lo_ = mid
            while lo_ > 0 and air[lo_ - 1]:
                lo_ -= 1
            hi_ = mid
            while hi_ < T - 1 and air[hi_ + 1]:
                hi_ += 1
            n_air = hi_ - lo_ + 1
        z = K["com"][a:b, 2]
        m["flights"].append(dict(
            start=a, end=b, to=to, ld=ld, major=bool(f.get("major", True)), frames_labelled=b - a, airborne_frames=int(n_air),
            com_apex_z=float(z.max()), com_rise_m=float(z.max() - K["com"][to, 2]), com_takeoff_z=float(K["com"][to, 2]), com_landing_z=float(K["com"][ld_, 2]),
            takeoff_vcom=K["vcom"][a].tolist(), landing_vcom=K["vcom"][min(b, T - 1)].tolist(), takeoff_L=K["L"][a].tolist(),
            landing_peak_acc_z=float(acc[b:min(b + 6, T), 2].max()) if b < T else 0.0,
            rot_takeoff=window_rotation(root_q, to, max(a - 1, to)), rot_flight=window_rotation(root_q, max(a - 1, 0), min(b, T - 1)), rot_landing=window_rotation(root_q, min(b, T - 1), ld_),
            rot_body_deg=window_rotation(root_q, to, ld_)["body_deg"], rot_path_deg=window_rotation(root_q, to, ld_)["path_deg"],
            max_jv_window=float(np.abs(jv[to:ld_ + 1]).max()), min_clear_in_window_mm=float(gmin[a:b].min() * 1000)))
    return m, K


# ============================================================================================================================== spec
@dataclass
class GuardSpec:
    """Thresholds + explicit change budget of one kind of step.  ``allowed_changes`` lists the quantities the step MAY change (with the upper bound used by the checks);
    everything not listed must stay within the ``keep`` tolerances."""
    name: str
    thresholds: dict
    allowed_changes: list = field(default_factory=list)
    forbidden_changes: list = field(default_factory=list)
    declared_required: bool = False
    notes: str = ""

    def to_dict(self):
        return dict(name=self.name, thresholds=copy.deepcopy(self.thresholds), allowed_changes=copy.deepcopy(self.allowed_changes), forbidden_changes=list(self.forbidden_changes),
                    declared_required=self.declared_required, notes=self.notes)


# V2.7 D thresholds (brief: duration +-1 frame or <=5 %, CoM rise <=10 %, rotation <=5 deg)
REFINE_THR = dict(
    orientation_identical=True, dur_frames=1, dur_frac=0.05, rise_frac=0.10, rot_deg=5.0, vz_abs=0.10, vz_frac=0.10, vxy_abs=0.15, L_abs=1.0, L_frac=0.10,
    land_acc_lo=0.85, land_acc_hi=2.5, flight_shape_mm=5.0, jv_frac=1.02, pen_mm=1.0, slip_frac=1.05, root_xy_dev_mm=75.0, joint_dev_deg=None, n_flights_must_match=True,
    mask_edit_check=True)


def guard_spec(name: str = "refine", **override) -> GuardSpec:
    """``"refine"`` - keep spec (V2.7 D).  ``"recon"`` - reconstruction spec for R (explicit change budget, declared changes required)."""
    if name == "refine":
        thr = dict(REFINE_THR); thr.update(override)
        return GuardSpec("refine", thr, allowed_changes=[
            dict(quantity="root z / root xy in SUPPORT phases", bound="root xy <= 75 mm (slip cap 60 mm + ballistic cap 15 mm); root z lowered by the support float only, cap 60 mm, never creates penetration"),
            dict(quantity="root z in take-off / flight / landing windows", bound=f"one constant rigid shift (non-linear residual <= {thr['flight_shape_mm']} mm); landing-ramp speed <= 0.05 m/s outside the flight"),
            dict(quantity="joint positions outside the protected windows (take-off..landing +-3 frames)", bound="velocity limiter local blend only; max joint velocity must not increase"),
        ], forbidden_changes=["root orientation (bit identical)", "flight duration > max(1 frame, 5 %)", "CoM apex rise > 10 %", "accumulated rotation > 5 deg", "take-off vz / vxy / L", "landing vz / impact peak",
                              "joint velocity increase", "new penetration > max(source, 1 mm)", "foot slip increase > 5 %"],
                         notes="Strict keep spec: refinement may only keep the flight geometry, never restore or shorten it.")
    if name == "recon":
        thr = dict(REFINE_THR)
        thr.update(
            orientation_identical=False,
            n_flights_must_match=True,                         # a flight may be reshaped but never removed / added silently
            dur_frames=1, dur_frac=0.05,                       # UNDECLARED duration change budget (same as keep)
            declared_dur_hard_frac=0.45,                       # even a declared change may not remove more than 45 % of the flight duration (proposal, unverified)
            rise_frac=0.10, declared_rise_hard_frac=0.60,     # CoM apex rise: undeclared 10 %, declared up to 60 % (proposal)
            rot_deg=5.0, declared_rot_hard_frac=0.25,          # accumulated rotation per phase: undeclared 5 deg, declared up to 25 % of |rotation| or 20 deg (proposal)
            vz_abs=0.50, vz_frac=0.30, vxy_abs=0.30,           # take-off velocity follows the reshaped apex (proposal: |dvz| <= max(0.5 m/s, 30 %))
            L_abs=2.0, L_frac=0.30,                            # take-off angular momentum (proposal)
            land_acc_lo=0.60, land_acc_hi=3.0,                 # landing impact may soften at most to 60 % and rise to 3x (proposal)
            flight_shape_mm=None,                              # root z in the flight is expected to change (reconstruction): not checked as rigid
            jv_frac=1.0,                                       # recon must NOT increase the max joint velocity and may not exceed the hardware limit more than the source
            joint_dev_deg=25.0,                                # max |joint position change| anywhere (proposal): the reconstruction stays near the reference pose trajectory
            root_xy_dev_mm=None, mask_edit_check=False)
        thr.update(override)
        return GuardSpec("recon", thr, allowed_changes=[
            dict(quantity="flight duration (frames)", bound="undeclared <= max(1 frame, 5 %); declared via declared['flight_duration_frames'] up to 45 % shortening", needs_declaration=True),
            dict(quantity="CoM apex rise", bound="undeclared <= 10 %; declared via declared['com_rise_frac'] up to 60 %", needs_declaration=True),
            dict(quantity="accumulated rotation per phase (take-off / flight / landing)", bound="undeclared <= 5 deg; declared via declared['rotation_scale'] up to 25 % of |rotation| or 20 deg", needs_declaration=True),
            dict(quantity="take-off CoM velocity vz/vxy and angular momentum", bound=f"|dvz| <= max({thr['vz_abs']} m/s, {thr['vz_frac']:.0%}); |dvxy| <= {thr['vxy_abs']} m/s; |dL| <= max({thr['L_abs']}, {thr['L_frac']:.0%}|L|)"),
            dict(quantity="root pose (xyz / orientation) in take-off / flight / landing", bound="free, subject to the rows above"),
            dict(quantity="joint positions", bound=f"|dq| <= {thr['joint_dev_deg']} deg"),
            dict(quantity="landing impact (peak CoM az after touch-down)", bound=f"{thr['land_acc_lo']:.0%} .. {thr['land_acc_hi']}x of source"),
        ], forbidden_changes=["removing / adding a flight", "silent (undeclared) shortening of a flight", "silent reduction of an accumulated rotation", "increase of max joint velocity", "more frames over the hardware velocity limit than the source",
                              "penetration > max(source, 1 mm)", "increase of support foot slip > 5 %"], declared_required=True,
                         notes="All numeric bounds of the recon spec are PROPOSALS (not validated on a closed loop); R reports the actual changes next to them.")
    raise KeyError(f"unknown guard spec {name!r} (refine | recon)")


# ============================================================================================================================== checks
def _chk(G, name, ok, detail, **kw):
    G.append(dict(name=name, passed=bool(ok), detail=detail, **kw))


def evaluate(spec: GuardSpec, m0: dict, m1: dict, rp0, rp1, rq0, rq1, q0=None, q1=None, rp_nobal=None, masks=None, skip=(), declared: dict | None = None):
    """-> list of dict(name, passed, detail).  m0 / m1 = ``measure`` of source / candidate.  ``declared`` (recon): {'flight_duration_frames': [delta per flight], 'com_rise_frac': [..],
    'rotation_scale': [..]} the intended changes; a change that matches the declaration within the keep tolerance passes the declared check."""
    thr = spec.thresholds; G = []; declared = declared or {}
    if thr.get("orientation_identical"):
        _chk(G, "orientation_bit_identical", np.array_equal(rq0, rq1), f"max|dq|={np.abs(np.asarray(rq0) - np.asarray(rq1)).max():.2e}")
    else:
        _chk(G, "orientation_unit_norm", np.allclose(np.linalg.norm(rq1, axis=1), 1.0, atol=1e-6), "quaternions must be unit norm")
    if thr.get("n_flights_must_match"):
        _chk(G, "flight count", m0["n_flights"] == m1["n_flights"], f"{m0['n_flights']} -> {m1['n_flights']}")
    if spec.name == "refine" or not declared:
        for k in ("rot_cum_world_z_deg", "rot_cum_body_x_deg", "rot_cum_body_y_deg", "rot_cum_body_z_deg"):
            if spec.name == "refine":
                _chk(G, f"rotation:{k}", abs(m1[k] - m0[k]) <= thr["rot_deg"], f"{m0[k]:.1f} -> {m1[k]:.1f}")
    for i, (f0, f1) in enumerate(zip(m0["flights"], m1["flights"])):
        tag = f"flight {f0['start']}-{f0['end']}"
        lab_n = f0["frames_labelled"]; n0, n1 = f0["airborne_frames"], f1["airborne_frames"]; tol = max(thr["dur_frames"], thr["dur_frac"] * lab_n)
        dd = n1 - n0
        dec = (declared.get("flight_duration_frames") or [0] * len(m0["flights"]))[i] if declared else 0
        if declared and dec != 0:
            hard = thr.get("declared_dur_hard_frac", 0.45)
            _chk(G, f"{tag}: airborne duration (declared {dec:+d} frames)", abs(dd - dec) <= tol and dd >= -hard * max(n0, lab_n), f"airborne frames {n0} -> {n1} (delta {dd:+d}); declared {dec:+d}, tol {tol:.1f}, hard floor -{hard:.0%}")
        else:
            _chk(G, f"{tag}: airborne duration vs label (must not move away from the label)", abs(n1 - lab_n) <= abs(n0 - lab_n) + tol if spec.name == "refine" else abs(dd) <= tol,
                 f"labelled {lab_n}; clear-of-planted-float frames {n0} -> {n1}")
        if f0["major"]:
            r0, r1 = f0["com_rise_m"], f1["com_rise_m"]; dr = (r1 - r0) / abs(r0) if r0 else 0.0
            decr = (declared.get("com_rise_frac") or [0.0] * len(m0["flights"]))[i] if declared else 0.0
            if declared and decr != 0.0:
                _chk(G, f"{tag}: CoM apex rise (declared {decr:+.0%})", abs(dr - decr) <= thr["rise_frac"] and abs(dr) <= thr.get("declared_rise_hard_frac", 0.6), f"{r0:.3f} -> {r1:.3f} m ({dr:+.1%}); declared {decr:+.0%}")
            else:
                _chk(G, f"{tag}: CoM apex rise", abs(dr) <= thr["rise_frac"], f"{r0:.3f} -> {r1:.3f} m ({dr:+.1%})")
        v0, v1 = np.array(f0["takeoff_vcom"]), np.array(f1["takeoff_vcom"])
        _chk(G, f"{tag}: takeoff vz", abs(v1[2] - v0[2]) <= max(thr["vz_abs"], thr["vz_frac"] * abs(v0[2])), f"{v0[2]:.3f} -> {v1[2]:.3f} m/s")
        _chk(G, f"{tag}: takeoff vxy", np.linalg.norm(v1[:2] - v0[:2]) <= thr["vxy_abs"], f"|dvxy|={np.linalg.norm(v1[:2] - v0[:2]):.3f} m/s")
        L0, L1 = np.array(f0["takeoff_L"]), np.array(f1["takeoff_L"])
        _chk(G, f"{tag}: takeoff L", np.linalg.norm(L1 - L0) <= max(thr["L_abs"], thr["L_frac"] * np.linalg.norm(L0)), f"|L| {np.linalg.norm(L0):.2f} -> {np.linalg.norm(L1):.2f}, |dL|={np.linalg.norm(L1 - L0):.2f}")
        l0, l1 = np.array(f0["landing_vcom"]), np.array(f1["landing_vcom"])
        _chk(G, f"{tag}: landing vz", abs(l1[2] - l0[2]) <= max(thr["vz_abs"], thr["vz_frac"] * abs(l0[2])), f"{l0[2]:.3f} -> {l1[2]:.3f} m/s")
        if f0["major"]:
            a0, a1 = f0["landing_peak_acc_z"], f1["landing_peak_acc_z"]
            _chk(G, f"{tag}: landing peak CoM az (impact kept)", a1 >= thr["land_acc_lo"] * a0 - 1.0 and a1 <= (1 + (thr["land_acc_hi"] - 1)) * a0 + 1.0, f"{a0:.1f} -> {a1:.1f} m/s2")
        if spec.name == "recon":   # accumulated rotation per phase: a reduction must be declared
            decs = (declared.get("rotation_scale") or [0.0] * len(m0["flights"]))[i] if declared else 0.0
            for ph in ("rot_takeoff", "rot_flight", "rot_landing"):
                r0, r1 = np.array(f0[ph]["body_deg"]), np.array(f1[ph]["body_deg"]); dmax = np.abs(r1 - r0).max(); big = max(20.0, thr.get("declared_rot_hard_frac", 0.25) * np.abs(r0).max())
                if decs != 0.0 and ph == "rot_flight":
                    ok = np.abs(r1 - r0 * (1 + decs)).max() <= thr["rot_deg"] + 5.0 and dmax <= big
                    _chk(G, f"{tag}: {ph} (declared scale {decs:+.0%})", ok, f"{np.round(r0, 1).tolist()} -> {np.round(r1, 1).tolist()} deg")
                else:
                    _chk(G, f"{tag}: {ph} accumulated rotation", dmax <= thr["rot_deg"], f"{np.round(r0, 1).tolist()} -> {np.round(r1, 1).tolist()} deg (max |d| {dmax:.1f})")
        if thr.get("flight_shape_mm") is not None:
            a, b = f0["to"], f0["end"]
            if b - a > 4:
                dz = (rp_nobal if rp_nobal is not None else rp1)[a:b + 1, 2] - np.asarray(rp0)[a:b + 1, 2]; t = np.arange(len(dz)); lin = np.polyval(np.polyfit(t, dz, 1), t)
                _chk(G, f"{tag}: root-z correction is rigid+linear", np.abs(dz - lin).max() * 1000 <= thr["flight_shape_mm"], f"nonlinear residual {np.abs(dz - lin).max() * 1000:.1f} mm")
    _chk(G, "max joint velocity not increased", m1["max_joint_vel"] <= thr["jv_frac"] * m0["max_joint_vel"] + 1e-9, f"{m0['max_joint_vel']:.2f} -> {m1['max_joint_vel']:.2f} rad/s")
    _chk(G, "frames over hw velocity not increased", m1["frames_over_hw"] <= m0["frames_over_hw"], f"{m0['frames_over_hw']} -> {m1['frames_over_hw']}")
    _chk(G, "penetration (all collision geoms vs z=0)", m1["penetration_all_geoms_mm"] <= max(m0["penetration_all_geoms_mm"], thr["pen_mm"]), f"{m0['penetration_all_geoms_mm']:.2f} -> {m1['penetration_all_geoms_mm']:.2f} mm")
    _chk(G, "max foot slip not increased", m1["max_foot_slip_mps"] <= thr["slip_frac"] * m0["max_foot_slip_mps"] + 1e-9, f"{m0['max_foot_slip_mps']:.3f} -> {m1['max_foot_slip_mps']:.3f} m/s")
    _chk(G, "slip p95 not increased", m1["foot_slip_p95_mps"] <= thr["slip_frac"] * m0["foot_slip_p95_mps"] + 1e-9, f"{m0['foot_slip_p95_mps']:.3f} -> {m1['foot_slip_p95_mps']:.3f} m/s")
    if thr.get("root_xy_dev_mm") is not None:
        dxy = np.linalg.norm(np.asarray(rp1)[:, :2] - np.asarray(rp0)[:, :2], axis=1).max()
        _chk(G, "root XY deviation bounded", dxy * 1000 <= thr["root_xy_dev_mm"] + 1e-3, f"{dxy * 1000:.1f} mm")
    if thr.get("joint_dev_deg") is not None and q0 is not None and q1 is not None:
        dq = np.degrees(np.abs(np.asarray(q1) - np.asarray(q0)).max())
        _chk(G, "joint position deviation bounded", dq <= thr["joint_dev_deg"], f"{dq:.1f} deg")
    if thr.get("mask_edit_check") and masks is not None:
        bad = check_edit_masks(masks, rp0, rp_nobal if rp_nobal is not None else rp1)
        _chk(G, "edit masks respected (flight: constant z shift only; windows: smooth ramp)", not bad, "ok" if not bad else f"{len(bad)} violation(s): {bad[:3]}")
    return [g for g in G if not any(g["name"].startswith(x) for x in skip)]


class Guard:
    """Stateful guard: fixes the SOURCE, then ``check`` any candidate against it; ``try_step`` implements the automatic roll-back."""

    def __init__(self, spec: GuardSpec, source: dict, flights: list, contact=None, phase=None, masks=None, K0=None, final_skip=("penetration",)):
        self.spec, self.flights, self.contact, self.phase, self.masks = spec, flights, contact, phase, masks
        self.src = dict(root_pos=np.asarray(source["root_pos"], float), root_quat=np.asarray(source["root_quat"], float), q=np.asarray(source["q"], float)); self.fps = float(source["fps"])
        self.m0, self.K0 = measure(self.src["root_pos"], self.src["root_quat"], self.src["q"], self.fps, flights, contact, phase, K0)
        self.step_skip = final_skip

    def measure(self, st):
        return measure(st["root_pos"], st["root_quat"], st["q"], self.fps, self.flights, self.contact, self.phase)

    def check(self, st, rp_nobal=None, skip=(), declared=None, m1=None):
        m1 = m1 or self.measure(st)[0]
        G = evaluate(self.spec, self.m0, m1, self.src["root_pos"], st["root_pos"], self.src["root_quat"], st["root_quat"], self.src["q"], st["q"], rp_nobal=rp_nobal, masks=self.masks, skip=skip, declared=declared)
        return dict(passed=all(g["passed"] for g in G), checks=G, reasons=[f"{g['name']}: {g['detail']}" for g in G if not g["passed"]], metrics=m1)

    def try_step(self, name, prev, new, rp_nobal=None, intermediate=True, declared=None):
        """-> (state, report): ``new`` if all (cumulative, against the source) checks pass, else ``prev``.  Intermediate steps skip the penetration check (a later step may repair it)."""
        rep = self.check(new, rp_nobal=rp_nobal, skip=self.step_skip if intermediate else (), declared=declared)
        rep["step"] = name; rep["accepted"] = rep["passed"]
        return (new if rep["passed"] else prev), rep


def summarize(G):
    return dict(passed=all(g["passed"] for g in G), n_pass=sum(g["passed"] for g in G), n_fail=sum(not g["passed"] for g in G), failed=[f"{g['name']}: {g['detail']}" for g in G if not g["passed"]])

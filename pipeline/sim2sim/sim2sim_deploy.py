"""Sim2Sim harness that mimics the C++ deployment control chain (runner.cpp + guard.cpp) around the repo-owned MuJoCo G1 model (g1_robot.py: mode_13_15 collision model,
explicit PD at 200 Hz, effort clip, friction-loss / armature). Runs in the repo's main .venv; no external checkout is needed.
The initial state can be rebuilt from a real-robot trace row (q, dq, IMU quat, gyro)."""
import os, sys, json, math, argparse
import numpy as np
PM = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mujoco
from pm_stack import Stack, load_params, load_motion, quat_to_mat, N, PKG

_MODEL = None
_PRIS = None   # pristine friction/mass/inertia of the cached model
def get_model():
    global _MODEL, _PRIS
    if _MODEL is None:
        import g1_robot
        m = g1_robot.load_sim_model()
        m.opt.timestep = 0.005
        eff = load_params()["effort_lim"]
        for i in range(29):
            m.actuator_ctrlrange[i] = (-eff[i], eff[i]); m.actuator_forcerange[i] = (-eff[i], eff[i])
        _MODEL = (m, [m.joint(n).qposadr[0] for n in g1_robot.JOINT_NAMES], [m.joint(n).dofadr[0] for n in g1_robot.JOINT_NAMES], list(g1_robot.JOINT_NAMES))
        # pristine physics snapshot. Conditions used to mutate the CACHED model (friction, mass,
        # inertia) and never restore it, so every later run in the same process inherited them
        # . run() now restores from this snapshot at entry.
        _PRIS = dict(friction=m.geom_friction.copy(), mass=m.body_mass.copy(), inertia=m.body_inertia.copy())
    return _MODEL

def settle_height(m, d, z0=1.2):
    lo, hi = 0.3, z0
    for _ in range(40):
        z = 0.5 * (lo + hi); d.qpos[2] = z; mujoco.mj_forward(m, d)
        touching = d.ncon > 0 and min(c.dist for c in d.contact[:d.ncon]) < 0
        if touching: lo = z
        else: hi = z
    d.qpos[2] = hi - 0.0005 ; mujoco.mj_forward(m, d)

def set_state(m, d, qadr, vadr, q, dq=None, quat=(1, 0, 0, 0), gyro=None, z=None):
    d.qpos[:] = 0; d.qvel[:] = 0
    d.qpos[3:7] = np.asarray(quat) / np.linalg.norm(quat)
    for i in range(29):
        d.qpos[qadr[i]] = q[i]
        if dq is not None: d.qvel[vadr[i]] = dq[i]
    if gyro is not None: d.qvel[3:6] = gyro
    mujoco.mj_forward(m, d)
    if z is None: settle_height(m, d)
    else: d.qpos[2] = z

def tilt_of(quat):
    R = quat_to_mat(np.asarray(quat, float)); return math.acos(max(-1.0, min(1.0, R[2, 2])))

class Guard:
    """Port of SafetyGuard::filter_command with the new (relaxed) or old (frozen) numbers."""
    OLD = dict(pos_margin=0.02, target_speed_frac=0.60, torque_cmd_frac=0.85)
    # target_speed_frac 1.0 -> 0.8, mirroring deploy/partymimic_cpp/include/pm/guard.hpp. Keep the two in
    # step: the guard is part of the deployment chain, so a Sim2Sim run must use the shipped value.
    NEW = dict(pos_margin=0.005, target_speed_frac=0.8, torque_cmd_frac=1.0)
    def __init__(self, P, mode="old"):
        c = dict(self.OLD if mode == "old" else self.NEW) if mode in ("old", "new") else dict(pos_margin=0, target_speed_frac=1e9, torque_cmd_frac=1e9)
        self.c, self.P = c, P
        self.speed = np.where(P["vel_lim"] > 0, P["vel_lim"], 20.0); self.prev = None; self.stats = dict(pos=0, slew=0, tq=0)
    def filt(self, qt, q, dq, dt):
        P, c = self.P, self.c
        lo, hi = P["pos_lo"] + c["pos_margin"], P["pos_hi"] - c["pos_margin"]
        o = np.clip(qt, lo, hi); self.stats["pos"] += int(np.any(o != qt))
        if self.prev is None: self.prev = q.copy()
        st = self.speed * c["target_speed_frac"] * dt
        s = np.clip(o, self.prev - st, self.prev + st); self.stats["slew"] += int(np.any(s != o)); o = s
        Lt = c["torque_cmd_frac"] * P["effort_lim"]; a = P["kd"] * dq
        o2 = q + np.clip(o - q, (-Lt + a) / P["kp"], (Lt + a) / P["kp"]); self.stats["tq"] += int(np.any(o2 != o))
        o = np.clip(o2, lo, hi); self.prev = o.copy(); return o

def smoothstep(x):
    x = min(max(x, 0.0), 1.0); return x * x * x * (10 + x * (-15 + 6 * x))

def run(onnx, init, authority=0.3, ramp_s=0.3, run_s=1.0, ref_mode="paused", guard="old", delay_substeps=0, seed=0, push=None,
        friction=None, kp_scale=1.0, record=True, fall_tilt=1.0, q_hold_mode="init", freeze_at=None, ref_override=None, stack=None, tail_hold_s=0.0, noise=0.0, rel=None):
    """init: dict(q, dq, quat, gyro). Returns dict with traces + summary. Control tick 50 Hz, physics 200 Hz.
    rel: dict(sidecar=<padded X.phase.npz>, criteria={...}) -> additionally judges the run against the reference with the phase-aware
    relative criteria of pmpipe.evalpa (needs the padded reference, i.e. ref_override): adds fell_t_rel / success_rel / fail_* keys; fell_t / max_tilt / the legacy success inputs are unchanged."""
    m, qadr, vadr, names = get_model(); d = mujoco.MjData(m); P = load_params()
    if _PRIS is not None:   # start every run from the pristine model (no condition leakage)
        m.geom_friction[:] = _PRIS['friction']; m.body_mass[:] = _PRIS['mass']; m.body_inertia[:] = _PRIS['inertia']
    if friction is not None:
        for g in range(m.ngeom): m.geom_friction[g, 0] = friction
    rng = np.random.default_rng(seed)
    set_state(m, d, qadr, vadr, init["q"], init.get("dq"), init["quat"], init.get("gyro"))
    st = stack or Stack(onnx, P, ref_override or None)
    G = Guard(P, guard)
    def read():
        q = np.array([d.qpos[a] for a in qadr]); dq = np.array([d.qvel[a] for a in vadr])
        quat = d.qpos[3:7].copy(); gyro = d.qvel[3:6].copy()
        if noise > 0:
            dq = dq + rng.normal(0, noise, 29); gyro = gyro + rng.normal(0, noise * 0.2, 3)
        return q, dq, gyro, quat
    q0, dq0, g0, quat0 = read(); q_hold = q0.copy()
    st.reset(q0, dq0, g0, quat0, ref_mode == "paused")
    kp, kd = P["kp"] * kp_scale, P["kd"]
    steps = int(round((run_s + tail_hold_s) * 50)); log = dict(t=[], tilt=[], act=[], qt=[], qcmd=[], q=[], gyro=[], z=[], tau=[], dq=[])
    rt = None; fell_rel = None
    if rel is not None:
        sys.path.insert(0, os.path.join(PM, "pipeline"))
        from pmpipe import evalpa as EPA
        Mr = st.M; R0, Rq = quat_to_mat(np.asarray(quat0, float)), quat_to_mat(np.asarray(Mr["rq"][0], float))
        yaw0 = math.atan2(R0[1, 0], R0[0, 0]) - math.atan2(Rq[1, 0], Rq[0, 0])          # the robot starts at an arbitrary heading; the reference is played rotated by it (Stack.off)
        rt = EPA.RelTick(dict(root_p=np.asarray(Mr["rp"], float), root_q=np.asarray(Mr["rq"], float)), EPA.load_side(rel["sidecar"], Mr["T"]), EPA.RelCriteria(**(rel.get("criteria") or {})), yaw_off=yaw0)
    qcmd_pipe = [q0.copy()] * delay_substeps; fell = None; max_tilt = 0; max_gyro = 0; tmax_act = 0; tau_r = 0.0; dq_r = 0.0; mae = []; Mref = st.M; vl = np.where(P['vel_lim'] > 0, P['vel_lim'], 20.0)
    for k in range(steps):
        t = k * 0.02
        q, dq, gyro, quat = read()
        if freeze_at is not None and t >= freeze_at - 1e-9: st.paused = True
        a, qt = st.tick(q, dq, gyro, quat)
        auth = authority * smoothstep(t / ramp_s) if ramp_s > 0 else authority
        qc = q_hold + auth * (qt - q_hold)
        qf = G.filt(qc, q, dq, 0.02)
        for sub in range(4):
            qcmd_pipe.append(qf); qcur = qcmd_pipe.pop(0)
            if push and abs(t + sub * 0.005 - push["t"]) < 0.0025:
                d.qvel[0:3] += np.array(push["v"]); 
            qq = np.array([d.qpos[x] for x in qadr]); dd = np.array([d.qvel[x] for x in vadr])
            tau = kp * (qcur - qq) - kd * dd
            tau = np.clip(tau, -P["effort_lim"], P["effort_lim"])
            d.ctrl[:29] = tau; mujoco.mj_step(m, d)
        tau_r = max(tau_r, float(np.abs(tau / P['effort_lim']).max())); dq_r = max(dq_r, float(np.abs(dd / vl).max()))
        if ref_mode == 'running' and t >= 1.0: mae.append(float(np.abs(np.array([d.qpos[x] for x in qadr]) - Mref['jp'][min(k + 1, Mref['T'] - 1)]).mean()))
        ti = tilt_of(d.qpos[3:7]); max_tilt = max(max_tilt, ti); max_gyro = max(max_gyro, float(np.linalg.norm(d.qvel[3:6]))); tmax_act = max(tmax_act, float(np.abs(a).max()))
        if record:
            log["t"].append(t + 0.02); log["tilt"].append(ti); log["act"].append(a); log["qt"].append(qt); log["qcmd"].append(qf)
            log["q"].append(q); log["gyro"].append(gyro); log["z"].append(float(d.qpos[2])); log["tau"].append(tau); log["dq"].append(dq)
        if fell is None and (ti > fall_tilt or d.qpos[2] < 0.45): fell = t + 0.02
        if rt is not None and fell_rel is None:
            if rt.step(k, d.qpos[3:7], float(d.qpos[2]))[0]: fell_rel = t + 0.02
    out = dict(max_tilt=max_tilt, max_gyro=max_gyro, max_abs_action=tmax_act, fell_t=fell, final_tilt=tilt_of(d.qpos[3:7]), final_z=float(d.qpos[2]),
               guard=G.stats, tau_ratio=tau_r, dq_ratio=dq_r, mae=(float(np.mean(mae)) if mae else None))
    if rt is not None:
        ff = rt.first_fail; fe = rt.first_fell
        out.update(fell_t_rel=fell_rel, success_rel=bool(ff is None), fail_tick_rel=None if ff is None else ff[0], fail_reason_rel=None if ff is None else ff[1], fell_reason_rel=None if fe is None else fe[1])
    if record: out["log"] = {k: np.array(v) for k, v in log.items()}
    return out

def init_from_trace(path, row=0):
    # stdlib CSV only: pandas is not a project dependency (a fresh `uv sync` must run Sim2Sim).
    import csv
    P = load_params(); n = P["names"]
    with open(path, newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if i == row:
                break
        else:
            raise IndexError(f"{path}: no trace row {row}")
    return dict(q=np.array([float(r["q:" + x]) for x in n]), dq=np.array([float(r["dq:" + x]) for x in n]),
                quat=np.array([float(r[k]) for k in ("quat_w", "quat_x", "quat_y", "quat_z")]),
                gyro=np.array([float(r[k]) for k in ("gyro_x", "gyro_y", "gyro_z")]))

def ss(x): 
    x = np.clip(x, 0, 1); return x * x * x * (10 + x * (-15 + 6 * x))

def bridged_motion(q_init, bridge_in_s=1.0, hold_s=0.0, ssb_s=0.0, bridge_out_s=0.0, z_stand=None, M0=None, out_pose=None):
    """Reference timeline: [bridge-in q_init->reference frame0] [hold frame0] [reference frames 0..ssb_s] [bridge-out -> out_pose (default q_init)] [hold]. 50 Hz."""
    M = M0 or load_motion(); fps = 50
    nb, nh, ns, no = [int(round(x * fps)) for x in (bridge_in_s, hold_s, ssb_s, bridge_out_s)]
    jp, rp, rq = [], [], []
    z0 = float(M["rp"][0, 2]); zs = z_stand if z_stand is not None else z0 - 0.07
    for k in range(nb):
        a = float(ss((k + 1) / max(nb, 1)))
        jp.append((1 - a) * q_init + a * M["jp"][0]); rp.append(np.array([M["rp"][0, 0], M["rp"][0, 1], (1 - a) * zs + a * z0])); rq.append(M["rq"][0])
    for k in range(nh): jp.append(M["jp"][0]); rp.append(M["rp"][0]); rq.append(M["rq"][0])
    for k in range(ns): idx = min(k, M["T"] - 1); jp.append(M["jp"][idx]); rp.append(M["rp"][idx]); rq.append(M["rq"][idx])
    last_j, last_p, last_q = jp[-1], rp[-1], rq[-1]; tgt = q_init if out_pose is None else out_pose
    for k in range(no):
        a = float(ss((k + 1) / max(no, 1)))
        jp.append((1 - a) * last_j + a * tgt); rp.append(np.array([last_p[0], last_p[1], (1 - a) * last_p[2] + a * zs])); rq.append(last_q)
    for k in range(12): jp.append(jp[-1]); rp.append(rp[-1]); rq.append(rq[-1])
    T = len(jp); jp = np.array(jp, np.float32); rp = np.array(rp, np.float32); rq = np.array(rq, np.float32)
    return dict(T=T, fps=fps, jp=jp, jv=np.zeros_like(jp), rp=rp, rq=rq)


def padded_motion(path=None):
    """(path is required: pass the padded reference npz) The padded reference (1 s hold of frame 0 + dance + 1 s hold of the last frame) as the deployed motion.bin would hold it (fp16 backing)."""
    z = np.load(path, allow_pickle=True); r = list(z["body_names"]).index("pelvis")
    f = lambda a: np.asarray(a, np.float16).astype(np.float32)
    jp, rp, rq = f(z["joint_pos"]), f(z["body_pos_w"][:, r]), f(z["body_quat_w"][:, r])
    return dict(T=len(jp), fps=50.0, jp=jp, jv=np.zeros_like(jp), rp=rp, rq=rq)

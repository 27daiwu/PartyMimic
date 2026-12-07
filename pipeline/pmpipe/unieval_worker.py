"""Worker of `pmpipe.unieval` (runs in the main .venv, CPU only): closed-loop rollouts of the unified independent validation, one process pool.

usage (called by `./pm validate`, not by hand): python unieval_worker.py --jobs jobs.json --out runs.json [--procs 16]
fresh_sim_model() builds the repo-owned G1 model (pipeline/sim2sim/g1_robot.py); nothing outside the repository is used.
Same deployment control chain as the admission Sim2Sim (pipeline/sim2sim: ONNX stack, authority ramp, C++ guard semantics, 200 Hz PD, effort clip, delay) - reused unchanged.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline/sim2sim")); sys.path.insert(0, str(REPO / "pipeline"))
from pmpipe import unieval as U  # noqa: E402
PAD = U.PAD


def fresh_sim_model(S):
    """(MjModel, qpos adr, dof adr, joint names) of the stock sim2real G1 MJCF used by Sim2Sim, FRESH per run (friction / mass / floor edits never leak between runs)."""
    S._MODEL = None
    return S.get_model()


RAMP_S = 0.3   # V2.13 M3: the shipped authority ramp (s); was hard-coded 0.1 in the loop below


def simulate(job):
    """Closed loop of one (condition, start). Returns (raw arrays R, meta). Pure simulation + raw logging, no metrics."""
    import mujoco, pm_stack
    onnx, params, padded = job["onnx"], job["params"], job["padded"]
    pm_stack.load_params.__defaults__ = (params,)
    import sim2sim_deploy as S, eval_bench
    S.padded_motion.__defaults__ = (padded,)
    eval_bench.LOGS = str(REPO / "pipeline/ref_data/walkrun_real_runs")
    spec = job["spec"]
    m, qadr, vadr, names = fresh_sim_model(S); d = mujoco.MjData(m); P = pm_stack.load_params(params); M = S.padded_motion(padded); T = M["T"]
    rng = np.random.default_rng(job["seed"])
    # ---- model edits of the condition
    if spec.get("friction") is not None:
        m.geom_friction[:, 0] = spec["friction"]
    if spec.get("mass"):
        m.body_mass[:] *= spec["mass"]; m.body_inertia[:] *= spec["mass"]
    floor = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE][0]
    floor_z = float(spec.get("floor_dz", 0.0)); m.geom_pos[floor, 2] += floor_z
    body_ids = [m.body(n).id for n in U.TRACKED]
    fg = np.array([g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE and m.body(m.geom_bodyid[g]).name in ("left_ankle_roll_link", "right_ankle_roll_link")])
    assert len(fg) == 14, len(fg)
    fside = np.array([0 if m.body(m.geom_bodyid[g]).name.startswith("left") else 1 for g in fg]); fbody = m.geom_bodyid[fg].copy()
    frad = m.geom_size[fg, 0].copy(); fhalf = m.geom_size[fg, 1].copy()
    # ---- start state
    if job["start"] == "ref":   # on the reference (zero velocity), evaluator-style initial perturbation: xy +-2 cm, yaw +-0.05 rad, joints +-0.03 rad
        r0 = np.random.default_rng(job["init_seed"])
        q0 = M["jp"][0].astype(np.float64).copy(); xy0 = M["rp"][0][:2].astype(np.float64) + r0.uniform(-1, 1, 2) * 0.02
        dy = r0.uniform(-1, 1) * 0.05
        quat0 = pm_stack.qmul(np.array([math.cos(dy / 2), 0, 0, math.sin(dy / 2)]), M["rq"][0].astype(np.float64))
        q0 = np.clip(q0 + r0.uniform(-1, 1, 29) * 0.03, P["pos_lo"], P["pos_hi"]); dq0 = np.zeros(29); gy0 = np.zeros(3)
    elif job["start"] == "adm":  # exactly the admission starts: 10 archived real poses + 14 sampled (pool seed 0, noise 0.03)
        init = eval_bench.sample_inits(14, 0)[job["idx"]]
        q0, dq0, quat0, gy0 = init["q"], init["dq"], init["quat"], init["gyro"]; xy0 = np.zeros(2)
    else:                       # NEW interpolated real-WalkRun-like standing poses (never the 10 archived real poses themselves, never admission's seed / noise)
        init = eval_bench.sample_inits(job["n_real_pool"], job["init_pool_seed"], noise=job["init_noise"])[10 + job["idx"]]
        q0, dq0, quat0, gy0 = init["q"], init["dq"], init["quat"], init["gyro"]; xy0 = np.zeros(2)
    S.set_state(m, d, qadr, vadr, q0, dq0, quat0, gy0, z=1.0); d.qpos[0:2] = xy0
    lo, hi = 0.2, 1.2
    for _ in range(40):  # settle the root height on the (possibly shifted) FLOOR only
        z = 0.5 * (lo + hi); d.qpos[2] = z; mujoco.mj_forward(m, d)
        touching = any(floor in (d.contact[i].geom1, d.contact[i].geom2) and d.contact[i].dist < 0 for i in range(d.ncon))
        lo, hi = (z, hi) if touching else (lo, z)
    d.qpos[2] = hi - 0.0005; mujoco.mj_forward(m, d)
    start_pose = np.concatenate([d.qpos[0:3], d.qpos[3:7]]).copy()
    # ---- control chain
    kps = spec.get("kp_scale", 1.0); dsub = spec.get("delay_substeps", 0)
    lim_phys = P["effort_lim"] * spec.get("effort", 1.0); kp, kd = P["kp"] * kps, P["kd"]
    nz, nzq, nzd = spec.get("noise", 0.0), spec.get("noise_q", 0.0), spec.get("noise_quat", 0.0)

    def read():
        q = np.array([d.qpos[a] for a in qadr]); dq = np.array([d.qvel[a] for a in vadr]); quat = d.qpos[3:7].copy(); gyro = d.qvel[3:6].copy()
        if nz > 0:
            dq = dq + rng.normal(0, nz, 29); gyro = gyro + rng.normal(0, nz * 0.2, 3)
        if nzq > 0:
            q = q + rng.normal(0, nzq, 29)
        if nzd > 0:
            e = rng.normal(0, nzd, 3); quat = pm_stack.qmul(quat, np.array([1.0, e[0] / 2, e[1] / 2, e[2] / 2])); quat = quat / np.linalg.norm(quat)
        return q, dq, gyro, quat
    q_, dq_, g_, quat_ = read(); q_hold = q_.copy()
    if job.get("policy") in ("stand", "replay"):   # V2.8 controls (no network): "stand" = hold the start pose; "replay" = open-loop PD on the reference joint angles (next frame)
        class _Ctl:
            def __init__(self): self.M = M; self.k = 0
            def reset(self, *a): self.k = 0
            def tick(self, q, dq, gyro, quat):
                self.k += 1
                qt = q0.copy() if job["policy"] == "stand" else M["jp"][min(self.k, T - 1)].astype(np.float64)
                return np.zeros(29), qt
        st = _Ctl(); st.reset()
    else:
        st = S.Stack(onnx, P, M); st.reset(q_, dq_, g_, quat_, False)
    Gd = S.Guard(P, "new")
    steps = T - 1
    push = spec.get("push"); push_tick = int(round(PAD + push[2] * (T - 2 * PAD))) if push else -1
    pw = spec.get("push_world"); pw_tick = int(round(pw[2] / 0.02)) if pw else -1
    R = dict(root_p=np.zeros((steps, 3)), root_q=np.zeros((steps, 4)), q=np.zeros((steps, 29)), body=np.zeros((steps, 14, 3)), tilt=np.zeros(steps),
             sat=np.zeros((steps, 29)), tau_peak=np.zeros((steps, 29)), guard_dev=np.zeros(steps),
             pen_a=np.zeros((steps, 4)), pen_b=np.zeros((steps, 4)), clr=np.zeros((steps, 4, 14), np.float32), pxy=np.zeros((steps, 4, 14, 2), np.float32),
             clr50=np.zeros((steps, 14), np.float32), pxy50=np.zeros((steps, 14, 2), np.float32),
             qcmd=np.zeros((steps, 29)), qt=np.zeros((steps, 29)), qref=np.zeros((steps, 29)), q0=np.zeros((steps, 29)))   # V2.12 diagnostics (pmpipe.metrics12): guard-filtered cmd, policy target, ref jp of the tick, measured q at tick start
    rt = None
    if job.get("rel"):   # V2.8 opt-in: phase-aware relative-to-reference fell rule (pmpipe.evalpa) replaces the absolute one as the STOP criterion; the legacy fall time is still recorded
        from pmpipe import evalpa as EPA
        Ms = np.load(padded, allow_pickle=True); Mr = dict(root_p=Ms["body_pos_w"][:, 0].astype(float), root_q=Ms["body_quat_w"][:, 0].astype(float))
        R0, Rq = U.quat_to_R(quat0), U.quat_to_R(M["rq"][0].astype(np.float64))
        yaw_off = U.yaw_of_R(R0) - U.yaw_of_R(Rq)          # heading of the start pose relative to the reference start (arbitrary for the "real" starts)
        rt = EPA.RelTick(Mr, EPA.load_side(job["rel"]["sidecar"], len(Mr["root_p"])), EPA.RelCriteria(**(job["rel"].get("criteria") or {})), yaw_off=yaw_off)
        R["com"] = np.zeros((steps, 3)); legacy_fell = None
    pipe = [q0.copy()] * dsub; fell = None; n_done = 0; run_max = -1.0; attrib = None; f6 = np.zeros(6)
    for k in range(steps):
        t = k * 0.02
        q, dq, gyro, quat = read()
        a, qt = st.tick(q, dq, gyro, quat)
        # V2.13 M3: 0.3 s = the shipped runner (recovered from the real logs, research/v213/replay/authority_check.py);
        # this line used to hard-code 0.1 and made every unieval/E2/E8 probe disagree with the robot's first 300 ms.
        qc = q_hold + S.smoothstep(t / RAMP_S) * (qt - q_hold)
        qf = Gd.filt(qc, q, dq, 0.02)
        R["guard_dev"][k] = float(np.abs(qf - qc).max())
        R["qcmd"][k] = qf; R["qt"][k] = qt; R["q0"][k] = q; R["qref"][k] = M["jp"][min(k + 1, T - 1)]   # Stack.tick plays frame k+1 at tick k (same index as run_metrics F = k + 1)
        satk = np.zeros(29); tpk = np.zeros(29)
        for sub in range(4):
            pipe.append(qf); qcur = pipe.pop(0)
            if pw and k == pw_tick and sub == 0:
                d.qvel[0:3] += np.array([pw[0], pw[1], 0.0])
            if push and k == push_tick and sub == 0:   # velocity kick, heading relative to the robot's yaw at that moment
                ang = U.yaw_of_R(U.quat_to_R(d.qpos[3:7])) + math.radians(push[1])
                d.qvel[0:3] += np.array([math.cos(ang), math.sin(ang), 0.0]) * push[0]
            qq = np.array([d.qpos[x] for x in qadr]); dd = np.array([d.qvel[x] for x in vadr])
            tp = kp * (qcur - qq) - kd * dd
            tau = np.clip(tp, -lim_phys, lim_phys)
            satk += (np.abs(tau) >= 0.98 * lim_phys) / 4.0; tpk = np.maximum(tpk, np.abs(tp) / lim_phys)
            d.ctrl[:29] = tau; mujoco.mj_step(m, d)
            nc = d.ncon
            if nc:  # (a) contact distance: deepest foot-capsule/floor contact generated in this step
                g1 = d.contact.geom1[:nc]; g2 = d.contact.geom2[:nc]; dist = d.contact.dist[:nc]
                isf = ((g1 == floor) & np.isin(g2, fg)) | ((g2 == floor) & np.isin(g1, fg))
                if isf.any() and dist[isf].min() < 0: R["pen_a"][k, sub] = float(-dist[isf].min())
            xp = d.geom_xpos[fg]; ax = d.geom_xmat[fg].reshape(-1, 3, 3)[:, :, 2]   # (b) capsule clearance (evaluator definition): lowest end point - radius - floor z
            sgn = np.where(ax[:, 2] > 0, -1.0, 1.0); pt = xp + ax * (sgn * fhalf)[:, None]; clr = pt[:, 2] - frad - floor_z
            R["clr"][k, sub] = clr; R["pxy"][k, sub] = pt[:, :2]
            pb = float(max(-clr.min(), 0.0)); R["pen_b"][k, sub] = pb
            if pb > run_max and k >= PAD - 5:   # attribution of the running maximum (rare event)
                run_max = pb; i = int(np.argmin(clr)); fb = fbody[i]
                ploc = d.xmat[fb].reshape(3, 3).T @ (pt[i] - d.xpos[fb]); fz = np.zeros(2); oth = 0.0
                for ci in range(nc):
                    c = d.contact[ci]
                    if floor in (c.geom1, c.geom2):
                        o = c.geom2 if c.geom1 == floor else c.geom1
                        mujoco.mj_contactForce(m, d, ci, f6); fw = c.frame.reshape(3, 3).T @ f6[:3]; v = max((1.0 if c.geom1 == floor else -1.0) * fw[2], 0.0)
                        if o in fg: fz[fside[int(np.nonzero(fg == o)[0][0])]] += v
                        else: oth += v
                attrib = dict(tick=k, t_s=round((k + sub / 4) * 0.02, 3), in_dance=bool(PAD <= k + 1 <= T - PAD), foot="LR"[fside[i]], capsule=int(i % 7) + 1, geom=int(fg[i]),
                              local_xy_m=[round(float(ploc[0]), 4), round(float(ploc[1]), 4)], pen_mm=round(1000 * pb, 3), load_N_L=round(float(fz[0]), 1), load_N_R=round(float(fz[1]), 1), other_load_N=round(oth, 1))
        mujoco.mj_kinematics(m, d)   # end-of-tick pose
        R["root_p"][k] = d.qpos[0:3]; R["root_q"][k] = d.qpos[3:7]; R["q"][k] = [d.qpos[x] for x in qadr]; R["body"][k] = d.xpos[body_ids]
        R["tilt"][k] = S.tilt_of(d.qpos[3:7]); R["sat"][k] = satk; R["tau_peak"][k] = tpk
        xp = d.geom_xpos[fg]; ax = d.geom_xmat[fg].reshape(-1, 3, 3)[:, :, 2]; sgn = np.where(ax[:, 2] > 0, -1.0, 1.0); pt = xp + ax * (sgn * fhalf)[:, None]
        R["clr50"][k] = pt[:, 2] - frad - floor_z; R["pxy50"][k] = pt[:, :2]
        n_done = k + 1
        if rt is not None:
            R["com"][k] = d.subtree_com[1]
            if legacy_fell is None and (R["tilt"][k] > 1.0 or d.qpos[2] < 0.45):
                legacy_fell = (k + 1) * 0.02
            if rt.step(k, d.qpos[3:7], float(d.qpos[2]))[0]:
                fell = (k + 1) * 0.02
                break
            continue
        if R["tilt"][k] > 1.0 or d.qpos[2] < 0.45:
            fell = (k + 1) * 0.02
            break
    meta = dict(fell_t=fell, n=n_done, steps=steps, T=T, start_pose=start_pose, attrib=attrib, joint_names=list(names), floor_z=floor_z)
    if rt is not None:
        meta.update(rel=True, yaw_off=yaw_off, legacy_fell_t=legacy_fell, success_rel=bool(rt.first_fail is None), fail_tick_rel=None if rt.first_fail is None else rt.first_fail[0],
                    fail_reason_rel=None if rt.first_fail is None else rt.first_fail[1], limits=dict(q_lo=P["pos_lo"], q_hi=P["pos_hi"], vel_lim=P["vel_lim"]))
    return R, meta


def job_entry(job):
    t0 = time.time()
    try:
        R, meta = simulate(job)
        rec = U.run_metrics(dict(cond=job["cond"], kind=job["kind"], start=job["start"], idx=job["idx"], seed=job["seed"]), R, meta, U.load_ref(job["padded"]), rel=job.get("rel"))
        if job.get("traces_dir"):
            np.savez_compressed(Path(job["traces_dir"]) / f"{job['cond']}_{job['start']}{job['idx']:02d}.npz", start_pose=meta["start_pose"], **R)
        rec["wall_s"] = round(time.time() - t0, 1)
        return rec
    except Exception as e:  # one failed job must not kill the pool; it is counted in the report
        import traceback
        return dict(cond=job["cond"], kind=job.get("kind"), start=job["start"], idx=job["idx"], error=repr(e), tb=traceback.format_exc()[-800:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True); ap.add_argument("--out", required=True); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    jobs = json.loads(Path(a.jobs).read_text())
    for j in jobs:
        for k, v in j["spec"].items():
            if isinstance(v, list): j["spec"][k] = tuple(v)
    from multiprocessing import get_context
    t0 = time.time(); runs = []
    with get_context("fork").Pool(max(1, min(a.procs, len(jobs))), maxtasksperchild=4) as p:
        for k, r in enumerate(p.imap_unordered(job_entry, jobs, chunksize=1)):
            runs.append(r)
            if (k + 1) % 20 == 0 or k + 1 == len(jobs): print(f"[unieval] {k + 1}/{len(jobs)} runs  {time.time() - t0:.0f}s", flush=True)
    Path(a.out).write_text(json.dumps(runs, default=float))


if __name__ == "__main__":
    main()

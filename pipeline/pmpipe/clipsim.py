#!/usr/bin/env python3
"""V1.9 A line: targeted Sim2Sim of a (clip) reference with FULL per-run metrics (runs in the sim2real py3.10 venv; MuJoCo CPU; no robot connection).

Same deployment control chain as the pipeline Sim2Sim (results/p4/scripts: ONNX stack, authority/ramp, C++ guard semantics, 200 Hz PD, effort clip, delay, push, noise) and the same initial states
(10 archived real WalkRun standing poses + sampled ones, eval_bench.sample_inits) - but the rollout records what the real-robot go/no-go needs: joint-limit margins (ankle roll / pitch),
joint speed ratios (shoulders separately), torque ratio, tracking error, root attitude and drift, penetration, guard activity, end-pose error for the hand-back.
usage: S2R_PY clipsim.py --padded-npz P --params policy_params.txt --onnx X --out out.json [--n 14] [--conds nominal,delay10,...] [--procs 8] [--lead 50] [--tail 25]
`--padded-npz` = lead-in (1 s) + clip + end hold (0.5 s) layout, as `pmpipe.clip.make_padded` writes it.
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "results/p4/scripts"))

# V1.9 A2 stress conditions beyond the pipeline grid (pushes land in the MIDDLE of a long dance; harsher gains; combined)
STRESS = {"push_f9": dict(push=dict(t=9.0, v=(0.4, 0, 0))), "push_b9": dict(push=dict(t=9.0, v=(-0.4, 0, 0))), "push_l9": dict(push=dict(t=9.0, v=(0, 0.4, 0))), "push_r9": dict(push=dict(t=9.0, v=(0, -0.4, 0))),
          "push_f14": dict(push=dict(t=14.0, v=(0.4, 0, 0))), "push_l14": dict(push=dict(t=14.0, v=(0, 0.4, 0))), "kp0.7d15": dict(kp_scale=0.7, delay_substeps=3), "kp1.3d15": dict(kp_scale=1.3, delay_substeps=3),
          "noise0.5": dict(noise=0.5), "delay25": dict(delay_substeps=5), "fric0.4": dict(friction=0.4)}
ANK_R = [5, 11]; ANK_P = [4, 10]; SHO = [15, 16, 17, 22, 23, 24]; ARMS = list(range(15, 29)); LEGS = list(range(0, 12))


def run_one(a, init_override=None, want_traces=False):
    onnx, params, padded, init_idx, cond, seed, lead, tail = a
    import mujoco, pm_stack
    pm_stack.load_params.__defaults__ = (params,)
    import sim2sim_deploy as S, eval_bench
    eval_bench.LOGS = str(REPO / "pipeline/ref_data/walkrun_real_runs")
    S._MODEL = None
    S.padded_motion.__defaults__ = (padded,)
    inits = eval_bench.sample_inits(NS, 0)
    init = init_override if init_override is not None else inits[init_idx]
    m, qadr, vadr, names = S.get_model(); d = mujoco.MjData(m); P = pm_stack.load_params(params); M = S.padded_motion(padded); T = M["T"]
    eval_bench.COND.update(STRESS)
    kw = dict(eval_bench.COND[cond]); dsub = kw.get("delay_substeps", 0); kps = kw.get("kp_scale", 1.0); fr = kw.get("friction"); push = kw.get("push"); noise = kw.get("noise", 0.0)
    if fr is not None:
        for g in range(m.ngeom): m.geom_friction[g, 0] = fr
    rng = np.random.default_rng(seed)
    S.set_state(m, d, qadr, vadr, init["q"], init.get("dq"), init["quat"], init.get("gyro"))
    floor_id = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_PLANE][0]
    foot = {g: (0 if m.body(m.geom_bodyid[g]).name == "left_ankle_roll_link" else 1 if m.body(m.geom_bodyid[g]).name == "right_ankle_roll_link" else 2) for g in range(m.ngeom)}
    def read():
        q = np.array([d.qpos[x] for x in qadr]); dq = np.array([d.qvel[x] for x in vadr]); quat = d.qpos[3:7].copy(); gyro = d.qvel[3:6].copy()
        if noise > 0: dq = dq + rng.normal(0, noise, 29); gyro = gyro + rng.normal(0, noise * 0.2, 3)
        return q, dq, gyro, quat
    q0, dq0, g0, quat0 = read(); q_hold = q0.copy()
    st = S.Stack(onnx, P, M); st.reset(q0, dq0, g0, quat0, False)
    G = S.Guard(P, "new"); lim = P["effort_lim"]; kp, kd = P["kp"] * kps, P["kd"]; vl = np.where(P["vel_lim"] > 0, P["vel_lim"], np.inf)
    steps = T - 1
    R = dict(q=np.zeros((steps, 29)), dq=np.zeros((steps, 29)), qpre=np.zeros((steps, 29)), tilt=np.zeros(steps), tau=np.zeros((steps, 29)), root=np.zeros((steps, 3)), pen=np.zeros(steps), clip=np.zeros(steps))
    pipe = [q0.copy()] * dsub; fell = None; prev = 0
    for k in range(steps):
        t = k * 0.02; q, dq, gyro, quat = read(); act, qt = st.tick(q, dq, gyro, quat)
        au = 1.0 * S.smoothstep(t / (init.get('ramp', 0.1) if isinstance(init, dict) else 0.1)); qc = q_hold + au * (qt - q_hold); qf = G.filt(qc, q, dq, 0.02)
        R["q"][k] = q; R["dq"][k] = dq; R["qpre"][k] = qc; R["root"][k] = d.qpos[0:3]; R["tilt"][k] = S.tilt_of(d.qpos[3:7])
        trm = np.zeros(29); pen = 0.0
        for sub in range(4):
            pipe.append(qf); qcur = pipe.pop(0)
            if push and abs(t + sub * 0.005 - push["t"]) < 0.0025: d.qvel[0:3] += np.array(push["v"])
            qq = np.array([d.qpos[x] for x in qadr]); dd = np.array([d.qvel[x] for x in vadr])
            tp = kp * (qcur - qq) - kd * dd; trm = np.maximum(trm, np.abs(tp) / lim); d.ctrl[:29] = np.clip(tp, -lim, lim); mujoco.mj_step(m, d)
            for i in range(d.ncon):
                c = d.contact[i]
                if floor_id in (c.geom1, c.geom2) and foot.get(c.geom2 if c.geom1 == floor_id else c.geom1, 2) != 2: pen = max(pen, -c.dist)
        R["tau"][k] = trm; R["pen"][k] = pen
        tot = G.stats["pos"] + G.stats["slew"] + G.stats["tq"]; R["clip"][k] = tot - prev; prev = tot
        if fell is None and (R["tilt"][k] > 1.0 or d.qpos[2] < 0.45): fell = t + 0.02
    # ---- metrics on the CLIP part (after the 1 s lead-in), per run
    lo, hi = P["pos_lo"], P["pos_hi"]; q = R["q"]; s = slice(lead, steps - tail) if steps - tail > lead else slice(lead, steps)
    ref = M["jp"][1:steps + 1]; err = np.abs(q - ref)
    mg = np.minimum(q - lo, hi - q); over_pre = np.maximum(np.maximum(lo - R["qpre"], R["qpre"] - hi), 0)
    sp = np.abs(R["dq"]) / vl
    root = R["root"]; rs = root[s]
    out = dict(idx=init_idx, cond=cond, fell_t=fell, max_tilt=float(R["tilt"].max()), max_tilt_clip=float(R["tilt"][s].max()),
               ankle_roll_margin_min=float(mg[:, ANK_R].min()), ankle_roll_margin_min_clip=float(mg[s][:, ANK_R].min()), ankle_roll_margin_p05=float(np.percentile(mg[s][:, ANK_R], 5)),
               ankle_pitch_margin_min=float(mg[:, ANK_P].min()), ankle_roll_err_max=float(err[s][:, ANK_R].max()), ankle_roll_err_p95=float(np.percentile(err[s][:, ANK_R], 95)),
               joint_limit_exceed_max=float(np.maximum(np.maximum(lo - q, q - hi), 0).max()), target_exceed_frames=int((over_pre.max(1) > 1e-6).sum()), target_exceed_max=float(over_pre.max()),
               speed_ratio_max=float(np.nanmax(sp)), shoulder_speed_ratio_max=float(sp[:, SHO].max()), speed_over1_frames=int((sp.max(1) > 1.0).sum()),
               tau_ratio_max=float(R["tau"].max()), tau_ratio_p99=float(np.percentile(R["tau"].max(1), 99)),
               trk_rms=float(np.sqrt((err[s] ** 2).mean())), trk_rms_legs=float(np.sqrt((err[s][:, LEGS] ** 2).mean())), trk_rms_arms=float(np.sqrt((err[s][:, ARMS] ** 2).mean())), trk_max=float(err[s].max()),
               root_drift_end_m=float(np.linalg.norm(rs[-1, :2] - rs[0, :2])), root_drift_max_m=float(np.linalg.norm(rs[:, :2] - rs[0, :2], axis=1).max()), root_z_min=float(root[:, 2].min()),
               pen_max_mm=float(1000 * R["pen"][s].max()), guard_clip_frac=float((R["clip"][s] > 0).mean()),
               end_pose_err_max=float(err[-5:].max()), end_tilt=float(R["tilt"][-1]))
    if want_traces:
        out["traces"] = dict(R, ref=ref, qcmd_unused=None)
    return out


NS = 14


def main():
    global NS
    ap = argparse.ArgumentParser()
    ap.add_argument("--padded-npz", required=True); ap.add_argument("--params", required=True); ap.add_argument("--onnx", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=14, help="SAMPLED initial states (total = n + 10 real poses)"); ap.add_argument("--conds", default="nominal"); ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--lead", type=int, default=50); ap.add_argument("--tail", type=int, default=25); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); NS = a.n
    conds = a.conds.split(","); total = a.n + 10
    jobs = [(a.onnx, a.params, a.padded_npz, i, c, a.seed + i, a.lead, a.tail) for c in conds for i in range(total)]
    from multiprocessing import Pool
    with Pool(min(a.procs, len(jobs)), initializer=_init, initargs=(a.n,)) as p:
        res = p.map(run_one, jobs, chunksize=1)
    summ = {}
    for c in conds:
        r = [x for x in res if x["cond"] == c]
        ok = [x["fell_t"] is None and x["max_tilt"] < 0.6 for x in r]
        agg = {}
        for k in r[0]:
            if k in ("idx", "cond", "fell_t"): continue
            v = np.array([x[k] for x in r], float)
            agg[k] = dict(max=float(v.max()), p95=float(np.percentile(v, 95)), med=float(np.median(v)), min=float(v.min()))
        summ[c] = dict(n=len(r), success=float(np.mean(ok)), **agg)
    json.dump(dict(args=vars(a), summary=summ, runs=res), open(a.out, "w"), indent=1, default=float)
    for c, s in summ.items():
        print(f"{c:9s} n={s['n']} succ={s['success']:.2f} ankMg_min={s['ankle_roll_margin_min']['min']:.3f}(p05 {s['ankle_roll_margin_min']['p95']:.3f}) tilt_max={s['max_tilt']['max']:.2f} trk_rms_med={s['trk_rms']['med']:.3f} "
              f"tau_max={s['tau_ratio_max']['max']:.2f} shoSpd_max={s['shoulder_speed_ratio_max']['max']:.2f} drift_med={s['root_drift_end_m']['med']:.2f} pen={s['pen_max_mm']['max']:.1f}mm endErr={s['end_pose_err_max']['med']:.3f}")


def _init(n):
    global NS
    NS = n


if __name__ == "__main__":
    main()

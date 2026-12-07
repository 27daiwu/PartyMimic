"""P4 Sim2Sim benchmark: initial states sampled from the real WalkRun standing distribution (10 real poses: 5 ready.json + 5 first-tick rows),
deployment control chain (authority/ramp/guard), disturbance conditions. Run with the repo main .venv python. Parallel (multiprocessing)."""
import os, sys, json, argparse, itertools
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from multiprocessing import Pool

LOGS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref_data", "walkrun_real_runs")  # archived real WalkRun standing poses (trace.csv + ready.json)
RUNS = ['20261125_090510', '20261125_090700', '20261125_090718', '20261125_090733', '20261125_090751']

def real_poses():
    from sim2sim_deploy import init_from_trace
    poses = []
    for r in RUNS:
        i = init_from_trace(f"{LOGS}/{r}/trace.csv"); poses.append(i)
        s = json.load(open(f"{LOGS}/{r}/ready.json"))["state"]
        poses.append(dict(q=np.array(s["q"]), dq=np.zeros(29), quat=i["quat"], gyro=np.zeros(3)))
    return poses

def sample_inits(n, seed=0, noise=0.03):
    rng = np.random.default_rng(seed); base = real_poses(); out = []
    for k in range(n):
        a, b = base[rng.integers(len(base))], base[rng.integers(len(base))]; w = rng.uniform()
        q = w * a["q"] + (1 - w) * b["q"] + rng.normal(0, noise, 29)
        yaw = rng.uniform(-np.pi, np.pi); tl = rng.normal(0, 0.02, 2)
        # quaternion = yaw * small tilt
        qa = np.array([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]); qt = np.array([1, tl[0] / 2, tl[1] / 2, 0.0]); qt /= np.linalg.norm(qt)
        from pm_stack import qmul
        out.append(dict(q=q, dq=rng.normal(0, 0.03, 29), quat=qmul(qa, qt), gyro=rng.normal(0, 0.02, 3)))
    return base + out

COND = {
    "nominal": dict(),
    "delay5": dict(delay_substeps=1), "delay10": dict(delay_substeps=2), "delay15": dict(delay_substeps=3), "delay20": dict(delay_substeps=4), "kp0.8": dict(kp_scale=0.8), "kp0.7": dict(kp_scale=0.7), "kp1.3": dict(kp_scale=1.3), "kp1.2": dict(kp_scale=1.2),
    "fric0.6": dict(friction=0.6), "fric1.2": dict(friction=1.2),
    "kp0.85": dict(kp_scale=0.85), "kp1.15": dict(kp_scale=1.15),
    "push_f": dict(push=dict(t=2.0, v=(0.35, 0, 0))), "push_b": dict(push=dict(t=2.0, v=(-0.35, 0, 0))), "push_l": dict(push=dict(t=2.0, v=(0, 0.35, 0))),
    "noise": dict(noise=0.3),
}

def _job(args):
    onnx, idx, init, cname, kw = args
    from sim2sim_deploy import run, padded_motion
    kw = dict(kw)
    if not kw.get("rel"): kw.pop("rel", None)
    if kw.pop('padded', False): kw['ref_override'] = padded_motion(); kw['run_s'] = (kw['ref_override']['T'] - 1) / 50.0
    try:
        o = run(onnx, init, record=False, seed=idx, **kw, **COND[cname])
    except Exception as e:
        return dict(idx=idx, cond=cname, err=str(e))
    o.pop("log", None); o.update(idx=idx, cond=cname); return o

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--auth", type=float, default=1.0); ap.add_argument("--ramp", type=float, default=0.3, help="authority ramp (s); 0.3 = the shipped runner (V2.13 M3), 0.1 was the harness default")
    ap.add_argument("--mode", default="running"); ap.add_argument("--run_s", type=float, default=7.0); ap.add_argument("--guard", default="new")
    ap.add_argument("--conds", default="nominal"); ap.add_argument("--procs", type=int, default=24); ap.add_argument("--padded", action="store_true"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rel-sidecar", default=None, help="V2.8 opt-in: padded X.phase.npz -> also report success_rel (phase-aware, relative-to-reference criteria of pmpipe.evalpa); needs --padded")
    a = ap.parse_args()
    from sim2sim_deploy import PKG
    inits = sample_inits(a.n, a.seed); conds = a.conds.split(",")
    kw = dict(authority=a.auth, ramp_s=a.ramp, ref_mode=a.mode, run_s=a.run_s, guard=a.guard, padded=a.padded)
    if a.rel_sidecar:
        assert a.padded, "--rel-sidecar needs --padded"; kw["rel"] = dict(sidecar=a.rel_sidecar)
    jobs = [(a.onnx, i, init, c, kw) for c in conds for i, init in enumerate(inits)]
    with Pool(a.procs) as p: res = p.map(_job, jobs, chunksize=1)
    summ = {}
    for c in conds:
        r = [x for x in res if x["cond"] == c and "err" not in x]
        ok = [x["fell_t"] is None and x["max_tilt"] < 0.6 for x in r]
        rel_ = {} if not any("success_rel" in x for x in r) else dict(success_rel=float(np.mean([x["success_rel"] for x in r])), fell_rel_frac=float(np.mean([x["fell_t_rel"] is not None for x in r])))
        summ[c] = dict(**rel_, n=len(r), success=float(np.mean(ok)), max_tilt_med=float(np.median([x["max_tilt"] for x in r])), max_tilt_p95=float(np.percentile([x["max_tilt"] for x in r], 95)),
                       mae_med=float(np.median([x["mae"] for x in r if x["mae"] is not None])) if any(x["mae"] is not None for x in r) else None,
                       tau_ratio_p95=float(np.percentile([x["tau_ratio"] for x in r], 95)), dq_ratio_p95=float(np.percentile([x["dq_ratio"] for x in r], 95)), act_max_p95=float(np.percentile([x["max_abs_action"] for x in r], 95)))
    import pm_stack, g1_robot
    eff = dict(ramp_s=a.ramp, authority=a.auth, guard=a.guard, mode=a.mode,
               params=pm_stack.params_digest(pm_stack.resolved_params_path()),
               armature={k: float(v) for k, v in sorted(g1_robot.ARMATURE.items()) if k.endswith(("hip_pitch_joint", "wrist_pitch_joint", "knee_joint"))},
               frictionloss=float(next(iter(g1_robot.FRICTIONLOSS.values()))),
               integrator="Euler", physics_dt=0.005, policy_hz=50.0)
    json.dump(dict(args=vars(a), effective=eff, summary=summ, runs=res), open(a.out, "w"), indent=1, default=float)
    print(os.path.basename(a.onnx), a.mode, "auth", a.auth, "ramp", a.ramp)
    for c, s in summ.items(): print("  %-8s n=%d succ=%.2f tilt med/p95 %.2f/%.2f mae %s tau95 %.2f dq95 %.2f act95 %.1f" % (c, s["n"], s["success"], s["max_tilt_med"], s["max_tilt_p95"], ("%.3f" % s["mae_med"]) if s["mae_med"] is not None else "-", s["tau_ratio_p95"], s["dq_ratio_p95"], s["act_max_p95"]))
if __name__ == "__main__": main()

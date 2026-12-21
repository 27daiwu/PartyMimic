"""Tests of the unified independent validation (pmpipe.unieval): data-free (synthetic arrays only), CPU only, no MuJoCo / no robot."""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "pipeline/sim2sim")); sys.path.insert(0, str(REPO / "src"))
from pmpipe import unieval as U  # noqa: E402
from pmpipe.core import load_cfg  # noqa: E402

PARAM_KEYS = {"kind", "kp_scale", "friction", "mass", "effort", "floor_dz", "delay_substeps", "noise", "noise_q", "noise_quat", "push", "push_world"}


def synth_ref(T=300, seed=0):
    r = np.random.default_rng(seed)
    root = np.stack([np.linspace(0, 0.5, T), np.zeros(T), np.full(T, 0.75)], 1)
    body = root[:, None, :] + r.normal(0, 0.3, (1, 14, 3)) * np.array([1, 1, 1.0])
    q = np.tile(np.array([1.0, 0, 0, 0]), (T, 1))
    return dict(body_p=body, root_p=root, root_q=q, q=r.normal(0, 0.2, (T, 29)))


def synth_run(ref, steps=299, pen_mm=0.0, fall_at=None, sat=0.0):
    """raw arrays the worker writes, for a perfect tracking run (sim == reference at the end of every tick)."""
    f = np.arange(1, steps + 1)
    R = dict(root_p=ref["root_p"][f].copy(), root_q=ref["root_q"][f].copy(), q=ref["q"][f].copy(), body=ref["body_p"][f].copy(), tilt=np.full(steps, 0.1), sat=np.full((steps, 29), sat),
             tau_peak=np.full((steps, 29), 0.5), guard_dev=np.zeros(steps), pen_a=np.zeros((steps, 4)), pen_b=np.zeros((steps, 4)), clr=np.full((steps, 4, 14), 0.05, np.float32),
             pxy=np.zeros((steps, 4, 14, 2), np.float32), clr50=np.full((steps, 14), 0.05, np.float32), pxy50=np.zeros((steps, 14, 2), np.float32))
    if pen_mm:
        R["pen_b"][150, 2] = pen_mm / 1000; R["pen_a"][150, 2] = pen_mm / 1000; R["clr"][150, 2, 3] = -pen_mm / 1000
    meta = dict(n=steps, steps=steps, T=steps + 1, fell_t=None, start_pose=np.concatenate([ref["root_p"][0], ref["root_q"][0]]), attrib=None, joint_names=[f"j{i}_ankle" if i < 2 else (f"j{i}_hip_roll" if i < 4 else f"j{i}") for i in range(29)])
    if fall_at:
        R["tilt"][fall_at:] = 1.2; meta.update(n=fall_at + 1, fell_t=(fall_at + 1) * 0.02)
    return R, meta


class TestMetrics(unittest.TestCase):
    def test_anchored_vs_global_are_different_numbers(self):
        ref = synth_ref(); f = np.arange(50, 251); st = np.concatenate([ref["root_p"][0], ref["root_q"][0]])
        same = U.fidelity(ref["body_p"][f], ref["root_p"][f], ref["root_q"][f], ref, f, st)
        self.assertLess(same["anch"].max(), 1e-9); self.assertLess(same["glob"].max(), 1e-9); self.assertLess(same["off"].max(), 1e-9)
        sh = np.array([0.10, 0.0, 0.0])      # the whole simulated trajectory drifted 10 cm in x AFTER the start
        d = U.fidelity(ref["body_p"][f] + sh, ref["root_p"][f] + sh, ref["root_q"][f], ref, f, st)
        self.assertLess(d["anch"].max(), 1e-9)                         # anchored MPJPE removes the XY offset ...
        self.assertAlmostEqual(float(d["glob"].mean()), 0.10, places=6)  # ... the global trajectory error does not
        self.assertAlmostEqual(float(d["off"].max()), 0.10, places=6)
        dz = U.fidelity(ref["body_p"][f] + np.array([0, 0, 0.02]), ref["root_p"][f] + np.array([0, 0, 0.02]), ref["root_q"][f], ref, f, st)
        self.assertAlmostEqual(float(dz["anch"].mean()), 0.02, places=6)   # root height is KEPT from the reference (a height offset is an error)
        self.assertLess(float(dz["anch_zfree"].max()), 1e-9)

    def test_start_alignment_is_rigid(self):
        ref = synth_ref(); f = np.arange(50, 251)
        a = 0.7; R = U.rz(a); off = np.array([3.0, -2.0, 0.0])        # a run whose world frame is rotated / shifted relative to the reference (non-reference start)
        body = (ref["body_p"] - ref["root_p"][0]) @ R.T + ref["root_p"][0] + off; root = (ref["root_p"] - ref["root_p"][0]) @ R.T + ref["root_p"][0] + off
        c, s = np.cos(a / 2), np.sin(a / 2); q = np.tile(np.array([c, 0, 0, s]), (len(f), 1))
        st = np.concatenate([root[0], [c, 0, 0, s]])
        r = U.fidelity(body[f], root[f], q, ref, f, st)
        self.assertLess(r["glob"].max(), 1e-9); self.assertLess(r["off"].max(), 1e-9); self.assertLess(r["anch"].max(), 1e-9)

    def test_slip_definition(self):
        N = 100; clr = np.zeros((N, 14)); pxy = np.zeros((N, 14, 2)); pxy[:, 0, 0] = np.arange(N) * 0.5 * 0.02   # one capsule point slides at 0.5 m/s while in contact
        v = U.slip_speeds(clr, pxy, 0.02)
        self.assertAlmostEqual(float(v[v > 0.1].mean()), 0.5, places=6)
        clr2 = clr.copy(); clr2[:, 0] = 0.02                           # lifted: not in contact -> excluded
        self.assertEqual(float((U.slip_speeds(clr2, pxy, 0.02) > 0.1).sum()), 0.0)
        pxy3 = pxy.copy(); pxy3[:, 0, 0] = np.arange(N) * 5.0 * 0.02   # 5 m/s: re-contact jump filter (< 3 m/s)
        self.assertEqual(float((U.slip_speeds(clr, pxy3, 0.02) > 0.1).sum()), 0.0)

    def test_run_metrics(self):
        ref = synth_ref(); rec0 = dict(cond="nominal", kind="env", start="ref", idx=0, seed=1)
        R, meta = synth_run(ref, pen_mm=7.5, sat=0.02)
        m = U.run_metrics(rec0, R, meta, ref)
        self.assertTrue(m["survived"] and m["completed_playback"] and m["valid_metrics"])
        self.assertLess(m["mpjpe_anchored_mm"], 1e-6); self.assertLess(m["mpjpe_global_mm"], 1e-6); self.assertLess(m["drift_end_m"], 1e-9)
        self.assertAlmostEqual(m["pen_clear_max_mm"], 7.5, places=6); self.assertAlmostEqual(m["pen_contact_max_mm"], 7.5, places=6); self.assertGreater(m["pen_gt5mm_frac"], 0)
        self.assertAlmostEqual(m["sat_frac_mean"], 0.02, places=9); self.assertEqual(m["slip50_mean_mps"], 0.0); self.assertEqual(m["guard_rewrite_share"], 0.0)
        Rf, mf = synth_run(ref, fall_at=120)                              # a fall: not survived, metrics not valid (excluded from fidelity aggregates)
        f = U.run_metrics(rec0, Rf, mf, ref)
        self.assertFalse(f["survived"]); self.assertFalse(f["completed_playback"]); self.assertFalse(f["valid_metrics"])
        Rt, mt = synth_run(ref); Rt["tilt"][100] = 0.62                     # no fall but tilt >= 0.6: admission success definition -> not survived
        self.assertFalse(U.run_metrics(rec0, Rt, mt, ref)["survived"])



class TestAggregationAndVerdict(unittest.TestCase):
    cfg = load_cfg("eval", "unified_v1")

    def runs(self, surv=1.0, pen=3.0, mp=40.0, slip=0.1, sat=0.01):
        out = []
        for c, spec in self.cfg["conditions"].items():
            for i in range(4):
                ok = i < round(surv * 4)
                r = {k: 1.0 for k in U.KEYS}; r.update(pen_clear_max_mm=pen, mpjpe_anchored_mm=mp, slip50_mean_mps=slip, sat_frac_mean=sat, max_tilt_rad=0.3)
                out.append(dict(r, cond=c, kind=spec["kind"], start="ref" if i % 2 else "real", idx=i, survived=ok, completed_playback=ok, valid_metrics=ok))
        return out

    def verdict(self, **kw):
        res = U.aggregate(self.runs(**kw), self.cfg["conditions"])
        return U.verdict(res["by_condition"], self.cfg["conditions"], self.cfg["thresholds"]), res

    def test_pass_and_each_gate_is_separate(self):
        v, _ = self.verdict()
        self.assertTrue(v["existing_gates_pass"] and v["penetration_guard_pass"] and v["proposed_pass"])
        v, _ = self.verdict(pen=9.0)           # penetration fails the penetration guard but NOT the survival gates
        self.assertTrue(v["existing_gates_pass"]); self.assertFalse(v["penetration_guard_pass"])
        v, _ = self.verdict(mp=120.0, slip=0.5, sat=0.3)   # proposed thresholds never touch the existing gates
        self.assertTrue(v["existing_gates_pass"]); self.assertFalse(v["proposed_pass"])
        v, _ = self.verdict(surv=0.5)
        self.assertFalse(v["existing_gates_pass"])
        self.assertTrue(all(c["status"] in ("existing", "existing-guard (not in admission)", "proposed") for c in v["checks"]))

    def test_render_and_groups(self):
        v, res = self.verdict()
        full = dict(dance="d", run="r", iteration=1, config="unified_v1", config_sha256="0" * 64, conditions=self.cfg["conditions"], runs=self.runs(), verdict=v, gpu_crosscheck=None, **res)
        md = U.render_md(full)
        self.assertIn("UNIFIED_EVAL", md); self.assertIn("仅报告", md); self.assertEqual(res["by_group"]["all"]["n"], 4 * len(self.cfg["conditions"]))
        self.assertEqual(res["by_group"]["envelope"]["n"] + res["by_group"]["stress"]["n"], res["by_group"]["all"]["n"])


class TestConfigAndJobs(unittest.TestCase):
    cfg = load_cfg("eval", "unified_v1")

    def test_config_shape(self):
        self.assertIn("nominal", self.cfg["conditions"])
        for c, spec in self.cfg["conditions"].items():
            self.assertLessEqual(set(spec), PARAM_KEYS, c); self.assertIn(spec["kind"], ("env", "stress"), c)
        for k, v in self.cfg["thresholds"].items():
            self.assertIn("source", v, k); self.assertTrue(v["source"].split(":")[0].split(" ")[0] in ("existing", "proposed", "report"), k)
        # existing thresholds are the numbers of the existing gates
        g = load_cfg("eval", "balance_first_v1")["sim2sim"]["gate"]
        self.assertEqual(self.cfg["thresholds"]["survival_nominal_min"]["value"], g["nominal_success_min"])
        self.assertEqual(self.cfg["thresholds"]["survival_each_env_min"]["value"], g["core_success_min"])
        self.assertEqual(self.cfg["thresholds"]["survival_mean_env_min"]["value"], g["mean_success_min"])

    def test_independent_of_the_admission_set(self):
        import eval_bench
        used = set(load_cfg("eval", "balance_first_v1")["sim2sim"]["conds"])      # the 15 conditions of the admission set (eval_bench.COND defines a few more that admission does not run)
        adm = {n: dict(delay=p.get("delay_substeps"), kp=p.get("kp_scale"), fric=p.get("friction"), push=(tuple(p["push"]["v"]), p["push"]["t"]) if p.get("push") else None, noise=p.get("noise"))
               for n, p in eval_bench.COND.items() if n in used and n != "nominal"}
        self.assertEqual(len(adm), 14)
        for c, s in self.cfg["conditions"].items():
            if c == "nominal":
                continue
            mine = dict(delay=s.get("delay_substeps"), kp=s.get("kp_scale"), fric=s.get("friction"), push=("u", tuple(s["push"])) if s.get("push") else None, noise=s.get("noise"))
            self.assertNotIn(mine, list(adm.values()), f"{c} duplicates an admission condition")
        st = self.cfg["starts"]
        self.assertNotEqual(st["init_pool_seed"], 0); self.assertGreater(st["seed_base"], 100)     # admission: pool seed 0, run seeds 0..23
        self.assertTrue({"mass", "effort", "floor_dz", "noise_q", "noise_quat"} <= {k for s in self.cfg["conditions"].values() for k in s})  # axes the admission set does not have

    def test_jobs_and_condition_selection(self):
        cs = U.expand_conditions(self.cfg, "envelope")
        self.assertTrue(cs and all(v["kind"] == "env" for v in cs.values()))
        jobs = U.make_jobs(self.cfg, cs, "a.onnx", "p.txt", "ref.npz", n_ref=2, n_real=3)
        self.assertEqual(len(jobs), len(cs) * 5); self.assertEqual(len({j["seed"] for j in jobs}), len(jobs))
        self.assertEqual({j["start"] for j in jobs}, {"ref", "real"})
        with self.assertRaises(KeyError):
            U.expand_conditions(self.cfg, "nominal,bogus")

    def test_cli_and_worker_wiring(self):
        from pmpipe import cli, oneclick
        a = cli.build_parser().parse_args(["validate", "kun", "--it", "4000", "--conds", "nominal", "--strict"])
        self.assertEqual((a.it, a.conds, a.strict, a.cfg), (4000, "nominal", True, "unified_v1"))
        self.assertTrue(oneclick.build_parser().parse_args(["run", "kun", "--no-validate"]).no_validate)
        import importlib.util
        spec = importlib.util.spec_from_file_location("unieval_worker", REPO / "pipeline/pmpipe/unieval_worker.py"); w = importlib.util.module_from_spec(spec); spec.loader.exec_module(w)
        self.assertTrue(callable(w.fresh_sim_model) and callable(w.simulate))   # the sim2real dependency lives in this one function


if __name__ == "__main__":
    unittest.main()

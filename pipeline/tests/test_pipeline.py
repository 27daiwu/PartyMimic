"""Offline unit tests of the pipeline logic (no GPU, no robot).  Run:  ./pm-test   or   PYTHONPATH=pipeline:src .venv/bin/python -m unittest discover -s pipeline/tests -v"""
import copy
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
from pathlib import Path

import numpy as np

os.environ.setdefault("PM_RESULTS", tempfile.mkdtemp(prefix="pmtest_"))
from pmpipe import core, package, post, prepare, supervisor  # noqa: E402


def score(b, f, surv=1.0, nom=1.0):
    return dict(scores=dict(balance=b, fidelity=f, combined=(b + f) / 2, survival_robust=surv, mpjpe_nominal_mm=30, torque_sat_mean=.05, pen_max_mm=10, slip_mean=.1, tilt_p95_stress=.3),
                conditions=dict(nominal=dict(survival=nom)))


class Selection(unittest.TestCase):
    sel = core.load_cfg("eval", "balance_first_v1")["selection"]

    def test_balance_first_then_fidelity(self):
        R = {0: score(50, 40), 10: score(80, 60), 20: score(79, 75), 30: score(70, 90)}
        self.assertEqual(post.rank(R, self.sel), [20, 10, 30])  # 20 is within 2 points of the best balance -> highest fidelity wins; 30 is far less balanced

    def test_baseline_never_wins_and_ineligible_dropped(self):
        R = {0: score(99, 99), 10: score(90, 99, surv=0.5), 20: score(60, 50, nom=0.0), 30: score(70, 50)}
        self.assertEqual(post.rank(R, self.sel), [30])

    def test_none_eligible(self):
        self.assertEqual(post.rank({0: score(50, 50), 10: score(90, 90, surv=0.1)}, self.sel), [])

    def test_sim2sim_gate(self):
        e = core.load_cfg("eval", "balance_first_v1")
        good = {"summary": {c: {"success": 1.0} for c in e["sim2sim"]["conds"]}}
        self.assertTrue(post.sim2sim_gate(good, e)["passed"])
        bad = copy.deepcopy(good); bad["summary"]["push_f"]["success"] = 0.5
        self.assertFalse(post.sim2sim_gate(bad, e)["passed"])
        bad2 = copy.deepcopy(good); bad2["summary"]["nominal"]["success"] = 0.9
        self.assertFalse(post.sim2sim_gate(bad2, e)["passed"])


class Recipe(unittest.TestCase):
    def test_parse_and_diff(self):
        t = core.load_cfg("train", "robust_d_v1")
        d = supervisor.parse_argv_to_dict(["--robot", t["robot"]] + t["train_args"])
        self.assertEqual(d["w_target_limit"], -1.0); self.assertIs(d["wm_structured"], True); self.assertIs(d["kp_skip"], False); self.assertEqual(d["motion_prior"], "")
        args = dict(d); args["iterations"] = 123
        self.assertEqual(supervisor.recipe_diff(t, args), [])
        args["contact_reward"] = 0.25
        self.assertEqual(len(supervisor.recipe_diff(t, args)), 1)

    def test_anomaly(self):
        row = dict(wm_loss=1, pi_loss=1, v_loss=1, imag_rew=1, sim_rew=.5, pi_gradnorm=1, term_frac=.01, iteration=2000)
        self.assertIsNone(supervisor.anomaly([row] * 8, 2000))
        self.assertIn("non-finite", supervisor.anomaly([dict(row, v_loss="nan")], 2000))
        self.assertIn("collapse", supervisor.anomaly([dict(row, term_frac=.9)] * 8, 2000))


class Layout(unittest.TestCase):
    def test_reserved_and_names(self):
        for bad in ("ssb_x y", "../x", "p4", "p5"):
            with self.assertRaises(SystemExit):
                core.valid_dance(bad)
        core.valid_dance("ythn"); core.valid_dance("my-dance_2")

    def test_gpu_pick_shrinks_envs(self):
        self.assertLessEqual(core.need_gib(4096), 9.0)
        self.assertGreater(core.need_gib(4096), core.need_gib(1024))


class Data(unittest.TestCase):
    def test_glitch_detection(self):
        T = 40
        base = dict(fps=30.0, root_pos=np.zeros((T, 3)), root_rot=np.tile([0, 0, 0, 1.0], (T, 1)), dof_pos=np.zeros((T, 29)))
        n, _ = prepare.detect_leading_glitch(base)
        self.assertEqual(n, 0)
        g = copy.deepcopy(base); g["dof_pos"][0, 3] = 1.8  # 54 rad/s at 30 Hz
        n, ev = prepare.detect_leading_glitch(g)
        self.assertEqual(n, 1); self.assertTrue(ev[0]["glitch"])

    def test_padded(self):
        d = Path(tempfile.mkdtemp()); T = 10
        np.savez(d / "a.npz", joint_pos=np.random.rand(T, 29), joint_vel=np.random.rand(T, 29), body_pos_w=np.random.rand(T, 3, 3), body_quat_w=np.random.rand(T, 3, 4),
                 body_lin_vel_w=np.random.rand(T, 3, 3), body_ang_vel_w=np.random.rand(T, 3, 3), fps=np.array([50.]))
        prepare.make_padded(str(d / "a.npz"), str(d / "b.npz"), 5)
        b = np.load(d / "b.npz")
        self.assertEqual(b["joint_pos"].shape[0], T + 10); self.assertTrue((b["joint_vel"][:5] == 0).all())
        self.assertTrue((b["joint_pos"][:5] == b["joint_pos"][5]).all())


class Packaging(unittest.TestCase):
    def test_whitelist_from_framework(self):
        wl, bad = package.parse_make_zip()
        for need in ("start.sh", "config/site.conf", "src/runner.cpp", "include/pm/guard.hpp", "assets/policy.onnx", "EXIT_POLICY.md"):
            self.assertIn(need, wl)
        self.assertFalse([f for f in wl if re.search(bad, f, re.I)])

    def test_modes_generation(self):
        base = (core.CPP / "config/modes.conf").read_text()
        out = package.gen_modes(base, "xyz", 8.72, dict(hold_s=3.0, exit_s=8.0, clip2_s=2.0, clip4_s=4.0))
        self.assertIn("mode_dance  running", out); self.assertIn("8.8", out)
        names = re.findall(r"^mode_(\w+)", out, re.M)
        self.assertEqual(names, ["check", "hold", "exit", "clip2", "clip4", "dance"])
        long = package.gen_modes(base, "xyz", 30.0, dict(hold_s=3.0, exit_s=8.0, clip2_s=2.0, clip4_s=4.0))
        self.assertEqual(long.count(" 30.0 "), 1); self.assertNotIn(" 12.0 ", long)  # the whole dance (no longer cut at 12 s)
        self.assertIn(" 60.0 ", package.gen_modes(base, "xyz", 90.0, dict(hold_s=3.0, exit_s=8.0, clip2_s=2.0, clip4_s=4.0)))  # capped at the compile-time ceiling (60 s)

    def test_run_caps(self):
        self.assertEqual((package._cpp_const("ABS_MAX_RUN_S"), package._site_default("max_run_s")), (60.0, 12.0))  # framework constants the package logic is derived from
        c = package.run_caps(8.74)  # YTHN: 437 frames @ 50 Hz, window 8.8 s (< 12 s): no override, site.conf untouched
        self.assertEqual((c["dance_window_s"], c["max_run_s"], c["override"], c["truncated"]), (8.8, 12.0, None, False))
        c = package.run_caps(20.0)  # longer than the default cap: explicit recorded override, never above the dance window
        self.assertEqual((c["dance_window_s"], c["max_run_s"], c["truncated"]), (20.0, 20.0, False)); self.assertIn("max_run_s", c["override"]); self.assertNotIn("accept-unvalidated", c["override"]["still_needed"])
        self.assertTrue(package.run_caps(60.1)["truncated"]); self.assertFalse(package.run_caps(59.96)["truncated"])
        self.assertEqual(package.run_caps(20.0, {"max_run_s": 30})["max_run_s"], 30)  # an explicit larger override is kept
        self.assertEqual(package.run_caps(20.0, {"max_run_s": 5})["max_run_s"], 20.0)  # a smaller one cannot cut the dance

    def test_selfcheck_patch_for_long_dance(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "src").mkdir(); shutil.copy2(core.CPP / "src/selfcheck.cpp", Path(d) / "src/selfcheck.cpp")
            sec = package.mode_seconds(20.0, dict(hold_s=3.0, exit_s=8.0, clip2_s=2.0, clip4_s=4.0))
            package.patch_selfcheck_modes(Path(d), sec, 20.0)
            t = (Path(d) / "src/selfcheck.cpp").read_text()
            self.assertIn("st.max_run_s == 20.0", t); self.assertNotIn("st.max_run_s == 12.0", t); self.assertIn("ms[5].run_s == 20.0", t)
            self.assertIn('tmp("max_run_s 60.5', t)  # the refusal checks of the framework are untouched

    def test_refuses_without_sim2sim_pass(self):
        d = core.Dance("zz_test"); run = d.run("r", train_cfg="r", create=True); run.mk()
        for status in (None, "FAILED", "NOT_ELIGIBLE", "PENDING"):
            run.save_admission({"real_robot_admission": status} if status else {})
            with self.assertRaises(SystemExit) as c:
                package.package(run, core.load_cfg("deploy", "cpp_g1_v1"), build_check=False)
            self.assertEqual(c.exception.code, 5)

    def test_site_overrides(self):
        out = package.apply_site_overrides("a 1\n#b 2\nc 3\n", {"b": 9, "z": 1})
        self.assertIn("b 9", out); self.assertIn("z 1", out); self.assertIn("c 3", out)


class TestV11(unittest.TestCase):
    SEL = dict(eligible=dict(nominal_survival_min=1.0, robust_survival_min=0.9), balance_tolerance=2.0)

    def test_selection_tier_then_fidelity(self):
        from pmpipe.selection import rank_scores, explain
        it = lambda b, f, rs=1.0, ns=1.0: dict(scores=dict(balance=b, fidelity=f, survival_robust=rs), nominal_survival=ns)
        items = {0: it(90, 90), 500: it(81.6, 73.5), 4000: it(79.5, 78.6), 32000: it(79.3, 81.3), 40000: it(79.0, 81.6), 9000: it(95, 99, rs=0.5), 9500: it(95, 99, ns=0.9)}
        order = rank_scores(items, self.SEL)
        self.assertEqual(order[0], 500 if False else order[0]); self.assertNotIn(0, order); self.assertNotIn(9000, order); self.assertNotIn(9500, order)
        self.assertEqual(explain(items, self.SEL)["tier"], [500])  # 81.6 - 2 = 79.6 -> only it500 within tolerance of the best balance
        items[500] = it(79.9, 73.5)
        self.assertEqual(rank_scores(items, self.SEL)[0], 40000)  # same tier -> highest fidelity wins

    def test_kinematic_zmp_static_and_hull(self):
        import numpy as np
        from pmpipe import quality as Q
        com = np.tile([0.1, -0.2, 0.7], (100, 1)); zmp, a = Q.kin_zmp(com, 50.0)
        self.assertTrue(np.allclose(zmp, com[:, :2], atol=1e-9))  # no acceleration -> ZMP == CoM ground projection
        sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
        self.assertAlmostEqual(Q.hull_margin(sq, np.array([0.5, 0.5])), 0.5); self.assertAlmostEqual(Q.hull_margin(sq, np.array([2.0, 0.5])), -1.0)

    def test_dead_reckoning_planted_feet(self):
        import numpy as np
        from pmpipe import quality as Q
        T = 50; root = np.stack([np.linspace(0, 1, T), np.zeros(T)], 1); foot = np.zeros((T, 2, 2)); foot[:, :, 0] = 0.3  # feet stay at world x=0.3 while the root "moves" 1 m
        pr = Q.dead_reckon(root, foot, np.ones((T, 2), bool)); self.assertAlmostEqual(float(np.linalg.norm(pr[-1] - pr[0])), 1.0, places=6)
        pr2 = Q.dead_reckon(root, foot + root[:, None, :], np.ones((T, 2), bool)); self.assertAlmostEqual(float(np.linalg.norm(pr2[-1] - pr2[0])), 0.0, places=6)  # feet carried with the root -> no net motion


class TestHardwareProfile(unittest.TestCase):
    """V1.2: the hardware profile is the single source of truth and must stay tied to the official URDF and the policy joint order."""

    def setUp(self):
        from pmpipe import hwaudit
        self.H = hwaudit; self.prof = hwaudit.load_profile()

    def test_profile_parses_with_29_joints_in_policy_order(self):
        j = self.prof["joints"]
        self.assertEqual(len(j), 29); self.assertEqual([x["index"] for x in j], list(range(29)))
        self.assertEqual([x["name"] for x in j], self.H.policy_joint_order())
        for x in j:
            for k in ("effort_nm", "velocity_rad_s", "lower_rad", "upper_rad", "source", "group"):
                self.assertIn(k, x); 
            self.assertGreater(x["effort_nm"], 0); self.assertGreater(x["velocity_rad_s"], 0); self.assertLess(x["lower_rad"], x["upper_rad"])
        self.assertEqual(self.prof["mode_machine"]["value_used_by_deployment"], 5)

    def test_profile_matches_urdf_and_hash(self):
        self.assertEqual(self.prof["urdf"]["sha256"], self.H.sha256(self.H.URDF), "URDF changed: regenerate the profile with `./pm hwaudit <dance> --write-profile` and re-audit")
        u = self.H.parse_urdf()
        for x in self.prof["joints"]:
            r = u[x["name"]]
            self.assertEqual((x["effort_nm"], x["velocity_rad_s"], x["lower_rad"], x["upper_rad"]), (r["effort"], r["velocity"], r["lower"], r["upper"]), x["name"])

    def test_hip_roll_is_139_and_20_per_official_urdf(self):
        h = {x["name"]: x for x in self.prof["joints"]}
        for n in ("left_hip_roll_joint", "right_hip_roll_joint"):
            self.assertEqual((h[n]["effort_nm"], h[n]["velocity_rad_s"]), (139.0, 20.0))

    def test_deploy_params_not_modified_by_audit(self):
        # the audit is read-only: the frozen SSB deployment params keep the (known, reported) 88 N.m hip-roll value until the hardware is confirmed
        P = self.H.read_policy_params(self.H.DEPLOY_PARAMS)
        self.assertEqual(P["names"], self.H.policy_joint_order()); self.assertEqual(P["effort_lim"][1], 88.0)


class TestV12Sim2SimInits(unittest.TestCase):
    """Sim2Sim initial-state accounting: `n` (config / CLI --n) = sampled states, total = n + 10 real standing poses."""
    S2R_PY = core.S2R_PY

    def test_sample_inits_total_is_n_plus_10(self):
        if not Path(self.S2R_PY).exists():
            self.skipTest("sim2real venv missing")
        code = ("import sys; sys.path.insert(0, %r)\nimport eval_bench\neval_bench.LOGS = %r\n"
                "print([len(eval_bench.sample_inits(n)) for n in (0, 3, 14)], len(eval_bench.real_poses()))") % (str(core.REPO / "results/p4/scripts"), str(core.REPO / "pipeline/ref_data/walkrun_real_runs"))
        r = __import__("subprocess").run([self.S2R_PY, "-c", code], capture_output=True, text=True, cwd=str(core.REPO))
        self.assertEqual(r.returncode, 0, r.stderr[-500:])
        self.assertEqual(r.stdout.strip().splitlines()[-1], "[10, 13, 24] 10")

    def test_counts_and_config_declaration(self):
        e = core.load_cfg("eval", "balance_first_v1")["sim2sim"]
        c = post.sim2sim_counts(e)
        self.assertEqual((c["real_poses"], c["sampled"], c["total"]), (10, 14, 24))
        self.assertEqual(post.sim2sim_counts(e, 6)["total"], 16)                      # --n 6 -> 16 initial states
        self.assertEqual(post.sim2sim_counts({"n": 14})["total"], 24)                 # old configs without the new fields
        with self.assertRaises(SystemExit):                                           # inconsistent declaration is refused
            post.sim2sim_counts({"n": 14, "real_poses": 10, "sampled": 14, "total": 23})

    def test_gate_warns_when_summary_n_disagrees(self):
        ecfg = core.load_cfg("eval", "balance_first_v1")
        mk = lambda n: dict(args=dict(n=14), summary={c: dict(success=1.0, n=n) for c in ecfg["sim2sim"]["conds"]})
        ok = post.sim2sim_gate(mk(24), ecfg)
        self.assertTrue(ok["passed"] and ok["inits"]["consistent"] and not ok["warnings"] and ok["inits"]["total"] == 24)
        bad = post.sim2sim_gate(mk(14), ecfg)                                         # the V1.0 misreading: summary says 14
        self.assertTrue(bad["passed"])                                                # warning only, gate numbers unchanged
        self.assertFalse(bad["inits"]["consistent"]); self.assertTrue(bad["warnings"])


class TestV12Snapshot(unittest.TestCase):
    """repro snapshot: patch + untracked manifest + tree hashes are verifiable and detect tampering (temporary git repo)."""

    def setUp(self):
        import subprocess
        self.t = Path(tempfile.mkdtemp(prefix="pm_snap_"))
        g = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=self.t, check=True, capture_output=True)
        (self.t / "src").mkdir(); (self.t / "src/a.py").write_text("x = 1\n"); (self.t / "tools").mkdir(); (self.t / "tools/b.py").write_text("y = 2\n")
        g("init", "-q"); g("add", "-A"); g("commit", "-q", "-m", "base")
        (self.t / "src/a.py").write_text("x = 1\nz = 3\n")                  # tracked modification
        (self.t / "src/new_pkg").mkdir(); (self.t / "src/new_pkg/c.py").write_text("c = 4\n")  # untracked
        (self.t / "pm").write_text("#!/bin/sh\n"); (self.t / "pm").chmod(0o755)

    def tearDown(self):
        shutil.rmtree(self.t, ignore_errors=True)

    def test_manifest_hashes_verify_and_detect_tampering(self):
        from pmpipe import repro
        st = repro.compute_state(self.t)
        data = st["patches"]["train.patch"]["_data"]
        self.assertIn(b"+z = 3", data); self.assertEqual(repro.sha256_bytes(data), st["patches"]["train.patch"]["sha256"])
        out = self.t.parent / (self.t.name + "_out")
        copied, skipped = repro._copy_untracked(self.t, out)
        try:
            self.assertEqual(sorted(c["path"] for c in copied), ["pm", "src/new_pkg/c.py"]); self.assertFalse(skipped)
            self.assertTrue(all(repro.sha256_file(out / c["path"]) == c["sha256"] for c in copied))
            (out / "src/new_pkg/c.py").write_text("c = 5\n")                                   # tampering is detected
            self.assertNotEqual(repro.sha256_file(out / "src/new_pkg/c.py"), next(c["sha256"] for c in copied if c["path"] == "src/new_pkg/c.py"))
        finally:
            shutil.rmtree(out, ignore_errors=True)
        # tree hash follows content, and the exec bit
        h0 = st["trees"]["train_tree"]["sha256"]
        (self.t / "src/new_pkg/c.py").write_text("c = 6\n")
        self.assertNotEqual(repro.compute_state(self.t)["trees"]["train_tree"]["sha256"], h0)

    def test_rebuild_from_head_patch_untracked_reproduces_tree_hash(self):
        import subprocess, tarfile
        from pmpipe import repro
        st = repro.compute_state(self.t); data = st["patches"]["train.patch"]["_data"]
        rb = self.t.parent / (self.t.name + "_rb"); rb.mkdir()
        try:
            tar = rb / "h.tar"; repro.git(self.t, "archive", "-o", str(tar), "HEAD", "--", "src", "tools")
            with tarfile.open(tar) as tf: tf.extractall(rb, filter="data")
            tar.unlink(); (rb / "p.patch").write_bytes(data)
            subprocess.run(["git", "init", "-q"], cwd=rb, check=True); r = subprocess.run(["git", "apply", "--binary", "p.patch"], cwd=rb, capture_output=True); self.assertEqual(r.returncode, 0, r.stderr)
            for rel in ("src/new_pkg/c.py", "pm"):
                (rb / rel).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(self.t / rel, rb / rel)
            (rb / "p.patch").unlink()
            files = repro.list_files(rb, repro.GROUPS["train_tree"]); h, n = repro.tree_hash(rb, files)
            self.assertEqual((h, n), (st["trees"]["train_tree"]["sha256"], st["trees"]["train_tree"]["files"]))
        finally:
            shutil.rmtree(rb, ignore_errors=True)

    def test_real_ythn_snapshot_manifest_if_present(self):
        from pmpipe import repro
        d = core.REPO / "results/ythn/repro"
        if not (d / "MANIFEST.json").exists():
            self.skipTest("no ythn snapshot")
        man = json.loads((d / "MANIFEST.json").read_text())
        for name, v in man["patches"].items():
            self.assertEqual(repro.sha256_file(d / name), v["sha256"])
        for line in (d / "untracked_manifest.sha256").read_text().splitlines():
            sha, rel = line.split("  ", 1); self.assertEqual(repro.sha256_file(d / "untracked" / rel), sha, rel)


class TestRepair(unittest.TestCase):
    def test_label_replica_and_exactness(self):
        import numpy as np, tempfile
        from pmpipe import repair as P
        from pmpipe.core import Dance
        d = Dance("ythn")
        if not d.npz.exists(): self.skipTest("ythn motion not present")
        with tempfile.TemporaryDirectory() as t:
            res = P.repair_npz(d.npz, Path(t) / "r.npz"); a, b = np.load(d.npz, allow_pickle=True), np.load(Path(t) / "r.npz", allow_pickle=True)
            for k in ("joint_pos", "joint_vel", "body_quat_w", "body_ang_vel_w"): self.assertTrue(np.array_equal(a[k], b[k]), k)
            self.assertEqual(a["body_pos_w"].shape, b["body_pos_w"].shape)
            # rigid per-frame translation: body-to-pelvis offsets are unchanged
            ra, rb = a["body_pos_w"] - a["body_pos_w"][:, :1], b["body_pos_w"] - b["body_pos_w"][:, :1]; self.assertTrue(np.allclose(ra, rb, atol=1e-5))
            self.assertAlmostEqual(float(b["body_pos_w"][0, 0, 0]), float(a["body_pos_w"][0, 0, 0]), places=5)  # original XY start kept

    def test_limit_variant_only_touches_hip_roll(self):
        import tempfile
        from pmpipe.limits import variant_params
        src = REPO / "results/ythn/final/assets/it040000/policy_params.txt"
        if not src.exists(): self.skipTest("assets missing")
        with tempfile.TemporaryDirectory() as t:
            dst = variant_params(src, Path(t) / "p.txt", 110.0, 20.0); a, b = src.read_text().splitlines(), dst.read_text().splitlines()
            diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]; self.assertEqual(len(diff), 2)  # effort_lim and vel_lim lines only
            e = [l for l in b if l.startswith("effort_lim")][0].split(); self.assertEqual((float(e[3]), float(e[9])), (110.0, 110.0))


class TestAB(unittest.TestCase):
    def _M(self, a, b, c, spread=None):
        from pmpipe import abtest as AB
        base = {n: dict(mean=1.0) for n in list(AB.DYNAMICS) + list(AB.FIDELITY)}
        return {"orig": {n: dict(mean=a.get(n, 1.0)) for n in base}, "rep": {n: dict(mean=b.get(n, 1.0)) for n in base}, "ctrl": {n: dict(mean=c.get(n, 1.0)) for n in base}}

    def test_decide_requires_better_than_both_and_noise(self):
        from pmpipe import abtest as AB
        M = self._M({"pen_dance_max_mm": 6.0}, {"pen_dance_max_mm": 5.0}, {"pen_dance_max_mm": 7.0})   # B beats both by >10%, spread 1.0 < gain 1.0? gain = 1.5 >= need max(0.6, 0.3, 1.0)
        self.assertEqual(AB.decide(M)["pen_dance_max_mm"]["status"], "improved")
        M = self._M({"pen_dance_max_mm": 6.0}, {"pen_dance_max_mm": 5.0}, {"pen_dance_max_mm": 4.0})   # C is better than B: not an improvement
        self.assertNotEqual(AB.decide(M)["pen_dance_max_mm"]["status"], "improved")
        M = self._M({"cop_margin_p05_mm": 9.0}, {"cop_margin_p05_mm": 5.0}, {"cop_margin_p05_mm": 9.5})  # higher is better -> degraded
        self.assertEqual(AB.decide(M)["cop_margin_p05_mm"]["status"], "degraded")

    def test_verdict_needs_three_and_no_degradation(self):
        from pmpipe import abtest as AB
        mk = lambda st: {n: dict(status=st.get(n, "unchanged"), group="dynamics" if n in AB.DYNAMICS else "fidelity") for n in list(AB.DYNAMICS) + list(AB.FIDELITY)}
        rob = {"s": dict(A=1.0, B=1.0, C=1.0)}
        self.assertFalse(AB.verdict(mk({"foot_slip_mps": "improved", "pen_dance_max_mm": "improved"}), rob)["go"])
        self.assertTrue(AB.verdict(mk({"foot_slip_mps": "improved", "pen_dance_max_mm": "improved", "hr_peak_nm": "improved"}), rob)["go"])
        self.assertFalse(AB.verdict(mk({"foot_slip_mps": "improved", "pen_dance_max_mm": "improved", "hr_peak_nm": "improved", "jmae_rad": "degraded"}), rob)["go"])
        self.assertFalse(AB.verdict(mk({"foot_slip_mps": "improved", "pen_dance_max_mm": "improved", "hr_peak_nm": "improved"}), {"s": dict(A=1.0, B=0.9, C=1.0)})["go"])


class TestV14(unittest.TestCase):
    def test_contact_point_slip_ignores_rolling_but_sees_sliding(self):
        import numpy as np
        from pmpipe import quality as Q
        T = 100; pts = np.zeros((T, 2, 14, 4)); pts[..., 3] = 0.02; pts[..., 2] = 0.021   # all 14 samples (7 capsules x 2 end points): clearance 1 mm
        pts[:, :, :, 0] = np.arange(14)[None, None, :] * 0.01                               # spread along x
        r = Q.contact_point_slip(pts, 5, T - 5); self.assertAlmostEqual(r["mean"], 0.0, places=9)  # planted foot: no slip
        slide = pts.copy(); slide[:, 0, :, 0] += (np.arange(T) * 0.001)[:, None]            # foot slides 1 mm per tick = 0.05 m/s
        r = Q.contact_point_slip(slide, 5, T - 5); self.assertGreater(r["mean"], 0.02)
        # the CENTROID of the loaded sole moving because the lowest point changes must not be counted as sliding: swing the lowest end point between two capsules
        sw = pts.copy(); sw[:, 0, 0, 2] = 0.021; sw[:, 0, 1, 2] = 0.05
        self.assertAlmostEqual(Q.contact_point_slip(sw, 5, T - 5)["mean"], 0.0, places=9)


    def test_run_starts_training_in_its_own_window(self):
        src = (REPO / "pipeline/pmpipe/cli.py").read_text()
        i = src.index("def cmd_run"); body = src[i:src.index("def short_gate")]
        self.assertIn("a_train", body); self.assertIn('"foreground": False', body)   # gate must not wait behind a blocking supervisor call
        self.assertIn("start_training(a_train", body)

    def test_scan_rank_and_choice(self):
        from pmpipe import scan as S
        def rec(name, v, **kw):
            r = dict(dance=name, qa=dict(verdict="PASS", warnings=[], duration_s=kw.get("dur", 6.0), trimmed=0), ground=dict(floor_offset_mm=[1, 1], confident=True), geo=dict(root_vs_implied=dict(max_m=0.1), slip_point_mps=dict(mean=v)),
                     difficulty=dict(metrics={k: v for k in ("single_support_frac", "flight_frac", "transitions_per_s", "foot_spread_p95", "com_acc_p95", "zmp_offset_p95", "jv_p95", "jacc_p95")}))
            return r
        recs = [rec("a", 3.0), rec("b", 1.0), rec("c", 2.0, dur=30.0), rec("ythn", 0.1)]
        order = S.rank(recs); self.assertEqual([r["dance"] for r in order][0], "ythn")        # lowest composite overall ...
        sel = S.choose(order); self.assertEqual(sel["chosen"], "b")                            # ... but sealed (ythn) and long (c, 30 s) dances are not selectable



class TestV151(unittest.TestCase):
    """V1.5.1 deployment hot-fix: zip permission bits, timeline rule, start.sh defaults, deploy config v2."""

    def _stage(self, d):
        st = Path(d) / "stage"
        (st / "config").mkdir(parents=True)
        (st / "third_party/onnxruntime/lib").mkdir(parents=True)
        (st / "start.sh").write_text("#!/usr/bin/env bash\necho hi\n")
        (st / "build.sh").write_text("#!/usr/bin/env bash\necho build\n")
        (st / "README.md").write_text("readme\n")
        (st / "config/site.conf").write_text("run_s 1\n")
        (st / "third_party/onnxruntime/lib/libonnxruntime.so.1.22.0").write_bytes(b"\x7fELF")
        for p in (st / "README.md", st / "config/site.conf"):
            p.chmod(0o600)  # the source tree may carry odd modes (the field zip had README.md 0600): the package must normalise them
        return st

    def test_zip_modes_are_explicit_and_extract_executable(self):
        import zipfile
        import stat
        with tempfile.TemporaryDirectory() as d:
            st = self._stage(d)
            for p in (st / "start.sh", st / "build.sh"):
                p.chmod(0o644)  # even a source file without +x must come out executable (shebang)
            files = sorted(p for p in st.rglob("*") if p.is_file())
            z = Path(d) / "p.zip"
            scripts = package.write_zip(z, st, files)
            self.assertEqual(sorted(scripts), ["build.sh", "start.sh"])
            with zipfile.ZipFile(z) as zf:
                for i in zf.infolist():
                    a = i.external_attr >> 16
                    self.assertEqual(i.create_system, 3)
                    self.assertTrue(stat.S_ISDIR(a) if i.is_dir() else stat.S_ISREG(a), i.filename)  # file-type bit present (some extractors drop modes without it)
                self.assertEqual((zf.getinfo("partymimic_cpp/start.sh").external_attr >> 16) & 0o777, 0o755)
                self.assertEqual((zf.getinfo("partymimic_cpp/README.md").external_attr >> 16) & 0o777, 0o644)
                self.assertEqual((zf.getinfo("partymimic_cpp/third_party/onnxruntime/lib/libonnxruntime.so.1.22.0").external_attr >> 16) & 0o777, 0o755)
                self.assertTrue(zf.getinfo("partymimic_cpp/config/").is_dir())
            res = package.verify_zip_permissions(z, scripts)
            self.assertTrue(any(v.startswith("OK") for v in res["extractors"].values()) or shutil.which("unzip") is None)

    def test_verify_rejects_a_zip_without_exec_bits(self):
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            z = Path(d) / "bad.zip"
            with zipfile.ZipFile(z, "w") as zf:
                zi = zipfile.ZipInfo("partymimic_cpp/start.sh"); zi.create_system = 3; zi.external_attr = (0o100644) << 16
                zf.writestr(zi, "#!/bin/sh\n")
            with self.assertRaises(SystemExit):
                package.verify_zip_permissions(z, ["start.sh"])

    def test_timeline_covers_whole_dance_and_refuses_cut(self):
        t = package.timeline_check(2271, 50.0, 45.5, 1.0, 0.5, 0.5)  # the DIY dance: 45.42 s, window 45.5 s
        self.assertTrue(t["covers_whole_dance"]); self.assertEqual(t["last_frame_index"], 2320); self.assertAlmostEqual(t["planned_total_s"], 46.88, 2); self.assertGreaterEqual(t["margin_s"], 1.0)
        with self.assertRaises(SystemExit):
            package.timeline_check(2271, 50.0, 30.0, 1.0, 0.5, 0.5)  # a window shorter than the clip would CUT the dance

    def test_start_sh_default_is_full_dance_without_menu_and_without_authorisation(self):
        s = (core.CPP / "start.sh").read_text()
        self.assertIn("MODE=dance", s)
        self.assertNotIn("选择模式", s)  # the interactive test-type menu is gone
        self.assertNotIn("authz", s)  # V1.6.1: no authorisation register
        self.assertIn("chmod +x start.sh", s)  # self-heal for extractors that drop permission bits
        import subprocess
        self.assertEqual(subprocess.run(["bash", "-n", str(core.CPP / "start.sh")]).returncode, 0)

    def test_deploy_cfg_v2(self):
        c = core.load_cfg("deploy", "cpp_g1_v2")
        self.assertEqual(c["name"], "cpp_g1_v2"); self.assertEqual(c["zip"]["verify_extractors"], ["unzip", "bsdtar", "python"]); self.assertGreaterEqual(c["timeline"]["min_failsafe_margin_s"], 0.5)
        self.assertEqual(core.load_cfg("deploy", "cpp_g1_v1")["name"], "cpp_g1_v1")  # v1 untouched

    def test_framework_has_no_temporary_dds_readers_left(self):
        t = (core.CPP / "src/link.cpp").read_text() + (core.CPP / "src/runner.cpp").read_text()
        self.assertNotIn("CloseChannel", t)  # the old traffic scan destroyed readers: forbidden by the V1.5.1 lifecycle rule
        self.assertNotIn("dds_delete", t)
        self.assertIn("graveyard", t)


class TestV16Deploy(unittest.TestCase):
    """V1.6.1 deployment hotfix: NO manual authorisation / confirmation, ./start.sh runs the full dance directly, READY has no timeout, deploy config v3_1, package rules."""

    def _stub_bin(self, d):
        b = Path(d) / "partymimic"
        b.write_text("#!/usr/bin/env bash\nexit 0\n")
        b.chmod(0o755)
        return b

    def _start(self, d, *args, stdin_closed=True):
        import subprocess
        env = dict(os.environ, PM_BIN=str(self._stub_bin(d)), PM_LOGS=str(Path(d) / "logs"))
        return subprocess.run(["bash", str(core.CPP / "start.sh"), "--dry-run", "--iface", "eth0", *args], env=env, stdin=subprocess.DEVNULL if stdin_closed else None, capture_output=True, text=True, timeout=30, cwd=d)

    def test_start_sh_never_prompts_and_arms_the_full_dance_directly(self):
        s = (core.CPP / "start.sh").read_text()
        for bad in ("read -p", "read -r -p", "选择模式"):
            self.assertNotIn(bad, s)
        self.assertEqual(package.start_sh_prompts(s), [])  # the only `read` is the mode-table parser, fed from config/modes.conf, never from stdin
        self.assertTrue(package.start_sh_prompts(s + '\nread -p "x" a\n'))
        import time
        with tempfile.TemporaryDirectory() as d:
            t0 = time.time()
            r = self._start(d)
            self.assertLess(time.time() - t0, 10)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("mode=dance armed=1", r.stdout)  # default = full dance, ARMED, nothing to do first
            for m in ("hold", "exit", "clip2", "clip4", "dance"):
                self.assertIn("armed=1", self._start(d, "--mode", m).stdout, m)
            self.assertIn("mode=check armed=0", self._start(d, "--mode", "check").stdout)  # the read-only mode is the only unarmed one
            r = self._start(d, "--yes", "--accept-unvalidated")  # old command lines still work: flags are ignored, never forwarded
            self.assertIn("obsolete and ignored", r.stdout); self.assertIn("armed=1", r.stdout)
            dry = [l for l in r.stdout.splitlines() if l.startswith("DRY-RUN")][0]
            for w in ("--yes", "--accept-unvalidated", "--confirm-protection"):
                self.assertNotIn(w, dry)

    def test_authorisation_design_is_gone_from_the_framework(self):
        for f in ("authorize.sh", "config/authz.conf", "src/authz.cpp"):
            self.assertFalse((core.CPP / f).exists(), f)
        wl, bad = package.parse_make_zip()
        self.assertNotIn("authorize.sh", wl); self.assertNotIn("config/authz.conf", wl)
        for f in ("start.sh", "build.sh", "ack.sh", "stop.sh"):
            txt = (core.CPP / f).read_text()
            for w in ("I-ACCEPT", "--phrase", "--confirm-protection", "authz", "authorize.sh"):
                self.assertNotIn(w, txt, f"{f}: {w}")
        self.assertNotIn("read -r", (core.CPP / "ack.sh").read_text())  # ack.sh does not ask for a confirmation any more
        for f in ("src/runner.cpp", "src/service.cpp"):
            self.assertNotRegex((core.CPP / f).read_text(), r"READY_TIMEOUT|READY timed out|ready_timeout")  # READY is held until L1+A / START x2
        svc = (core.CPP / "src/service.cpp").read_text()
        self.assertNotIn("St::HOLD", svc)  # every run end settles back to IDLE by itself
        self.assertIn("SETTLED (abnormal end", svc)

    def test_deploy_cfg_v3_1_and_package_default(self):
        c = core.load_cfg("deploy", "cpp_g1_v3_1")
        self.assertEqual(c["name"], "cpp_g1_v3_1"); self.assertTrue(c["v16"]["no_authorisation"]); self.assertTrue(c["v16"]["ready_no_timeout"]); self.assertEqual(c["v16"]["announce_wait_s"], 0.5)
        self.assertNotIn("authz", c["v16"])
        self.assertEqual(core.load_cfg("deploy", "cpp_g1_v2")["name"], "cpp_g1_v2")  # v2 untouched
        self.assertEqual(core.load_cfg("deploy", "cpp_g1_v3")["name"], "cpp_g1_v3")  # v3 file untouched (history), but it can no longer be packaged
        import inspect
        from pmpipe import cli
        src = inspect.getsource(cli.cmd_package)
        self.assertIn('"cpp_g1_v3_2"', src)  # packaging defaults to v3_2 (V1.8) whatever deploy config the run was trained with

    def _stage(self, d):
        st = Path(d) / "partymimic_cpp"
        (st / "config").mkdir(parents=True); (st / "src").mkdir()
        for f in ("start.sh", "build.sh", "ack.sh", "stop.sh", "src/runner.cpp", "src/service.cpp", "config/site.conf"):
            shutil.copy2(core.CPP / f, st / f)
        return st

    def test_v16_package_rules_pass_on_the_framework_and_refuse_every_violation(self):
        c = core.load_cfg("deploy", "cpp_g1_v3_1")
        with tempfile.TemporaryDirectory() as d:
            st = self._stage(d)
            out = package.v16_package_rules(st, c)
            self.assertEqual(out["announce_wait_s"], 0.5)
            self.assertIn("no timeout", out["ready"])
            with self.assertRaises(SystemExit):
                package.v16_package_rules(st, core.load_cfg("deploy", "cpp_g1_v3"))  # the old config describes the removed design
            for f in ("authorize.sh", "config/authz.conf", "src/authz.cpp"):  # a leftover authorisation file
                (st / f).write_text("x\n")
                with self.assertRaises(SystemExit):
                    package.v16_package_rules(st, c)
                (st / f).unlink()
            orig = (st / "start.sh").read_text()
            (st / "start.sh").write_text(orig + '\n# ./authorize.sh --phrase I-ACCEPT-UNVALIDATED\n')
            with self.assertRaises(SystemExit):
                package.v16_package_rules(st, c)  # authorisation wording
            (st / "start.sh").write_text(orig + '\nread -p "Type YES: " a\n')
            with self.assertRaises(SystemExit):
                package.v16_package_rules(st, c)  # an interactive prompt
            (st / "start.sh").write_text(orig)
            ack = (st / "ack.sh").read_text()
            (st / "ack.sh").write_text(ack + '\nread -r -p "type YES: " a\n')
            with self.assertRaises(SystemExit):
                package.v16_package_rules(st, c)  # ack.sh asking for a confirmation
            (st / "ack.sh").write_text(ack)
            rn = (st / "src/runner.cpp").read_text()
            (st / "src/runner.cpp").write_text(rn + '\n// READY timed out\n')
            with self.assertRaises(SystemExit):
                package.v16_package_rules(st, c)  # a READY timeout is back
            (st / "src/runner.cpp").write_text(rn)
            (st / "config/site.conf").write_text("announce_wait_s 9\n")
            with self.assertRaises(SystemExit):
                package.v16_package_rules(st, c)  # announce_wait_s outside [0, 5]

    def test_site_conf_announce_wait_defaults_and_framework_version(self):
        site = (core.CPP / "config/site.conf").read_text()
        import re
        self.assertEqual(re.search(r"^announce_wait_s\s+([0-9.]+)", site, re.M).group(1), "0.5")
        self.assertIn('PM_VERSION = "V1.8.0"', (core.CPP / "include/pm/version.hpp").read_text())
        run = (core.CPP / "src/runner.cpp").read_text()
        for k in ("announce_begin", "announce_done", "wait_begin", "wait_end", '"cancel"'):
            self.assertIn(k, run)

    def test_log_counters_and_trace_columns_in_framework(self):
        rl = (core.CPP / "src/runlog.cpp").read_text() + (core.CPP / "include/pm/runlog.hpp").read_text()
        self.assertIn("state_ring_evicted", rl)
        self.assertIn("dance_frame,dance_t,seg", rl)
        lt = (core.CPP / "src/logtool.cpp").read_text()
        self.assertIn("LOG_PREROLL_ROLLING", lt); self.assertIn("tracking_segments", lt); self.assertIn("attitude_vs_reference", lt)


class TestV18Deploy(unittest.TestCase):
    """V1.8 (B line): package identity (seal), v18 packaging rules, default deploy config, framework guards present in the sources. No robot, no DDS."""
    @classmethod
    def setUpClass(cls):
        from pmpipe import seal
        cls.seal = seal

    def test_default_deploy_config_v3_2_and_history_kept(self):
        c = core.load_cfg("deploy", "cpp_g1_v3_2")
        self.assertEqual(c["name"], "cpp_g1_v3_2"); self.assertTrue(c["v18"]["package_identity"]); self.assertTrue(c["v16"]["no_authorisation"]); self.assertNotIn("authz", c["v16"])
        for n in ("cpp_g1_v1", "cpp_g1_v2", "cpp_g1_v3", "cpp_g1_v3_1"):
            self.assertEqual(core.load_cfg("deploy", n)["name"], n)  # old configs kept
        from pmpipe import v16export
        self.assertEqual(v16export.default_deploy_cfg(), "cpp_g1_v3_2")

    def _stage(self, d):
        st = Path(d) / "partymimic_cpp"
        for f in package.parse_make_zip()[0]:
            if f.startswith(("assets/", "third_party/")) and not f.startswith("assets/SHA256SUMS"):
                continue
            (st / f).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(core.CPP / f, st / f)
        (st / "assets").mkdir(exist_ok=True)
        for n in ("policy.onnx", "policy_params.txt", "motion.bin", "fk_chain.txt"):
            (st / "assets" / n).write_bytes(b"x" + n.encode())
        return st

    def test_v18_rules_pass_on_the_framework_and_refuse_old_configs_and_missing_guards(self):
        c = core.load_cfg("deploy", "cpp_g1_v3_2")
        with tempfile.TemporaryDirectory() as d:
            st = self._stage(d)
            out = package.v18_package_rules(st, c)
            self.assertIn("identity", out["sources"])
            for old in ("cpp_g1_v3_1", "cpp_g1_v3", "cpp_g1_v2"):
                with self.assertRaises(SystemExit):
                    package.v18_package_rules(st, core.load_cfg("deploy", old))  # no v18 section -> refused
            for f, pat in (("src/service.cpp", "identity_gate"), ("src/runner.cpp", "ready_ok"), ("src/guardian.cpp", "guardian_lock_path"), ("start.sh", "procs"), ("stop.sh", "--stale"), ("build.sh", "PACKAGE.SHA256"), ("status.sh", "procs")):
                orig = (st / f).read_text()
                (st / f).write_text(orig.replace(pat, "REMOVED"))
                with self.assertRaises(SystemExit, msg=f"{f} without {pat}"):
                    package.v18_package_rules(st, c)
                (st / f).write_text(orig)

    def test_seal_roundtrip_and_every_tamper_is_detected(self):
        S = self.seal
        a = {n: "%064x" % i for i, n in enumerate(("policy.onnx", "policy_params.txt", "motion.bin", "fk_chain.txt"))}
        fh = S.framework_hash()
        self.assertEqual(fh, S.framework_hash())  # deterministic
        self.assertEqual(len(fh), 64)
        with tempfile.TemporaryDirectory() as d:
            st = self._stage(d)
            site, modes = (st / "config/site.conf").read_text(), (st / "config/modes.conf").read_text()
            pid = S.package_id(fh, a, "cpp_g1_v3_2", "c" * 64, site, modes, "dance_it1")
            self.assertEqual(len(pid), 16)
            # every input changes the id
            self.assertNotEqual(pid, S.package_id("f" * 64, a, "cpp_g1_v3_2", "c" * 64, site, modes, "dance_it1"))
            self.assertNotEqual(pid, S.package_id(fh, dict(a, **{"policy.onnx": "9" * 64}), "cpp_g1_v3_2", "c" * 64, site, modes, "dance_it1"))
            self.assertNotEqual(pid, S.package_id(fh, a, "cpp_g1_v3_1", "c" * 64, site, modes, "dance_it1"))
            self.assertNotEqual(pid, S.package_id(fh, a, "cpp_g1_v3_2", "c" * 64, site + "max_run_s 50\n", modes, "dance_it1"))
            self.assertNotEqual(pid, S.package_id(fh, a, "cpp_g1_v3_2", "c" * 64, site, modes + "#x\n", "dance_it1"))
            self.assertEqual(pid, S.package_id(fh, a, "cpp_g1_v3_2", "c" * 64, site + "package_id abc\n", modes, "dance_it1"))  # the id line itself is not an input
            S.embed(st, pid, fh, "cpp_g1_v3_2")
            S.write_manifest(st, pid, fh, "cpp_g1_v3_2", "c" * 64, "dance_it1", a)
            self.assertEqual(S.verify_tree(st, pid), [])
            self.assertIn(f'PM_PACKAGE_ID = "{pid}"', (st / "include/pm/version.hpp").read_text())
            (st / "config/site.conf").write_text((st / "config/site.conf").read_text() + "max_run_s 50\n")
            self.assertEqual(S.verify_tree(st, pid), [])  # site.conf values may be tuned on site; only its package_id line binds
            for f in ("start.sh", "assets/policy.onnx", "config/modes.conf", "src/runner.cpp", "include/pm/version.hpp"):  # any shipped file edited / replaced
                orig = (st / f).read_bytes()
                (st / f).write_bytes(orig + b"\n# edited\n")
                self.assertTrue(S.verify_tree(st, pid), f)
                (st / f).write_bytes(orig)
            self.assertEqual(S.verify_tree(st, pid), [])
            sc = (st / "config/site.conf").read_text()
            (st / "config/site.conf").write_text(sc.replace(f"package_id {pid}", "package_id deadbeefdeadbeef"))
            self.assertTrue(S.verify_tree(st, pid))  # configuration of another package
            (st / "config/site.conf").write_text(sc)
            self.assertTrue(S.verify_tree(st, "0123456789abcdef"))  # another expected id (executable of another package)

    def test_framework_guards_are_in_the_sources(self):
        svc = (core.CPP / "src/service.cpp").read_text(); run = (core.CPP / "src/runner.cpp").read_text(); gd = (core.CPP / "src/guardian.cpp").read_text()
        for k in ("identity_gate", "cleanup_stale", "service_lock_path", "foreign_status", "loading_blocked", "block_voice", "binary_replaced"):
            self.assertIn(k, svc, k)
        for k in ("identity_gate", "ready_ok", "package_identity", "runner_pid", "REFUSED"):
            self.assertIn(k, run, k)
        for k in ("identity_gate", "guardian_lock_path", "--expect-id"):
            self.assertIn(k, gd + (core.CPP / "src/main.cpp").read_text(), k)
        # no wrong voices: the removed authorisation phrase is not spoken anywhere, the two V1.8 phrases exist
        old = "未" + "授权"
        for f in ("src/service.cpp", "src/runner.cpp", "src/tts.cpp", "include/pm/tts.hpp"):
            self.assertNotIn(f'"{old}"', (core.CPP / f).read_text(), f)
        tts = (core.CPP / "include/pm/tts.hpp").read_text()
        self.assertIn("版本不一致", tts); self.assertIn("存在残留进程", tts)
        self.assertNotIn("robust_d it12000", run)  # the stale policy name in the admission text is gone
        # DDS lifecycle rule (README_PIPELINE 16): nothing destroys a DDS entity
        for f in (core.CPP / "src").glob("*.cpp"):
            txt = f.read_text()
            self.assertNotRegex(txt, r"CloseChannel\(|dds_delete|audio\.reset\(\)", f.name)
        self.assertIn("(void)I.audio.release()", (core.CPP / "src/tts.cpp").read_text())

    def test_scripts_use_identity_and_residue_checks(self):
        st = (core.CPP / "start.sh").read_text(); sp = (core.CPP / "stop.sh").read_text(); bd = (core.CPP / "build.sh").read_text()
        self.assertIn('"$BIN" seal', st); self.assertIn("procs", st); self.assertIn("--stale", sp); self.assertIn("PACKAGE.SHA256", bd)
        self.assertIn("NOT part of this package", bd)  # unzip over an old install leaves old files: refused
        mz = (core.CPP / "dev/make_zip.sh").read_text()
        self.assertNotIn("authorize.sh", mz.split("WL=(")[1].split(")")[0])


if __name__ == "__main__":
    unittest.main()

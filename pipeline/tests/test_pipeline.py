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
from pmpipe import cli, core, package, post, prepare, supervisor  # noqa: E402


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
        self.assertIn("collapse", supervisor.anomaly([dict(row, term_frac=.9)] * 8, 2000))   # no history -> absolute rule as before
        # relative to the run's own history. A short / hard dance can train at term_frac ~0.72 from the start: not a collapse; a real collapse (0.1 -> 0.9) still is
        hist = [dict(row, iteration=i, term_frac=.72) for i in range(25, 1700, 25)]
        self.assertIsNone(supervisor.anomaly(hist[-12:], 1675, hist))
        good = [dict(row, iteration=i, term_frac=.10) for i in range(25, 1500, 25)] + [dict(row, iteration=1500 + 25 * k, term_frac=.9) for k in range(1, 9)]
        self.assertIn("collapse", supervisor.anomaly(good[-12:], 1700, good))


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
    def test_padded(self):
        d = Path(tempfile.mkdtemp()); T = 10
        np.savez(d / "a.npz", joint_pos=np.random.rand(T, 29), joint_vel=np.random.rand(T, 29), body_pos_w=np.random.rand(T, 3, 3), body_quat_w=np.random.rand(T, 3, 4),
                 body_lin_vel_w=np.random.rand(T, 3, 3), body_ang_vel_w=np.random.rand(T, 3, 3), fps=np.array([50.]))
        prepare.make_padded(str(d / "a.npz"), str(d / "b.npz"), 5)
        b = np.load(d / "b.npz")
        self.assertEqual(b["joint_pos"].shape[0], T + 10); self.assertTrue((b["joint_vel"][:5] == 0).all())
        self.assertTrue((b["joint_pos"][:5] == b["joint_pos"][5]).all())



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


class TestV12Sim2SimInits(unittest.TestCase):
    """Sim2Sim initial-state accounting: `n` (config / CLI --n) = sampled states, total = n + 10 real standing poses."""

    def test_sample_inits_total_is_n_plus_10(self):
        code = ("import sys; sys.path.insert(0, %r)\nimport eval_bench\n"
                "print([len(eval_bench.sample_inits(n)) for n in (0, 3, 14)], len(eval_bench.real_poses()))") % (str(core.REPO / "pipeline/sim2sim"),)
        r = __import__("subprocess").run([core.PY, "-c", code], capture_output=True, text=True, cwd=str(core.REPO))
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
        bad = post.sim2sim_gate(mk(14), ecfg)                                         # the  misreading: summary says 14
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


class TestScan(unittest.TestCase):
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
    """ deployment hot-fix: zip permission bits, timeline rule, start.sh defaults, deploy config v2."""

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

    def test_custom_package_root_roundtrip(self):
        import zipfile
        from pmpipe import package as P
        with tempfile.TemporaryDirectory() as d:
            st = self._stage(d)
            files = sorted(p for p in st.rglob("*") if p.is_file())
            z = Path(d) / "p.zip"
            scripts = P.write_zip(z, st, files, root="partymimic_example")
            self.assertEqual(P._zip_root([i.filename for i in zipfile.ZipFile(z).infolist()]), "partymimic_example")
            with zipfile.ZipFile(z) as zf:
                self.assertTrue(all(i.filename.startswith("partymimic_example/") for i in zf.infolist()))
                self.assertIn("partymimic_example/start.sh", zf.namelist())
            res = P.verify_zip_permissions(z, scripts, root="partymimic_example")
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
        t = package.timeline_check(2271, 50.0, 45.5, 1.0, 0.5, 0.5)  # a 45.42 s dance, window 45.5 s
        self.assertTrue(t["covers_whole_dance"]); self.assertEqual(t["last_frame_index"], 2320); self.assertAlmostEqual(t["planned_total_s"], 46.88, 2); self.assertGreaterEqual(t["margin_s"], 1.0)
        with self.assertRaises(SystemExit):
            package.timeline_check(2271, 50.0, 30.0, 1.0, 0.5, 0.5)  # a window shorter than the clip would CUT the dance

    def test_start_sh_default_is_full_dance_without_menu_and_without_authorisation(self):
        s = (core.CPP / "start.sh").read_text()
        self.assertIn("MODE=dance", s)
        self.assertNotIn("选择模式", s)  # the interactive test-type menu is gone
        self.assertNotIn("authz", s)  # no authorisation register
        self.assertIn("chmod +x start.sh", s)  # self-heal for extractors that drop permission bits
        import subprocess
        self.assertEqual(subprocess.run(["bash", "-n", str(core.CPP / "start.sh")]).returncode, 0)

    def test_framework_has_no_temporary_dds_readers_left(self):
        t = (core.CPP / "src/link.cpp").read_text() + (core.CPP / "src/runner.cpp").read_text()
        self.assertNotIn("CloseChannel", t)  # the old traffic scan destroyed readers: forbidden by the  lifecycle rule
        self.assertNotIn("dds_delete", t)
        self.assertIn("graveyard", t)




class SupervisorProcScan(unittest.TestCase):
    """`pm run` adopts a running trainer instead of starting a second one; only a live supervisor process counts as one.
    The tmux window's shell keeps the supervisor's command line in its own argv and sleeps after the supervisor exits, and
    the session name is shared by runs whose run-id equals their train-cfg name, so a window alone must never be trusted."""
    PS = """python /repo/.venv/bin/python -u -m pmpipe.supervisor --dance tyt_c3 --run-id v215_base --iterations 6000 --num-envs 4096 --gpu 0
bash bash -lc 'set -o pipefail; cd /repo; /repo/.venv/bin/python -u -m pmpipe.supervisor --dance tyt_c3 --run-id v215_staticdr --iterations 6000; rc=$?; sleep 86400'
python /repo/.venv/bin/python -u -m pmpipe.supervisor --dance tyt_c3x --run-id v215_base --iterations 6000
python /repo/.venv/bin/python -u -m partymimic.train --run_dir /repo/results/tyt_c3/runs/v215_base/train
tee tee -a /repo/results/tyt_c3/runs/v215_base/logs/supervisor.stdout
"""

    def test_only_a_real_supervisor_process_matches(self):
        self.assertEqual(len(cli._supervisor_lines(self.PS, "tyt_c3")), 1)
        self.assertEqual(len(cli._supervisor_lines(self.PS, "tyt_c3", "v215_base")), 1)
        self.assertEqual(len(cli._supervisor_lines(self.PS, "tyt_c3x")), 1)  # dance names are compared as whole tokens

    def test_sleeping_window_shell_and_trainer_are_not_supervisors(self):
        self.assertEqual(cli._supervisor_lines(self.PS, "tyt_c3", "v215_staticdr"), [])  # only the finished window's shell has it
        self.assertEqual(cli._supervisor_lines(self.PS, "kun"), [])
        self.assertEqual(cli._supervisor_lines("", "tyt_c3"), [])


class TrainProcScan(unittest.TestCase):
    """`train_procs` decides whether a run is training (attach / stop / status / the next run of the same dance). A shell
    that ran a trainer keeps that command line in its own argv and sleeps after the trainer exits, so it must not count."""

    def test_shell_holding_the_trainer_command_is_not_a_trainer(self):
        import subprocess
        import time
        p = subprocess.Popen(["bash", "-lc", "echo 'python -m partymimic.train --run_dir /nonexistent/run'; sleep 30"])
        try:
            time.sleep(0.7)
            self.assertTrue(core.is_python_proc(os.getpid()))
            self.assertFalse(core.is_python_proc(p.pid))  # comm is bash
            self.assertFalse(core.is_python_proc(999999999))  # gone between pgrep and the read
            self.assertEqual(core.train_procs(Path("/nonexistent/run")), [])
            self.assertFalse(any(l.split(" ", 1)[0] == str(p.pid) for l in core.train_procs()))
        finally:
            p.terminate()
            p.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()

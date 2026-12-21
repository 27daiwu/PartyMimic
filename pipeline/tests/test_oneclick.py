""" tests: native NPZ detection (raw / crop / padded, no re-pad), run naming, package grading, stage selection. CPU only, no GPU / no robot."""
import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "src"))
FIX = REPO / "pipeline/tests/fixtures/reference_padded/reference_padded.npz"


def _save(path: Path, z: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **z)


class TestNative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pmpipe import native
        cls.N = native
        cls.pad = native._load(FIX)
        cls.unp = native.unpad(cls.pad)

    def test_padded_detection_and_roundtrip(self):
        N = self.N
        self.assertTrue(N.looks_padded(self.pad))
        self.assertFalse(N.looks_padded(self.unp))
        self.assertEqual(len(self.unp["joint_pos"]) + 100, len(self.pad["joint_pos"]))
        self.assertEqual(N.padded_consistency(self.unp, self.pad), [])           # padded twin adopted as is: nothing is padded twice
        bad = {k: v.copy() for k, v in self.pad.items()}; bad["joint_pos"][10] += 1.0
        self.assertTrue(N.padded_consistency(self.unp, bad))                     # an inconsistent twin is detected (then regenerated)

    def test_discovery_layouts_and_crop_preference(self):
        N = self.N
        with tempfile.TemporaryDirectory() as t:
            root = Path(t) / "proj" / "partymimic"
            _save(root / "proj" / "proj.npz", self.unp); _save(root / "proj_padded" / "proj_padded.npz", self.pad)
            s = N.discover(str(Path(t) / "proj"))
            self.assertEqual((s["name"], s["variant"]), ("proj", "raw")); self.assertIsNotNone(s["padded"])
            _save(root / "proj_crop" / "proj_crop.npz", self.unp); _save(root / "proj_crop_padded" / "proj_crop_padded.npz", self.pad)
            s = N.discover(str(Path(t) / "proj"))
            self.assertEqual((s["name"], s["variant"]), ("proj", "crop"))        # the user's crop wins, no second crop
            self.assertEqual(N.discover(str(Path(t) / "proj"), use="raw")["variant"], "raw")
            s = N.discover(str(root / "proj_padded" / "proj_padded.npz"))        # a padded file alone resolves to its unpadded sibling
            self.assertEqual(s["name"], "proj"); self.assertTrue(str(s["npz"]).endswith("proj/proj.npz"))
            with self.assertRaises(SystemExit):
                N.discover(str(Path(t) / "nothing_here"))

    def test_source_change_is_refused_when_old_runs_exist(self):
        from pmpipe import native as N
        d = SimpleNamespace(name="kun_v2", index=lambda: {"runs": {"robust_d_v1": {}}})
        prev = dict(input_npz_sha256="raw", input_padded_sha256="raw_pad", variant="raw")
        N.refuse_motion_source_change(d, prev, dict(variant="raw"), "raw", "raw_pad")
        with self.assertRaises(SystemExit):
            N.refuse_motion_source_change(d, prev, dict(variant="crop"), "crop", None)

    def test_non_50hz_refused_not_resampled(self):
        from pmpipe.core import Dance
        N = self.N
        with tempfile.TemporaryDirectory() as t:
            z = dict(self.unp); z["fps"] = np.array([30.0], np.float32)
            f = Path(t) / "p" / "partymimic" / "p" / "p.npz"; _save(f, z)
            d = Dance("unit_test_30hz")
            try:
                with self.assertRaises(SystemExit):
                    N.import_native(d, str(Path(t) / "p"))
            finally:
                import shutil; shutil.rmtree(d.dir, ignore_errors=True)


class TestOneclickRules(unittest.TestCase):
    def _a(self, **kw):
        d = dict(iters=None, smoke=False, no_gate=False, init_from=None, run_id=None, num_envs=None, stages=None, only=None, from_stage=None, to_stage=None)
        d.update(kw)
        return argparse.Namespace(**d)

    def test_run_ids_keep_the_default_run_clean(self):
        from pmpipe import oneclick as O
        from pmpipe.core import load_cfg
        t = load_cfg("train", "robust_d_v1")
        self.assertEqual(O.resolve_run_id(self._a(), t), ("robust_d_v1", False))
        self.assertEqual(O.resolve_run_id(self._a(iters=6000), t), ("exp_i6000", True))
        self.assertEqual(O.resolve_run_id(self._a(smoke=True), t), ("smoke", True))
        self.assertEqual(O.resolve_run_id(self._a(init_from="x.pt"), t), ("exp_init", True))
        self.assertEqual(O.resolve_run_id(self._a(no_gate=True), t), ("exp_nogate", True))
        self.assertEqual(O.resolve_run_id(self._a(run_id="mine", iters=5), t), ("mine", True))
        self.assertEqual(O.resolve_run_id(self._a(allow_qa_fail=True), t), ("exp_qa", True))

    def test_long_training_override_is_duration_only(self):
        from pmpipe.prepare import DURATION_CHECK, long_training_override
        report = dict(verdict="FAIL", clip=dict(duration_s=220.02),
                      checks={DURATION_CHECK: False, "finite": True, "fps_50": True, "ground_clearance_ok": True})
        self.assertTrue(long_training_override(report, True))
        self.assertFalse(long_training_override(report, False))
        self.assertFalse(long_training_override(dict(report, clip=dict(duration_s=59.0)), True))
        bad = dict(report, checks=dict(report["checks"], finite=False))
        self.assertFalse(long_training_override(bad, True))

    def test_run_motion_binding_blocks_raw_to_crop_reuse(self):
        from pmpipe import cli
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "motion.npz"; p.write_bytes(b"crop")
            d = SimpleNamespace(name="kun_v2")
            run = SimpleNamespace(id="robust_d_v1", motion_npz=p, motion_padded_npz=p, ckpts=lambda: ["old.pt"],
                                  manifest=lambda: {"motion_npz_sha256": "0" * 64})
            with self.assertRaises(SystemExit):
                cli.verify_run_motion_binding(run, d, {})
            legacy = SimpleNamespace(id="robust_d_v1", motion_npz=p, motion_padded_npz=p, ckpts=lambda: ["old.pt"],
                                     manifest=lambda: {"updated": "2026-12-03 10:46:09"})
            with self.assertRaises(SystemExit):
                cli.verify_run_motion_binding(legacy, d, {"time": "2026-12-03 12:01:22"})
            cli.verify_run_motion_binding(legacy, d, {"time": "2026-12-03 10:34:05"})
            fresh = SimpleNamespace(manifest=lambda: {"created": "2026-12-03 12:00:00"}, ckpts=lambda: [], motion_npz=p, motion_padded_npz=p)
            cli.verify_run_motion_binding(fresh, d, {"time": "2026-12-03 12:01:22"})

    def test_stage_selection(self):
        from pmpipe import oneclick as O
        self.assertEqual(O.stage_list(self._a()), O.STAGES)
        self.assertEqual(O.stage_list(self._a(from_stage="sim2sim")), ["sim2sim", "package", "report"])
        self.assertEqual(O.stage_list(self._a(stages="package,import")), ["import", "package"])
        self.assertEqual(O.stage_list(self._a(only="train")), ["train"])
        with self.assertRaises(SystemExit):
            O.stage_list(self._a(stages="bogus"))

    def test_package_grade(self):
        from types import SimpleNamespace
        from pmpipe import package as P
        from pmpipe.core import load_cfg, sha256
        cfg = load_cfg("train", "robust_d_v1"); dcfg = load_cfg("deploy", "cpp_g1_v4")
        def run(**m):
            man = dict(train_cfg="robust_d_v1", train_cfg_frozen=cfg["_path"], gpu=dict(num_envs=cfg["num_envs"]), smoke=False); man.update(m.pop("man", {}))
            gate = m.pop("gate", True)
            return SimpleNamespace(id="robust_d_v1", manifest=lambda: man, iteration=lambda: m.pop("it", cfg["iterations"]), meta=m, done=lambda n: gate and n == "gate_pass")
        self.assertEqual(P.grade_package(run(), dcfg), ("formal", []))
        for r, why in ((run(it=6000), "iterations"), (run(man=dict(smoke=True)), "smoke"), (run(man=dict(train_cfg="other")), "train config"), (run(man=dict(gpu=dict(num_envs=512))), "num_envs"),
                       (run(gate=False), "gate"), (run(init_from="x.pt"), "reused"), (run(clip={"label": "c"}), "reused"), (run(man=dict(allow_qa_fail=True)), "QA")):
            g, reasons = P.grade_package(r, dcfg)
            self.assertEqual(g, "experimental", why); self.assertTrue(any(why in x for x in reasons), (why, reasons))
        self.assertEqual(P.grade_package(run(), dcfg, force_experimental=True)[0], "experimental")
        self.assertEqual(P.grade_package(run(), dict(dcfg, name="cpp_g1_other"))[0], "experimental")

    def test_gate_failure_records_train_state_without_training(self):
        from pmpipe import oneclick as O
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); markers = set()
            run = SimpleNamespace(iteration=lambda: 6000, done=lambda n: n in markers, reports=root)
            d = SimpleNamespace(name="kun_v2", dir=root, pm=root, npz=SimpleNamespace(exists=lambda: True), padded_npz=SimpleNamespace(exists=lambda: True),
                                index=lambda: {"runs": {"robust_d_v1": {}}}, run=lambda rid: run)
            a = SimpleNamespace(name="kun_v2", train_cfg="robust_d_v1", stages="train", init_from=None, resume=False, allow_qa_fail=False,
                                iters=None, gpu="auto", num_envs=None, smoke=False, allow_concurrent=False, no_gate=False, eval_cfg=None)
            def stopped(*args, **kw):
                markers.add("gate_fail")
                return 9
            with mock.patch.object(O, "Dance", return_value=d), mock.patch.object(O, "load_cfg", return_value={"name": "robust_d_v1", "iterations": 40000}), \
                 mock.patch.object(O, "resolve_run_id", return_value=("robust_d_v1", False)), mock.patch.object(O, "stage_list", return_value=["train"]), \
                 mock.patch.object(O, "preflight_resources"), mock.patch.object(O.PPC, "plan_from_args", return_value=None), mock.patch.object(O, "call_pm", side_effect=stopped):
                with self.assertRaises(SystemExit) as cm:
                    O.run_stages(a)
            self.assertEqual(cm.exception.code, 9)
            state = json.loads((root / "oneclick_robust_d_v1.json").read_text())["train"]
            self.assertEqual((state["status"], state["gate"], state["iterations"]), ("STOPPED_GATE_FAIL", "FAIL", 6000))

    def test_sim2sim_stage_registers_an_admitted_run_without_a_register_call(self):
        from pmpipe import oneclick as O
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            run = SimpleNamespace(done=lambda n: False, manifest=lambda: {"train_cfg": "robust_d_v1"}, iteration=lambda: 40000,
                                  admission=lambda: {"real_robot_admission": "PASS", "final": {"iteration": 40000}, "sim2sim": {"passed": True},
                                                     "onnx_parity": {"pass": True}, "eval_gate": {"passed": True}})
            d = SimpleNamespace(name="kun_v2", dir=root, pm=root, npz=SimpleNamespace(exists=lambda: True), padded_npz=SimpleNamespace(exists=lambda: True),
                                index=lambda: {"runs": {"robust_d_v1": {}}}, run=lambda rid: run,
                                metrics=root, reports=root, deploy=root / "deploy")
            a = SimpleNamespace(name="kun_v2", train_cfg="robust_d_v1", stages="sim2sim", init_from=None, resume=False, allow_qa_fail=False,
                                iters=None, gpu="auto", num_envs=None, smoke=False, allow_concurrent=False, no_gate=False, eval_cfg=None,
                                procs=4, allow_unadmitted=False, experimental=False)
            calls, reg = [], {}
            def fake_call(*args, **kw):
                calls.append(args[0])
                return 0
            def fake_reg(r, **kw):
                reg["called"] = True
                return {"name": "kun_v2"}, None
            with mock.patch.object(O, "Dance", return_value=d), mock.patch.object(O, "load_cfg", return_value={"name": "robust_d_v1", "iterations": 40000}), \
                 mock.patch.object(O, "resolve_run_id", return_value=("robust_d_v1", False)), mock.patch.object(O, "stage_list", return_value=["sim2sim"]), \
                 mock.patch.object(O, "preflight_resources"), mock.patch.object(O.PPC, "plan_from_args", return_value=None), mock.patch.object(O, "call_pm", side_effect=fake_call), \
                 mock.patch.object(O, "summary", return_value=""), mock.patch("pmpipe.registry.try_register", side_effect=fake_reg):
                O.run_stages(a)
            self.assertNotIn("register", calls)       # no separate `pm register` subprocess any more
            self.assertTrue(reg.get("called"))
            self.assertTrue(json.loads((root / "oneclick_robust_d_v1.json").read_text())["register"]["ok"])

    def test_status_distinguishes_gate_fail_from_interrupted_pending(self):
        from pmpipe import oneclick as O
        with tempfile.TemporaryDirectory() as td:
            def summary_for(markers):
                run = SimpleNamespace(iteration=lambda: 6000, done=lambda n: n in markers, manifest=lambda: {"train_cfg": "robust_d_v1"},
                                      reports=Path(td), deploy=Path(td) / "missing", meta={}, admission=lambda: {})
                d = SimpleNamespace(name="kun_v2", metrics=Path(td), index=lambda: {"runs": {"robust_d_v1": {}}}, run=lambda rid: run)
                return O.summary(d, "robust_d_v1")
            failed = summary_for({"gate_fail", "gate_stage_done"})
            self.assertIn("gate FAIL", failed); self.assertIn("normal adaptive-gate elimination", failed)
            pending = summary_for({"gate_stage_done"})
            self.assertIn("gate PENDING", pending); self.assertIn("without retraining", pending)

    def test_launcher_and_cli_wiring(self):
        from pmpipe import cli, oneclick as O
        p = O.build_parser()
        help_text = p.format_help()
        self.assertIn("PartyMimic 一键流水线", help_text)
        self.assertIn("部署包", help_text)
        self.assertIn("PASS / FAIL / PENDING", help_text)
        self.assertIn("partymimic.sh pack --dances", help_text)
        a = p.parse_args(["run", "kun", "--iters", "100", "--from", "select", "--experimental"])
        self.assertEqual((a.iters, a.from_stage, a.experimental), (100, "select", True))
        cli.build_parser().parse_args(["run", "d", "--stop-after", "eval", "--experimental"])
        a = O.build_parser().parse_args(["run", "example", "--allow-qa-fail", "--eval-cfg", "staged_40k_v1"])
        self.assertTrue(a.allow_qa_fail)
        self.assertEqual(a.eval_cfg, "staged_40k_v1")
        self.assertTrue(cli.build_parser().parse_args(["run", "example", "--allow-qa-fail"]).allow_qa_fail)
        cli.build_parser().parse_args(["prepare", "d", "--source", "x.npz", "--use", "crop"])
        self.assertTrue((REPO / "partymimic.sh").stat().st_mode & 0o111)
        # Regression: these files have no executable bit in Git; both must be
        # launched through the venv interpreter rather than as OS executables.
        import inspect
        from pmpipe import post
        self.assertIn("sh([PY, DEPLOY_ASSETS", inspect.getsource(post.export_model))
        self.assertIn("sh([PY, SIM2SIM_BENCH", inspect.getsource(post.sim2sim))


if __name__ == "__main__":
    unittest.main()

"""unit tests of pmpipe.postprocess (V2.4) on synthetic g1mj motions (no result files needed): flags / profiles / experimental labelling, off-by-default, invariants (frames, fps, source never
overwritten, root orientation, joint limits, rhythm), steps (smooth is local, velocity / ankle reuse refprep), airborne protection, package grading."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth_dance import FPS, corrupt, make_truth, to_npz  # noqa: E402

from pmpipe.postprocess import api, config, steps  # noqa: E402


class TestConfigAndFlags(unittest.TestCase):
    def test_off_by_default(self):
        from pmpipe import cli, oneclick
        a = cli.build_parser().parse_args(["run", "x"]); self.assertIsNone(config.plan_from_args(a))
        b = oneclick.build_parser().parse_args(["run", "x"]); self.assertIsNone(config.plan_from_args(b))
        rid, dev = oneclick.resolve_run_id(b, __import__("pmpipe.core", fromlist=["load_cfg"]).load_cfg("train", "robust_d_v1")); self.assertEqual((rid, dev), ("robust_d_v1", False))  # formal run name untouched

    def test_flag_parsing_and_profiles(self):
        from pmpipe import oneclick
        P = oneclick.build_parser()
        a = P.parse_args(["run", "x", "--postprocess"]); self.assertEqual(config.plan_from_args(a).profile, config.DEFAULT_PROFILE)
        a = P.parse_args(["run", "x", "--postprocess", "contact"]); self.assertEqual(config.plan_from_args(a).steps, ("velocity", "ankle", "contact", "slip"))
        a = P.parse_args(["run", "x", "--pp-steps", "ground,ankle,velocity"]); pl = config.plan_from_args(a); self.assertEqual((pl.profile, pl.steps), ("custom", ("velocity", "ankle", "ground")))  # canonical order
        with self.assertRaises(ValueError): config.parse_steps("ankle,bogus")
        with self.assertRaises(ValueError): config.resolve("nope")
        self.assertIn("contact", config.resolve(None, "slip").steps)  # slip needs contact identification

    def test_validated_vs_experimental(self):
        self.assertEqual(config.resolve("conservative").status, "validated")
        for p in ("ground", "contact", "full"):
            self.assertEqual(config.resolve(p).status, "experimental", p)
        for s in ("smooth", "slip", "root", "ground"):
            pl = config.resolve(None, s); self.assertEqual(pl.status, "experimental"); self.assertIn("EXPERIMENTAL", config.banner(pl))
        self.assertEqual(config.resolve(None, "ankle,velocity").status, "validated")

    def test_run_id_never_formal_name(self):
        from pmpipe import oneclick
        a = oneclick.build_parser().parse_args(["run", "x", "--postprocess"]); from pmpipe.core import load_cfg
        rid, dev = oneclick.resolve_run_id(a, load_cfg("train", "robust_d_v1")); self.assertTrue(dev); self.assertEqual(rid, "exp_ppconservative")

    def test_cli_subcommand(self):
        from pmpipe import cli
        a = cli.build_parser().parse_args(["postprocess", "x.npz", "--pp-steps", "ankle", "--video"]); self.assertEqual((a.target, a.pp_steps, a.video, a.profile), ("x.npz", "ankle", True, None))


class TestSteps(unittest.TestCase):
    def test_smooth_is_local_and_leaves_clean_signal_bit_identical(self):
        T = 300; t = np.arange(T) / FPS; q = np.stack([0.3 * np.sin(2 * np.pi * 0.4 * t + j) for j in range(29)], 1)
        pl = config.resolve(None, "smooth"); qn, info = steps.smooth_spikes(q, FPS, pl); self.assertTrue(np.array_equal(qn, q)); self.assertEqual(info["joints_touched"], 0)
        q2 = q.copy(); q2[150, 17] += 0.4; qn, info = steps.smooth_spikes(q2, FPS, pl)
        self.assertLess(abs(qn[150, 17] - q[150, 17]), 0.1); self.assertEqual(np.abs(qn - q2)[:, [j for j in range(29) if j != 17]].max(), 0.0)
        self.assertEqual(np.abs(qn - q2)[np.r_[0:140, 160:T], 17].max(), 0.0)  # local: nothing changes outside the taper
        self.assertEqual(np.abs(qn - q2)[:, :12].max(), 0.0)  # legs are never smoothed

    def test_rigid_in_windows_keeps_boundaries_and_linearises(self):
        d = np.zeros((100, 1)); d[:, 0] = np.sin(np.arange(100) / 5.0); r = steps.rigid_in_windows(d, [dict(start=40, end=60)], pad=3)
        self.assertTrue(np.array_equal(r[:37], d[:37])); self.assertTrue(np.array_equal(r[64:], d[64:])); self.assertLess(np.abs(np.diff(r[37:64, 0], 2)).max(), 1e-12)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); tr = make_truth(); co = corrupt(tr, hover_mm=35.0, drift_mm=0.0, skate=0.0)
        cls.src = Path(cls.tmp.name) / "synth.npz"; to_npz(cls.src, co); cls.rr = Path(cls.tmp.name) / "res"
        cls.sha = hashlib.sha256(cls.src.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_conservative_invariants_and_format(self):
        plan = config.resolve("conservative"); r = api.run(self.src, "synth", plan, results_root=self.rr, labels=False, log=lambda *a: None)
        self.assertEqual(hashlib.sha256(self.src.read_bytes()).hexdigest(), self.sha)  # source never touched
        z0 = np.load(self.src, allow_pickle=True); z = np.load(r["paths"]["npz"], allow_pickle=True); zp = np.load(r["paths"]["padded_npz"], allow_pickle=True)
        self.assertEqual(set(z.files), set(z0.files) | {"postprocess_info"}); self.assertEqual(z["joint_pos"].shape, z0["joint_pos"].shape); self.assertEqual(zp["joint_pos"].shape[0], z0["joint_pos"].shape[0] + 100)
        self.assertTrue(np.array_equal(z["fps"], z0["fps"])); self.assertTrue(all(z[k].dtype == z0[k].dtype for k in z0.files))
        self.assertLess(np.abs(z["body_quat_w"][:, 0] - z0["body_quat_w"][:, 0]).max(), 1e-5)  # root orientation unchanged
        info = json.loads(str(z["postprocess_info"])); self.assertEqual(info["plan"]["steps"], ["velocity", "ankle"]); self.assertEqual(info["source_sha256"], self.sha)
        self.assertTrue(all(i["passed"] for i in r["metrics"]["invariants"]), [i for i in r["metrics"]["invariants"] if not i["passed"]])
        self.assertTrue((r["report_dir"] / "metrics.json").exists() and (r["report_dir"] / "postprocess_conservative.png").exists() and (r["report_dir"] / "POSTPROCESS_conservative.md").exists())
        rows = {x["metric"] for x in r["metrics"]["rows"]}; self.assertTrue(any("floating" in g["group"] or "penetration" in g["group"] for g in r["metrics"]["rows"])); self.assertTrue(any("slip" in m for m in rows))
        again = api.run(self.src, "synth", plan, results_root=self.rr, labels=False, log=lambda *a: None); self.assertTrue(again["reused"])

    def test_ground_step_flight_and_timing_preserved(self):
        plan = config.resolve(None, "ground,contact"); r = api.run(self.src, "synth", plan, results_root=self.rr, labels=False, log=lambda *a: None)
        m = r["metrics"]; self.assertEqual(m["status"], "experimental"); self.assertTrue(all(i["passed"] for i in m["invariants"]), [i for i in m["invariants"] if not i["passed"]])
        z0 = np.load(self.src, allow_pickle=True); z = np.load(r["paths"]["npz"], allow_pickle=True)
        dz = z["body_pos_w"][:, 0, 2] - z0["body_pos_w"][:, 0, 2]; self.assertLess(dz.mean(), -0.02)  # the 35 mm hover is (mostly) removed
        self.assertEqual(np.abs(z["joint_pos"] - z0["joint_pos"]).max(), 0.0)  # ground touches only the root
        self.assertTrue(m["agreement"]["windows_all_matched"])

    def test_refuses_to_overwrite_foreign_tag_and_source(self):
        plan = config.resolve(None, "ankle", tag="dup"); api.run(self.src, "synth", plan, results_root=self.rr, labels=False, log=lambda *a: None)
        with self.assertRaises(SystemExit):  # same tag, different plan: refuse (use --force)
            api.run(self.src, "synth", config.resolve(None, "velocity", tag="dup"), results_root=self.rr, labels=False, log=lambda *a: None)

    def test_contact_only_writes_no_motion(self):
        r = api.run(self.src, "synth", config.resolve(None, "contact"), results_root=self.rr, labels=False, log=lambda *a: None)
        self.assertTrue(r["analysis_only"]); self.assertFalse((self.rr / "synth" / "motions" / "synth_ppcontact").exists())


class TestGrading(unittest.TestCase):
    def test_postprocessed_run_is_experimental(self):
        from pmpipe import package
        from pmpipe.core import load_cfg
        run = SimpleNamespace(meta={"postprocess": {"profile": "conservative", "steps": ["velocity", "ankle"], "status": "validated"}, "motion_dir": "/x"}, id="exp_ppconservative", manifest=lambda: {"train_cfg": "robust_d_v1"},
                              done=lambda n: True, iteration=lambda: 40000, motion_npz=Path("/nonexistent.npz"), motion_padded_npz=Path("/nonexistent_p.npz"))
        grade, why = package.grade_package(run, load_cfg("deploy", package.FORMAL_DEPLOY_CFG))
        self.assertEqual(grade, "experimental"); self.assertTrue(any("post-processed" in w for w in why)); self.assertFalse(any("fine-tuned" in w for w in why))

    def test_grading_reads_the_npz_marker_too(self):
        from pmpipe import package
        tmp = tempfile.TemporaryDirectory(); p = Path(tmp.name) / "m.npz"; np.savez(p, postprocess_info=np.array(json.dumps(dict(plan=dict(profile="conservative", steps=["ankle"])))))
        run = SimpleNamespace(meta={}, motion_npz=p, motion_padded_npz=p); self.assertEqual(package._motion_postprocess(run)["profile"], "conservative"); tmp.cleanup()
        run = SimpleNamespace(meta={}, motion_npz=Path("/nonexistent"), motion_padded_npz=Path("/nonexistent")); self.assertIsNone(package._motion_postprocess(run))


if __name__ == "__main__":
    unittest.main()

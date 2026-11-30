"""unit tests of pmpipe.contact_refine on synthetic g1mj motions with KNOWN truth (marching in place + one ballistic jump + drifting hover + skating root)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth_dance import FPS, corrupt, make_truth, to_npz  # noqa: E402

from pmpipe.contact_refine import api, config, contacts, export, geometry as Gm, ground, metrics, pipeline as PL, qa  # noqa: E402

FROZEN_GATES_SHA256 = "0c5c23ad6f59bd30d326a8f46f6c6c0fbaf6e28dbe5e3eacece905542a8a0dea"  # pre-registered QA table (config.QA_GATES); a change must be a conscious version bump


def _mot(m):
    return dict(root_p=m["root_p"], root_q=m["root_q"], q=m["q"], jv=np.gradient(m["q"], 1 / FPS, axis=0), fps=FPS)


class TestGeometry(unittest.TestCase):
    def test_point_jacobian_matches_finite_difference(self):
        tr = make_truth(n_steps=2); sl = slice(30, 33)
        for side in (0, 1):
            cols = Gm.leg_idx(side); J, P = Gm.point_jacobians(tr["root_p"][sl], tr["root_q"][sl], tr["q"][sl], side, cols)
            for k, c in enumerate(cols):
                q2 = tr["q"][sl].copy(); q2[:, c] += 1e-6; F = Gm.fk(tr["root_p"][sl], tr["root_q"][sl], q2)
                self.assertLess(np.abs((F["sole"][:, side] - P) / 1e-6 - J[..., k]).max(), 1e-4)

    def test_truth_is_planted_and_on_the_floor(self):
        tr = make_truth(); F = Gm.fk(tr["root_p"], tr["root_q"], tr["q"]); h = Gm.sole_height(F)
        self.assertLess(np.abs(h[tr["mode"] == 0, 0].min(-1)).max(), 1e-9); self.assertLess(h.min(), 1e-9)


class TestGroundAndContacts(unittest.TestCase):
    def test_ground_drift_recovered_and_flight_not_absorbed(self):
        tr = make_truth(); co = corrupt(tr); M = _mot(co); p = config.Params(); A0 = PL.analyze_arrays(M["root_p"], M["root_q"], M["q"], M["jv"], FPS, p, log=lambda *a: None)
        err = np.abs(A0["g"] - co["hover"]); fl = tr["mode"] == 2
        self.assertLess(err[~fl].mean() * 1000, 8.0); self.assertLess(np.median(err) * 1000, 6.0)
        self.assertTrue(A0["ground"]["info"]["rate_ok"])

    def test_true_flight_detected_and_hover_rejected(self):
        tr = make_truth(); co = corrupt(tr); M = _mot(co); p = config.Params(); A0 = PL.analyze_arrays(M["root_p"], M["root_q"], M["q"], M["jv"], FPS, p, log=lambda *a: None)
        fm = A0["ident"]["flight"]["mask"]; truth = tr["mode"] == 2
        self.assertGreaterEqual((fm & truth).sum(), 12); self.assertEqual((fm & ~truth).sum(), 0)
        c = [x for x in A0["ident"]["flight"]["candidates"] if x["true_flight"]][0]; self.assertLess(abs(c["fit_az"] + 9.81), 2.5)
        # a hover (constant height, both feet 40 mm above the floor for 20 frames) is a FALSE flight
        T = 60; e = np.full((T, 2), 0.002); e[20:40] = 0.04; com = np.full((T, 3), 0.8); feat = dict(e=e, vh=np.zeros((T, 2)), vz=np.zeros((T, 2)), H=np.zeros((T, 2, 14)), tilt=np.zeros((T, 2)))
        fl = contacts.detect_flight(feat, com, FPS, config.Params(), np.zeros((T, 2), bool))
        self.assertFalse(fl["mask"].any()); self.assertTrue(fl["false_mask"][25])
        # a ballistic one is true
        t = np.arange(T) / FPS; com2 = com.copy(); tt = t - 20 / FPS; com2[:, 2] = 0.8 + 9.81 * 0.2 * tt - 0.5 * 9.81 * tt ** 2
        fl2 = contacts.detect_flight(feat, com2, FPS, config.Params(), np.zeros((T, 2), bool)); self.assertTrue(fl2["mask"][30])

    def test_hysteresis_min_run(self):
        p = config.Params(); rng = np.random.default_rng(1); T = 400; e = np.zeros((T, 2)) + 0.03; e[100:200] = 0.002; e += rng.normal(0, 0.004, e.shape)
        feat = dict(e=e, vh=np.full((T, 2), 0.02), vz=np.full((T, 2), 0.02), H=np.zeros((T, 2, 14)), tilt=np.zeros((T, 2)))
        c = contacts.classify_feet(feat, p)
        for f in (0, 1):
            for a, b in Gm.runs(c["stance"][:, f]): self.assertGreaterEqual(b - a, p.min_run)
        self.assertTrue(c["stance"][120:180].all()); self.assertFalse(c["stance"][220:380].any())


class TestRefine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = make_truth(); cls.co = corrupt(cls.tr); cls.M = _mot(cls.co); cls.p = config.Params()
        cls.R = PL.refine(cls.M, cls.p, log=lambda *a: None)

    def test_root_height_and_xy_recovered(self):
        e0 = np.abs(self.co["root_p"][:, 2] - self.tr["root_p"][:, 2]); e1 = np.abs(self.R["root_p"][:, 2] - self.tr["root_p"][:, 2])
        self.assertGreater(np.median(e0), 0.03); self.assertLess(np.median(e1), 0.005); self.assertLess(e1.max(), 0.012)
        x0 = self.co["root_p"][:, :2] - self.tr["root_p"][:, :2]; x1 = self.R["root_p"][:, :2] - self.tr["root_p"][:, :2]
        r = lambda x: np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean())
        self.assertLess(r(x1), 0.5 * r(x0))

    def test_flight_ballistic_shape_kept_and_upper_body_untouched(self):
        fl = self.tr["mode"] == 2; z0 = self.co["root_p"][fl, 2]; z1 = self.R["root_p"][fl, 2]
        d = z1 - z0; self.assertLess(np.abs(d - d.mean()).max(), 0.004)  # a rigid shift: the parabola keeps its shape
        self.assertEqual(np.abs(self.R["q"][:, 12:] - self.M["q"][:, 12:]).max(), 0.0)
        self.assertLess(np.degrees(np.abs(self.R["q"] - self.M["q"])).max(), 6.5)

    def test_no_penetration(self):
        F = Gm.fk(self.R["root_p"], self.M["root_q"], self.R["q"]); self.assertGreater(Gm.sole_height(F).min(), -0.0006)

    def test_files_written_compatible_and_source_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); src = to_npz(td / "synth.npz", self.co); sha = export_sha(src)
            from pmpipe.core import Dance
            d = Dance("synthtest"); r = api.refine_dance(d, self.p, force=True, src=src, results_root=td, log=lambda *a: None, baselines=False)
            self.assertEqual(export_sha(src), sha)
            z = np.load(r["paths"]["padded_npz"], allow_pickle=True); z0 = np.load(src, allow_pickle=True)
            self.assertEqual(z["joint_pos"].shape[0], z0["joint_pos"].shape[0] + 100); self.assertTrue(set(z0.files) <= set(z.files)); self.assertIn("contactfix_info", z.files)
            info = json.loads(str(z["contactfix_info"])); self.assertEqual(info["source_sha256"], sha); self.assertIn("params", info)
            import mujoco
            from pmpipe.motion_fk import load_g1_model
            mg = load_g1_model(); self.assertEqual(tuple(str(n) for n in z["body_names"]), tuple(mujoco.mj_id2name(mg, mujoco.mjtObj.mjOBJ_BODY, k) for k in range(1, mg.nbody)))
            for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"): self.assertEqual(z[k].dtype, z0[k].dtype)
            zf = np.load(r["paths"]["npz"], allow_pickle=True)  # all body fields self-consistent: root lin vel = gradient of root position, joint_vel = gradient(joint_pos)
            self.assertLess(np.abs(zf["body_lin_vel_w"][:, 0] - np.gradient(zf["body_pos_w"][:, 0].astype(float), 1 / FPS, axis=0)).max(), 2e-3)
            self.assertLess(np.abs(zf["joint_vel"] - np.gradient(zf["joint_pos"].astype(float), 1 / FPS, axis=0)).max(), 2e-3)
            self.assertEqual(r["verdict"]["verdict"], "PASS", r["verdict"]["failed"])
            self.assertTrue((td / "synthtest" / "v16" / "B_contact" / "qa_verdict.json").exists())

    def test_qa_negative_control_identity_fails(self):
        with tempfile.TemporaryDirectory() as td:
            src = to_npz(Path(td) / "synth.npz", self.co); M = Gm.load_motion(src); A0 = PL.analyze_arrays(M["root_p"], M["root_q"], M["q"], M["jv"], FPS, self.p, log=lambda *a: None)
            res, _, _ = api.candidate_metrics(M, A0, M["root_p"], M["q"], self.p, src); res.pop("_series"); v = qa.evaluate(res)
            self.assertEqual(v["verdict"], "FAIL"); self.assertIn("slip_p95_reduction", v["failed"]); self.assertIn("stance_height_p95", v["failed"])

    def test_qa_negative_control_destroying_style_fails(self):
        with tempfile.TemporaryDirectory() as td:
            src = to_npz(Path(td) / "synth.npz", self.co); M = Gm.load_motion(src); A0 = PL.analyze_arrays(M["root_p"], M["root_q"], M["q"], M["jv"], FPS, self.p, log=lambda *a: None)
            q = self.R["q"].copy(); q[:, 15] += 0.2  # move an arm joint 11 degrees: the gate must notice
            res, _, _ = api.candidate_metrics(M, A0, self.R["root_p"], q, self.p, src); res.pop("_series"); v = qa.evaluate(res)
            self.assertEqual(v["verdict"], "FAIL"); self.assertIn("upper_body_delta", v["failed"])


def export_sha(p):
    from pmpipe.core import sha256
    return sha256(p)


class TestGatesAndCli(unittest.TestCase):
    def test_gate_table_is_frozen(self):
        self.assertEqual(config.gates_digest(), FROZEN_GATES_SHA256); self.assertEqual(len(config.QA_GATES), 23)

    def test_cli_commands_registered(self):
        from pmpipe import cli
        a = cli.build_parser().parse_args(["contact-refine", "diy", "--analyze-only", "--focus", "320"]); self.assertTrue(a.analyze_only); self.assertEqual(a.focus, 320)
        b = cli.build_parser().parse_args(["contact-qa", "diy"]); self.assertEqual(b.dance, "diy")


if __name__ == "__main__":
    unittest.main()

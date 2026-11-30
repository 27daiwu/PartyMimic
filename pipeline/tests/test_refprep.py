"""unit tests of pmpipe.refprep (V1.9 B1) on synthetic g1mj motions: soft limit, velocity limiting, ground calibration, end-to-end write, CLI back-compat."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth_dance import FPS, corrupt, make_truth, to_npz  # noqa: E402

from pmpipe.contact_refine import geometry as Gm  # noqa: E402
from pmpipe.refprep import ankle, api, common, ground, velocity  # noqa: E402


class TestAnkleSoftLimit(unittest.TestCase):
    def test_range_identity_monotone_c1(self):
        x = np.linspace(-0.2618, 0.2618, 4001); y = ankle.soft_limit(x, -0.2618, 0.2618, 0.08)
        self.assertLess(np.abs(y).max(), 0.2618 - 0.08); self.assertTrue((np.diff(y) > 0).all())  # strictly monotone, strictly inside the margin
        self.assertLessEqual(np.diff(y).max() / (x[1] - x[0]), 1.0 + 1e-9)  # slope <= 1: velocities never grow
        k = 0.2618 - 0.08 - 0.10; self.assertTrue(np.allclose(y[np.abs(x) <= k], x[np.abs(x) <= k]))  # identity below the knee
        d = np.diff(y) / (x[1] - x[0]); self.assertLess(np.abs(np.diff(d)).max(), 0.02)  # no slope jump (C1)

    def test_compress_changes_only_ankle_roll_and_no_new_speed(self):
        names = [str(n) for n in Gm.model()["joint_names"]]; lo, hi = common.joint_limits(); T = 200; q = np.zeros((T, 29)); i = names.index("left_ankle_roll_joint"); q[:, i] = np.clip(0.5 * np.sin(np.arange(T) / 15), -0.2618, 0.2618)
        q[:, 3] = 0.3
        qn, info = ankle.compress(q, names, lo, hi, 0.08)
        self.assertEqual(np.abs(qn - q)[:, [j for j in range(29) if j != i]].max(), 0.0); self.assertLess(np.abs(qn[:, i]).max(), 0.2618 - 0.08)
        self.assertLessEqual(velocity.speed(qn, 0.02)[:, i].max(), velocity.speed(q, 0.02)[:, i].max() + 1e-9)
        self.assertGreater(info["left_ankle_roll_joint"]["min_margin_after"], 0.08)


class TestVelocityLimit(unittest.TestCase):
    def test_spike_removed_locally_without_new_violations(self):
        T = 300; t = np.arange(T) / 50.0; q = np.stack([0.4 * np.sin(2 * np.pi * 0.5 * t + j) for j in range(29)], 1); q0 = q.copy()
        q[120:122, 17] += 0.9  # a 1-2 frame spike on left shoulder yaw (limit 37 rad/s)
        vlim = common.VEL_LIM.copy(); self.assertGreater(velocity.speed(q, 0.02)[:, 17].max(), 0.9 * 37)
        qn, info = velocity.limit(q, 50.0, vlim, 0.9)
        self.assertLessEqual(velocity.speed(qn, 0.02)[:, 17].max(), 0.9 * 37 + 1e-6); self.assertEqual(info["new_exceed_frames"], 0); self.assertEqual(info["frames_over_after"], 0)
        other = [j for j in range(29) if j != 17]; self.assertEqual(np.abs(qn - q)[:, other].max(), 0.0)
        far = np.r_[0:90, 160:T]; self.assertEqual(np.abs(qn - q)[far, 17].max(), 0.0)  # correction is local
        self.assertEqual(qn.shape, q.shape)

    def test_clean_motion_untouched(self):
        t = np.arange(200) / 50.0; q = np.stack([0.3 * np.sin(2 * np.pi * 0.4 * t + j) for j in range(29)], 1)
        qn, info = velocity.limit(q, 50.0, common.VEL_LIM, 0.9); self.assertTrue(np.array_equal(q, qn)); self.assertEqual(info["frames_over_before"], 0)


class TestGroundAndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); tr = make_truth(); co = corrupt(tr, hover_mm=35.0, drift_mm=0.0, skate=0.0)
        cls.src = Path(cls.tmp.name) / "synth.npz"; to_npz(cls.src, co); cls.hover = 0.035
        cls.dance = SimpleNamespace(name="synth", npz=cls.src, motions=Path(cls.tmp.name) / "motions")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_ground_curve_recovers_constant_hover_and_changes_only_z(self):
        M = common.load(self.src); root, info = ground.apply(M, "curve")
        self.assertLess(np.abs(root[:, :2] - M["root_p"][:, :2]).max(), 1e-12)
        self.assertLess(np.abs((root[:, 2] - M["root_p"][:, 2]) + self.hover).max(), 0.004)  # recovers the 35 mm hover to within 4 mm
        r2, mx = ground.lift(root, M["root_q"], M["q"], M["fps"]); F = Gm.fk(r2, M["root_q"], M["q"]); self.assertGreater(Gm.sole_height(F).min(), -0.0006)

    def test_end_to_end_write_format_and_invariants(self):
        res = api.run(self.dance, "t", api.Options(ankle_margin=0.08, vel_limit=0.9, ground="curve"), results_root=Path(self.tmp.name) / "res", report=False, log=lambda *a: None)
        P = res["paths"]; z0 = np.load(self.src, allow_pickle=True); z = np.load(P["npz"], allow_pickle=True); zp = np.load(P["padded_npz"], allow_pickle=True)
        self.assertEqual(set(z0.files) | {"refprep_info"}, set(z.files)); self.assertEqual(z["joint_pos"].shape, z0["joint_pos"].shape)
        self.assertEqual(zp["joint_pos"].shape[0], z0["joint_pos"].shape[0] + 2 * common.PAD)
        self.assertTrue(np.array_equal(z["fps"], z0["fps"])); self.assertTrue(np.array_equal(z["joint_names"], z0["joint_names"]))
        self.assertTrue(np.abs(zp["joint_vel"][:common.PAD]).max() == 0)  # padded hold has zero velocity (prepare.make_padded)
        # body states are consistent with (root, joints) through the converter
        from pmpipe.contact_refine import export
        st = export.recompute_states(z["body_pos_w"][:, 0].astype(float), z["body_quat_w"][:, 0].astype(float), z["joint_pos"].astype(float), 50.0)
        self.assertLess(np.abs(st["body_pos_w"] - z["body_pos_w"]).max(), 1e-3); self.assertLess(np.abs(st["joint_vel"] - z["joint_vel"]).max(), 1e-3)
        self.assertFalse(np.array_equal(z["joint_pos"], z0["joint_pos"]) and np.array_equal(z["body_pos_w"], z0["body_pos_w"]))
        self.assertTrue(common.paths(self.dance, "t")["name"] == "synth_t")

    def test_nothing_to_do_refuses(self):
        with self.assertRaises(SystemExit):
            api.run(self.dance, "none", api.Options(), results_root=Path(self.tmp.name) / "res2", report=False)


class TestCliBackCompat(unittest.TestCase):
    def test_subcommand_added_and_prepare_defaults_unchanged(self):
        from pmpipe import cli
        p = cli.build_parser(); a = p.parse_args(["refprep", "x", "--tag", "t", "--ankle-margin", "0.08"])
        self.assertEqual((a.ankle_margin, a.vel_limit, a.ground, a.fix_root), (0.08, None, "none", "none"))
        b = p.parse_args(["prepare", "x"]); self.assertEqual((b.trim, b.force, b.source), ("auto", False, None))


if __name__ == "__main__":
    unittest.main()

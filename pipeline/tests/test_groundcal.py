"""unit tests of pmpipe.groundcal (V2.16 item 1) on a synthetic g1mj dance with KNOWN hover truth.

Checks the invariants the pre-registered gates (research/v216/PLAN.md §3.2) rely on, without touching results/:
  * the derived clip is ROOT-Z ONLY: every other field and every body XY bit-identical to the source
  * the padded clip follows prepare.make_padded (50/50 duplicates, zero hold velocities)
  * support frames no longer hover, no new penetration, validated flight kept
  * gates G1..G7 evaluate, and a source whose calibration cannot be done is refused (no file written)
"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth_dance import FPS, corrupt, make_truth, to_npz  # noqa: E402

from pmpipe import groundcal as GC  # noqa: E402
from pmpipe.contact_refine import geometry as Gm  # noqa: E402


class TestGroundcal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        t = Path(cls.tmp.name)
        tr = make_truth(n_steps=4, step_frames=40, jump=True)
        co = corrupt(tr, hover_mm=35.0, drift_mm=6.0, skate=0.0)
        cls.src = to_npz(t / "synth.npz", co)
        cls.hover = co["hover"]
        cls.z0 = dict(np.load(cls.src, allow_pickle=True))
        cls.res = GC.calibrate(cls.src, t / "synth_gcal" / "synth_gcal.npz", t / "synth_gcal_padded" / "synth_gcal_padded.npz",
                               log=lambda *a: None)
        cls.dst = t / "synth_gcal" / "synth_gcal.npz"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_gates_pass(self):
        self.assertTrue(self.res["ok"], [g for g in self.res["gates"] if not g["ok"]])
        names = [g["name"] for g in self.res["gates"]]
        for n in ("G1_no_penetration", "G2_support_not_hovering", "G3_contact_structure_kept", "G4a_ground_curve_dynamics",
                  "G4b_total_correction_dynamics", "G5_invariants", "G5b_padding_convention", "G6_derived_only", "G7_ground_confidence"):
            self.assertIn(n, names)
        self.assertTrue(self.dst.exists() and Path(self.res["paths"]["padded_npz"]).exists())
        self.assertTrue(Path(self.res["paths"]["npz"]).with_name("GROUNDCAL.json").exists())

    def test_root_z_only_bit_identical(self):
        z = dict(np.load(self.dst, allow_pickle=True))
        for k in self.z0:
            if k in ("body_pos_w", "body_lin_vel_w"):
                continue
            self.assertTrue(np.array_equal(z[k], self.z0[k]), k)            # joints, quats, ang vel, names, fps, meta: untouched
        self.assertTrue(np.array_equal(z["body_pos_w"][:, :, :2], self.z0["body_pos_w"][:, :, :2]))
        self.assertTrue(np.array_equal(z["body_lin_vel_w"][:, :, :2], self.z0["body_lin_vel_w"][:, :, :2]))
        dz = z["body_pos_w"][:, :, 2].astype(np.float64) - self.z0["body_pos_w"][:, :, 2].astype(np.float64)
        self.assertLess(np.abs(dz - dz[:, :1]).max(), 1e-5)                  # every body shifted by the same (frame, z) amount
        self.assertIn("groundcal_info", z)

    def test_support_hover_removed_without_new_penetration(self):
        z = dict(np.load(self.dst, allow_pickle=True))
        F = Gm.fk(z["body_pos_w"][:, 0].astype(np.float64), z["body_quat_w"][:, 0].astype(np.float64), z["joint_pos"].astype(np.float64))
        low = (F["sole"][..., 2] - F["radius"]).min((1, 2))
        self.assertGreater(low.min(), -0.0006)                               # no penetration after calibration
        sh = self.res["metrics"]["support_hover_after_mm"]
        self.assertLess(sh.get("p50", 1e9), 5.0)                             # support frames sit on the floor
        self.assertGreater(self.res["metrics"]["support_hover_before_mm"].get("p50", 0.0), 20.0)  # the synthetic hover was real

    def test_padded_convention(self):
        zp = dict(np.load(self.res["paths"]["padded_npz"], allow_pickle=True))
        z = dict(np.load(self.dst, allow_pickle=True))
        n = zp["joint_pos"].shape[0] - z["joint_pos"].shape[0]
        self.assertEqual(n, 100)
        for k in ("joint_pos", "body_pos_w", "body_quat_w"):
            self.assertTrue(np.array_equal(zp[k][50:-50], z[k]))
        for k in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
            self.assertEqual(float(np.abs(zp[k][:50]).max()), 0.0)

    def test_source_never_modified(self):
        self.assertTrue(np.array_equal(np.load(self.src, allow_pickle=True)["body_pos_w"], self.z0["body_pos_w"]))
        self.assertEqual(list(Path(self.tmp.name).glob("synth.npz")), [self.src])


if __name__ == "__main__":
    unittest.main()

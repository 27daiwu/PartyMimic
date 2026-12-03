"""unit tests of pmpipe.postprocess.mapcheck (V2.11) on synthetic g1mj motions (CPU, no dataset files): model-intrinsic detection (elbow backfold, joint at limit, temporal jump),
backfold repair, the arm IK on a constructed window (towards a given elbow / wrist target), SMPL-X helpers (pelvis frame, offset search on a synthetic track), integration through
config / steps / api (profile `refined`, informational report), and that a clean clip is left bit-identical."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth_dance import FPS, make_truth, to_npz  # noqa: E402

from pmpipe.contact_refine import geometry as Gm  # noqa: E402
from pmpipe.postprocess import mapcheck as MC  # noqa: E402
from pmpipe.postprocess import api, config  # noqa: E402


def _M(tr):
    return dict(root_p=tr["root_p"], root_q=tr["root_q"], q=tr["q"], jv=np.gradient(tr["q"], 1.0 / FPS, axis=0), fps=FPS, joint_names=Gm.model()["joint_names"], body_names=Gm.model()["body_names"])


class TestDetection(unittest.TestCase):
    def test_clean_clip_has_no_model_intrinsic_flags(self):
        M = _M(make_truth()); det = MC.detect(M, "/nonexistent/source.npz", log=lambda *a: None)
        self.assertFalse(det["flags"]["source_available"]); self.assertFalse(det["flags"]["elbow_backfold"]); self.assertFalse(det["flags"]["joint_at_limit"]); self.assertFalse(det["flags"]["temporal_jump"])
        self.assertEqual(det["windows"], []); self.assertIn("note", det["metrics"])

    def test_backfold_limit_jump_detected_and_repaired(self):
        tr = make_truth(); q = tr["q"].copy(); jn = {str(n): i for i, n in enumerate(Gm.model()["joint_names"])}
        q[100:104, jn["right_elbow_joint"]] = np.radians(100.0)            # backfold (4 frames)
        q[200:206, jn["left_shoulder_roll_joint"]] = np.radians(129.0)     # at the limit (6 frames)
        q[300, jn["right_shoulder_yaw_joint"]] = np.radians(60.0)          # single-frame jump
        tr["q"] = q; M = _M(tr); det = MC.detect(M, "/nonexistent/source.npz", log=lambda *a: None)
        self.assertTrue(det["flags"]["elbow_backfold"]); self.assertEqual(det["metrics"]["elbow_backfold_frames"], 4)
        self.assertTrue(det["flags"]["joint_at_limit"]); self.assertIn("left_shoulder_roll_joint", det["metrics"]["joints_near_limit"])
        self.assertTrue(det["flags"]["temporal_jump"]); self.assertGreaterEqual(det["metrics"]["temporal_jump_frames"], 1)
        R = MC.repair(M, det, MC.MapParams(), log=lambda *a: None); q1 = R["q"]
        self.assertLessEqual(np.degrees(q1[:, jn["right_elbow_joint"]]).max(), 93.0); self.assertEqual(R["info"]["backfold"]["changed_frames"], 4)   # soft compression: <= repair_deg + 0.08 rad (92.6 deg) < the 95 deg flag
        self.assertTrue(np.array_equal(q1[:100], q[:100]) and np.array_equal(q1[105:], q[105:]))   # the compression is local: nothing else changes
        det2 = MC.detect(dict(M, q=q1), "/nonexistent/source.npz", log=lambda *a: None); self.assertFalse(det2["flags"]["elbow_backfold"])

    def test_repair_ik_moves_the_arm_towards_the_human_target(self):
        tr = make_truth(); M = _M(tr); q0 = M["q"].copy()
        # a fake "human" comparison: move the human's right wrist 12 cm forward of where the robot's is for frames 60..72 -> one window -> the IK must bring the wrist closer
        RP, RR = MC.SC.fk_bodies(M["root_p"], M["root_q"], M["q"]); m = MC.load_model(); bn = [m.body(i).name for i in range(1, m.nbody)]; b = {n: i for i, n in enumerate(bn)}
        Rr = MC.SC.quat_wxyz_to_R(M["root_q"]); tr_ = np.einsum("tji,tbj->tbi", Rr, RP - M["root_p"][:, None])
        hum = {k: tr_[:, b[v]].copy() for k, v in dict(Lsho="left_shoulder_pitch_link", Rsho="right_shoulder_pitch_link", Lelbow="left_elbow_link", Relbow="right_elbow_link", Lwrist="left_wrist_yaw_link", Rwrist="right_wrist_yaw_link").items()}
        hum["Rwrist"][60:72, 0] += 0.12
        det = dict(windows=[dict(start=55, end=78, frames=23)], _human=dict(hum=hum, valid=np.ones(len(q0), bool), off=0.0))
        R = MC.repair(M, det, MC.MapParams(), log=lambda *a: None); q1 = R["q"]
        RP1, _ = MC.SC.fk_bodies(M["root_p"], M["root_q"], q1)
        err0 = np.linalg.norm(RP[60:72, b["right_wrist_yaw_link"]] - (RP[60:72, b["right_wrist_yaw_link"]] + np.c_[np.full(12, 0.12), np.zeros((12, 2))]), axis=1).mean()
        # the wrist must have moved forward (x in the world frame ~ pelvis x) and the frames outside the window are untouched
        self.assertGreater((RP1[60:72, b["right_wrist_yaw_link"], 0] - RP[60:72, b["right_wrist_yaw_link"], 0]).mean(), 0.03)
        self.assertTrue(np.array_equal(q1[:55], q0[:55]) and np.array_equal(q1[78:], q0[78:]))
        self.assertGreater(len(R["info"]["windows"]), 0); self.assertLessEqual(np.abs(q1 - q0).max(), np.radians(120))


class TestSmplHelpers(unittest.TestCase):
    def test_pelvis_frame_and_offset(self):
        T = 300; t = np.arange(T) / 30.0   # track 10 s; the robot clip (5 s) is a crop starting 1.0 s in
        # a synthetic "human": pelvis at the origin, root identity, ankles z oscillating (|sin|), wrists fixed
        bump = lambda tt: 0.1 * np.exp(-((tt - 2.0) / 0.3) ** 2)      # one non-periodic dip (a squat) at t = 2 s of the track
        pos = np.zeros((T, 22, 3)); pos[:, MC.JID["head"]] = [0, 0.6, 0.0]; pos[:, MC.JID["Lankle"]] = np.c_[np.full(T, 0.1), -0.8 + bump(t), np.zeros(T)]
        pos[:, MC.JID["Rankle"]] = np.c_[np.full(T, -0.1), -0.8 + bump(t), np.zeros(T)]   # SMPL frame: x left, y up, z forward
        H = dict(pos=pos, R_root=np.tile(np.eye(3), (T, 1, 1)), fps=30.0)
        hp = MC.human_pelvis_frame(H); self.assertAlmostEqual(float(hp[0, MC.JID["head"], 2]), 0.6, places=6)   # SMPL y-up -> robot z-up: head above the pelvis
        self.assertAlmostEqual(float(hp[5, MC.JID["Lankle"], 1]), 0.1, places=6)                              # SMPL x-left -> robot y-left
        # robot ankle height (pelvis frame, robot axes) = the same signal sampled 1.0 s later at 50 Hz
        sig = -0.8 + bump(np.arange(250) / 50.0 + 1.0); rz = np.stack([np.c_[np.full(250, 0.1), np.zeros(250), sig], np.c_[np.full(250, -0.1), np.zeros(250), sig]], 1)   # (T, 2 feet, xyz) in the pelvis frame, 1.0 s into the track
        off, corr = MC.estimate_time_offset(rz, H, 50.0); self.assertAlmostEqual(off, 1.0, delta=0.06); self.assertGreater(corr, 0.99)
        off0, _ = MC.estimate_time_offset(rz[:150], H, 50.0, max_off_s=0.0); self.assertAlmostEqual(off0, 0.0, delta=1e-9)   # the admissible range is a crop at the start only
        self.assertIsNone(MC.find_source_track("/nonexistent.npz"))


class TestIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); cls.src = Path(cls.tmp.name) / "synth.npz"; to_npz(cls.src, make_truth()); cls.rr = Path(cls.tmp.name) / "res"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_profile_refined_runs_and_reports(self):
        plan = config.resolve("refined"); self.assertIn("mapcheck", plan.steps); self.assertEqual(plan.status, "experimental"); self.assertIn("mapcheck", config.STEP_DOC)
        r = api.run(self.src, "synth", plan, results_root=self.rr, labels=False, log=lambda *a: None)
        st = r["metrics"]["steps"]; self.assertIn("mapcheck", st); self.assertFalse(st["mapcheck"]["flags"]["source_available"]); self.assertNotIn("repair", st["mapcheck"])
        md = (r["report_dir"] / "POSTPROCESS_refined.md").read_text(); self.assertIn("mapcheck", md)
        self.assertTrue(r["metrics"]["installed"])
        a = config.resolve("refined", map_repair=False); self.assertFalse(a.map_repair)
        from pmpipe import oneclick
        args = oneclick.build_parser().parse_args(["run", "x", "--postprocess", "refined", "--pp-map-detect-only"]); self.assertFalse(config.plan_from_args(args).map_repair)
        args = oneclick.build_parser().parse_args(["run", "x", "--postprocess", "refined", "--pp-map-dir-cos", "0.7"]); self.assertEqual(config.plan_from_args(args).map_dir_cos, 0.7)

    def test_mapcheck_only_keeps_a_clean_clip_bit_identical(self):
        from pmpipe.postprocess import steps as ST
        plan = config.resolve(None, "mapcheck"); M0 = Gm.load_motion(self.src)
        R = ST.process(M0, plan, log=lambda *a: None, src_path=str(self.src)); self.assertTrue(np.array_equal(R["q"], M0["q"])); self.assertFalse(R["steps"]["mapcheck"]["flags"]["elbow_backfold"])


if __name__ == "__main__":
    unittest.main()

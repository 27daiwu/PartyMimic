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


def _touch_pose(M):
    """both arms forward and adducted (L roll -0.2, R roll +0.2, elbow 0.3): the hand capsules overlap by 70 mm on frames 100..112 -> a 'crossing'."""
    q = M["q"].copy(); jn = {str(n): i for i, n in enumerate(M["joint_names"])}
    for s, sg in (("left", -1.0), ("right", +1.0)):
        q[100:112, jn[f"{s}_shoulder_pitch_joint"]] = -1.6; q[100:112, jn[f"{s}_shoulder_roll_joint"]] = sg * 0.2; q[100:112, jn[f"{s}_elbow_joint"]] = 0.3
    return q


class TestWideDetectAndLegitCrossing(unittest.TestCase):
    """V2.12 wide preset (reach 0.15 + capsule term) and the hand-hand exemption of the repair collision term on legit-crossing frames."""

    def test_defaults_unchanged_and_reach_threshold(self):
        p = MC.MapParams(); self.assertFalse(p.wide_detect); self.assertEqual(p.reach_excess_m, 0.25); self.assertEqual(p.elbow_repair_deg, 80.0)
        w = MC.MapParams(wide_detect=True); self.assertTrue(w.wide_detect); self.assertEqual(w.wide_reach_m, 0.15); self.assertEqual(w.reach_excess_m, 0.25)   # the validated profiles keep reach 0.25

    def test_capsule_term_and_wide_windows(self):
        tr = make_truth(); M = _M(tr); q = _touch_pose(M); Mq = dict(M, q=q); T = len(q)
        cap = MC.capsule_term(Mq, np.ones(T, bool), np.full(T, 0.05), MC.MapParams())
        self.assertTrue(cap["close"][100:112].all()); self.assertLess(cap["dmin_hh"][100:112].max(), 0.0); self.assertGreater(cap["dmin_hh"][:100].min(), 0.0)   # hand capsules overlap only on the touch frames
        self.assertTrue(cap["legit"][100:112].all())                                                                                     # human hands 5 cm apart -> legit crossing
        cap2 = MC.capsule_term(Mq, np.ones(T, bool), np.full(T, 0.30), MC.MapParams()); self.assertFalse(cap2["legit"].any())            # human hands 30 cm apart -> NOT legit (robot-only crossing)
        self.assertTrue(cap2["close"][100:112].all())
        clean = MC.capsule_term(M, np.ones(T, bool), np.full(T, 0.05), MC.MapParams()); self.assertFalse(clean["legit"].any()); self.assertGreater(clean["dmin_hh"].min(), 0.0)
        touch = cap["dmin_hh"] < 0.0; self.assertEqual(int(touch.sum()), 12)
        mm = np.zeros(T, bool); rb = np.zeros(T, bool); mm[200:206] = True
        p0 = MC.MapParams(); w0 = MC.build_windows(mm, rb, touch, cap["legit"], p0, T)
        self.assertEqual([(w["start"], w["end"]) for w in w0], [(200, 206)])                                           # default preset: the capsule run is not a window (pad = merge distance only)
        self.assertFalse(w0[0]["legit_crossing"]); self.assertEqual(w0[0]["legit_frames"], 0)
        w1 = MC.build_windows(mm, rb, touch, cap["legit"], MC.MapParams(wide_detect=True), T)
        self.assertEqual([(w["start"], w["end"]) for w in w1], [(100, 112), (200, 206)])
        self.assertTrue(w1[0]["legit_crossing"]); self.assertEqual(w1[0]["legit_frames"], 12); self.assertEqual(w1[0]["reach_frames"], 0)  # the crossing window is flagged legit
        self.assertFalse(w1[1]["legit_crossing"])
        w2 = MC.build_windows(mm, rb, touch, cap2["legit"], MC.MapParams(wide_detect=True), T); self.assertFalse(w2[0]["legit_crossing"])  # human does not cross -> repair window
        short = touch.copy(); short[100:112] = False; short[300:303] = True
        self.assertEqual(len(MC.build_windows(mm, rb, short, short, MC.MapParams(wide_detect=True), T)), 1)                                            # < min_run capsule frames: no window

    def test_repair_exempts_hand_hand_on_legit_frames(self):
        tr = make_truth(); M = _M(tr); q = _touch_pose(M); Mq = dict(M, q=q); T = len(q)
        RP, RR = MC.SC.fk_bodies(M["root_p"], M["root_q"], q); m = MC.load_model(); bn = [m.body(i).name for i in range(1, m.nbody)]; b = {n: i for i, n in enumerate(bn)}
        Rr = MC.SC.quat_wxyz_to_R(M["root_q"]); tr_ = np.einsum("tji,tbj->tbi", Rr, RP - M["root_p"][:, None])
        # the "human" = the robot itself (targets = current elbow / wrist positions): the only thing the IK can do is resolve (or keep) the hand-hand overlap
        hum = {k: tr_[:, b[v]].copy() for k, v in dict(Lsho="left_shoulder_pitch_link", Rsho="right_shoulder_pitch_link", Lelbow="left_elbow_link", Relbow="right_elbow_link", Lwrist="left_wrist_yaw_link", Rwrist="right_wrist_yaw_link").items()}
        legit = np.zeros(T, bool); legit[100:112] = True
        win = dict(start=95, end=117, frames=22, legit_crossing=True, legit_frames=12)
        T_sc = MC.SC.tables(); hh = MC.hand_hand_pairs(T_sc)
        def hh_dist(qq):
            P, R = MC.SC.fk_bodies(M["root_p"], M["root_q"], qq); return MC.SC.pair_distances(P, R, T_sc)[:, hh].min(1)
        def wrist_dist(qq):
            P, _ = MC.SC.fk_bodies(M["root_p"], M["root_q"], qq); return np.linalg.norm(P[:, b["left_wrist_yaw_link"]] - P[:, b["right_wrist_yaw_link"]], axis=1)
        d0 = hh_dist(q)[100:112].max()
        R1 = MC.repair(Mq, dict(windows=[win], _human=dict(hum=hum, valid=np.ones(T, bool), off=0.0), _legit=legit), MC.MapParams(), log=lambda *a: None)
        self.assertEqual(R1["info"]["windows"][0]["legit_exempt_frames"], 12)
        R0 = MC.repair(Mq, dict(windows=[win], _human=dict(hum=hum, valid=np.ones(T, bool), off=0.0), _legit=np.zeros(T, bool)), MC.MapParams(), log=lambda *a: None)
        self.assertEqual(R0["info"]["windows"][0]["legit_exempt_frames"], 0)
        d1, d0b = hh_dist(R1["q"])[100:112].max(), hh_dist(R0["q"])[100:112].max()
        # exemption: the crossing is kept (hands still within 10 cm, overlap unchanged up to the IK prior / smoothness); no exemption: the collision floor separates the hands
        self.assertLess(wrist_dist(R1["q"])[100:112].max(), 0.10); self.assertLess(d1, 0.0)
        self.assertGreater(d0b, d1 + 0.05); self.assertGreater(wrist_dist(R0["q"])[100:112].max(), wrist_dist(R1["q"])[100:112].max() + 0.03)
        self.assertTrue(np.array_equal(R1["q"][:95], q[:95]) and np.array_equal(R1["q"][117:], q[117:]))   # outside the window nothing changes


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

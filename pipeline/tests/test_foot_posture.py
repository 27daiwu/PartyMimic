import unittest
import numpy as np
from pmpipe import foot_posture as FP


def _build(pitches, z0=0.0, fps=50.0, dy=None):
    """synthetic left+right foot: foot frame pitched about y by pitches[t] (positive = toe down), pivot at the heel/toe tip so that the lowest sample touches z=z0 + radius."""
    loc, tags, r = FP.sole_layout()
    T = len(pitches); sole = np.zeros((T, 2, 14, 3)); R = np.zeros((T, 2, 3, 3))
    for t, a in enumerate(pitches):
        c, s = np.cos(a), np.sin(a)
        Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
        for f in (0, 1):
            pts = loc[f] @ Ry.T
            pts = pts + np.array([0.3 * f + (dy[t] if dy is not None else 0), 0, 0])
            pts[:, 2] += (z0 + r) - pts[:, 2].min()
            sole[t, f] = pts; R[t, f] = Ry
    return sole, R, loc, tags, r


class TestFootPosture(unittest.TestCase):
    def test_hull_area(self):
        sq = np.array([[0, 0], [0.1, 0], [0.1, 0.05], [0, 0.05], [0.05, 0.02]])
        r = 0.01
        a = FP.support_area(sq, r)
        self.assertAlmostEqual(a, 0.1 * 0.05 + 0.3 * r + np.pi * r * r, places=9)
        self.assertAlmostEqual(FP.support_area(np.zeros((1, 2)), r), np.pi * r * r, places=9)
        self.assertEqual(FP.support_area(np.zeros((0, 2)), r), 0.0)
        self.assertEqual(len(FP.convex_hull(np.array([[0, 0], [1, 1], [2, 2.0]]))), 2)   # collinear -> segment

    def test_morphology_flat_heel_toe(self):
        s, R, loc, tags, r = _build([0.0, 0.15, -0.15])
        P = FP.foot_posture_series(s, R, r, 0.0, 50.0, loc, tags)
        self.assertEqual(list(P["morph"][:, 0]), [FP.FLAT, FP.TOE, FP.HEEL])      # +pitch: toe goes down -> toe contact
        self.assertGreater(P["area"][0, 0], 5 * P["area"][1, 0] * 0 + 0.002)        # flat sole has a real area
        self.assertGreater(P["area"][0, 0], P["area"][1, 0]); self.assertGreater(P["len_x"][0, 0], P["len_x"][2, 0])
        self.assertAlmostEqual(P["tilt"][1, 0], 0.15, places=6)

    def test_floor_offset_and_penetration(self):
        s, R, loc, tags, r = _build([0.0] * 5)
        s2 = s.copy(); s2[2, 0, :, 2] -= 0.02                                          # frame 2 left foot sunk by 20 mm
        P = FP.foot_posture_series(s2, R, r, 0.0, 50.0, loc, tags)
        self.assertAlmostEqual(P["pen_mm"][2, 0], 20.0, places=6); self.assertLess(P["pen_mm"][1, 0], 1e-9)
        A = FP.classify_artifacts(P)
        self.assertTrue(A["flags"][2, 0] & FP.F_PEN); self.assertFalse(A["flags"][1, 0] & FP.F_PEN)
        P2 = FP.foot_posture_series(s2, R, r, np.full(5, -0.02), 50.0, loc, tags)       # a floor curve 20 mm lower: no penetration
        self.assertAlmostEqual(P2["pen_mm"][2, 0], 0.0, places=6)

    def test_flicker_vs_reasonable_heel(self):
        pit = [0.0] * 5 + [-0.15] * 12 + [0.0] * 5 + [0.15, 0.0, 0.0, 0.0, -0.15, 0.0] + [0.0] * 5
        s, R, loc, tags, r = _build(pit)
        P = FP.foot_posture_series(s, R, r, 0.0, 50.0, loc, tags); A = FP.classify_artifacts(P)
        self.assertEqual(set(A["label"][6:16, 0]), {2})                              # 12-frame heel contact, planted: reasonable
        fl = A["flags"][:, 0]
        self.assertTrue(fl[22] & FP.F_FLICKER and fl[26] & FP.F_FLICKER)             # one-frame toe / heel blips between flat frames
        self.assertFalse(fl[8] & FP.F_FLICKER)
        self.assertEqual(A["label"][22, 0], 4)

    def test_rolling_flag(self):
        pit = [0.0] * 3 + [-0.15, 0.15, -0.15, 0.15, -0.15, 0.15] + [0.0] * 3
        s, R, loc, tags, r = _build(pit); P = FP.foot_posture_series(s, R, r, 0.0, 50.0, loc, tags); A = FP.classify_artifacts(P)
        self.assertTrue((A["flags"][:, 0] & FP.F_ROLLING).any())
        s, R, loc, tags, r = _build([0.0] * 3 + [-0.15] * 6 + [0.0] * 3 + [0.15] * 6 + [0.0] * 3)   # heel -> flat -> toe: one clean roll, NOT rolling
        P = FP.foot_posture_series(s, R, r, 0.0, 50.0, loc, tags); A = FP.classify_artifacts(P)
        self.assertFalse((A["flags"][:, 0] & FP.F_ROLLING).any())

    def test_point_support_and_edge_hover(self):
        s, R, loc, tags, r = _build([0.0] * 3)
        s2 = s.copy(); s2[1, 0, :, 2] += 0.03; s2[1, 0, 3, 2] -= 0.03            # only the toe point 3 touches, sole raised elsewhere
        R2 = R.copy(); c, sn = np.cos(0.5), np.sin(0.5); R2[1, 0] = np.array([[c, 0, sn], [0, 1, 0], [-sn, 0, c]])
        P = FP.foot_posture_series(s2, R2, r, 0.0, 50.0, loc, tags); A = FP.classify_artifacts(P)
        self.assertEqual(int(P["n_contact"][1, 0]), 1)
        self.assertTrue(A["flags"][1, 0] & FP.F_POINT); self.assertTrue(A["flags"][1, 0] & FP.F_EDGE_HOVER)

    def test_transitions(self):
        pit = [0.0] * 20; s, R, loc, tags, r = _build(pit)
        s[10:, 0, :, 2] += 0.05                                                      # left foot lifts off at frame 10
        P = FP.foot_posture_series(s, R, r, 0.0, 50.0, loc, tags); Tr = FP.transitions(P, win=4)
        ev = [e for e in Tr["events"] if e[0] == 0]
        self.assertEqual(ev, [(0, 10, "liftoff")]); self.assertEqual(Tr["area_cm2"].shape[1], 9)
        self.assertGreater(FP.transition_summary(Tr)["max_area_jump_cm2_p50"], 10.0)

    def test_confusion_and_fractions(self):
        C = FP.morph_agreement([1, 2, 3, 2], [1, 1, 3, 2]); self.assertEqual(C[2, 1], 1); self.assertEqual(C.sum(), 4)
        A = dict(label=np.array([[0, 1], [2, 4]], np.int8)); fr = FP.label_fractions(A)
        self.assertAlmostEqual(fr["flat"], .25); self.assertAlmostEqual(fr["artifact"], .25)


if __name__ == "__main__":
    unittest.main()

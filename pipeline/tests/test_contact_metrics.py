"""synthetic-data unit tests of pmpipe.contact_metrics (pure-array layer + one MuJoCo smoke on the synthetic g1mj motion)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from pmpipe import contact_metrics as CM  # noqa: E402

FPS = 50.0


def _cp(T, speed_in_contact=0.0, lift=None):
    """(T,2,7,2) contact points: foot 0 slides with `speed_in_contact` m/s in x; heights 0 (touching) except where lift (T,2) bool"""
    xy = np.zeros((T, 2, 7, 2)); xy[:, 0, :, 0] = np.arange(T)[:, None] * speed_in_contact / FPS
    h = np.zeros((T, 2, 7)); 
    if lift is not None: h += lift[:, :, None] * 0.05
    return xy, h


class TestMasksAndSlip(unittest.TestCase):
    def test_toggle_distance(self):
        m = np.array([0, 0, 0, 1, 1, 1, 1, 1, 0, 0], bool); d = CM.toggle_dist(m)
        self.assertEqual(list(d[:6]), [2, 1, 0, 0, 1, 2]); self.assertTrue(CM.transition_mask(m, 1)[[2, 3, 7, 8]].all())
        self.assertEqual(CM.toggle_dist(np.ones(5, bool))[0], 10 ** 6)

    def test_slip_stable_and_transition_separated(self):
        T = 60; xy, h = _cp(T, 0.1); mask = np.zeros((T, 2), bool); mask[10:50] = True
        xy[10, 0, :, 0] += 0.0
        # touch-down kick: big jump on frames 10->11 (inside transition window) must show up only in `transition`
        xy[11:, 0, :, 0] += 0.05
        r = CM.foot_slip(xy, h, mask, FPS)
        self.assertAlmostEqual(r["stable"]["p95"], 0.1, places=6); self.assertGreater(r["transition"]["max"], 2.0); self.assertGreater(r["stable"]["n"], 100)
        self.assertLess(r["stable"]["max"], 0.11)

    def test_slip_ignores_swing_points_and_extra_mask(self):
        T = 40; lift = np.zeros((T, 2), bool); lift[:, 0] = True; xy, h = _cp(T, 1.0, lift); mask = np.ones((T, 2), bool)
        r = CM.foot_slip(xy, h, mask, FPS); self.assertEqual(r["stable"]["n"] + r["transition"]["n"], 7 * 2 * 0 + (T - 1) * 7 * 1)  # only foot 1 counts: points of foot 0 are 50 mm up
        self.assertAlmostEqual(r["stable"]["mean"], 0.0)
        r2 = CM.foot_slip(xy, h, mask, FPS, extra=np.zeros((T, 2), bool)); self.assertEqual(r2["stable"]["n"], 0)

    def test_stats_empty(self):
        self.assertEqual(CM.stats([])["n"], 0)


class TestRootFeet(unittest.TestCase):
    def _walk(self, T=600, v=0.2, root_extra=0.0):
        """planted feet alternate; the root moves at v, the (world-planted) ankles follow the true motion; root_extra = additional root skating [m/s] that the feet do not see"""
        t = np.arange(T) / FPS; true = np.stack([v * t, 0 * t], 1); ank = np.zeros((T, 2, 2)); ank[:, :, 0] = true[:, 0:1] + np.array([-0.1, 0.1])[None]  # ankles rigid with the true root
        # world-planted ankle: x fixed at touch-down value => relative to the *true* root it moves back; that is what the dead reckoning integrates
        mask = np.zeros((T, 2), bool); mask[:, 0] = True; plant = ank[0, 0, 0]; ank[:, 0, 0] = plant + 0.0
        root = true + np.stack([root_extra * t, 0 * t], 1)
        return root, ank, mask

    def test_consistent_root_has_zero_error_and_sliding_foot_grows(self):
        T = 600; t = np.arange(T) / FPS; root = np.stack([0.2 * t, 0 * t], 1); ank = np.zeros((T, 2, 2)); ank[:, 1, 0] = 5.0  # foot 0 planted at x=0, foot 1 far away
        mask = np.zeros((T, 2), bool); mask[:, 0] = True
        # the root moves 0.2 m/s relative to a truly planted ankle -> the planted-foot dead reckoning explains all of it
        r = CM.root_feet_consistency(root, ank, mask, FPS, slice(0, T)); self.assertLess(r["cum_max_m"], 1e-9); self.assertAlmostEqual(r["coverage"], 1.0, places=2)
        ank2 = ank.copy(); ank2[:, 0, 0] += 0.05 * t  # the "planted" foot skates at 0.05 m/s while masked -> error grows at exactly that rate
        r2 = CM.root_feet_consistency(root, ank2, mask, FPS, slice(0, T)); self.assertAlmostEqual(r2["cum_end_m"], 0.05 * t[-1], delta=0.01)
        self.assertAlmostEqual(r2["win_growth_mean_m"], 0.05 * 5.0, delta=0.01); self.assertAlmostEqual(r2["win_growth_rate_mps"], 0.05, delta=0.003)  # window growth = rate * 5 s, independent of the clip length
        r3 = CM.root_feet_consistency(root[:300], ank2[:300], mask[:300], FPS, slice(0, 300)); self.assertAlmostEqual(r3["win_growth_rate_mps"], 0.05, delta=0.003); self.assertLess(r3["cum_end_m"], 0.8 * r2["cum_end_m"])

    def test_unsupported_frames_skip_vs_count(self):
        T = 200; root = np.stack([np.arange(T) * 0.01, np.zeros(T)], 1); ank = np.zeros((T, 2, 2)); mask = np.zeros((T, 2), bool)  # never supported
        self.assertEqual(CM.root_feet_consistency(root, ank, mask, FPS, unsupported="skip")["cum_max_m"], 0.0)
        self.assertGreater(CM.root_feet_consistency(root, ank, mask, FPS, unsupported="count")["cum_max_m"], 1.0)

    def test_same_mask_same_algorithm_decomposition_is_exact(self):
        rng = np.random.default_rng(0); T = 300
        sim_root = np.cumsum(rng.normal(0, 0.01, (T, 2)), 0); ref_root = np.cumsum(rng.normal(0, 0.01, (T, 2)), 0)
        sa = sim_root[:, None] + rng.normal(0, 0.1, (T, 2, 2)); ra = ref_root[:, None] + rng.normal(0, 0.1, (T, 2, 2)); sm = rng.random((T, 2)) > 0.3; rm = rng.random((T, 2)) > 0.3
        d = CM.decompose_root_offset(sim_root, sa, sm, ref_root, ra, rm, slice(0, T)); self.assertLess(d["check_max_abs"], 1e-9)
        self.assertLess(np.abs(d["total"][-1] - (sim_root[-1] - ref_root[-1] - (sim_root[0] - ref_root[0]))).max(), 1e-9)


class TestFlickerConfusion(unittest.TestCase):
    def test_flicker_rate_and_short_runs(self):
        T = 500; L = np.zeros((T, 2), bool); L[100:400, :] = True  # 2 edges per foot in 10 s -> 0.1/s/foot... (edges counted: 2/10s/ (1 foot) = .2 per foot?) -> n_toggles 4, 10 s, 2 feet
        r = CM.flicker(L, FPS); self.assertEqual(r["n_toggles"], 4); self.assertAlmostEqual(r["toggles_per_s_per_foot"], 0.2); self.assertEqual(r["short_run_toggles_per_s_per_foot"], 0.0)
        L2 = L.copy(); L2[200, 0] = False  # a 1-frame dropout -> 2 more toggles, both belong to a short run
        r2 = CM.flicker(L2, FPS); self.assertEqual(r2["n_toggles"], 6); self.assertGreater(r2["short_run_toggles_per_s_per_foot"], 0.0)

    def test_confusion_matrix_and_kappa(self):
        ref = np.array([[1, 1, 0, 0]] * 25, bool).reshape(-1, 2) if False else np.tile(np.array([True, True, False, False]), 25).reshape(50, 2)
        c = CM.confusion(ref, ref); self.assertEqual(c["agreement"], 1.0); self.assertAlmostEqual(c["kappa"], 1.0)
        c2 = CM.confusion(ref, ~ref); self.assertEqual(c2["agreement"], 0.0); self.assertAlmostEqual(c2["ref_contact_sim_unloaded"], 0.5); self.assertAlmostEqual(c2["ref_swing_sim_loaded"], 0.5)
        valid = np.zeros_like(ref); valid[:10] = True; self.assertEqual(CM.confusion(ref, ~ref, valid)["n"], 20)

    def test_airborne_split_flight_vs_hover(self):
        T = 100; load = np.ones((T, 2), bool); load[20:30] = False; fl = np.zeros(T, bool); fl[20:30] = True; hv = np.zeros(T, bool); hv[60:70] = True
        r = CM.airborne_split(load, fl, hv); self.assertAlmostEqual(r["sim_airborne_during_ref_flight"], 1.0); self.assertAlmostEqual(r["sim_airborne_during_ref_hover"], 0.0); self.assertAlmostEqual(r["sim_airborne_frac"], 0.1)


class TestMujocoSmoke(unittest.TestCase):
    def test_ref_bundle_on_synthetic_dance(self):
        import tempfile
        from synth_dance import make_truth, to_npz
        tr = make_truth(n_steps=3)
        try:
            with tempfile.TemporaryDirectory() as d:
                p = os.path.join(d, "syn.npz"); to_npz(p, tr); b = CM.ref_bundle(p); r = CM.ref_metrics(b)
        except ImportError as e:  # no mujoco / robot assets: pure-array tests above still cover the maths
            self.skipTest(str(e))
        self.assertEqual(set(b["masks"]), {"main", "b1", "v11", "v11_25", "train"}); self.assertEqual(b["masks"]["main"].shape, (b["T"], 2))
        self.assertTrue(np.isfinite(r["consistency"]["cum_mean_m"])); self.assertGreater(r["slip"]["stable"]["n"], 0)


if __name__ == "__main__":
    unittest.main()

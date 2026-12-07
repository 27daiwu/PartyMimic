"""V2.13 E8 diagnostic (pmpipe.limit_press): synthetic arrays, CPU only.

The cases mirror the real findings in research/v213/REPORT.md §11.7:
  * tyt_y6 right ankle roll: reference flat -0.042, target pushed to -0.20 (util 100 %, near 85 %)
  * a joint that only touches a limit for one tick must NOT count as a press
  * a target beyond the hard limit clips to util 100 % but is still a press only if it persists
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline"))
from pmpipe import limit_press as LP  # noqa: E402

LO = np.array([-1.0, -0.2618])
HI = np.array([1.0, 0.2618])
NAMES = ["wide_joint", "right_ankle_roll_joint"]


def run(ankle, ref=None, wide=None, n=26):
    qt = np.zeros((n, 2))
    qt[:, 0] = 0.0 if wide is None else wide
    qt[:, 1] = ankle
    r = np.zeros((n, 2)) if ref is None else np.asarray(ref, float)
    r[:, 1] = -0.0417 if ref is None else r[:, 1]
    return LP.limit_press(qt, r, LO, HI, names=NAMES)


class TestLimitPress(unittest.TestCase):
    def test_mid_range_is_not_a_press(self):
        rec = run(-0.15, ref=np.column_stack([np.zeros(26), np.full(26, -0.15)]))
        self.assertFalse(rec["press_any"])
        # -0.15 on +-0.2618: 0.1118 from the low limit -> util 0.573
        self.assertAlmostEqual(rec["per_joint"]["right_ankle_roll_joint"]["util_max"], 0.573, places=3)

    def test_tyt_y6_reproduces_a_press(self):
        # the archived y6 trace: -0.19 on the first ticks, ~-0.24 for the rest, one tick past -0.2618
        a = np.full(26, -0.24)
        a[:4] = -0.19
        a[16] = -0.265
        rec = run(a, ref=np.column_stack([np.zeros(26), np.full(26, -0.0417)]))
        j = rec["per_joint"]["right_ankle_roll_joint"]
        self.assertEqual(j["util_max"], 1.0)               # one tick is beyond the hard limit
        self.assertAlmostEqual(j["near_frac"], 22 / 26, places=6)
        self.assertLess(j["bias_mean"], -0.18)             # published y6 mean was -0.198
        self.assertTrue(rec["press_any"])
        self.assertEqual(rec["press"][0]["joint"], "right_ankle_roll_joint")

    def test_single_tick_touch_is_not_a_press(self):
        a = np.full(26, -0.10)
        a[13] = -0.2618
        rec = run(a)
        self.assertFalse(rec["press_any"])

    def test_beyond_the_limit_clips_to_100_percent(self):
        # 0.098 rad THROUGH the stop: zero (negative) travel left -> util 100 % and a press,
        # even though the target is not "within 0.05 rad" of the limit in the two-sided sense.
        rec = run(-0.36)
        j = rec["per_joint"]["right_ankle_roll_joint"]
        self.assertEqual(j["util_max"], 1.0)
        self.assertEqual(j["near_frac"], 1.0)
        self.assertTrue(j["press"])
        self.assertAlmostEqual(j["bias_mean"], -0.36 + 0.0417, places=4)

    def test_second_worst_and_worst_joint(self):
        rec = run(-0.20, wide=np.full(26, 0.99))
        self.assertEqual(rec["worst_joint"], "wide_joint")
        # 0.99 on +-1.0 -> util 0.99 and within 0.05 of the limit -> presses; -0.20 -> util 0.764 -> does not
        self.assertEqual(len(rec["press"]), 1)
        self.assertEqual(rec["press"][0]["joint"], "wide_joint")

    def test_shape_validation(self):
        with self.assertRaises(ValueError):
            LP.limit_press(np.zeros((5, 3)), np.zeros((5, 2)), np.zeros(2), np.ones(2))

    def test_summary_text(self):
        rec = run(-0.255)
        txt = LP.summarise(rec)
        self.assertIn("right_ankle_roll_joint", txt)
        self.assertIn("pressed", txt)

    def test_zero_span_joint_is_not_a_press(self):
        rec = LP.limit_press(np.zeros((10, 2)), np.zeros((10, 2)), np.array([-1.0, 0.0]), np.array([1.0, 0.0]), names=NAMES)
        self.assertFalse(rec["per_joint"]["right_ankle_roll_joint"]["press"])


if __name__ == "__main__":
    unittest.main()

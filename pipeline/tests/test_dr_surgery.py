"""--init from a checkpoint with a narrower sim context (the static DR terms, --dr_torsion, ...): which xi slices a
checkpoint already has, and how its columns map into this run's wider world-model / critic input.  Pure CPU (no mjlab
sim, no checkpoint file): the end-to-end path is train.py's dr_surgery."""
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "src"))
from partymimic import grip  # noqa: E402
from partymimic.dr import layout_from_args, widen_cols  # noqa: E402

ROBOT = "g1mj_ythn"  # a robot whose default DomainRandCfg carries pd_gain_startup, i.e. kp / kd whatever --dr_kp says


class TestWidenCols(unittest.TestCase):
    """widen_cols: the columns of an input trained with the layout ``old`` inside a wider input with the layout ``new``."""

    def test_same_layout_is_the_identity(self):
        lay = {"friction": slice(0, 1), "kp": slice(1, 4), "torsion": slice(4, 5)}
        cols = widen_cols(lay, lay, prefix=7, dim=7 + 5 + 2)
        self.assertEqual(cols.tolist(), list(range(14)))  # prefix + xi + the two entries after xi

    def test_a_new_slice_is_skipped_and_the_rest_keeps_its_name(self):
        old = {"friction": slice(0, 1), "kp": slice(1, 4)}  # no torsion
        new = {"friction": slice(0, 1), "kp": slice(1, 4), "torsion": slice(4, 5)}
        cols = widen_cols(old, new, prefix=7, dim=7 + 5 + 2)
        self.assertEqual(cols.tolist(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13])  # 11 = torsion, then the suffix
        self.assertEqual(len(cols), 7 + 4 + 2)

    def test_a_slice_inserted_in_the_middle_moves_the_later_ones(self):
        old = {"friction": slice(0, 1), "kp": slice(1, 4)}
        new = {"solref": slice(0, 2), "friction": slice(2, 3), "kp": slice(3, 6)}
        cols = widen_cols(old, new, prefix=2, dim=2 + 6)
        self.assertEqual(cols.tolist(), [0, 1, 4, 5, 6, 7])  # friction -> 4, kp -> 5..7; solref (2, 3) stays zero

    def test_a_slice_the_run_does_not_have_is_an_error(self):
        with self.assertRaises(ValueError):
            widen_cols({"payload": slice(0, 2)}, {"friction": slice(0, 1)}, prefix=0, dim=1)

    def test_a_slice_that_changed_width_is_an_error(self):
        with self.assertRaises(ValueError):
            widen_cols({"link_mass": slice(0, 4)}, {"link_mass": slice(0, 5)}, prefix=0, dim=5)


class TestLayoutFromArgs(unittest.TestCase):
    """layout_from_args: the xi layout a checkpoint's own arguments describe."""

    def test_kp_kd_are_in_the_layout_without_dr_kp(self):
        lay = layout_from_args({"robot": ROBOT})
        self.assertIn("kp", lay.slices)
        self.assertIn("kd", lay.slices)
        self.assertNotIn("torsion", lay.slices)
        # the regression: a checkpoint whose arguments carry no --dr_kp at all still has the 58 kp / kd columns, so a run
        # that only adds --dr_torsion adds exactly one column, not 59
        tor = layout_from_args({"robot": ROBOT, "dr_torsion": "0.002,0.02"})
        self.assertEqual([n for n in tor.slices if n not in lay.slices], ["torsion"])
        self.assertEqual(tor.dim, lay.dim + 1)

    def test_missing_dr_keys_count_as_off(self):
        a = {"robot": ROBOT}
        b = {"robot": ROBOT, "dr_solref": "", "dr_kp": "", "dr_armature": "", "dr_damping": "", "dr_torsion": ""}
        self.assertEqual(layout_from_args(a).slices, layout_from_args(b).slices)

    def test_static_dr_terms_add_their_slices(self):
        base = layout_from_args({"robot": ROBOT})
        dr = layout_from_args({"robot": ROBOT, "dr_solref": "0.01,0.03", "dr_dampratio": "1,1",
                               "dr_armature": "0.8,1.2", "dr_damping": "0.8,1.2"})  # fmt: skip
        self.assertEqual([n for n in dr.slices if n not in base.slices], ["solref", "armature", "damping"])
        cols = widen_cols(base.slices, dr.slices, prefix=0, dim=dr.dim)
        self.assertEqual(len(cols), base.dim)

    def test_the_grip_flag_position_of_the_caller_is_kept(self):
        grip.XI_ON = 7
        try:
            layout_from_args({"robot": ROBOT})
            self.assertEqual(grip.XI_ON, 7)  # building a layout for a checkpoint must not move this run's grip slice
        finally:
            grip.XI_ON = -1

    def test_an_unknown_robot_raises(self):
        with self.assertRaises(Exception):
            layout_from_args({"robot": "no_such_robot"})


if __name__ == "__main__":
    unittest.main()

"""V2.15 contact-friction plumbing: the ground selection, the torsion geom matching, the MuJoCo contact rules the
randomizer relies on, and the read-only terrain resolution.  Pure CPU (no mjlab sim, no robot): the numerical check on
the real model is tools/check_contact_friction.py."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "src"))
import partymimic.dr as pm_dr  # noqa: E402
from partymimic import terrain_infer  # noqa: E402
from partymimic.robot import get_robot  # noqa: E402

# mjlab's scene: the floor is a geom of the static body "terrain" (welded to the world), not of the world body
XML = """
<mujoco><worldbody>
  <geom name="world_plane" type="plane" size="10 10 .01"/>
  <body name="terrain" pos="0 0 0"><geom name="terrain" type="plane" size="10 10 .01"/></body>
  <body name="robot" pos="0 0 1"><freejoint/><geom name="foot" type="box" size=".1 .05 .02" friction="0.6 0.02 0.001"/></body>
</worldbody></mujoco>
"""


XML_CONTACT = """
<mujoco><worldbody>
  <body name="terrain" pos="0 0 0"><geom name="terrain" type="plane" size="10 10 .01"/></body>
  <body name="robot" pos="0 0 1"><freejoint/><geom name="foot" type="box" size=".1 .05 .02" friction="0.6 0.02 0.001"/></body>
</worldbody></mujoco>
"""


class TestGroundSelection(unittest.TestCase):
    def test_mjlab_floor_needs_the_weld_rule(self):
        m = mujoco.MjModel.from_xml_string(XML)
        name = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i)  # noqa: E731
        self.assertEqual([name(i) for i in np.nonzero(pm_dr.ground_geom_mask(m, False))[0]], ["world_plane"])  # the local rule
        self.assertEqual([name(i) for i in np.nonzero(pm_dr.ground_geom_mask(m, True))[0]], ["world_plane", "terrain"])  # upstream's

    def test_contact_rules_the_randomizer_relies_on(self):
        """max of the pair at equal priority, the higher-priority geom alone otherwise, condim = max; the torsional
        component is used only from condim 4 on (why the torsion term raises it)."""
        m = mujoco.MjModel.from_xml_string(XML_CONTACT)
        floor = m.geom("terrain").id
        m.geom_friction[floor] = (5.0, 0.5, 0.01)
        foot = m.geom("foot").id
        d = mujoco.MjData(m)
        d.qpos[2] = 0.015  # the box (half height 0.02) sinks 5 mm into the floor
        mujoco.mj_forward(m, d)
        c = [d.contact[i] for i in range(d.ncon) if foot in d.contact[i].geom][0]
        self.assertEqual(c.dim, 3)
        self.assertAlmostEqual(c.friction[0], 5.0, places=6)  # max(5.0, 0.6)
        self.assertAlmostEqual(c.friction[2], 0.5, places=6)  # written, but unused at condim 3
        m.geom_condim[foot] = 4
        mujoco.mj_forward(m, d)
        c = [d.contact[i] for i in range(d.ncon) if foot in d.contact[i].geom][0]
        self.assertEqual(c.dim, 4)  # max(3, 4)
        self.assertAlmostEqual(c.friction[2], 0.5, places=6)
        m.geom_priority[foot] = 1
        mujoco.mj_forward(m, d)
        c = [d.contact[i] for i in range(d.ncon) if foot in d.contact[i].geom][0]
        self.assertAlmostEqual(c.friction[0], 0.6, places=6)  # the foot decides alone
        self.assertAlmostEqual(c.friction[2], 0.02, places=6)
        self.assertEqual(c.dim, 4)


class TestTorsionMatching(unittest.TestCase):
    def test_regex_covers_both_foot_naming_conventions(self):
        import re

        pat = get_robot("g1mj").dr.torsion_geoms
        for n in ("left_foot1_collision", "right_foot7_collision", "left_foot_center_collision", "left_foot_toe_neg_collision",
                  "robot/left_foot1_collision", "robot/left_foot_center_collision"):
            self.assertIsNotNone(re.fullmatch(pat, n), n)
        for n in ("left_hip_roll_link_collision", "left_hand_collision", "torso_collision", "robot/pelvis_collision"):
            self.assertIsNone(re.fullmatch(pat, n), n)

    def test_apply_cli_defaults(self):
        """--dr_solref without --dr_dampratio used to crash on float(''); a historical run without the keys is untouched."""
        base = get_robot("g1mj")
        self.assertIs(pm_dr.apply_cli(base, {}).dr, base.dr)
        r = pm_dr.apply_cli(base, {"dr_solref": "0.01,0.03"})
        self.assertEqual(r.dr.solref_timeconst, (0.01, 0.03))
        self.assertEqual(r.dr.solref_dampratio, (1.0, 1.0))
        self.assertTrue(r.dr.static)
        r = pm_dr.apply_cli(base, {"dr_torsion": "0.002,0.02", "ground_weld": False})
        self.assertEqual(r.dr.torsion_range, (0.002, 0.02))
        self.assertFalse(r.dr.ground_weld)  # the ground selection stays the caller's


class TestRaiseTorsionCondim(unittest.TestCase):
    """The condim of the torsion geoms has to be raised on the model itself, before MuJoCo-Warp puts it on the device:
    it sizes the constraint rows (nmaxpyramid, contact.efc_address) from the condim at put_model time, so a condim-4
    contact on a model put with condim 3 silently runs with a condim-3 budget."""

    @staticmethod
    def _robot(torsion):
        import dataclasses
        import types

        dr = get_robot("g1mj").dr
        return types.SimpleNamespace(dr=dataclasses.replace(dr, torsion_range=torsion))

    def test_no_torsion_leaves_the_model_alone(self):
        m = mujoco.MjModel.from_xml_string(XML_CONTACT)
        before = m.geom_condim.copy()
        self.assertEqual(pm_dr.raise_torsion_condim(m, self._robot(None)), [])
        self.assertTrue((m.geom_condim == before).all())

    def test_matched_geoms_get_condim_4_and_the_floor_does_not(self):
        m = mujoco.MjModel.from_xml_string(XML_CONTACT)  # the geom is named "foot" on body "robot": neither rule matches
        with self.assertRaises(AssertionError):  # never silently run a torsion DR that selects no geom
            pm_dr.raise_torsion_condim(m, self._robot((0.002, 0.02)))
        self.assertTrue((m.geom_condim == 3).all())
        m2 = mujoco.MjModel.from_xml_string(XML_CONTACT.replace('name="foot"', 'name="left_foot1_collision"'))
        sel = pm_dr.raise_torsion_condim(m2, self._robot((0.002, 0.02)))
        self.assertEqual([mujoco.mj_id2name(m2, mujoco.mjtObj.mjOBJ_GEOM, g) for g in sel], ["left_foot1_collision"])
        self.assertEqual(int(m2.geom_condim[sel[0]]), 4)
        self.assertEqual(int(m2.geom_condim[m2.geom("terrain").id]), 3)  # the floor keeps the MJCF's condim
        self.assertEqual(pm_dr.raise_torsion_condim(m2, self._robot((0.002, 0.02))), sel)  # idempotent

    def test_unnamed_foot_geoms_fall_back_to_the_foot_bodies(self):
        xml = """<mujoco><worldbody>
          <body name="terrain" pos="0 0 0"><geom name="terrain" type="plane" size="10 10 .01"/></body>
          <body name="robot" pos="0 0 1"><freejoint/>
            <body name="left_ankle_roll_link"><geom type="box" size=".1 .05 .02"/></body>
            <body name="torso_link"><geom type="box" size=".1 .05 .02"/></body>
          </body></worldbody></mujoco>"""
        m = mujoco.MjModel.from_xml_string(xml)
        sel = pm_dr.torsion_geom_ids(m, self._robot((0.002, 0.02)))
        bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[g])) for g in sel]
        self.assertEqual(bodies, ["left_ankle_roll_link"])  # the torso's colliding geom is not a foot


class TestTerrainReadOnly(unittest.TestCase):
    def test_build_refuses_the_motion_directory(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                terrain_infer.build(td, "g1", out_dir=td)
            with self.assertRaises(ValueError):
                terrain_infer.build(td, "g1", out_dir=os.path.join(td, "."))
            self.assertEqual(os.listdir(td), [])  # nothing written, nothing started

    def test_resolve_default_legacy_and_dropped(self):
        with tempfile.TemporaryDirectory() as td:
            motion, derived = os.path.join(td, "m"), os.path.join(td, "m_terrain")
            os.makedirs(motion)
            os.makedirs(derived)
            write = lambda path, obj: open(path, "w").write(json.dumps(obj))  # noqa: E731
            self.assertEqual(terrain_infer.resolve(motion), (derived, []))
            write(os.path.join(derived, "terrain.json"), {"a": []})
            write(os.path.join(derived, "terrain_summary.json"), {"clips": 2, "dropped_clips": ["b"]})
            self.assertEqual(terrain_infer.resolve(motion), (derived, ["b"]))
            self.assertEqual(terrain_infer.resolve(motion, derived), (derived, ["b"]))
            os.remove(os.path.join(derived, "terrain.json"))  # only an earlier in-place build is left
            os.remove(os.path.join(derived, "terrain_summary.json"))
            write(os.path.join(motion, "terrain.json"), {"a": []})
            write(os.path.join(motion, "terrain_summary.json"), {"clips": 2, "dropped": 1})
            self.assertEqual(terrain_infer.resolve(motion), (motion, []))


if __name__ == "__main__":
    unittest.main()

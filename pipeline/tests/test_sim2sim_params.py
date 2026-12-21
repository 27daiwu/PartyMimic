"""V2.13 E3: Sim2Sim must use the trained dynamics and the shipped parameter table.

The three mismatches were fixed in
pipeline/sim2sim/{g1_robot,pm_stack,sim2sim_deploy}.py + pipeline/sim2sim/eval_bench.py:

  M1  g1_robot.ARMATURE hip_pitch was the 7520-22 (2.466x the trained 7520-14) and wrist_pitch/yaw
      the 5010 (0.513x the trained 4010)  -> now equal to the authoritative table in
      src/partymimic/g1/g1_constants.py.
  M2  pm_stack.load_params() defaulted to the STALE dev-tree table (hip_roll effort 88 vs 139 N.m,
      hip_roll vel 32 vs 20, waist vel unknown->20 vs 37) -> now resolves library/ssb (the shipped
      table) first and warns when it has to fall back.
  M3  the authority ramp defaulted to 0.1 s; the shipped runner uses 0.3 s (recovered from the real
      logs) -> defaults now 0.3 s.

These tests are data-free (except the g1_constants cross-check, which is skipped when mjlab is
unavailable): the point is that the numbers cannot drift back silently.
"""
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "pipeline/sim2sim")); sys.path.insert(0, str(REPO / "src"))

import g1_robot  # noqa: E402
import pm_stack  # noqa: E402


class TestArmature(unittest.TestCase):
    def test_hip_pitch_is_7520_14(self):
        # 0.010177520, the trained value; the file used to hold 0.025101925 (2.466x)
        # the reflected-inertia formula gives 0.01017752004132231; the literal is the rounded 7520-14 value
        self.assertAlmostEqual(g1_robot.ARMATURE["left_hip_pitch_joint"], 0.010177520, places=9)
        self.assertAlmostEqual(g1_robot.ARMATURE["right_hip_pitch_joint"], 0.010177520, places=9)

    def test_wrist_pitch_yaw_is_4010(self):
        for j in ("left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint"):
            self.assertAlmostEqual(g1_robot.ARMATURE[j], 0.00425, places=12)

    def test_hip_roll_and_knee_keep_7520_22(self):
        for j in ("left_hip_roll_joint", "right_hip_roll_joint", "left_knee_joint", "right_knee_joint"):
            self.assertAlmostEqual(g1_robot.ARMATURE[j], 0.025101925, places=12)

    def test_matches_the_authoritative_table(self):
        try:
            from partymimic.g1 import g1_constants as GC
        except Exception as e:                                    # mjlab not importable here
            self.skipTest(f"g1_constants unavailable: {e}")
        for name, arm in g1_robot.ARMATURE.items():
            self.assertAlmostEqual(arm, GC.motor_of(name)[2], places=9, msg=name)

    def test_kp_matches_the_armature_not_the_old_one(self):
        # kp = arm * (2*pi*10)^2 exactly for the 4010 wrist and the 7520-14 hip pitch
        import math
        w2 = (2 * math.pi * 10.0) ** 2
        self.assertAlmostEqual(g1_robot.ARMATURE["left_wrist_pitch_joint"] * w2, 16.778327, places=4)
        self.assertAlmostEqual(g1_robot.ARMATURE["left_hip_pitch_joint"] * w2, 40.179238, places=4)


class TestParamsResolution(unittest.TestCase):
    def test_prefers_the_shipped_table(self):
        p = pm_stack.resolved_params_path().replace(os.sep, "/")
        self.assertTrue(p.endswith("policy_params.txt"))
        self.assertTrue(p.endswith("deploy/partymimic_cpp/assets/example/policy_params.txt"), p)

    def test_shipped_limits_are_the_deployed_ones(self):
        P = pm_stack.load_params()
        names = list(P["names"])
        i = names.index("left_hip_roll_joint")
        self.assertAlmostEqual(P["effort_lim"][i], 139.0)          # the stale table said 88
        self.assertAlmostEqual(P["vel_lim"][i], 20.0)              # the stale table said 32
        j = names.index("waist_roll_joint")
        self.assertAlmostEqual(P["vel_lim"][j], 37.0)              # the stale table said 0 -> 20 fallback

    def test_explicit_path_wins(self):
        p = REPO / "deploy/partymimic_cpp/assets/example/policy_params.txt"
        if not p.exists():
            self.skipTest("dev-tree example missing")
        self.assertEqual(pm_stack.resolved_params_path(str(p)), str(p))

    def test_digest_records_path_and_sha(self):
        d = pm_stack.params_digest(pm_stack.resolved_params_path())
        self.assertTrue(d["params_path"].endswith("policy_params.txt"))
        self.assertEqual(len(d["params_sha256"]), 16)
        self.assertEqual(len(d["effort_lim"]), 29)

    def test_trace_initial_state_needs_no_pandas(self):
        import csv
        import tempfile
        from unittest import mock
        import builtins
        from sim2sim_deploy import init_from_trace
        names = pm_stack.load_params()["names"]
        header = [f"q:{n}" for n in names] + [f"dq:{n}" for n in names] + ["quat_w", "quat_x", "quat_y", "quat_z", "gyro_x", "gyro_y", "gyro_z"]
        row = [0.01] * 29 + [0.02] * 29 + [1.0, 0.0, 0.0, 0.0, 0.03, 0.04, 0.05]
        real_import = builtins.__import__

        def blocked(name, *args, **kwargs):
            if name == "pandas" or name.startswith("pandas."):
                raise ModuleNotFoundError("pandas blocked for this test")
            return real_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as td, mock.patch("builtins.__import__", side_effect=blocked):
            trace = Path(td) / "trace.csv"
            with open(trace, "w", newline="") as f:
                w = csv.writer(f); w.writerow(header); w.writerow(row)
            s = init_from_trace(str(trace))
        self.assertEqual(len(s["q"]), 29)
        self.assertEqual(len(s["dq"]), 29)
        self.assertEqual(len(s["quat"]), 4)
        self.assertEqual(len(s["gyro"]), 3)
        self.assertAlmostEqual(float(s["q"][0]), 0.01)
        self.assertAlmostEqual(float(s["quat"][0]), 1.0)

    def test_wrapper_makes_the_run_params_canonical(self):
        import subprocess
        params = REPO / "deploy/partymimic_cpp/assets/example/policy_params.txt"
        code = ("import sys; sys.path[:0] = [%r, %r]; sys.argv = ['sim2sim_bench.py', '--params', %r]; "
                "import sim2sim_bench, pm_stack; print(pm_stack.resolved_params_path())") % (
            str(REPO / "pipeline/sim2sim"), str(REPO / "pipeline/pmpipe"), str(params))
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=str(REPO))
        self.assertEqual(r.returncode, 0, r.stderr[-1000:])
        self.assertEqual(r.stdout.strip().splitlines()[-1], str(params))


class TestRampDefault(unittest.TestCase):
    def test_deploy_run_default_is_the_shipped_three_tenths(self):
        import inspect
        import sim2sim_deploy as S
        sig = inspect.signature(S.run)
        self.assertAlmostEqual(sig.parameters["ramp_s"].default, 0.3)

    def test_eval_bench_default_is_the_shipped_three_tenths(self):
        src = (REPO / "pipeline/sim2sim/eval_bench.py").read_text()
        self.assertIn('"--ramp", type=float, default=0.3', src)


if __name__ == "__main__":
    unittest.main()

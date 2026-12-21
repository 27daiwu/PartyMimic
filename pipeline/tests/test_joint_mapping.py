"""29-joint per-channel mapping check: training MJCF vs Unitree URDF vs hardware yaml vs the deployment tables, and the deployed package
(names / order / limits / data / observation layout).  Pure CPU, no robot.  The package part uses a real export when its files exist (skipped otherwise)."""
import os, shutil, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "pipeline/sim2sim")); sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "tools"))
import check_joint_mapping as CJ  # noqa: E402


class TestModels(unittest.TestCase):
    def test_urdf_vs_mjcf_every_channel(self):
        if not Path(CJ.URDF).exists():
            self.skipTest("G1 URDF not downloaded (run tools/download_data.sh)")
        from pmpipe import motion_fk as MF
        import mujoco
        m = MF.load_g1_model(); U = CJ.parse_urdf(CJ.URDF); rev = [n for n, j in U.items() if j["type"] == "revolute"]
        mj_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
        self.assertEqual(mj_names, list(MF.G1_JOINT_NAMES)); self.assertEqual(rev, list(MF.G1_JOINT_NAMES))
        qadr = np.array([m.jnt_qposadr[i] for i in range(1, m.njnt)]); d = mujoco.MjData(m)
        def mj_fk(q):
            d.qpos[:] = 0; d.qpos[3] = 1.0; d.qpos[qadr] = q; mujoco.mj_kinematics(m, d); return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): d.xpos[i].copy() for i in range(1, m.nbody)}
        for k, n in enumerate(MF.G1_JOINT_NAMES):
            q = np.zeros(29); q[k] = 0.3; child = U[n]["child"]
            up = CJ.urdf_fk(U, {n: 0.3})[child][1]; up0 = CJ.urdf_fk(U, {})[child][1]; mp = mj_fk(q)[child]; mp0 = mj_fk(np.zeros(29))[child]
            self.assertLess(np.linalg.norm(up0 - mp0), 2e-3, f"{n}: zero pose differs between URDF and MJCF")
            self.assertLess(np.linalg.norm((up - up0) - (mp - mp0)), 2e-3, f"{n}: +0.3 rad moves the {child} differently in URDF vs MJCF (axis / sign)")
        # a few anatomical expectations (URDF): knee + bends the ankle backwards, elbow + extends the forearm downwards, shoulder pitch + swings the elbow backwards
        base = CJ.urdf_fk(U, {})
        d_knee = CJ.urdf_fk(U, {"left_knee_joint": 0.3})["left_ankle_pitch_link"][1] - base["left_ankle_pitch_link"][1]
        d_elb = CJ.urdf_fk(U, {"left_elbow_joint": 0.3})["left_wrist_yaw_link"][1] - base["left_wrist_yaw_link"][1]
        d_sh = CJ.urdf_fk(U, {"left_shoulder_pitch_joint": 0.3})["left_elbow_link"][1] - base["left_elbow_link"][1]
        self.assertLess(d_knee[0], -0.02); self.assertLess(d_elb[2], -0.02); self.assertLess(d_sh[0], -0.02)

    def test_limits_tables_match_hardware(self):
        if not Path(CJ.URDF).exists():
            self.skipTest("G1 URDF not downloaded (run tools/download_data.sh)")
        import yaml
        import g1_robot as R
        from pmpipe import motion_fk as MF
        hw = yaml.safe_load(open(CJ.HW))
        for j in hw["joints"]:
            self.assertEqual(R.VEL_LIMIT.get(j["name"]), j["velocity_rad_s"], j["name"]); self.assertEqual(R.EFFORT_LIMIT.get(j["name"]), j["effort_nm"], j["name"])
            self.assertAlmostEqual(R.POS_LOWER[j["name"]], j["lower_rad"], places=4); self.assertAlmostEqual(R.POS_UPPER[j["name"]], j["upper_rad"], places=4)
        self.assertEqual(list(R.JOINT_NAMES), list(MF.G1_JOINT_NAMES))


class TestDeployedPackage(unittest.TestCase):
    EXP = REPO / "results/tyt/runs/exp_ppdynfeas-y6/final"   # a real export (ONNX + exporter yaml); skipped when absent
    def test_deploy_assets_match_hardware_and_motion(self):
        if not Path(CJ.URDF).exists():
            self.skipTest("G1 URDF not downloaded (run tools/download_data.sh)")
        onnx = next(self.EXP.rglob("*.onnx"), None) if self.EXP.exists() else None
        if onnx is None:
            self.skipTest("no exported package on this machine")
        yml = onnx.with_suffix(".yaml")
        if not yml.exists():
            self.skipTest("exporter yaml missing")
        motion = REPO / "results/tyt/motions/tyt_ppdynfeas-y6/tyt_ppdynfeas-y6.npz"
        if not motion.exists():
            self.skipTest("reference npz missing")
        tmp = tempfile.mkdtemp()
        try:
            r = subprocess.run([str(REPO / ".venv/bin/python"), str(REPO / "pipeline/pmpipe/deploy_assets.py"), "--onnx", str(onnx), "--yaml", str(yml), "--motion", str(motion), "--out", tmp], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr[-800:])
            P = CJ.load_params(Path(tmp) / "policy_params.txt"); M = CJ.load_motion_bin(Path(tmp) / "motion.bin")
            from pmpipe import motion_fk as MF; import yaml
            hw = yaml.safe_load(open(CJ.HW))
            self.assertEqual(P["names"], list(MF.G1_JOINT_NAMES))
            self.assertTrue(np.allclose(P["pos_lo"], [j["lower_rad"] for j in hw["joints"]], atol=1e-4) and np.allclose(P["pos_hi"], [j["upper_rad"] for j in hw["joints"]], atol=1e-4))
            self.assertTrue(np.allclose(P["vel_lim"], [j["velocity_rad_s"] for j in hw["joints"]]) and np.allclose(P["effort_lim"], [j["effort_nm"] for j in hw["joints"]]), "policy_params vel / effort limits == hardware yaml")
            z = np.load(motion, allow_pickle=True); f16 = lambda x: np.asarray(x, np.float16).astype(np.float32); pi = [str(x) for x in z["body_names"]].index("pelvis")
            self.assertEqual(M["jp"].shape, z["joint_pos"].shape); self.assertLessEqual(np.abs(M["jp"] - f16(z["joint_pos"])).max(), 1e-6)
            self.assertLessEqual(np.abs(M["rp"] - f16(z["body_pos_w"][:, pi])).max(), 1e-6); self.assertLessEqual(np.abs(M["rq"] - f16(z["body_quat_w"][:, pi])).max(), 1e-6)
            H, F = P["history"], len(P["future"]); self.assertEqual(H * 93 + H * 8 + F * 29 + F * 7, 1442)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()

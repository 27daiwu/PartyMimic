"""V2.12 diagnostic metrics (pmpipe.metrics12): data-free synthetic arrays, CPU only, no MuJoCo model needed for the block functions.
compute() is exercised on the unieval synthetic run (FK needs the g1mj model -> skipped when unavailable)."""
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "pipeline/sim2sim")); sys.path.insert(0, str(REPO / "src"))
from pmpipe import metrics12 as M  # noqa: E402

FS = 50.0


def rpy_quat(yaw):
    return M.quat_wxyz_from_rpy(np.zeros_like(yaw), np.zeros_like(yaw), yaw)


class TestGlobalRootPath(unittest.TestCase):
    def test_reference_followed_exactly(self):
        T = 400; yaw = np.cumsum(np.full(T, 0.01)); xy = np.stack([np.cos(yaw), np.sin(yaw)], 1) * 0.0 + np.cumsum(np.stack([np.cos(yaw), np.sin(yaw)], 1), 0) * 0.01
        r = M.global_root_path(xy, yaw, xy.copy(), yaw.copy())
        self.assertAlmostEqual(r["path_ratio"], 1.0, places=12); self.assertLess(r["end_xy_err_m"], 1e-12); self.assertAlmostEqual(r["yaw_path_ratio"], 1.0, places=12); self.assertLess(r["yaw_end_err_rad"], 1e-12)
        a, off = 0.7, np.array([3.0, -2.0])                                              # same path in a rotated / shifted world: rigid start alignment must remove it
        c, s = np.cos(a), np.sin(a); ach = xy @ np.array([[c, s], [-s, c]]) + off
        r = M.global_root_path(xy, yaw, ach, yaw + a, start=(ach[0], yaw[0] + a, xy[0], yaw[0]))
        self.assertAlmostEqual(r["path_ratio"], 1.0, places=12); self.assertLess(r["end_xy_err_m"], 1e-12)
        self.assertAlmostEqual(M.global_root_path(xy, yaw, xy + off, yaw)["path_ratio"], 1.0, places=12)   # path length is translation invariant

    def test_dance_in_place_vs_travelling_reference(self):
        T = 300; ref = np.stack([np.linspace(0, 5, T), np.zeros(T)], 1); ach = np.zeros((T, 2))
        r = M.global_root_path(ref, np.zeros(T), ach, np.zeros(T))
        self.assertAlmostEqual(r["path_ratio"], 0.0, places=12); self.assertAlmostEqual(r["end_xy_err_m"], 5.0, places=9); self.assertEqual(r["ref_path_m"], 5.0)
        self.assertTrue(np.isnan(r["yaw_path_ratio"]))                                   # no turning at all -> ratio undefined, not a crash
        self.assertEqual(r["path_log_ratio"], -M.LOG_RATIO_CLIP)                          # motionless robot over a travelling reference: bounded worst value, never -inf
        self.assertTrue(np.isnan(r["net_dir_cos"]))                                       # achieved net = 0 -> no achieved direction

    def test_log_ratio_and_net_direction_are_direction_safe(self):
        T = 200; z = np.zeros(T); ref = np.stack([np.linspace(0, 5, T), np.zeros(T)], 1)
        r = M.global_root_path(ref, z, np.stack([np.linspace(0, 10, T), np.zeros(T)], 1), z)      # 2x over-travel along the reference line
        self.assertAlmostEqual(r["path_ratio"], 2.0, places=12); self.assertAlmostEqual(r["path_log_ratio"], math.log(2.0), places=12); self.assertEqual(r["net_dir_cos"], 1.0)
        r = M.global_root_path(ref, z, np.stack([np.linspace(0, 2.5, T), np.zeros(T)], 1), z)      # 2x under-travel: same |log ratio|, opposite sign (symmetric, bounded)
        self.assertAlmostEqual(r["path_log_ratio"], -math.log(2.0), places=12); self.assertEqual(r["net_dir_cos"], 1.0)
        r = M.global_root_path(ref, z, np.stack([np.zeros(T), np.linspace(0, 5, T)], 1), z)        # same path length but sideways: log ratio 0 would read "perfect" -> dir cos 0 flags it
        self.assertAlmostEqual(r["path_log_ratio"], 0.0, places=12); self.assertAlmostEqual(r["net_dir_cos"], 0.0, places=12); self.assertAlmostEqual(r["end_xy_err_m"], math.sqrt(50), places=9)
        r = M.global_root_path(ref, z, np.stack([-np.linspace(0, 5, T), np.zeros(T)], 1), z)       # backwards
        self.assertAlmostEqual(r["net_dir_cos"], -1.0, places=12)
        a, off = 0.7, np.array([3.0, -2.0]); c, s = np.cos(a), np.sin(a)                          # rigid start alignment (yaw + XY) removes the world frame of the achieved path
        ach = np.stack([np.linspace(0, 5, T), np.zeros(T)], 1) @ np.array([[c, s], [-s, c]]) + off
        r = M.global_root_path(ref, z, ach, z + a, start=(ach[0], a, ref[0], 0.0))
        self.assertAlmostEqual(r["net_dir_cos"], 1.0, places=12); self.assertAlmostEqual(r["path_log_ratio"], 0.0, places=12)
        r = M.global_root_path(ref, z, ref + np.array([0.0, 0.04]), z)                             # achieved net < 5 cm different: direction still defined (achieved net 5.0002 m)
        self.assertGreater(r["net_dir_cos"], 0.999)

    def test_in_place_reference_gives_nan_not_noise(self):
        T = 300; z = np.zeros(T); th = np.linspace(0, 5 * np.pi, T)                                # open arc: ends 0.4 m from its start
        ref = np.zeros((T, 2)); ach = np.stack([np.cos(th), np.sin(th)], 1) * 0.2                 # zero reference travel, robot dances in a 20 cm circle
        r = M.global_root_path(ref, z, ach, z)
        self.assertEqual(r["ref_path_m"], 0.0); self.assertTrue(np.isnan(r["path_ratio"])); self.assertTrue(np.isnan(r["path_log_ratio"])); self.assertTrue(np.isnan(r["net_dir_cos"]))
        self.assertAlmostEqual(r["end_xy_err_m"], 0.4, places=12)                                   # the end error is still there: the only direction-safe number left
        small = np.stack([np.linspace(0, 0.10, T), np.linspace(0, 0.03, T)], 1)                    # in-place reference with 10 cm of real travel (tym_1_ppcontactret: net 0.10 m): path ratio is defined ...
        r = M.global_root_path(small, z, small * 1.7, z)
        self.assertAlmostEqual(r["path_ratio"], 1.7, places=12); self.assertAlmostEqual(r["path_log_ratio"], math.log(1.7), places=12)
        self.assertTrue(np.isnan(r["net_dir_cos"]))                                                 # ... but its net direction is below NET_REF_MIN_M -> not a direction to agree with
        r = M.global_root_path(small * 4, z, small * 6.8, z)                                        # 0.4 m net reference: defined
        self.assertAlmostEqual(r["net_dir_cos"], 1.0, places=12)
        fl = M.flatten(dict(root=r, contact=dict(flat_frac=0.5)))
        self.assertIn("root_path_log_ratio", fl); self.assertIn("root_net_dir_cos", fl); self.assertNotIn("hf_cmd_frac_mean", fl)
        fl = M.flatten(dict(root=M.global_root_path(ref, z, ach, z), contact=dict(flat_frac=0.5)))  # NaN keys are dropped (never NaN in a report / mean), finite keys untouched
        self.assertNotIn("root_path_log_ratio", fl); self.assertNotIn("root_net_dir_cos", fl); self.assertNotIn("root_path_ratio", fl); self.assertEqual(fl["root_end_xy_err_m"], 0.4); self.assertEqual(fl["contact_flat_frac"], 0.5)
        self.assertIn("root_path_log_ratio", M.KEYS); self.assertIn("root_net_dir_cos", M.KEYS); self.assertIn("root_path_ratio", M.KEYS)   # old key kept for compatibility
        for k in ("root_path_log_ratio", "root_net_dir_cos"):
            self.assertIn(f"m12.{k}", M.DEFS)


class TestContactAndSlip(unittest.TestCase):
    def test_skating_reference_vs_planted_robot(self):
        n = 200; pitch = np.zeros((n, 2)); roll = np.zeros((n, 2))
        ref_h = np.full((n, 2), 0.05); ref_h[:100, 0] = 0.0; ref_h[100:, 1] = 0.0            # reference: left stance 1st half, right stance 2nd half
        rob_h = ref_h.copy(); pitch[:, :] = 5.0                                             # robot: same stance schedule, soles flat (< 10 deg)
        c = M.foot_contact(pitch, roll, rob_h, ref_h < M.STANCE_THR_M)
        self.assertAlmostEqual(c["flat_frac"], 1.0); self.assertAlmostEqual(c["stance_precision"], 1.0); self.assertAlmostEqual(c["stance_recall"], 1.0)
        self.assertAlmostEqual(c["floating_p50_mm"], 0.0); self.assertAlmostEqual(c["swing_clear_p50_mm"], 50.0)
        pitch2 = pitch.copy(); pitch2[:, 0] = 15.0                                         # left sole pitched 15 deg in stance -> flat 0.5, pitch p95 15
        c2 = M.foot_contact(pitch2, roll, rob_h, ref_h < M.STANCE_THR_M)
        self.assertAlmostEqual(c2["flat_frac"], 0.5); self.assertAlmostEqual(c2["sole_pitch_p95_deg"], 15.0)
        rob_h2 = np.full((n, 2), 0.0)                                                       # robot keeps BOTH feet down while the reference swings one
        c3 = M.foot_contact(pitch, roll, rob_h2, ref_h < M.STANCE_THR_M)
        self.assertAlmostEqual(c3["stance_precision"], 0.5); self.assertAlmostEqual(c3["stance_recall"], 1.0); self.assertAlmostEqual(c3["swing_clear_p50_mm"], 0.0)   # both feet down during the reference swing -> clearance 0
        # slip: the planted foot does not move (0), the skating reference slides at 0.3 m/s while "in stance"
        xy = np.zeros((n, 2, 2)); st = rob_h < M.STANCE_THR_M
        self.assertEqual(M.foot_slip(xy, st, FS)["slip_mean_mps"], 0.0)
        xy_ref = np.zeros((n, 2, 2)); xy_ref[:, 0, 0] = np.arange(n) * 0.3 / FS
        s = M.foot_slip(xy_ref, ref_h < M.STANCE_THR_M, FS)
        self.assertAlmostEqual(s["slip_mean_mps"], 0.15, places=9); self.assertAlmostEqual(s["slip_p95_mps"], 0.3, places=9); self.assertGreater(s["slip_n"], 90)   # pooled: left slides 0.3, right planted 0 -> mean 0.15
        sf = M.foot_slip(xy_ref * 100, ref_h < M.STANCE_THR_M, FS); self.assertEqual((sf["slip_n"], sf["slip_mean_mps"]), (99, 0.0))   # 30 m/s sliding foot = re-contact jump -> filtered (< 3 m/s), planted foot stays

    def test_sole_angles_are_yaw_invariant(self):
        yaw = np.array([0.0, 1.3, -2.0]); base = M.R_from_rpy(np.full(3, 0.1), np.full(3, 0.2), np.zeros(3))   # ankle frame tilted 0.1 rad about x / 0.2 rad about y at every tick
        ank = np.repeat(base[:, None], 2, 1)
        p, r, tilt = M.sole_angles(ank, yaw)
        self.assertAlmostEqual(float(p[0, 0]), 0.2 * M.DEG, places=9); self.assertAlmostEqual(float(r[1, 0]), 0.1 * M.DEG, places=9)
        self.assertTrue(np.allclose(p, p[0]) and np.allclose(r, r[0]))                       # pelvis yaw does not change the heading-frame sole angles
        Rz = np.array([[np.cos(1.0), -np.sin(1.0), 0], [np.sin(1.0), np.cos(1.0), 0], [0, 0, 1]])
        p2, r2, _ = M.sole_angles(np.repeat((Rz @ base[0])[None, None], 3, 0), yaw)       # the sole itself yawed with the pelvis -> same angles
        self.assertTrue(np.allclose(p2, p2[0]) and abs(p2[0, 0] - p[0, 0]) < 1e-9)
        q = M.quat_wxyz_from_rpy(np.array([0.1]), np.array([0.2]), np.array([0.7]))       # quaternion <-> rpy round trip
        Rq = M.R_from_rpy(np.array([0.1]), np.array([0.2]), np.array([0.7]))[0]
        w, x, y, z = q[0]; R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        self.assertTrue(np.allclose(R, Rq, atol=1e-12))


class TestOscillationAndLead(unittest.TestCase):
    def test_hf_oscillation(self):
        n = 502; t = np.arange(n) / FS; cmd = 0.1 * np.sin(2 * np.pi * 7.0 * t)[:, None] * np.ones((1, 3))   # 7 Hz on every joint (500 d2 samples = exactly 70 periods)
        cmd[:, 1] = 0.1 * np.sin(2 * np.pi * 0.5 * t); cmd[:, 2] = 0.0                                                     # joint 1: 0.5 Hz, joint 2: constant
        h = M.hf_oscillation(cmd, cmd * 0.5, FS, 5.0, ["a", "b", "c"])
        self.assertGreater(h["hf_cmd_frac_per_joint"][0], 0.9); self.assertLess(h["hf_cmd_frac_per_joint"][1], 0.1)
        self.assertEqual(h["hf_cmd_frac_worst_joint"], "a"); self.assertEqual(h["hf_cmd_d2_worst_joint"], "a")
        self.assertAlmostEqual(h["hf_cmd_d2_rms_worst"], 2 * 0.1 * (1 - np.cos(2 * np.pi * 7 / FS)) / np.sqrt(2), places=9)   # exact 2nd-difference RMS of a sinusoid
        self.assertTrue(h["hf_observable"]); self.assertAlmostEqual(h["hf_tgt_d2_rms_mean"], h["hf_cmd_d2_rms_mean"] * 0.5, places=12)
        h10 = M.hf_oscillation(cmd[::5], cmd[::5], 10.0, 5.0, ["a", "b", "c"])                                              # 10 Hz trace: > 5 Hz not observable -> NaN, flagged
        self.assertFalse(h10["hf_observable"]); self.assertTrue(np.isnan(h10["hf_cmd_frac_mean"]))
        h10b = M.hf_oscillation(cmd[::5], cmd[::5], 10.0, 2.5, ["a", "b", "c"])
        self.assertTrue(h10b["hf_observable"]); self.assertEqual(h10b["hf_cut_hz"], 2.5)

    def test_constant_lead(self):
        n, J = 100, 4; q = np.zeros((n, J)); lead = M.target_lead(q + 0.5, q, q + 0.2, q, names=["w", "x", "y", "z"])
        self.assertAlmostEqual(lead["lead_rms_rad"], 0.5); self.assertAlmostEqual(lead["lead_max_rad"], 0.5); self.assertEqual(lead["lead_gt1rad_frac"], 0.0)
        self.assertAlmostEqual(lead["policy_ref_rms_rad"], 0.2)
        q2 = q.copy(); q2[:10, 1] = -1.6                                                    # measured joint 1 drops 1.6 rad on 10 % of the ticks while the command stays q + 0.5 -> lead 2.1 rad
        l2 = M.target_lead(q + 0.5, q2, q, q, names=["w", "x", "y", "z"])
        self.assertAlmostEqual(l2["lead_gt1rad_frac"], 0.1); self.assertEqual(l2["lead_gt1rad_frac_joints"], {"x": 0.1}); self.assertEqual(l2["lead_worst_joint"], "x"); self.assertAlmostEqual(l2["lead_max_rad"], 2.1)


class TestComputeAndWiring(unittest.TestCase):
    def test_compute_on_unieval_synth_run_without_qcmd(self):
        from pmpipe import unieval as U
        import test_unieval as TU
        ref = TU.synth_ref(); R, meta = TU.synth_run(ref); rec = U.run_metrics(dict(cond="nominal", kind="env", start="ref", idx=0, seed=1), R, meta, ref)
        self.assertIn("m12", rec); m = rec["m12"]
        self.assertLess(abs(m["root"]["path_ratio"] - 1.0), 1e-9); self.assertLess(m["root"]["end_xy_err_m"], 1e-9)   # perfect tracking of the path
        self.assertLess(abs(m["root"]["path_log_ratio"]), 1e-9); self.assertAlmostEqual(m["root"]["net_dir_cos"], 1.0, places=9)   # new direction-safe keys on the synth run (a travelling reference)
        fl0 = M.flatten(m); self.assertEqual(fl0["root_path_log_ratio"], m["root"]["path_log_ratio"]); self.assertEqual(fl0["root_net_dir_cos"], m["root"]["net_dir_cos"])
        self.assertTrue(any("hf/lead" in x for x in m["missing"]))                                                      # no qcmd / qt arrays in the old recording -> listed, not raised
        self.assertTrue(all(k not in rec for k in ("lead_rms_rad", "root_path_ratio", "root_path_log_ratio", "root_net_dir_cos")))          # diagnostic keys live under rec["m12"], existing keys unchanged
        v = [dict(r, m12=m) for r in TU.TestAggregationAndVerdict().runs()]
        a = U.agg(v); self.assertIsNotNone(a["m12"]); self.assertAlmostEqual(a["m12"]["root_path_ratio"]["mean"], 1.0)
        self.assertAlmostEqual(a["m12"]["root_path_log_ratio"]["mean"], 0.0); self.assertAlmostEqual(a["m12"]["root_net_dir_cos"]["mean"], 1.0); self.assertEqual(a["m12"]["root_net_dir_cos"]["n"], len(v))
        a2 = U.agg([dict(r, m12=dict(root=M.global_root_path(np.zeros((50, 2)), np.zeros(50), np.zeros((50, 2)), np.zeros(50)))) for r in v])  # in-place reference only: key absent, not NaN
        self.assertIsNone(a2["m12"]["root_path_log_ratio"]); self.assertIsNone(a2["m12"]["root_net_dir_cos"])
        self.assertTrue(all(any(k == c for c, _ in U.M12_COLS) for k in ("root_path_log_ratio", "root_net_dir_cos")))  # rendered in the report table
        self.assertIsNone(U.agg(TU.TestAggregationAndVerdict().runs())["m12"])                                       # runs without the block -> None, no crash
        cfg = TU.load_cfg("eval", "unified_v1")["conditions"]
        self.assertIn("V2.12", U.render_md(dict(dance="d", run="r", iteration=1, config="c", config_sha256="0" * 64, conditions=cfg, runs=v, verdict=None, gpu_crosscheck=None,
                                             by_condition={c: U.agg([r for r in v if r["cond"] == c]) for c in cfg}, by_group=dict(all=U.agg(v)))))
        fl = M.flatten(m); self.assertEqual(fl["root_path_ratio"], m["root"]["path_ratio"]); self.assertNotIn("hf_cmd_frac_mean", fl)

    def test_worker_records_the_command_path(self):
        src = (REPO / "pipeline/pmpipe/unieval_worker.py").read_text()
        for k in ("qcmd", "qt", "qref", "q0"):
            self.assertIn(f'R["{k}"][k]', src); self.assertIn(f"{k}=np.zeros((steps, 29))", src)

    def test_real_trace_reader(self):
        d = REPO / "research/v211/real/logs/logs/runs/20261204_100301"
        if not (d / "trace_compact.csv").exists():
            self.skipTest("field trace not present")
        tr = M.load_trace_compact(d)
        self.assertEqual(tr["q"].shape[1], 29); self.assertEqual(tr["q_cmd"].shape, tr["q"].shape); self.assertEqual(tr["q_policy"].shape, tr["q"].shape)
        self.assertEqual(len(tr["roll"]), len(tr["q"])); self.assertTrue((tr["seg"] == 1).sum() > 50)


if __name__ == "__main__":
    unittest.main()

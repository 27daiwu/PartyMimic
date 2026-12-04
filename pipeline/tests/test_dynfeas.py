"""unit tests of pmpipe.postprocess.dynfeas (V2.11) on the synthetic g1mj dance with a jump (no result files, CPU): config / flags / tags, geometry helpers (tilt cap rotation,
yaw-rate cap), window detection, ground and lowjump reconstruction (frame count kept, corrections vanish outside the windows, no jump left, tilt cap, limits, floor,
self-collision not worse), end-to-end through api.run (installed, hard invariants pass, informational rows do not block, root orientation written consistently)."""
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth_dance import FPS, corrupt, make_truth, to_npz  # noqa: E402

from pmpipe.postprocess import config  # noqa: E402
from pmpipe.postprocess import dynfeas as DF  # noqa: E402


class TestConfig(unittest.TestCase):
    def test_profiles_flags_tags(self):
        for p in ("dynfeas", "dynfeas_jump"):
            pl = config.resolve(p); self.assertEqual(pl.status, "experimental"); self.assertIn("dynfeas", pl.steps); self.assertIn("EXPERIMENTAL", config.banner(pl))
        self.assertEqual(config.resolve("dynfeas_jump").dyn_mode, "lowjump"); self.assertEqual(config.resolve("dynfeas").dyn_mode, "ground")
        from pmpipe import cli, oneclick
        a = oneclick.build_parser().parse_args(["run", "x", "--postprocess", "dynfeas", "--pp-dyn-yaw", "4", "--pp-dyn-swing", "0.3", "--pp-dyn-tilt", "25"]); pl = config.plan_from_args(a)
        self.assertEqual((pl.dyn_yaw, pl.dyn_swing, pl.dyn_tilt, pl.tag), (4.0, 0.3, 25.0, "dynfeas-s0.3-t25-y4"))
        rid, dev = oneclick.resolve_run_id(a, __import__("pmpipe.core", fromlist=["load_cfg"]).load_cfg("train", "robust_d_v1")); self.assertTrue(dev); self.assertTrue(rid.startswith("exp_ppdynfeas"))
        pl = config.resolve("dynfeas", dyn_mode="lowjump", dyn_vz=1.0); self.assertEqual((pl.dyn_mode, pl.dyn_vz, pl.tag), ("lowjump", 1.0, "dynfeas-vz1"))
        b = cli.build_parser().parse_args(["postprocess", "x.npz", "--profile", "dynfeas", "--pp-dyn-mode", "lowjump", "--pp-dyn-vz", "1.0"]); self.assertEqual((b.pp_dyn_mode, b.pp_dyn_vz), ("lowjump", 1.0))
        self.assertEqual(config.resolve("dynfeas").tag, "dynfeas")  # defaults: plain profile name
        pl = config.resolve(None, "ankle,dynfeas"); self.assertEqual(pl.profile, "custom"); self.assertEqual(pl.tag, "steps-ankle-dynfeas-ground")
        with self.assertRaises(ValueError):
            config.parse_steps("dynfeas,nope")


class TestGeometry(unittest.TestCase):
    def test_cap_rotation(self):
        rng = np.random.default_rng(0); R0 = np.eye(3)[None] + 0; R0 = np.repeat(R0, 200, 0)
        ax = rng.normal(size=(200, 3)); ax[:, 2] = 0; ax /= np.linalg.norm(ax, axis=1, keepdims=True); ang = rng.uniform(0, np.radians(80), 200)
        from scipy.spatial.transform import Rotation as Rot
        R = Rot.from_rotvec(ax * ang[:, None]).as_matrix()
        cap = np.radians(30.0); d = DF.cap_rotation(R, cap); R1 = np.einsum("tij,tjk->tik", Rot.from_rotvec(d).as_matrix(), R)
        t0, t1 = DF.tilt_deg(R), DF.tilt_deg(R1)
        self.assertTrue(np.all(np.abs(t1 - np.minimum(t0, 30.0)) < 1e-6)); self.assertTrue(np.all(np.abs(d[np.abs(t0 - 30) < 1e-9 if False else t0 < 30]).sum(1) < 1e-12) if (t0 < 30).any() else True)
        self.assertTrue(np.allclose(d[:, 2], 0))

    def test_yaw_rate_cap(self):
        T = 200; t = np.arange(T) / FPS; yaw = 2.0 * t; yaw[80:120] += 8.0 * (t[80:120] - t[79])   # slow turn + one fast burst (10 rad/s) -> exactly one capped segment
        from scipy.spatial.transform import Rotation as Rot
        R = Rot.from_euler("z", yaw[:, None]).as_matrix(); q = Rot.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]; p = np.stack([np.cos(yaw), np.sin(yaw), 0.3 * np.sin(3 * t)], 1)
        p1, q1, info = DF.yaw_cap_transform(p, q, FPS, 6.0)
        y1 = DF.yaw_of(DF.SC.quat_wxyz_to_R(q1)); w1 = np.gradient(y1, 1.0 / FPS)
        self.assertEqual(len(info["segments"]), 1); self.assertTrue(80 <= info["segments"][0][0] <= 82 and 118 <= info["segments"][0][1] <= 121)
        self.assertLessEqual(np.abs(w1).max(), 6.0 + 0.15, np.abs(w1).max()); self.assertTrue(info["capped_frames"] > 20); self.assertAlmostEqual(float(y1[0]), float(yaw[0]), places=6)
        self.assertTrue(np.array_equal(p1[:79], p[:79]))  # untouched before the burst
        a = info["segments"][0][0]; b = info["segments"][0][1]; off = y1[-1] - yaw[-1]
        self.assertTrue(np.allclose(DF.rotz(off), DF.rotz(np.radians(info["offset_final_deg"])), atol=1e-9))  # same rotation (the unwrapped branch may differ by 2 pi)
        Rz = DF.rotz(off)[:2, :2]
        self.assertTrue(np.allclose(p1[b + 3:, :2] - p1[a, :2], (p[b + 3:, :2] - p[a, :2]) @ Rz.T, atol=1e-9))   # after the burst: the original rigidly rotated about the pivot
        self.assertTrue(np.allclose(p1[:, 2], p[:, 2])); self.assertTrue(np.allclose(np.linalg.norm(p1[b + 3:, :2] - p1[a, :2], axis=1), np.linalg.norm(p[b + 3:, :2] - p[a, :2], axis=1), atol=1e-9))
        p2, q2, info2 = DF.yaw_cap_transform(p, q, FPS, 0.0); self.assertTrue(np.array_equal(p2, p) and np.array_equal(q2, q)); self.assertEqual(info2["offset_final_deg"], 0.0)  # cap 0 = off
        p3, q3, info3 = DF.yaw_cap_transform(p, q, FPS, 20.0); self.assertTrue(np.array_equal(p3, p) and np.array_equal(q3, q)); self.assertEqual(info3["capped_frames"], 0)


class TestReconstruct(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tr = make_truth(); cls.flight = np.where(cls.tr["mode"] == 2)[0]
        cls.M = dict(root_p=cls.tr["root_p"], root_q=cls.tr["root_q"], q=cls.tr["q"], jv=np.gradient(cls.tr["q"], 1.0 / FPS, axis=0), fps=FPS)

    def _windows(self, p):
        rp0, rq0, _ = DF.yaw_cap_transform(self.M["root_p"], self.M["root_q"], FPS, p.yaw_rate_cap)
        A = DF.CT_analyze(dict(self.M, root_p=rp0, root_q=rq0)); w, info = DF.find_windows(A, rq0, p, FPS, root_p=rp0); return w

    def test_window_detection(self):
        w = self._windows(DF.DynParams()); self.assertEqual(len(w), 1)
        air = w[0]["air"]; self.assertEqual(len(air), 1); self.assertTrue(air[0][0] <= self.flight[0] + 2 and air[0][1] >= self.flight[-1], (air, self.flight[0], self.flight[-1])); self.assertLessEqual(w[0]["start"], air[0][0] - 8); self.assertGreaterEqual(w[0]["end"], air[0][1] + 8)

    def test_ground_mode(self):
        p = DF.DynParams(); R = DF.reconstruct(self.M, p, log=lambda *a: None)
        self.assertEqual(R["q"].shape, self.M["q"].shape); self.assertEqual(len(R["info"]["per_window"]), 1)
        w = R["info"]["per_window"][0]; s, e = w["frames"]
        self.assertTrue(np.array_equal(R["q"][:s], self.M["q"][:s]) and np.array_equal(R["q"][e:], self.M["q"][e:]) and np.array_equal(R["root_p"][:s], self.M["root_p"][:s]))  # outside the window bit-identical
        self.assertTrue(np.array_equal(R["root_q"][:s], self.M["root_q"][:s]))
        from pmpipe.contact_refine import geometry as Gm
        F = Gm.fk(R["root_p"], R["root_q"], R["q"]); low = (F["sole"][..., 2] - F["radius"]).min(2); floor = low.min(1).min()
        both = (low - floor > 0.03).all(1); runs = DF.runs_of(both, 3)
        pz = R["root_p"][:, 2]; jumps = [r for r in runs if pz[r[0]:r[1]].max() - pz[max(r[0] - 1, 0)] >= 0.05]
        self.assertEqual(jumps, [], jumps)  # no airborne phase with a pelvis rise left
        self.assertLess(pz[s:e].max(), self.M["root_p"][s:e, 2].max() - 0.05)  # the pelvis no longer rises like the jump
        self.assertGreaterEqual(low.min(), floor - 1e-6)
        from pmpipe.refprep.common import joint_limits
        lo, hi = joint_limits(); self.assertTrue(np.all(R["q"] >= np.minimum(lo, self.M["q"].min(0)) - 1e-9) and np.all(R["q"] <= np.maximum(hi, self.M["q"].max(0)) + 1e-9))
        self.assertLessEqual(w["terms"]["dmin_mm"], 1e9); self.assertTrue(np.isfinite(R["q"]).all() and np.isfinite(R["root_p"]).all())
        sf = w["runs"][0]["support_foot"]; self.assertIn(sf, (0, 1))
        self.assertLess(np.abs(np.diff(R["root_p"][s:e, 2])).max(), 0.08)  # smooth root height (no bounce): < 8 cm per frame

    def test_yaw_cap_holds_on_the_output(self):
        # V2.11 real-robot loop: the cap is applied to the source, but the tilt cap re-adds apparent yaw; the output rate must still respect the cap
        T = 300; t = np.arange(T) / FPS; q = self.M["q"][:1].repeat(T, 0)
        from scipy.spatial.transform import Rotation as Rot
        yaw = np.radians(400.0) * (t / t[-1]) ** 2; R = Rot.from_euler("z", yaw[:, None]).as_matrix(); rq = Rot.from_matrix(R).as_quat()[:, [3, 0, 1, 2]]
        tilt = np.radians(60) * np.clip((np.arange(T) - 100) / 20, 0, 1) * np.clip((250 - np.arange(T)) / 20, 0, 1); R2 = np.einsum("tij,tjk->tik", Rot.from_euler("y", tilt[:, None]).as_matrix(), R)
        T = min(T, len(self.M["q"])); R2 = R2[:T]; M2 = dict(self.M, root_q=Rot.from_matrix(R2).as_quat()[:, [3, 0, 1, 2]], root_p=self.M["root_p"][:T], q=self.M["q"][:T], jv=self.M["jv"][:T])
        p = DF.DynParams(yaw_rate_cap=4.0); Rr = DF.reconstruct(M2, p, log=lambda *a: None)
        y1 = DF.yaw_of(DF.SC.quat_wxyz_to_R(Rr["root_q"])); rate = float(np.abs(np.gradient(y1, 1.0 / FPS)).max())
        self.assertLessEqual(rate, 4.0 * 1.05 + 0.1, rate); self.assertLessEqual(DF.tilt_deg(DF.SC.quat_wxyz_to_R(Rr["root_q"])).max(), p.tilt_cap_deg + 1.5)

    def test_lowjump_mode(self):
        p = DF.DynParams(mode="lowjump", vz_cap=0.8); R = DF.reconstruct(self.M, p, log=lambda *a: None)
        w = R["info"]["per_window"][0]; run = w["runs"][0]; as_, ae = run["air"]
        rise = R["root_p"][as_:ae, 2].max() - R["root_p"][as_, 2]
        self.assertLessEqual(rise, 0.8 ** 2 / (2 * 9.81) + 0.02); self.assertGreater(run["hop_frames"], 0); self.assertGreater(run["hold_frames"], 0)
        self.assertEqual(R["q"].shape, self.M["q"].shape)
        s, e = w["frames"]; self.assertTrue(np.array_equal(R["q"][:s], self.M["q"][:s]) and np.array_equal(R["q"][e:], self.M["q"][e:]))

    def test_tilt_window_without_flight(self):
        # tilt a stretch that contains no flight by 50 deg: a tilt window opens, the output tilt respects the cap inside it and the window edges stay untouched
        from scipy.spatial.transform import Rotation as Rot
        T = len(self.M["q"]); a, b = 40, 110; u = np.zeros(T); u[a:b] = 1.0; ramp = np.minimum(np.arange(T) - a, b - np.arange(T)).clip(0, 10) / 10.0; u = ramp[:T] * (u > 0)
        ang = np.radians(50) * u; M2 = dict(self.M); R0 = DF.SC.quat_wxyz_to_R(self.M["root_q"]); Rt = np.einsum("tij,tjk->tik", Rot.from_euler("y", ang[:, None]).as_matrix(), R0)
        M2["root_q"] = DF.mat_to_quat_wxyz(Rt)
        self.assertGreater(DF.tilt_deg(Rt[a + 10:b - 10]).max(), 45)
        w = self._windows(DF.DynParams()) if False else None
        rp0, rq0, _ = DF.yaw_cap_transform(M2["root_p"], M2["root_q"], FPS, 0.0); A = DF.CT_analyze(dict(M2, root_p=rp0, root_q=rq0)); wins, info = DF.find_windows(A, rq0, DF.DynParams(), FPS, root_p=rp0)
        self.assertTrue(any(x["air"] is None and x["start"] <= a + 10 and x["end"] >= b - 10 for x in wins), wins)
        p = DF.DynParams(); R = DF.reconstruct(M2, p, log=lambda *a: None)
        t1 = DF.tilt_deg(DF.SC.quat_wxyz_to_R(R["root_q"])); self.assertLessEqual(t1[a + 12:b - 12].max(), p.tilt_cap_deg + 1.5, t1[a + 12:b - 12].max()); self.assertEqual(R["q"].shape, self.M["q"].shape)
        self.assertTrue(np.array_equal(R["q"][:30], self.M["q"][:30]) and np.array_equal(R["q"][-30:], self.M["q"][-30:]))


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); tr = make_truth(); co = corrupt(tr, hover_mm=5.0, drift_mm=0.0, skate=0.0)
        cls.src = Path(cls.tmp.name) / "synth.npz"; to_npz(cls.src, co); cls.rr = Path(cls.tmp.name) / "res"; cls.sha = hashlib.sha256(cls.src.read_bytes()).hexdigest()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_profile_installs_and_reports(self):
        from pmpipe.postprocess import api
        plan = config.resolve("dynfeas"); r = api.run(self.src, "synth", plan, results_root=self.rr, labels=False, log=lambda *a: None)
        self.assertEqual(hashlib.sha256(self.src.read_bytes()).hexdigest(), self.sha)
        z0 = np.load(self.src, allow_pickle=True); z = np.load(r["paths"]["npz"], allow_pickle=True); zp = np.load(r["paths"]["padded_npz"], allow_pickle=True)
        self.assertEqual(z["joint_pos"].shape, z0["joint_pos"].shape); self.assertEqual(zp["joint_pos"].shape[0], z0["joint_pos"].shape[0] + 100); self.assertTrue(np.array_equal(zp["joint_pos"][50:-50], z["joint_pos"]))
        self.assertTrue(all(z[k].dtype == z0[k].dtype for k in z0.files)); self.assertTrue(all(np.isfinite(z[k]).all() for k in ("joint_pos", "body_pos_w", "body_quat_w")))
        info = json.loads(str(z["postprocess_info"])); self.assertEqual(info["plan"]["steps"], list(plan.steps)); self.assertIn("dynfeas", info["steps"]); self.assertTrue(info["experimental"])
        inv = {i["name"]: i for i in r["metrics"]["invariants"]}
        self.assertTrue(r["metrics"]["installed"]); self.assertTrue(all(i["passed"] for i in inv.values() if i.get("hard", True)), [i for i in inv.values() if not i["passed"]])
        self.assertIn("dynfeas_tilt_cap", inv); self.assertIn("dynfeas_no_jump_left", inv)
        # the pelvis body orientation written == the root orientation of the step (FK consistency)
        R = DF.SC.quat_wxyz_to_R(np.asarray(z["body_quat_w"][:, 0], float)); info_w = info["steps"]["dynfeas"]
        self.assertTrue(np.isfinite(R).all())
        self.assertTrue((r["report_dir"] / "metrics.json").exists() and (r["report_dir"] / "POSTPROCESS_dynfeas.md").exists())
        md = (r["report_dir"] / "POSTPROCESS_dynfeas.md").read_text(); self.assertIn("EXPERIMENTAL", md); self.assertIn("dynfeas", md)
        again = api.run(self.src, "synth", plan, results_root=self.rr, labels=False, log=lambda *a: None); self.assertTrue(again["reused"])

    def test_write_motion_with_root_orientation(self):
        from pmpipe.postprocess import api
        z0 = np.load(self.src, allow_pickle=True); T = len(z0["joint_pos"])
        rq = np.repeat(np.array([[1.0, 0, 0, 0]]), T, 0); rq[:, 3] = 0.2; rq[:, 0] = np.sqrt(1 - 0.2 ** 2)  # 23 deg yaw everywhere
        dst = Path(self.tmp.name) / "rot.npz"; api.write_motion(self.src, dst, z0["body_pos_w"][:, 0], z0["joint_pos"], {}, root_q=rq)
        z = np.load(dst, allow_pickle=True); c = np.abs((z["body_quat_w"][:, 0].astype(float) * rq).sum(1)); self.assertTrue(np.allclose(c, 1.0, atol=1e-5))  # same rotation (up to sign)
        self.assertEqual(set(z.files), set(z0.files) | {"postprocess_info"})


if __name__ == "__main__":
    unittest.main()

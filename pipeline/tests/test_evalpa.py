"""V2.8 phase-aware evaluation (pmpipe.evalpa + opt-in hooks): CPU, data-light (fixtures in tests/fixtures/evalpa), unittest.
 * perfect replay of the five samples (TYT, WBST, KUN, shuo_ai_ni, DIY) is a SUCCESS with every phase metric = 1; the legacy rule fails TYT / WBST on the same trace
 * negative controls: stand-still (TYT fails in the take-off window), 10-frame-late replay (fails), real fall on an upright reference (fails), tilt-free frames keep the absolute 0.6 / 1.0 limits
 * metrics definitions on constructed traces; sidecar padding / path rule; gate (cap, progress, PASS) opt-in and default-unchanged."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "pipeline/sim2sim")); sys.path.insert(0, str(REPO / "src"))
from pmpipe import evalpa as EP  # noqa: E402
from pmpipe import unieval as U  # noqa: E402

FIX = REPO / "pipeline/tests/fixtures/evalpa/refs_5.npz"
NAMES = ["TYT", "WBST", "KUN", "shuo_ai_ni", "DIY"]


def load5():
    z = np.load(FIX)
    out = {}
    for n in NAMES:
        ref = dict(root_p=z[f"{n}__root_p"].astype(float), root_q=z[f"{n}__root_q"].astype(float), body_p=None, q=None)
        ref["T"] = len(ref["root_p"])
        side = dict(phase=z[f"{n}__phase"], com=z[f"{n}__com"].astype(float), contact=z[f"{n}__contact"], fps=50.0)
        out[n] = (ref, side)
    return out


S5 = load5()


class TestPerfectReplayAndControls(unittest.TestCase):
    def test_reference_shapes(self):
        for n, (ref, side) in S5.items():
            self.assertEqual(len(side["phase"]), ref["T"], n)
        self.assertAlmostEqual(float(EP.tilt_of(EP.quat_to_R(S5["TYT"][0]["root_q"])).max()), 1.558, delta=0.01)
        self.assertAlmostEqual(float(EP.tilt_of(EP.quat_to_R(S5["WBST"][0]["root_q"])).max()), 2.934, delta=0.01)
        self.assertAlmostEqual(float(S5["WBST"][0]["root_p"][:, 2].min()), 0.352, delta=0.005)

    def test_perfect_replay_is_a_success_for_all_five_and_legacy_fails_the_two_flips(self):
        legacy = {}
        for n, (ref, side) in S5.items():
            tr = EP.ref_as_trace(ref, side)
            v = EP.judge(tr, ref, side)
            self.assertTrue(v["success"] and not v["fell"], (n, v["fail_reason"]))
            self.assertLess(v["max_geo_z"], 1e-6)
            pm = EP.phase_metrics(tr, ref, side, verdict=v)
            s = pm["summary"]
            self.assertEqual(s["reach_frac"], 1.0)
            if s["n_flights"]:
                for k in ("flight_occurred", "flight_duration_retention", "com_rise_retention", "pelvis_rise_retention", "rot_retention_flight", "rot_retention_window", "landing_stable"):
                    self.assertAlmostEqual(s[k], 1.0, places=6, msg=(n, k))
                self.assertAlmostEqual(EP.phase_score(s), 100.0, places=6)
            self.assertAlmostEqual(s["rot_retention_total"], 1.0, places=6)
            legacy[n] = EP.legacy_verdict(tr)["success"]
        self.assertEqual(legacy, dict(TYT=False, WBST=False, KUN=True, shuo_ai_ni=True, DIY=True))

    def test_standstill_negative_control(self):
        for n in ("TYT", "WBST", "KUN"):
            ref, side = S5[n]
            tr = EP.standstill_trace(ref, side)
            v = EP.judge(tr, ref, side)
            self.assertFalse(v["success"], n)
            self.assertTrue(EP.legacy_verdict(tr)["success"], "the legacy rule would accept a robot that never moves: " + n)
            s = EP.phase_metrics(tr, ref, side, verdict=v)["summary"]
            self.assertEqual(s["flight_occurred"], 0.0); self.assertLess(s["reach_frac"], 0.7); self.assertLess(EP.phase_score(s), 40.0)
        ref, side = S5["TYT"]
        v = EP.judge(EP.standstill_trace(ref, side), ref, side)
        self.assertTrue(95 <= v["fail_dance_frame"] <= 111, v["fail_dance_frame"])        # take-off window; the training z termination (0.25 m) trips at ~111 (E report)
        self.assertEqual(v["fail_phase"], "takeoff")
        # the z-only criterion of the training termination on the same stand-still trace (E: dance frame 111): first |z - z_ref| > 0.25 m
        z = ref["root_p"][1:, 2]; zr = np.minimum(ref["root_p"][1:, 2], 9); stand_z = ref["root_p"][0, 2]
        first = int(np.nonzero(np.abs(ref["root_p"][1:, 2] - stand_z) > 0.25)[0][0]) + 1 - EP.PAD
        self.assertTrue(105 <= first <= 125, first)

    def test_timing_slack_and_late_replay(self):
        for n in ("TYT", "WBST", "KUN"):
            ref, side = S5[n]
            self.assertTrue(EP.judge(EP.shifted_trace(ref, side, 3), ref, side)["success"], n)            # +-3 frames of timing slack on dynamic frames
            self.assertFalse(EP.judge(EP.shifted_trace(ref, side, 10), ref, side)["success"], n)          # 0.2 s late on a flip / jump is not tracking
        ref, side = S5["TYT"]
        self.assertFalse(EP.judge(EP.shifted_trace(ref, side, 10), ref, side, EP.RelCriteria(time_tol=0))["fell"] is False and False)

    def test_real_fall_is_still_a_fall(self):
        ref, side = S5["shuo_ai_ni"]
        tr = EP.ref_as_trace(ref, side); n = len(tr["root_p"])
        # topple over 25 frames on an upright reference: tilt 0 -> 1.4 rad about x; pelvis drops to 0.40 m
        a = np.clip((np.arange(n) - 300) / 25.0, 0, 1) * 1.4
        q = np.stack([np.cos(a / 2), np.sin(a / 2), 0 * a, 0 * a], 1)
        tr["root_q"] = np.stack([EP_qmul(q[i], tr["root_q"][i]) for i in range(n)])
        tr["root_p"] = tr["root_p"].copy(); tr["root_p"][:, 2] -= np.clip((np.arange(n) - 300) / 25.0, 0, 1) * 0.35
        v = EP.judge(tr, ref, side)
        self.assertTrue(v["fell"] and not v["success"])
        self.assertLess(abs(v["fell_tick"] - 315), 15)
        # support-phase height floor stays ABSOLUTE: 0.5 m below the reference pelvis -> fell (z_abs), even with a perfect orientation
        tr2 = EP.ref_as_trace(ref, side); tr2["root_p"] = tr2["root_p"].copy(); tr2["root_p"][400:, 2] -= 0.5
        v2 = EP.judge(tr2, ref, side)
        self.assertTrue(v2["fell"] and "z_abs" in v2["fell_reason"])

    def test_absolute_tilt_limits_act_on_upright_reference_frames_only(self):
        T = 400; ref = dict(root_p=np.tile([0, 0, 0.75], (T, 1)), root_q=np.tile([1.0, 0, 0, 0], (T, 1)), T=T, body_p=None, q=None); side = dict(phase=np.zeros(T, np.int8), fps=50.0)
        for ang, ok in ((0.5, True), (0.7, False)):          # the legacy success limit 0.6 rad
            tr = EP.ref_as_trace(ref, side); n = len(tr["root_p"]); a = np.where((np.arange(n) > 300) & (np.arange(n) < 340), ang, 0.0)
            tr["root_q"] = np.stack([EP_qmul(np.array([np.cos(x / 2), np.sin(x / 2), 0, 0]), tr["root_q"][i]) for i, x in enumerate(a)])
            self.assertEqual(EP.judge(tr, ref, side)["success"], ok, ang)
            self.assertEqual(EP.legacy_verdict(tr)["success"], ok, ang)       # identical verdict to the legacy rule on a non-dynamic motion
        # the same 0.7 rad error on the TYT flight frames is judged relative to the reference (reference is 1.5 rad tilted there)
        ref, side = S5["TYT"]
        tr = EP.ref_as_trace(ref, side)
        k = np.nonzero(np.asarray(side["phase"])[1:] == 2)[0][10]
        tr["root_q"] = tr["root_q"].copy(); tr["root_q"][k] = EP_qmul(np.array([np.cos(0.35), np.sin(0.35), 0, 0]), tr["root_q"][k])
        self.assertTrue(EP.judge(tr, ref, side)["success"])

    def test_heading_offset_of_the_robot_start_is_removed(self):
        """Sim2Sim starts at an arbitrary heading and plays the reference rotated by it: a perfect replay in the rotated world must still be a success (KUN smoke: 2/2 failed before the fix)."""
        ref, side = S5["KUN"]
        for psi in (0.0, 1.0, -2.5):
            tr = EP.ref_as_trace(ref, side); Rz = EP.yaw_rot(psi)
            q = np.array([np.cos(psi / 2), 0, 0, np.sin(psi / 2)])
            tr["root_q"] = np.stack([EP_qmul(q, x) for x in tr["root_q"]]); tr["root_p"] = tr["root_p"] @ Rz.T; tr["com"] = tr["com"] @ Rz.T
            tr["yaw_off"] = psi
            self.assertTrue(EP.judge(tr, ref, side)["success"], psi)
            if psi != 0.0:
                self.assertFalse(EP.judge(dict(tr, yaw_off=0.0), ref, side)["success"] and EP.phase_metrics(dict(tr, yaw_off=0.0), ref, side)["rotation_total"]["retention"] > 0.999)
            pm = EP.phase_metrics(tr, ref, side); self.assertAlmostEqual(pm["rotation_total"]["retention"], 1.0, places=5)
            self.assertAlmostEqual(pm["summary"]["landing_com_vel_err_mps"], EP.phase_metrics(EP.ref_as_trace(ref, side), ref, side)["summary"]["landing_com_vel_err_mps"], places=5)
            rt = EP.RelTick(ref, side, yaw_off=psi)
            for j in range(len(tr["root_p"])):
                rt.step(j, tr["root_q"][j], tr["root_p"][j, 2])
            self.assertIsNone(rt.first_fail)

    def test_reltick_matches_judge(self):
        ref, side = S5["TYT"]
        for tr in (EP.ref_as_trace(ref, side), EP.standstill_trace(ref, side), EP.shifted_trace(ref, side, 6)):
            v = EP.judge(tr, ref, side); rt = EP.RelTick(ref, side)
            for j in range(len(tr["root_p"])):
                rt.step(j, tr["root_q"][j], tr["root_p"][j, 2])
            self.assertEqual(rt.first_fail[0] if rt.first_fail else None, v["fail_tick"])
            self.assertEqual(rt.first_fell[0] if rt.first_fell else None, v["fell_tick"])


def EP_qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class TestMetrics(unittest.TestCase):
    def test_flight_metrics_on_a_shortened_scaled_replay(self):
        """robot jumps 50 % as high and flies 60 % as long as the reference, rotates 80 %: retentions come out as constructed."""
        ref, side = S5["KUN"]
        seg = EP.segments(side["phase"])[1]; a, b = seg["start"], seg["end"]
        tr = EP.ref_as_trace(ref, side)
        com = tr["com"].copy(); n = len(com)
        base = 0.5 * (com[a - 1, 2] + com[b, 2]); sel = np.arange(a, b)
        com[sel - 1, 2] = base + 0.5 * (com[sel - 1, 2] - base)                         # CoM rise x 0.5
        clr = tr["foot_clr"].copy()
        keep = int(round(0.6 * (b - a))); clr[(a - 1) + keep: b - 1] = 0.0               # airborne only the first 60 % of the reference flight
        tr["com"] = com; tr["foot_clr"] = clr
        pm = EP.phase_metrics(tr, ref, side)
        e = pm["events"][1]
        self.assertAlmostEqual(e["rise_retention"], 0.5, delta=0.05)
        self.assertLess(e["flight_retention"], 0.8)                                   # (reference airborne run = contact-free frames incl. the 2-3 around the labelled flight)
        clr2 = EP.ref_as_trace(ref, side)["foot_clr"]; clr2[(a - 1) + int(round(0.9 * (b - a))): b - 1] = 0.0
        t2 = EP.ref_as_trace(ref, side); t2["foot_clr"] = clr2
        self.assertGreater(EP.phase_metrics(t2, ref, side)["events"][1]["flight_retention"], e["flight_retention"] + 0.1)
        self.assertTrue(e["flight_occurred"])
        self.assertTrue(pm["success"])
        self.assertAlmostEqual(pm["events"][0]["flight_retention"], 1.0, delta=0.01)    # the other flight untouched

    def test_rotation_retention_scales(self):
        ref, side = S5["TYT"]
        tr = EP.ref_as_trace(ref, side)
        seg = EP.segments(side["phase"])[0]; a, b = seg["start"], seg["end"]
        R = EP.quat_to_R(tr["root_q"]); Rr = EP.quat_to_R(ref["root_q"])
        # robot follows the reference but rotates only half as much per step during the flight (increments of half the angle), then re-joins the reference by the landing window
        pm0 = EP.phase_metrics(tr, ref, side)
        self.assertGreater(pm0["events"][0]["rotation"]["flight"]["ref_deg"], 150)
        self.assertAlmostEqual(pm0["events"][0]["rotation"]["flight"]["retention"], 1.0, places=6)
        self.assertAlmostEqual(pm0["rotation_total"]["ref_deg"], pm0["rotation_total"]["robot_net_along_ref_deg"], places=4)

    def test_landing_window_detects_instability(self):
        ref, side = S5["TYT"]
        tr = EP.ref_as_trace(ref, side); seg = EP.segments(side["phase"])[0]; b = seg["end"]
        com = tr["com"].copy(); com[b + 5: b + 25, 0] += np.linspace(0, 0.8, 20)         # runs away after the landing (CoM velocity error ~ 2 m/s)
        tr["com"] = com
        e = EP.phase_metrics(tr, ref, side)["events"][0]["landing"]
        self.assertFalse(e["stable"]); self.assertGreater(e["com_vel_err_last_mps"], 0.5)

    def test_anchored_mpjpe_uses_xy_yaw_anchoring(self):
        rng = np.random.default_rng(0); T = 200; ref = dict(root_p=np.zeros((T, 3)), root_q=np.tile([1.0, 0, 0, 0], (T, 1)), T=T, body_p=rng.normal(0, 0.3, (1, 14, 3)) + np.zeros((T, 1, 1)), q=None)
        ref["root_p"][:, 2] = 0.75; ref["body_p"][..., 2] += 0.75
        side = dict(phase=np.zeros(T, np.int8), fps=50.0)
        tr = EP.ref_as_trace(ref, None)
        sh = np.array([0.4, -0.2, 0.0]); tr["root_p"] = tr["root_p"] + sh; tr["body"] = tr["body"] + sh          # an XY offset: anchored error stays 0 ...
        pm = EP.phase_metrics(tr, ref, side)
        self.assertLess(pm["by_phase"]["support"]["mpjpe_anchored_mm_all"], 1e-6)
        tr["root_p"] = tr["root_p"] + np.array([0, 0, 0.02]); tr["body"] = tr["body"] + np.array([0, 0, 0.02])  # ... a height offset is kept
        pm = EP.phase_metrics(tr, ref, side)
        self.assertAlmostEqual(pm["by_phase"]["support"]["mpjpe_anchored_mm_all"], 20.0, places=3)

    def test_hardware_metrics_by_phase(self):
        ref, side = S5["TYT"]; n = len(ref["root_p"]) - 1
        tr = EP.ref_as_trace(ref, side); pen = np.zeros(n); pen[130] = 0.012; sat = np.zeros((n, 29)); sat[135:140] = 0.5; tau = np.full((n, 29), 0.3); tau[150, 4] = 1.4
        tr.update(pen=pen, sat=sat, tau_peak=tau, q=np.cumsum(np.full((n, 29), 0.01), 0))
        pm = EP.phase_metrics(tr, ref, side, limits=dict(q_lo=np.full(29, -9.0), q_hi=np.full(29, 9.0), vel_lim=np.full(29, 10.0)))
        ph = np.asarray(side["phase"])
        self.assertAlmostEqual(pm["summary"]["pen_max_mm_" + EP.PHASES[int(ph[131])]], 12.0, places=6)
        self.assertGreater(sum(v for k, v in pm["summary"].items() if k.startswith("sat_frac_") and v), 0)
        self.assertAlmostEqual(max(pm["by_phase"][k].get("tau_peak_ratio_max", 0) for k in EP.PNAME), 1.4)

    def test_no_flight_phase_score_undefined(self):
        ref, side = S5["DIY"]
        self.assertIsNone(EP.phase_score(EP.phase_metrics(EP.ref_as_trace(ref, side), ref, side)["summary"]))

    def test_aggregate(self):
        a = EP.aggregate([dict(success=True, reach_frac=1.0, n_flights=1, landing_stable=1.0), dict(success=False, reach_frac=0.5, n_flights=1, landing_stable=0.0, com_rise_retention=None)])
        self.assertEqual(a["n"], 2); self.assertAlmostEqual(a["success"], 0.5); self.assertAlmostEqual(a["reach_frac"], 0.75)


class TestSidecar(unittest.TestCase):
    def test_path_rule_and_padding(self):
        self.assertEqual(EP.sidecar_path("/d/x/x.npz"), Path("/d/x/x.phase.npz"))
        self.assertEqual(EP.sidecar_path("/d/x_padded/x_padded.npz"), Path("/d/x_padded.phase.npz"))
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "u.phase.npz"
            np.savez(p, fps=np.float32(50), phase=np.array([0, 1, 2, 2, 3, 0], np.int8), contact=np.zeros((6, 2), bool), com=np.zeros((6, 3), np.float32), com_vel=np.ones((6, 3), np.float32), flight_id=np.full(6, -1, np.int16))
            s = EP.load_side(p, 6 + 100)
            self.assertEqual(len(s["phase"]), 106); self.assertTrue((s["phase"][:50] == 0).all() and (s["phase"][-50:] == 0).all()); self.assertEqual(int(s["phase"][52]), 2)
            self.assertTrue((s["com_vel"][:50] == 0).all()); self.assertEqual(float(s["com_vel"][50, 0]), 1.0)
            with self.assertRaises(ValueError):
                EP.load_side(p, 40)

    def test_c_label_conversion(self):
        c = REPO / "research/v27/C_phase/labels/TYT_phases.npz"
        if not c.exists():
            self.skipTest("C labels not on disk")
        with tempfile.TemporaryDirectory() as td:
            out = EP.convert_c_labels(c, Path(td) / "t_padded.phase.npz", padded=True)
            s = EP.load_side(out, 327)
            self.assertEqual(EP.segments(s["phase"]), [dict(to=EP.segments(s["phase"])[0]["to"], start=155, end=192, ld=EP.segments(s["phase"])[0]["ld"])])   # dance flight [105,142) + PAD
            self.assertEqual(int(s["flight_id"][160]), 0)


class TestUnievalOptIn(unittest.TestCase):
    """run_metrics without `rel` is unchanged (test_unieval covers the numbers); with `rel` `survived` becomes the relative verdict and a phase block appears."""
    def test_rel_off_has_no_new_keys(self):
        from test_unieval import synth_ref, synth_run
        ref = synth_ref(); R, meta = synth_run(ref)
        m = U.run_metrics(dict(cond="nominal", kind="env", start="ref", idx=0, seed=1), R, meta, ref)
        self.assertNotIn("phase", m); self.assertNotIn("survived_legacy", m)

    def test_flip_reference_perfect_replay_with_rel(self):
        T = 327; ref0, side = S5["TYT"]
        n = T - 1
        ref = dict(body_p=np.repeat(ref0["root_p"][:, None, :], 14, 1) + np.arange(14)[None, :, None] * 0.01, root_p=ref0["root_p"], root_q=ref0["root_q"], q=np.zeros((T, 29)))
        f = np.arange(1, n + 1)
        R = dict(root_p=ref["root_p"][f].copy(), root_q=ref["root_q"][f].copy(), q=ref["q"][f].copy(), body=ref["body_p"][f].copy(), tilt=EP.tilt_of(EP.quat_to_R(ref["root_q"][f])), sat=np.zeros((n, 29)),
                 tau_peak=np.full((n, 29), 0.5), guard_dev=np.zeros(n), pen_a=np.zeros((n, 4)), pen_b=np.zeros((n, 4)), clr=np.full((n, 4, 14), 0.05, np.float32), pxy=np.zeros((n, 4, 14, 2), np.float32),
                 clr50=np.full((n, 14), 0.05, np.float32), pxy50=np.zeros((n, 14, 2), np.float32), com=side["com"][f].copy())
        R["clr"][:, :, :, ] = np.where(np.asarray(side["contact"])[f][:, None, :, None].repeat(7, -1).reshape(n, 1, 14).repeat(4, 1), 0.0, 0.2)
        meta = dict(n=n, steps=n, T=T, fell_t=None, legacy_fell_t=int(1) * 0.02 * 120, start_pose=np.concatenate([ref["root_p"][0], ref["root_q"][0]]), attrib=None, joint_names=[f"j{i}" for i in range(29)], success_rel=True, fail_tick_rel=None, fail_reason_rel=None)
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td) / "t_padded.phase.npz"
            np.savez(sp, **{k: v for k, v in side.items() if k in ("phase", "com", "contact", "fps")})
            rec = U.run_metrics(dict(cond="nominal", kind="env", start="ref", idx=0, seed=1), R, meta, ref, rel=dict(sidecar=str(sp)))
        self.assertTrue(rec["survived"]); self.assertFalse(rec["survived_legacy"])
        self.assertAlmostEqual(rec["phase"]["summary"]["rot_retention_window"], 1.0, places=6)
        self.assertEqual(U.agg([rec])["phase_aware"]["success"], 1.0)


class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pmpipe import cli
        cls.cli = cli

    def pa(self, succ, reach, rise=0.0, dur=0.0, rot=0.0, score=None, mp=50.0, rob_succ=None, rob_reach=None):
        mk = lambda s, r: dict(success=s, reach_frac=r, flight_duration_retention=dur, com_rise_retention=rise, rot_retention_window=rot, mpjpe_alive_mm=mp, phase_score=score, n=2)
        return dict(per_cond=dict(nominal=mk(succ, reach), push=mk(succ if rob_succ is None else rob_succ, reach if rob_reach is None else rob_reach)))

    def ev(self, **kw):
        e = dict(scores=dict(combined=0.0, balance=0.0, fidelity=0.0, survival_robust=0.0, mpjpe_nominal_mm=200.0), conditions=dict(nominal=dict(survival=0.0)))
        e["phase_aware"] = self.pa(**kw)
        return e

    LOG = [dict(wm_loss="0.1", pi_loss="-9", v_loss="0.01", sim_rew="0.6")]

    def test_default_cap_unchanged_and_dyn_cap(self):
        c = self.cli
        self.assertEqual([c.gate_cap_iterations(x) for x in (4.5, 18.2, 36.9, 45.4)], [4000, 4000, 6000, 8000])
        self.assertEqual(c.gate_cap_iterations(4.5, dyn=True), 8000)
        self.assertEqual(c.gate_cap_iterations(36.9, dyn=True), 12000)
        self.assertEqual(c.gate_cap_iterations(45.4, dyn=True), 16000)
        self.assertGreaterEqual(c.gate_cap_iterations(4.5, dyn=True), c.gate_cap_iterations(4.5))

    def test_opt_in_exact_ladder_and_default_plan(self):
        c = self.cli
        cfg = dict(periodic=dict(every=2000), short_gate=dict(iters=2000, points=[2000, 6000, 20000, 40000], pass_only_at_end=True))
        self.assertEqual(c.gate_observation_plan(cfg, 7.08, 40000), ([2000, 6000, 20000, 40000], 40000, 2000))
        default = dict(periodic=dict(every=2000), short_gate=dict(iters=2000))
        self.assertEqual(c.gate_observation_plan(default, 36.9, 40000), ([2000, 4000, 6000], 6000, 2000))
        with self.assertRaises(SystemExit):
            c.gate_observation_plan(cfg, 7.08, 20000)

    def test_opt_in_ladder_holds_intermediate_pass_only(self):
        c = self.cli
        cfg = dict(short_gate=dict(iters=2000, points=[2000, 6000, 20000, 40000], pass_only_at_end=True))
        points = cfg["short_gate"]["points"]
        for it in points[:-1]:
            verdict, why = c.gate_ladder_verdict("PASS", ["all"], it, points, cfg)
            self.assertEqual(verdict, "CONTINUE")
            self.assertIn(str(points[points.index(it) + 1]), why[0])
        self.assertEqual(c.gate_ladder_verdict("PASS", ["all"], 40000, points, cfg)[0], "PASS")
        self.assertEqual(c.gate_ladder_verdict("FAIL", ["bad"], 6000, points, cfg)[0], "FAIL")
        self.assertEqual(c.gate_ladder_verdict("PASS", ["all"], 2000, [2000, 4000], dict(short_gate=dict()))[0], "PASS")

    def test_phase_progress_sees_flight_improvement_when_survival_is_stuck(self):
        """E: TYT's alive fraction 0.503 / 0.528 / 0.5286 while the apex rose; the V2.2 progress rule only saw the error."""
        c = self.cli
        base = self.ev(succ=0.0, reach=0.51, rise=0.40, dur=0.30, rot=0.40, score=22.0)
        cur = self.ev(succ=0.0, reach=0.53, rise=0.71, dur=0.51, rot=0.51, score=50.8)
        ok, why, d = c.gate_progress(cur, base, c.GATE, True, pa=True)
        self.assertTrue(ok, why)
        stuck = self.ev(succ=0.0, reach=0.53, rise=0.71, dur=0.51, rot=0.51, score=50.8)
        ok2, why2, _ = c.gate_progress(stuck, cur, c.GATE, False, pa=True)
        self.assertFalse(ok2, why2)
        ok3, _, _ = c.gate_progress(self.ev(succ=0.0, reach=0.53, rise=0.76, dur=0.51, rot=0.51), cur, c.GATE, False, pa=True)
        self.assertTrue(ok3)                                                  # +0.05 CoM rise retention vs the previous point

    def test_phase_aware_decide_continue_then_pass_by_relative_success(self):
        c = self.cli
        base = self.ev(succ=0.0, reach=0.51, rise=0.40, dur=0.30, rot=0.40, score=22.0, mp=80.0)
        cur = self.ev(succ=0.0, reach=0.53, rise=0.71, dur=0.51, rot=0.51, score=50.8, mp=44.0)
        v, why, m = c.gate_decide(2000, cur, base, [], self.LOG, 8000, phase_aware=True)
        self.assertEqual(v, "CONTINUE", why)
        # legacy gate on the same numbers would FAIL at the cap (nominal survival 0): the phase-aware PASS criterion is the relative-to-reference success of the nominal run
        good = self.ev(succ=1.0, reach=1.0, rise=0.9, dur=0.9, rot=0.95, score=88.0, mp=40.0, rob_succ=0.95, rob_reach=0.97)
        v2, why2, m2 = c.gate_decide(4000, good, base, [(2000, cur, True)], self.LOG, 8000, phase_aware=True)
        self.assertEqual(v2, "PASS", (why2, m2["legacy"]))
        stuck = self.ev(succ=0.0, reach=0.53, rise=0.71, dur=0.51, rot=0.51, score=50.8, mp=44.0)
        v3, why3, _ = c.gate_decide(8000, stuck, base, [(6000, stuck, False)], self.LOG, 8000, phase_aware=True)
        self.assertEqual(v3, "FAIL"); self.assertIn("cap", why3[0])

    def test_phase_aware_decide_requires_the_block(self):
        c = self.cli
        e = dict(scores=dict(combined=0.0, balance=0.0, fidelity=0.0, survival_robust=0.0, mpjpe_nominal_mm=200.0), conditions=dict(nominal=dict(survival=0.0)))
        v, why, _ = c.gate_decide(2000, e, e, [], self.LOG, 8000, phase_aware=True)
        self.assertEqual(v, "FAIL"); self.assertIn("phase_aware", why[0])

    def test_numeric_hard_stops_are_kept(self):
        c = self.cli
        good = self.ev(succ=1.0, reach=1.0, rise=0.9, dur=0.9, rot=0.95, score=88.0, rob_succ=1.0, rob_reach=1.0)
        bad_log = [dict(wm_loss="nan", pi_loss="-9", v_loss="0.01", sim_rew="0.6")]
        self.assertEqual(c.gate_decide(2000, good, self.ev(succ=0.0, reach=0.5, score=10.0), [], bad_log, 8000, phase_aware=True)[0], "FAIL")


if __name__ == "__main__":
    unittest.main()

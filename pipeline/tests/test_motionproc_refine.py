"""unit tests of pmpipe.motionproc.refine / guards (V2.8 A2) on the synthetic g1mj dance (one ballistic jump, known truth) + the V2.7-D negative controls.
run: PYTHONPATH=pipeline:src:pipeline/tests .venv/bin/python -m unittest pipeline/tests/test_motionproc_refine.py   (no pytest needed)"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth_dance import corrupt, make_truth, to_npz  # noqa: E402

from pmpipe.motionproc import guards as GD  # noqa: E402
from pmpipe.motionproc import phase as PH  # noqa: E402
from pmpipe.motionproc import refine as RF  # noqa: E402
from pmpipe.motionproc.io import Motion  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
_CACHE = {}


def synth(spin=False):
    """(Motion, phase labels, tmpdir).  corrupt() adds a hover / ground drift and xy skating (what the refinement should repair); ``spin`` adds a 360 deg yaw turn during the flight."""
    key = ("s", spin)
    if key not in _CACHE:
        tr = corrupt(make_truth())
        if spin:
            from scipy.spatial.transform import Rotation as R
            fl = np.where(tr["mode"] == 2)[0]; T = len(tr["q"]); yaw = np.zeros(T); yaw[fl[0]:fl[-1] + 1] = np.linspace(0, 2 * np.pi, len(fl)); yaw[fl[-1] + 1:] = 2 * np.pi
            q = R.from_rotvec(np.stack([np.zeros(T), np.zeros(T), yaw], 1)).as_quat()[:, [3, 0, 1, 2]]; tr = dict(tr, root_q=q)
        d = tempfile.mkdtemp(); p = to_npz(d + "/s.npz", tr); m = Motion.load(p)
        _CACHE[key] = (m, PH.label_motion(m)["labels"], d)
    return _CACHE[key]


def state(m):
    return dict(root_pos=m.root_pos.copy(), root_quat=m.root_quat_wxyz.copy(), q=m.joint_pos.copy())


def make_guard(spec="refine", spin=False):
    m, lab, _ = synth(spin); fl = GD.flights_from_phases(lab)
    return m, lab, fl, GD.Guard(GD.guard_spec(spec), dict(state(m), fps=m.fps), fl, contact=lab["contact"].astype(bool), phase=lab["phase"].astype(int), masks=GD.derive_masks(lab))


class TestPhaseBookkeeping(unittest.TestCase):
    def test_flights_and_masks_from_sidecar(self):
        m, lab, _ = synth(); fl = GD.flights_from_phases(lab)
        self.assertEqual(len(fl), 1); f = fl[0]; self.assertLess(f["to"], f["start"]); self.assertLess(f["end"], f["ld"]); self.assertGreater(f["rise_m"], 0.05)
        M = GD.derive_masks(lab)
        self.assertTrue((M["edit_level"][f["start"]:f["end"]] == 2).all())                        # flight frozen
        self.assertTrue((M["edit_level"][f["to"]:f["start"]] >= 1).all() and (M["edit_level"][f["end"]:f["ld"]] >= 1).all())  # windows rigid-only
        self.assertTrue(M["forbid_smoothing"][f["to"]:f["ld"]].all()); self.assertFalse(M["forbid_smoothing"][0].any())
        self.assertTrue(M["forbid_ground_snap"][f["start"]:f["end"]].all())

    def test_mask_edit_check_detects_flight_flattening(self):
        m, lab, _ = synth(); M = GD.derive_masks(lab); f = GD.flights_from_phases(lab)[0]
        rp1 = m.root_pos.copy(); rp1[f["start"]:f["end"], 2] -= np.hanning(f["end"] - f["start"]) * 0.05
        self.assertTrue(len(GD.check_edit_masks(M, m.root_pos, rp1)) > 0)
        rp2 = m.root_pos.copy(); rp2[:, 2] -= 0.02                                              # constant shift is fine
        self.assertEqual(GD.check_edit_masks(M, m.root_pos, rp2), [])


class TestRefineStep(unittest.TestCase):
    def test_default_ops_and_toggles(self):
        c = RF.merge_cfg(None); self.assertEqual(c["ops"], ["vel", "floor"])          # D: vel(outside windows) + floor; slip / ballistic default OFF
        self.assertEqual(RF.merge_cfg(dict(slip=True))["ops"], ["vel", "floor", "slip"]); self.assertEqual(RF.merge_cfg(dict(vel=False))["ops"], ["floor"])
        self.assertEqual(RF.merge_cfg(dict(ops="floor,ballistic"))["ops"], ["floor", "ballistic"]); self.assertEqual(RF.merge_cfg(dict(floor_cap_m=0.03))["params"]["floor_cap_m"], 0.03)

    def test_refine_repairs_support_and_keeps_flight(self):
        m, lab, _ = synth(); out, info = RF.refine(m, lab, dict(ops="vel,floor,slip"))
        self.assertEqual(info["status"], "REFINED"); self.assertTrue(info["guard_all_pass"], [g for g in info["guard"] if not g["passed"]])
        b, a = info["before"], info["after"]
        self.assertGreater(max(b["support_float_mm"]), 5.0); self.assertTrue(all(abs(x - 1.0) < 0.5 for x in a["support_float_mm"]))   # hover repaired to +1 mm margin
        self.assertEqual(a["penetration_all_geoms_mm"], 0.0); self.assertTrue(np.array_equal(out.root_quat_wxyz, m.root_quat_wxyz))         # orientation untouched
        f0, f1 = b["flights"][0], a["flights"][0]
        self.assertLessEqual(abs(f1["com_rise_m"] - f0["com_rise_m"]), 0.1 * f0["com_rise_m"]); self.assertAlmostEqual(f1["takeoff_vcom"][2], f0["takeoff_vcom"][2], delta=0.1)
        self.assertEqual(f1["frames_labelled"], f0["frames_labelled"]); self.assertIn("refine", out.meta["steps"])
        self.assertTrue(np.array_equal(m.root_pos, synth()[0].root_pos))                           # input motion not modified

    def test_flight_root_z_is_rigid_and_ramp_lands_in_support(self):
        m, lab, _ = synth(); f = GD.flights_from_phases(lab)[0]
        out, info = RF.refine(m, lab, dict(ops="floor")); dz = out.root_pos[:, 2] - m.root_pos[:, 2]
        seg = dz[f["to"]:f["end"] + 1]; t = np.arange(len(seg)); lin = np.polyval(np.polyfit(t, seg, 1), t)
        self.assertLess(np.abs(seg - lin).max() * 1000, 5.0)                                        # rigid + linear through take-off / flight
        dv = np.abs(np.diff(dz) * m.fps)[f["end"]:]; self.assertLess(dv.max(), 0.06)                # landing ramp adds <= ~0.05 m/s
        self.assertEqual(np.abs(np.diff(dz)[f["start"]:f["end"]]).max() * m.fps < 0.06, True)       # nothing inside the flight window beyond the rigid shift

    def test_vel_blend_not_inside_protected_window(self):
        m, lab, _ = synth(); q = m.joint_pos.copy(); f = GD.flights_from_phases(lab)[0]
        i = 5; q[f["start"] + 4, i] += 0.8; q[f["start"] + 5, i] -= 0.8                           # velocity spike INSIDE the flight, one outside
        k = 40; q[k, i] += 0.8; q[k + 1, i] -= 0.8
        m2 = m.replace(joint_pos=q); out, info = RF.refine(m2, lab, dict(ops="vel", guard=False))
        self.assertTrue(np.array_equal(out.joint_pos[f["to"] - 3:f["ld"] + 3], q[f["to"] - 3:f["ld"] + 3]))   # protected window keeps the original joints
        self.assertGreater(np.abs(out.joint_pos[k - 2:k + 4] - q[k - 2:k + 4]).max(), 0.05)       # spike outside is limited

    def test_rotation_untouched_with_spin(self):
        m, lab, _ = synth(spin=True); out, info = RF.refine(m, lab, dict(ops="vel,floor,slip,ballistic"))
        self.assertTrue(np.array_equal(out.root_quat_wxyz, m.root_quat_wxyz)); b, a = info["before"], info["after"]
        self.assertAlmostEqual(a["rot_cum_world_z_deg"], b["rot_cum_world_z_deg"], places=6); self.assertGreater(abs(b["rot_cum_world_z_deg"]), 300)

    def test_disable_everything_is_identity(self):
        m, lab, _ = synth(); out, info = RF.refine(m, lab, dict(ops=[])); self.assertIs(out, m); self.assertTrue(info["status"].startswith("UNCHANGED"))

    def test_registry(self):
        from pmpipe.motionproc import api
        self.assertIn("refine", api.STEPS); self.assertIs(api.STEPS["refine"], RF.step_refine)
        m, lab, _ = synth(); res = PH.label_motion(m)
        out, info = api.STEPS["refine"](m, res, dict(refine=dict(ops="vel,floor")), dict(log=lambda *_: None))
        import json
        json.dumps(info); self.assertEqual(info["verdict"], "REFINED"); self.assertIn("phase_drift", info)     # JSON-serialisable info incl. boundary drift

    def test_process_end_to_end(self):
        from pmpipe.motionproc import api
        m, lab, d = synth(); od = Path(d) / "proc"
        rep = api.process(d + "/s.npz", od, steps=("phase", "refine"), cfg=dict(figs=False, refine=dict(ops="vel,floor,slip")), log=lambda *_: None)
        self.assertTrue((od / "s_mp.npz").exists() and (od / "s_mp.phase.npz").exists() and (od / "s_mp_padded.phase.npz").exists())
        self.assertIn("refine", rep["steps"] if isinstance(rep.get("steps"), dict) else str(rep))


class TestNegativeControls(unittest.TestCase):
    """V2.7 D negative controls: harmful outputs (what ground_curve / repair / smoothing / slow-down do) must be REJECTED and rolled back."""

    def candidate(self, m, lab, kind):
        f = GD.flights_from_phases(lab)[0]; s = state(m); a, b = f["start"], f["end"]
        if kind == "flatten_flight":              # 'ground curve': pelvis pushed down into the flight (kills apex rise)
            s["root_pos"][a - 3:b + 3, 2] -= np.hanning(b - a + 6) * 0.08
        elif kind == "lowpass_root_z":            # 'repair': 4 Hz Z low-pass
            from scipy.ndimage import gaussian_filter1d
            s["root_pos"][:, 2] = gaussian_filter1d(s["root_pos"][:, 2], 3.0, mode="nearest")
        elif kind == "ramp_in_flight":            # 'rigid_in_windows': different shifts at the two ends = linear velocity injection (+0.5 m/s)
            s["root_pos"][a - 3:b + 3, 2] += np.linspace(0, -0.075 * (b - a + 6) / 25, b - a + 6) * 6
        elif kind == "soften_landing":            # landing smoothed
            from scipy.ndimage import gaussian_filter1d
            s["root_pos"][b - 2:b + 12, 2] = gaussian_filter1d(s["root_pos"][b - 6:b + 16, 2], 4.0, mode="nearest")[4:18]
        elif kind == "slowdown_flight":           # time warp: flight 15 -> 20 frames (0.3 -> 0.4 s)
            src = np.arange(len(s["q"])); T = len(src); n2 = int(round((b - a) * 1.33))
            tw = np.concatenate([np.arange(a), a + np.arange(n2) / 1.33, b + np.arange(T)])[:T].clip(0, T - 1).astype(float)     # flight slowed down, same length
            for k in ("root_pos", "q"):
                s[k] = np.stack([np.interp(tw, src, s[k][:, j]) for j in range(s[k].shape[1])], 1)
            s["root_quat"] = np.stack([np.interp(tw, src, s["root_quat"][:, j]) for j in range(4)], 1)
        elif kind == "pen":                       # penetration
            s["root_pos"][:, 2] -= 0.02
        elif kind == "orientation":
            s["root_quat"][a:b] = np.array([0.9, 0.0, 0.0, 0.43589]) / np.linalg.norm([0.9, 0.0, 0.0, 0.43589])
        elif kind == "joint_spike":
            s["q"][40, 3] += 1.0; s["q"][41, 3] -= 1.0
        return s

    def test_harmful_candidates_rejected_and_rolled_back(self):
        m, lab, fl, g = make_guard()
        prev = state(m)
        for kind in ("flatten_flight", "lowpass_root_z", "ramp_in_flight", "soften_landing", "slowdown_flight", "pen", "orientation", "joint_spike"):
            cand = self.candidate(m, lab, kind); new, rep = g.try_step(kind, prev, cand, intermediate=False)
            with self.subTest(kind=kind):
                self.assertFalse(rep["accepted"], f"{kind} should be rejected: {rep['reasons']}"); self.assertGreater(len(rep["reasons"]), 0)
                self.assertIs(new, prev)                                                           # automatic roll-back to the previous state

    def test_rejection_reasons_name_the_invariant(self):
        m, lab, fl, g = make_guard()
        rep = g.check(self.candidate(m, lab, "flatten_flight")); txt = " | ".join(rep["reasons"]); self.assertIn("apex rise", txt)
        rep = g.check(self.candidate(m, lab, "orientation")); self.assertIn("orientation", " | ".join(rep["reasons"]))
        rep = g.check(self.candidate(m, lab, "pen")); self.assertIn("penetration", " | ".join(rep["reasons"]))
        rep = g.check(self.candidate(m, lab, "joint_spike")); self.assertIn("joint velocity", " | ".join(rep["reasons"]))

    def test_source_itself_passes(self):
        m, lab, fl, g = make_guard(); self.assertTrue(g.check(state(m))["passed"])

    def test_harmful_op_in_refine_is_reverted_and_output_equals_source(self):
        m, lab, _ = synth(); s = self.candidate(m, lab, "flatten_flight"); p = tempfile.mktemp(suffix=".npz"); np.savez(p, root_p=s["root_pos"], q=s["q"])
        out, info = RF.refine(m, lab, dict(ops=["file:" + p]))
        self.assertEqual(info["status"], "REJECTED_ALL_OPS(source unchanged)"); self.assertIs(out, m); self.assertEqual(len(info["ops_reverted"]), 1); self.assertIn("apex rise", " ".join(info["ops_reverted"][0]["reasons"]))
        os.remove(p)

    def test_final_guard_failure_falls_back_to_source(self):
        m, lab, _ = synth(); s = self.candidate(m, lab, "pen"); p = tempfile.mktemp(suffix=".npz"); np.savez(p, root_p=s["root_pos"], q=s["q"])
        out, info = RF.refine(m, lab, dict(ops=["file:" + p]))      # penetration is only judged on the final result -> 'ALL(final guard)'
        self.assertIs(out, m); self.assertTrue(any(r["op"].startswith("ALL") for r in info["ops_reverted"])); os.remove(p)

    @unittest.skipUnless((REPO / "research/v27/D_refine/scratch/harm/WBST_refprep.ground_curve.npz").exists() and (REPO / "research/v27/data/wbst/wbst/wbst.npz").exists(), "V2.7 D scratch data not present")
    def test_d_negative_controls_on_real_wbst(self):
        m = Motion.load(REPO / "research/v27/data/wbst/wbst/wbst.npz"); lab = PH.label_motion(m)["labels"]; fl = GD.flights_from_phases(lab)
        g = GD.Guard(GD.guard_spec("refine"), dict(state(m), fps=m.fps), fl, contact=lab["contact"], phase=lab["phase"], masks=GD.derive_masks(lab))
        for name in ("refprep.ground_curve", "contact_refine.full", "postprocess.ground"):      # D: WBST rejects (apex rise 0 / 57 / 21 %)
            z = np.load(REPO / f"research/v27/D_refine/scratch/harm/WBST_{name}.npz"); rep = g.check(dict(root_pos=z["root_p"], root_quat=m.root_quat_wxyz, q=z["q"]), skip=("penetration",))
            with self.subTest(name=name):
                self.assertFalse(rep["passed"]); self.assertIn("apex rise", " ".join(rep["reasons"]))
        z = np.load(REPO / "research/v27/D_refine/scratch/harm/WBST_refprep.velocity0.9.npz") if (REPO / "research/v27/D_refine/scratch/harm/WBST_refprep.velocity0.9.npz").exists() else None
        if z is not None:                                                                        # D: joint-only op retains 100 % -> accepted
            self.assertTrue(g.check(dict(root_pos=z["root_p"], root_quat=m.root_quat_wxyz, q=z["q"]))["passed"])


class TestReconSpec(unittest.TestCase):
    def reshape(self, m, lab, frac):
        f = GD.flights_from_phases(lab)[0]; s = state(m); a, b = f["start"], f["end"]
        bump = np.zeros(len(s["q"])); n = b - a; bump[a:b] = 1 - ((np.arange(n) - (n - 1) / 2) / ((n + 1) / 2)) ** 2
        s["root_pos"][:, 2] -= frac * f["rise_m"] * bump; return s

    def test_spec_lists_allowed_changes(self):
        sp = GD.guard_spec("recon"); d = sp.to_dict()
        self.assertTrue(sp.declared_required); self.assertGreaterEqual(len(d["allowed_changes"]), 5); self.assertIn("silent (undeclared) shortening of a flight", d["forbidden_changes"])
        self.assertFalse(sp.thresholds["orientation_identical"]); self.assertEqual(GD.guard_spec("refine").name, "refine")
        self.assertEqual(GD.guard_spec("recon", joint_dev_deg=10.0).thresholds["joint_dev_deg"], 10.0)
        with self.assertRaises(KeyError):
            GD.guard_spec("nope")

    def test_recon_requires_declaration(self):
        m, lab, fl, g = make_guard("recon"); cand = self.reshape(m, lab, 0.20)
        rep = g.check(cand); self.assertFalse(rep["passed"]); self.assertIn("apex rise", " ".join(rep["reasons"]))              # silent rise reduction rejected
        rep = g.check(cand, declared=dict(com_rise_frac=[-0.20])); fails = [c for c in rep["checks"] if not c["passed"] and "rise" in c["name"]]
        self.assertEqual(fails, [], fails)                                                                                        # declared -20 % rise accepted
        rep = g.check(self.reshape(m, lab, 0.20), declared=dict(com_rise_frac=[-0.50])); self.assertTrue(any("rise" in c["name"] and not c["passed"] for c in rep["checks"]))  # declaration must match the actual change

    def test_recon_keeps_other_guards(self):
        m, lab, fl, g = make_guard("recon"); s = self.reshape(m, lab, 0.0); s["root_pos"][:, 2] -= 0.02
        rep = g.check(s); self.assertFalse(rep["passed"]); self.assertIn("penetration", " ".join(rep["reasons"]))               # penetration still a hard rule
        s = state(m); s["q"][40, 3] += 1.0; s["q"][41, 3] -= 1.0; self.assertFalse(g.check(s)["passed"])                          # joint velocity may not increase
        m2, lab2, fl2, g2 = make_guard("recon", spin=True); s = state(m2); f = fl2[0]; s["root_quat"][f["start"]:f["end"]] = s["root_quat"][f["start"]]            # 360 deg removed silently
        rep = g2.check(s); self.assertFalse(rep["passed"]); self.assertIn("rotation", " ".join(rep["reasons"]))

    def test_recon_flight_count_must_match(self):
        m, lab, fl, g = make_guard("recon"); s = state(m); s["root_pos"][:, 2] = s["root_pos"][:, 2].min()  # no flight any more
        self.assertFalse(g.check(s)["passed"])


class TestEndToEnd(unittest.TestCase):
    def test_save_sidecar_and_phase_drift(self):
        m, lab, d = synth(); out, info = RF.refine(m, lab, dict(ops="vel,floor"), dict(redetect=lambda mm: PH.label_motion(mm)["labels"]))
        sv = out.save(Path(d) / "out" / "x_mp.npz", padded=True); m2 = Motion.load(sv["npz"]); res2 = PH.label_motion(m2); PH.write_sidecars(m2, res2, sv["npz"], sv["padded_npz"])
        self.assertTrue(PH.sidecar_path(sv["npz"]).exists() and PH.sidecar_path(sv["padded_npz"]).exists())
        pd = RF.phase_drift(lab, res2["labels"]); self.assertEqual(pd["n_flights"], [1, 1]); self.assertLessEqual(pd["max_boundary_shift_frames"], 2)
        self.assertEqual(info["phase_drift"]["n_flights"], [1, 1]); self.assertEqual(Motion.load(sv["padded_npz"]).num_frames, m.num_frames)   # padded loads back stripped
        prov = out.provenance(); self.assertEqual(prov["source_npz_sha256"], m.meta["source_sha256"]); self.assertIn("refine", prov["steps"])


if __name__ == "__main__":
    unittest.main()

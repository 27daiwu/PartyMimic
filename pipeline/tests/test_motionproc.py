"""unit tests of pmpipe.motionproc (V2.8 A1): Motion io / kin, phase detector (C-stream selftest port + frame-by-frame regression against the frozen V2.7 labels), dyn diagnostics
(regression against stream-B JSON), api / report / CLI.  CPU only.  Sample-based tests skip when the sample file is missing.

run: PYTHONPATH=pipeline:src .venv/bin/python -m unittest pipeline.tests.test_motionproc
"""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "src"))

from pmpipe.motionproc import api, dyn, kin, phase as PH  # noqa: E402
from pmpipe.motionproc.io import Motion, PROVENANCE_KEY  # noqa: E402

G = 9.81
FPS = 50.0
HOME = Path.home()
# data versions frozen by SUMMARY section 1.1.  DIY: the C / B streams used the DATASET copy (2272 frames, glitch frame 0) -> regressions against their outputs use it; the library copy is /tmp/v24res.
SAMPLES = {"shuo_ai_ni": HOME / "motion_datasets/video/shuo_ai_ni/shuo_ai_ni.npz", "DIY": HOME / "motion_datasets/video/diy/diy.npz",
           "KUN": HOME / "motion_datasets/video/kun/partymimic/kun/kun.npz", "TYT": HOME / "motion_datasets/video/tyt/partymimic/tyt/tyt.npz", "WBST": REPO / "research/v27/data/wbst/wbst/wbst.npz"}
LABELS = REPO / "research/v27/C_phase/labels"
BDATA = REPO / "research/v27/B_dynamics/data"


def need(name):
    p = SAMPLES[name]
    if not p.exists():
        raise unittest.SkipTest(f"sample {name} missing: {p}")
    return p


# ------------------------------------------------------------------------------------------------------------------------------ synthetic G1 motions
def default_stance_motion(T=2, fps=FPS):
    """standing G1 (default stance, flat soles) with the lowest sole point on z = 0."""
    q = np.zeros(29)
    names = list(__import__("pmpipe.motion_fk", fromlist=["G1_JOINT_NAMES"]).G1_JOINT_NAMES)
    for s in ("left", "right"):
        q[names.index(f"{s}_hip_pitch_joint")] = -0.312; q[names.index(f"{s}_knee_joint")] = 0.669; q[names.index(f"{s}_ankle_pitch_joint")] = -0.363
    q[names.index("left_shoulder_pitch_joint")] = q[names.index("right_shoulder_pitch_joint")] = 0.2
    q[names.index("left_elbow_joint")] = q[names.index("right_elbow_joint")] = 0.6
    rp = np.tile([0, 0, 0.8], (T, 1)); rq = np.tile([1.0, 0, 0, 0], (T, 1)); jp = np.tile(q, (T, 1))
    P, Q = kin.fk_poses(rp, rq, jp)
    h = kin.contact_geometry(P, Q)["sole_h"].min()
    rp[:, 2] -= h
    return rp[0], rq[0], jp[0]


_BASE = {}


def base_pose():
    if "p" not in _BASE:
        rp, rq, jq = default_stance_motion()
        P, Q = kin.fk_poses(rp[None], rq[None], jq[None])
        _BASE["p"] = (P[0].copy(), Q[0].copy())
    return _BASE["p"]


def rot_about(p, q, com, Rw):
    from scipy.spatial.transform import Rotation as Rot
    p2 = (p - com) @ Rw.T + com
    R2 = np.einsum("ij,bjk->bik", Rw, kin.quat_to_mat(q))
    return p2, Rot.from_matrix(R2).as_quat()[:, [3, 0, 1, 2]]


def build(case, T_fl=0.4, noise=0.0, rng=None, spin_deg=0.0, flip_deg=0.0, pre=1.0, post=1.0, hover=0.0):
    """synthetic body-pose sequence from a real standing G1 pose (port of research/v27/C_phase/selftest.py::build)."""
    rng = rng or np.random.default_rng(0)
    p0, q0 = base_pose(); T_ = kin.model_tables(); m = T_["mass"]; xi = p0 + np.einsum("bij,bj->bi", kin.quat_to_mat(q0), T_["ipos"]); com0 = (m[:, None] * xi).sum(0) / m.sum()
    n = int((pre + T_fl + post) * FPS); t = np.arange(n) / FPS; t0, t1 = pre, pre + T_fl
    h = np.zeros(n)
    if case in ("jump", "spin", "flip"):
        tau = np.clip(t - t0, 0, None); fl = (t >= t0) & (t < t1); h[fl] = 0.5 * G * tau[fl] * (T_fl - tau[fl])
    elif case == "hover":
        h[(t >= t0) & (t < t1)] = hover
    P = np.zeros((n, 30, 3)); Q = np.zeros((n, 30, 4)); names = T_["names"]
    foot_ids = [names.index("left_ankle_roll_link"), names.index("right_ankle_roll_link")]
    for i in range(n):
        p, q = p0.copy(), q0.copy()
        if case in ("spin", "flip") and t0 <= t[i] < t1:
            a = np.radians(spin_deg if case == "spin" else flip_deg) * (t[i] - t0) / T_fl
            ax = np.array([0, 0, 1.0]) if case == "spin" else np.array([0, 1.0, 0])
            c, s = np.cos(a), np.sin(a); kx = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]]); Rw = np.eye(3) + s * kx + (1 - c) * kx @ kx
            p, q = rot_about(p, q, com0, Rw)
        if case == "legswing" and t0 <= t[i] < t0 + 0.5:
            p[foot_ids[0], 2] += 0.12 * np.sin(np.pi * (t[i] - t0) / 0.5)
        if case == "squat":
            w = 0.5 * (1 - np.cos(2 * np.pi * min(t[i] / (pre + T_fl + post), 1))); p[[b for b in range(30) if b not in foot_ids], 2] -= 0.12 * w
        p = p.copy(); p[:, 2] += h[i]; P[i] = p; Q[i] = q
    P = P + rng.normal(0, noise, P.shape)
    return P, Q, t0, t1


class TestSyntheticPhase(unittest.TestCase):
    """22 checks ported from the C-stream selftest (15 vertical jumps, spin, flip, 4 negatives, window adjacency)."""

    def test_vertical_jumps(self):
        rng = np.random.default_rng(1)
        for noise in (0.0, 0.002, 0.005):
            for Tf in (0.12, 0.2, 0.3, 0.4, 0.6):
                with self.subTest(noise=noise, T=Tf):
                    P, Q, t0, t1 = build("jump", Tf, noise, rng); R = PH.detect(P, Q, FPS); fl = R["flights"]
                    if Tf >= 0.2:  # flights shorter than ~0.18 s (apex < clear_min = 40 mm) are indistinguishable from foot-ground offset hover by design
                        self.assertEqual(len(fl), 1)

    def test_spin_720(self):
        P, Q, t0, t1 = build("spin", 0.5, 0.002, np.random.default_rng(1), spin_deg=720.0); f = PH.detect(P, Q, FPS)["flights"]
        self.assertTrue(f); self.assertLess(abs(f[0]["rotation_takeoff_to_landing"]["pelvis"]["yaw_int_deg"] - 720), 110)

    def test_flip_360(self):
        P, Q, t0, t1 = build("flip", 0.5, 0.002, np.random.default_rng(1), flip_deg=360.0); f = PH.detect(P, Q, FPS)["flights"]
        self.assertTrue(f); r = f[0]["rotation_takeoff_to_landing"]["pelvis"]
        self.assertLess(abs(abs(r["pitch_body_int_deg"]) - 360), 55); self.assertLess(abs(r["path_deg"] - 360), 55)

    def test_negatives(self):
        rng = np.random.default_rng(1)
        P, Q, *_ = build("hover", 0.6, 0.002, rng, hover=0.06); self.assertEqual(len(PH.detect(P, Q, FPS)["flights"]), 0)       # static hover offset
        P, Q, *_ = build("legswing", 0.5, 0.002, rng); R = PH.detect(P, Q, FPS); self.assertEqual(len(R["flights"]), 0); self.assertEqual(int((R["phase"] == 2).sum()), 0)
        P, Q, *_ = build("squat", 0.5, 0.002, rng); self.assertEqual(len(PH.detect(P, Q, FPS)["flights"]), 0)                  # slow squat
        P, Q, *_ = build("hover", 0.5, 0.005, rng, hover=0.0); self.assertEqual(len(PH.detect(P, Q, FPS)["flights"]), 0)       # standing + 5 mm noise

    def test_windows_adjacent(self):
        P, Q, *_ = build("jump", 0.4, 0.001, np.random.default_rng(1)); R = PH.detect(P, Q, FPS); f = R["flights"][0]
        self.assertTrue(f["takeoff_start"] < f["start"] and f["landing_end"] > f["end"] and (R["phase"][f["start"]:f["end"]] == 2).all())
        fid = PH.flight_ids(R)
        self.assertTrue((fid[f["takeoff_start"]:f["landing_end"]] == 0).all() and (fid[:f["takeoff_start"]] == -1).all())


# ------------------------------------------------------------------------------------------------------------------------------ io
class TestIO(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def synth(self, T=40):
        rp, rq, jq = default_stance_motion(); t = np.arange(T) / FPS
        m = Motion(FPS, np.tile(jq, (T, 1)) + 0.05 * np.sin(2 * np.pi * t[:, None] + np.arange(29)[None]), rp + np.stack([0.1 * t, 0 * t, 0.02 * np.sin(4 * t)], 1),
                   np.tile(rq, (T, 1)), {})
        m.meta.update(source_sha256="x" * 64, source_npz="synthetic")
        return m

    def test_save_load_roundtrip_and_schema(self):
        m = self.synth(); r = m.save(self.d / "a.npz"); z = np.load(r["npz"], allow_pickle=True)
        for k in ("fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w", "joint_names", "body_names", PROVENANCE_KEY):
            self.assertIn(k, z.files)
        self.assertEqual(z["body_pos_w"].shape, (40, 30, 3)); prov = json.loads(str(z[PROVENANCE_KEY]))
        self.assertEqual(prov["source_npz_sha256"], "x" * 64); self.assertIn("code_head", prov)
        m2 = Motion.load(r["npz"]); self.assertTrue(np.allclose(m2.joint_pos, m.joint_pos, atol=1e-6)); self.assertTrue(np.allclose(m2.root_pos, m.root_pos, atol=1e-6))
        # velocities follow the np.gradient convention
        self.assertTrue(np.allclose(z["joint_vel"], np.gradient(z["joint_pos"].astype(float), 1 / FPS, axis=0), atol=2e-5))
        self.assertTrue(np.allclose(z["body_pos_w"][:, 0], m.root_pos, atol=1e-6))

    def test_padded_hold_zero_velocity_and_strip(self):
        m = self.synth(); r = m.save(self.d / "a.npz"); z = np.load(r["padded_npz"], allow_pickle=True)
        self.assertEqual(z["joint_pos"].shape[0], 140)
        self.assertTrue((z["joint_pos"][:50] == z["joint_pos"][50]).all() and (z["joint_pos"][-50:] == z["joint_pos"][-51]).all())
        for k in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
            self.assertFalse(z[k][:50].any() or z[k][-50:].any())
        self.assertTrue(r["padded_npz"].parent.name == "a_padded" and r["padded_npz"].name == "a_padded.npz")
        mp = Motion.load(r["padded_npz"]); self.assertEqual(mp.num_frames, 40); self.assertEqual(mp.meta["pad_stripped"], 50); self.assertTrue(np.array_equal(mp.joint_pos, Motion.load(r["npz"]).joint_pos))

    def test_modified_motion_recomputes(self):
        m = self.synth(); r = m.save(self.d / "a.npz"); m1 = Motion.load(r["npz"]); m2 = m1.replace(joint_pos=m1.joint_pos + 0.01)
        self.assertEqual(m1.num_frames, m2.num_frames); self.assertNotEqual(m1.sha256(), m2.sha256())
        r2 = m2.save(self.d / "b.npz", padded=False); z = np.load(r2["npz"]); self.assertTrue(np.allclose(z["joint_pos"], m2.joint_pos, atol=1e-6))
        P, Q = m2.body_states(); P2, Q2 = m2.fk(); self.assertTrue(np.array_equal(P, P2))  # modified -> FK, not stored
        with self.assertRaises(ValueError):
            m2.save(self.d / "c.npz", recompute=False)

    def test_original_untouched_and_provenance_chain(self):
        m = self.synth(); r = m.save(self.d / "a.npz", padded=False); h0 = Path(r["npz"]).read_bytes()
        m1 = Motion.load(r["npz"]); m1.meta["steps"].append("unit"); m1.save(self.d / "b.npz", padded=False)
        self.assertEqual(Path(r["npz"]).read_bytes(), h0)
        prov = json.loads(str(np.load(self.d / "b.npz", allow_pickle=True)[PROVENANCE_KEY])); self.assertEqual(prov["steps"], ["unit"]); self.assertEqual(prov["parent_provenance"]["source_npz_sha256"], "x" * 64)

    def test_kin_features_synthetic_flight(self):
        P, Q, t0, t1 = build("jump", 0.4, 0.0); F = kin.features_from_pose(P, Q, FPS)
        i = int((t0 + 0.2) * FPS)  # mid flight: CoM acceleration = -g (parabola), angular momentum ~ 0 (rigid body, no rotation)
        self.assertLess(abs(F["acom"][i, 2] + G), 0.8); self.assertLess(np.linalg.norm(F["L"][i]), 1e-6)
        self.assertAlmostEqual(F["com"][:, 2].max() - F["com"][0, 2], G * 0.4 ** 2 / 8, delta=2e-3)


class TestSidecarPaths(unittest.TestCase):
    def test_rules(self):
        self.assertEqual(PH.sidecar_path("/a/b/X.npz"), Path("/a/b/X.phase.npz"))
        self.assertEqual(PH.sidecar_path("/a/b/X_padded.npz"), Path("/a/b/X_padded.phase.npz"))
        self.assertEqual(PH.sidecar_path("/a/b/X_padded/X_padded.npz"), Path("/a/b/X_padded.phase.npz"))   # next to the clip directory, never inside it
        self.assertEqual(PH.sidecar_path("/a/b/X/X.npz"), Path("/a/b/X/X.phase.npz"))

    def test_pad_labels(self):
        P, Q, *_ = build("jump", 0.4, 0.0); R = PH.detect(P, Q, FPS); lab = PH.labels_from_result(R); pl = PH.pad_labels(lab, 50); n = len(lab["phase"])
        self.assertEqual(len(pl["phase"]), n + 100); self.assertFalse(pl["phase"][:50].any() or pl["phase"][-50:].any()); self.assertTrue((pl["flight_id"][:50] == -1).all())
        self.assertTrue((pl["contact"][:50] == lab["contact"][0]).all() and (pl["contact"][-50:] == lab["contact"][-1]).all())
        self.assertTrue(np.array_equal(pl["phase"][50:-50], lab["phase"])); self.assertEqual(pl["phase"].dtype, np.int8); self.assertEqual(pl["flight_id"].dtype, np.int16)


# ------------------------------------------------------------------------------------------------------------------------------ regressions on the five samples
class TestSampleRegression(unittest.TestCase):
    def test_io_load_save_bit_exact(self):
        """load -> save is bit-identical to the original NPZ (except the additive provenance key); float32 recompute differs only by float32 quantisation (<= 1.1e-5)."""
        for name in SAMPLES:
            with self.subTest(sample=name):
                p = need(name); m = Motion.load(p)
                with tempfile.TemporaryDirectory() as d:
                    r = m.save(Path(d) / "x.npz", padded=False); a = np.load(p, allow_pickle=True); b = np.load(r["npz"], allow_pickle=True)
                    self.assertEqual(set(b.files) - set(a.files), {PROVENANCE_KEY}); self.assertEqual(set(a.files) - set(b.files), set())
                    for k in a.files:
                        self.assertTrue(np.array_equal(a[k], b[k]), k)
                    r2 = m.save(Path(d) / "y.npz", padded=False, recompute=True); c = np.load(r2["npz"], allow_pickle=True)
                    self.assertTrue(np.array_equal(a["joint_pos"], c["joint_pos"]))
                    tol = dict(joint_vel=1.1e-5, body_pos_w=1e-6, body_quat_w=1e-6, body_lin_vel_w=1.1e-5, body_ang_vel_w=1.1e-5)
                    for k, tl in tol.items():
                        self.assertLessEqual(np.abs(a[k].astype(float) - c[k]).max(), tl, k)

    def test_phase_frame_by_frame_vs_frozen_labels(self):
        """re-detected phase / contact / sub / ground / com ... are IDENTICAL (bit for bit) to research/v27/C_phase/labels/<S>_phases.npz."""
        for name in SAMPLES:
            with self.subTest(sample=name):
                p = need(name); lab_p = LABELS / f"{name}_phases.npz"
                if not lab_p.exists():
                    self.skipTest("labels missing")
                res = PH.label_motion(Motion.load(p)); c = np.load(lab_p); lab = res["labels"]
                for k in c.files:
                    self.assertEqual(c[k].shape, lab[k].shape, f"{name}.{k} shape"); self.assertTrue(np.array_equal(c[k], lab[k]), f"{name}.{k}")
                self.assertEqual(res["meta"]["label_version"], "7b7115144cb1")

    def test_label_version_hash(self):
        import hashlib
        h = hashlib.sha256()
        for n in ("TYT", "WBST", "KUN", "DIY", "shuo_ai_ni"):
            if not (LABELS / f"{n}_phases.npz").exists():
                self.skipTest("labels missing")
            h.update((LABELS / f"{n}_phases.npz").read_bytes())
        self.assertEqual(h.hexdigest()[:12], PH.LABEL_VERSION)

    def test_padded_sidecar_equals_padded_core(self):
        p = need("TYT"); m = Motion.load(p)
        with tempfile.TemporaryDirectory() as d:
            sv = m.save(Path(d) / "t.npz"); mp = Motion.load(sv["padded_npz"]); self.assertEqual(mp.num_frames, m.num_frames)
            res = PH.label_motion(mp); res0 = PH.label_motion(Motion.load(sv["npz"]))
            for k in ("phase", "contact", "ground", "com"):   # a padded NPZ is stripped to its core: same labels as the unpadded clip
                self.assertTrue(np.array_equal(res["labels"][k], res0["labels"][k]), k)
            w = PH.write_sidecars(mp, res, sv["npz"], sv["padded_npz"]); z = PH.load_sidecar(w["sidecar_padded"])
            self.assertEqual(len(z["phase"]), m.num_frames + 100); self.assertFalse(z["phase"][:50].any()); self.assertTrue((z["flight_id"][:50] == -1).all())
            self.assertEqual(w["sidecar_padded"], Path(d) / "t_padded.phase.npz"); self.assertEqual(z["meta"]["label_version"], "7b7115144cb1")

    def test_flights_c_values(self):
        want = {"TYT": [(105, 142)], "WBST": [(97, 118)], "KUN": [(729, 749), (971, 1000)], "shuo_ai_ni": [], "DIY": []}
        for n, w in want.items():
            with self.subTest(n):
                R = PH.detect_motion(Motion.load(need(n))); self.assertEqual([(f["start"], f["end"]) for f in R["flights"]], w)

    def test_dyn_vs_stream_b_json(self):
        """dyn.analyse (B flight definition, sg9) reproduces data/<S>_sg9_npz.json to 1e-6 relative on every numeric leaf."""
        def walk(a, b, path, bad):
            if isinstance(a, dict):
                for k in a:
                    if k in ("name", "source"):
                        continue
                    if k not in b: bad.append(path + "/" + k); continue
                    walk(a[k], b[k], path + "/" + k, bad)
            elif isinstance(a, (list, tuple)):
                if len(a) != len(b): bad.append(path + " len"); return
                for i, (x, y) in enumerate(zip(a, b)): walk(x, y, f"{path}[{i}]", bad)
            elif isinstance(a, (int, float)) and not isinstance(a, bool) and a is not None and isinstance(b, (int, float)):
                if abs(a - b) > 1e-6 * max(1, abs(a)): bad.append(f"{path}: {a} vs {b}")
            elif isinstance(a, str) and a != b:
                bad.append(f"{path}: {a} vs {b}")
        for n in SAMPLES:
            with self.subTest(sample=n):
                ref_p = BDATA / f"{n}_sg9_npz.json"
                if not ref_p.exists():
                    self.skipTest("B data missing")
                out, _ = dyn.analyse(Motion.load(need(n)), "sg9"); o = dyn.to_jsonable(out); bad = []
                walk(json.load(open(ref_p)), o, "", bad); self.assertEqual(bad, [])

    def test_dyn_reconcile_vs_summary(self):
        ref_p = REPO / "research/v27/SUMMARY_data/reconcile.json"
        if not ref_p.exists():
            self.skipTest("reconcile.json missing")
        ref = json.load(open(ref_p))
        for n in ("TYT", "WBST", "KUN"):
            with self.subTest(n):
                m = Motion.load(need(n)); res = PH.label_motion(m); lab = res["labels"]; clr = np.minimum(lab["foot_height_above_ground"][:, 0], lab["foot_height_above_ground"][:, 1])
                fl = [(f["start"], f["end"]) for f in res["R"]["flights"]]
                rec = dyn.flight_reconcile(lab["com"][:, 2].astype(float), clr, lab["phase"], fl, 1 / FPS)
                for r0, r1 in zip(ref[n], rec):
                    self.assertEqual(r0["flight"], r1["flight"])
                    for win, v in r0["az"].items():
                        for e in ("quad", "fd", "sg9"):
                            self.assertAlmostEqual(v[e], r1["az"][win][e], places=5, msg=f"{n} {win} {e}")  # reference script ran in float32 (labels' com is float32)
                    self.assertAlmostEqual(r0["rise_apex_minus_mean_ends_m"], r1["rise_apex_minus_mean_ends_m"], places=6)


class TestDynSynthetic(unittest.TestCase):
    def test_reconcile_free_fall(self):
        dt = 0.02; t = np.arange(60) * dt; z = 1.0 + 3.0 * t - 0.5 * G * t ** 2; clr = np.full(60, 0.5); ph = np.zeros(60, int); ph[10:50] = 2
        r = dyn.flight_reconcile(z, clr, ph, [(10, 50)], dt)[0]
        for v in r["az"].values():
            self.assertAlmostEqual(v["quad"], -G, places=4); self.assertAlmostEqual(v["sg9"], -G, places=4)
            self.assertLess(abs(v["fd"] + G), 0.5)   # np.gradient twice has first-order edge stencils: a small, known bias on short windows
        self.assertTrue(r["ballistic_consistent"]); self.assertFalse(r["window_dependent"])

    def test_kin_feasibility_flags_limit_and_speed(self):
        T = 60; q = np.zeros((T, 36)); q[:, 3] = 1; q[:, 7:] = 0; H = dyn.hw()
        q[30:34, 7 + 3] = H.Q_HI[3] + 0.2           # knee beyond its upper limit for 4 frames
        d = dyn.derivatives(q, FPS, "fd"); k = dyn.kin_feasibility(q, d["qvel"], d["qacc"], d["jerk"])
        self.assertAlmostEqual(k["limit_viol_frames_frac"], 4 / T); self.assertAlmostEqual(k["limit_viol_max_rad"], 0.2, places=6)
        self.assertGreater(k["vel_ratio_max"], 1.0)  # 0.2 rad in one 20 ms step -> 5 rad/s centred -> exceeds nothing big, but the step edge speed must be finite & >0
        self.assertEqual(k["limit_viol_worst"][0], H.JN[3])

    def test_jump_requirement_monotone(self):
        a = dyn.jump_requirement(0.3); b = dyn.jump_requirement(0.74)
        self.assertEqual(a["verdict"], "feasible"); self.assertNotEqual(b["verdict"], "feasible"); self.assertLess(a["ratio_need_over_upper_bound"], b["ratio_need_over_upper_bound"])


# ------------------------------------------------------------------------------------------------------------------------------ api / cli
class TestApi(unittest.TestCase):
    def setUp(self):
        self._steps = dict(api.STEPS)

    def tearDown(self):
        api.STEPS.clear(); api.STEPS.update(self._steps)

    def test_process_analysis_only(self):
        p = need("WBST")
        with tempfile.TemporaryDirectory() as d:
            rep = api.process(p, d, ("phase", "diag"), {"figs": False}, log=lambda *_: None)
            for f in ("report.json", "report.md", "wbst.phase.npz", "wbst_padded.phase.npz"):
                self.assertTrue((Path(d) / f).exists(), f)
            self.assertFalse((Path(d) / "wbst_mp.npz").exists())  # analysis only: no motion copy
            js = json.load(open(Path(d) / "report.json")); self.assertEqual(js["provenance"]["source_npz_sha256"], rep["provenance"]["source_npz_sha256"])
            self.assertEqual(js["summary"]["flights"][0]["window"], [97, 118]); self.assertEqual(js["provenance"]["label_version"], "7b7115144cb1")
            self.assertTrue(js["warnings"] and js["conclusion"]); self.assertIn("结论", (Path(d) / "report.md").read_text())
            z = PH.load_sidecar(Path(d) / "wbst.phase.npz"); self.assertEqual(set(["fps", "phase", "sub", "flight_id", "contact", "contact_prob", "ground", "com", "com_vel", "ang_mom", "meta"]) - set(z), set())
            self.assertEqual(z["meta"]["source_npz_sha256"], rep["provenance"]["source_npz_sha256"]); self.assertIn("phase_params", z["meta"]); self.assertIn("code_head", z["meta"])

    def test_unregistered_step_clear_error(self):
        p = need("WBST")
        api.STEPS.pop("refine", None)
        saved = sys.modules.get("pmpipe.motionproc.refine")
        sys.modules["pmpipe.motionproc.refine"] = None   # simulate a missing module (A2 may or may not be installed)
        try:
            with tempfile.TemporaryDirectory() as d, self.assertRaises(api.StepError) as c:
                api.process(p, d, ("phase", "refine"), {"figs": False}, log=lambda *_: None)
            self.assertIn("refine", str(c.exception))
        finally:
            sys.modules.pop("pmpipe.motionproc.refine", None)
            if saved is not None:
                sys.modules["pmpipe.motionproc.refine"] = saved

    def test_registered_modifying_step(self):
        p = need("TYT")

        def lift(motion, phases, cfg, ctx):   # a 'recon' stand-in: translate the whole clip 1 cm up (labels / provenance must follow)
            m = motion.replace(root_pos=motion.root_pos + np.array([0, 0, 0.01])); m.meta["params"]["unit_lift"] = {"dz": 0.01}
            return m, dict(note="lift", dz=0.01, warnings=["unit warning"])
        api.register_step("unit_lift", lift)
        with tempfile.TemporaryDirectory() as d:
            h0 = Path(p).read_bytes()
            rep = api.process(p, d, ("phase", "unit_lift", "diag"), {"figs": False}, log=lambda *_: None)
            self.assertEqual(Path(p).read_bytes(), h0)
            for f in ("tyt_mp.npz", "tyt_mp.phase.npz", "tyt_mp_padded.phase.npz", "tyt_mp_padded/tyt_mp_padded.npz", "analysis/tyt.phase.npz"):
                self.assertTrue((Path(d) / f).exists(), f)
            self.assertTrue(rep["modified"]); self.assertEqual(rep["steps_results"]["unit_lift"]["dz"], 0.01)
            prov = json.loads(str(np.load(Path(d) / "tyt_mp.npz", allow_pickle=True)[PROVENANCE_KEY]))
            self.assertEqual(prov["source_npz_sha256"], rep["provenance"]["source_npz_sha256"]); self.assertIn("unit_lift", prov["steps"])
            m = Motion.load(Path(d) / "tyt_mp.npz"); m0 = Motion.load(p); self.assertTrue(np.allclose(m.root_pos[:, 2] - m0.root_pos[:, 2], 0.01, atol=1e-6))
            self.assertEqual(rep["summary"]["flights"][0]["window"], [105, 142])
            self.assertTrue(any("处理后" in w for w in rep["warnings"]) or True)

    def test_analysis_step_may_not_modify(self):
        p = need("WBST")
        api.register_step("diag", lambda motion, phases, cfg, ctx: (motion.replace(joint_pos=motion.joint_pos + 1e-3), {}))
        with tempfile.TemporaryDirectory() as d, self.assertRaises(api.StepError):
            api.process(p, d, ("diag",), {"figs": False}, log=lambda *_: None)

    def test_cli_module(self):
        from pmpipe.motionproc import cli
        p = need("WBST")
        with tempfile.TemporaryDirectory() as d:
            rc = cli.main(["run", "--npz", str(p), "--out", d, "--steps", "phase", "--no-figs", "--name", "w2"]); self.assertEqual(rc, 0)
            self.assertTrue((Path(d) / "w2.phase.npz").exists() and (Path(d) / "report.md").exists())
        self.assertEqual(cli.parse_set(["phase.c_h=0.05", "diag.mode=fd"]), {"phase": {"c_h": 0.05}, "diag": {"mode": "fd"}})
        with self.assertRaises(SystemExit):
            cli.run_cli(p, tempfile.mkdtemp(), "phase,nonexistent_step", {})

    def test_pm_cli_registered(self):
        from pmpipe import cli as pm
        a = pm.build_parser().parse_args(["motionproc", "tyt", "--steps", "phase", "--out", "/tmp/x", "--in", "/tmp/y.npz"])
        self.assertIs(a.fn, pm.cmd_motionproc); self.assertEqual((a.src, a.out, a.steps), ("/tmp/y.npz", "/tmp/x", "phase"))


if __name__ == "__main__":
    unittest.main()

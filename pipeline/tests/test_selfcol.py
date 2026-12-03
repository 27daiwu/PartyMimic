"""unit tests of the V2.10 self-collision step (pmpipe.postprocess.selfcol / feasible) on synthetic g1mj motions (no result files needed):
capsule distance correctness (numpy vs torch vs brute force), monitored pair table, detection / classification, reconstruction resolves an injected arm-arm
overlap without new collisions, touching nothing outside the windows, and the `feasible` profile through the postprocess API (invariants + experimental label)."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from synth_dance import FPS, make_truth, to_npz  # noqa: E402

from pmpipe.postprocess import api, config, feasible as FE, selfcol as SC  # noqa: E402

CROSS = {15: -0.9, 16: -0.2, 18: 1.0, 22: -0.9, 23: 0.2, 25: 1.0}  # both forearms across the chest: wrists / hands interpenetrate by ~66 mm


def inject_cross(q, a, b, ramp=15):
    q = q.copy(); T = len(q); w = np.zeros(T)
    w[a:b] = 1.0; w[a - ramp:a] = np.linspace(0, 1, ramp); w[b:b + ramp] = np.linspace(1, 0, ramp)
    for j, v in CROSS.items():
        q[:, j] = (1 - w) * q[:, j] + w * v
    return q


class TestGeometry(unittest.TestCase):
    def test_segment_distance_matches_bruteforce_and_torch(self):
        import torch
        rng = np.random.default_rng(0); P = rng.normal(size=(200, 4, 3)); P[:20, 1] = P[:20, 0]  # include degenerate (sphere) segments
        d, _, _ = SC.seg_dist(P[:, 0], P[:, 1], P[:, 2], P[:, 3])
        u = np.linspace(0, 1, 201); A = P[:, None, 0] + u[None, :, None] * (P[:, 1] - P[:, 0])[:, None]; B = P[:, None, 2] + u[None, :, None] * (P[:, 3] - P[:, 2])[:, None]
        bf = np.linalg.norm(A[:, :, None] - B[:, None], axis=-1).min((1, 2))
        self.assertTrue(np.all(d <= bf + 1e-9)); self.assertLess(np.abs(d - bf).max(), 5e-3)
        dt = FE.seg_dist_t(*(torch.tensor(P[:, k]) for k in range(4))).numpy(); self.assertLess(np.abs(dt - d).max(), 1e-4)

    def test_pair_table(self):
        T = SC.tables(); self.assertGreater(len(T["pairs"]), 300)
        self.assertEqual(set(T["klass"]), set(SC.CLASSES))
        par = SC._model().body_parentid[1:] - 1
        for i, j in T["pairs"]:  # never a parent / child pair or a same-body pair (MuJoCo does not collide those either)
            bi, bj = T["body"][i], T["body"][j]; self.assertNotEqual(bi, bj); self.assertNotEqual(par[bi], bj); self.assertNotEqual(par[bj], bi)
        P, R = SC.fk_bodies(np.array([[0, 0, 0.79]]), np.array([[1.0, 0, 0, 0]]), np.zeros((1, 29)))
        self.assertGreater(SC.pair_distances(P, R).min(), SC.STRUCT_M)  # the zero pose is collision-free


class TestReconstruction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tr = make_truth(n_steps=3, jump=False); cls.tr = tr; cls.q = inject_cross(tr["q"], 50, 80)

    def test_detects_and_classifies_injected_overlap(self):
        A = SC.analyze(self.tr["root_p"], self.tr["root_q"], self.q, FPS)
        s = A["summary"]["classes"]["arm_arm"]; self.assertLess(s["min_dist_mm"], -40); self.assertGreater(s["collision_frac"], 0)
        ev = s["events"][0]; self.assertLessEqual(ev[0], 52); self.assertGreaterEqual(ev[1], 78)

    def test_resolves_without_new_collisions_and_is_local(self):
        R = FE.reconstruct(self.tr["root_p"], self.tr["root_q"], self.q, FPS, log=lambda *a: None)
        v = R["info"]["verification"]; p = FE.FeasParams()
        self.assertGreaterEqual(R["D1"].min(), p.clearance["arm_arm"] - p.tol)       # every pair clear (30 mm default) up to the declared tolerance
        self.assertTrue(np.all(R["D1"] >= R["C"] - p.tol) == (v["relaxed_frames"] == 0)); self.assertEqual(v["floor_violations"], 0)
        self.assertTrue(np.all(R["C"] >= 0.030 - 1e-12) and np.all(R["C"] <= 0.045 + 1e-12))  # adaptive target within [base, cap]
        inside = np.zeros(len(self.q), bool)
        for a, b in R["windows"]:
            inside[a:b] = True
        self.assertTrue(np.array_equal(R["q"][~inside], self.q[~inside]))             # bit-identical outside the windows
        self.assertLess(np.abs(R["q"][:, :12] - self.q[:, :12]).max(), 0.01)          # legs essentially untouched
        dq = R["q"] - self.q; self.assertLess(np.abs(np.diff(dq, axis=0)).max(), 0.05) # smooth correction (< 2.5 rad/s added speed)


class TestProfile(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(); d = Path(cls.tmp.name); tr = make_truth(n_steps=3, jump=False)
        cls.src = to_npz(d / "synthx.npz", dict(tr, q=inject_cross(tr["q"], 50, 80))); cls.rr = d / "results"

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_feasible_profile(self):
        plan = config.resolve("feasible"); self.assertEqual(plan.status, "experimental"); self.assertIn("selfcol", plan.steps)
        r = api.run(self.src, "synthx", plan, results_root=self.rr, labels=False, log=lambda *a: None); m = r["metrics"]
        self.assertTrue(all(i["passed"] for i in m["invariants"]), [i for i in m["invariants"] if not i["passed"]])
        self.assertIn("self_collision_not_worse", {i["name"] for i in m["invariants"]}); self.assertIn("selfcol_clearance_floor", {i["name"] for i in m["invariants"]})
        sc = m["self_collision"]; self.assertGreater(sc["before"]["collision_frac"], 0); self.assertEqual(sc["after"]["collision_frac"], 0.0)
        info = json.loads(str(np.load(r["paths"]["npz"], allow_pickle=True)["postprocess_info"])); self.assertEqual(info["plan"]["steps"], ["rootdyn", "velocity", "ankle", "selfcol", "contact"])
        self.assertTrue(any("self-collision" in x["group"] for x in m["rows"]))

    def test_clearance_flag_and_tag(self):
        from pmpipe import oneclick
        a = oneclick.build_parser().parse_args(["run", "x", "--postprocess", "feasible", "--pp-selfcol-clearance", "30"])
        pl = config.plan_from_args(a); self.assertEqual(pl.selfcol_clearance_mm, 30.0); self.assertEqual(pl.tag, "feasible-c30")
        a = oneclick.build_parser().parse_args(["run", "x", "--postprocess", "feasible_safe", "--pp-selfcol-fixed"])
        pl = config.plan_from_args(a); self.assertEqual((pl.selfcol_clearance_mm, pl.selfcol_adaptive, pl.tag), (45.0, False, "feasible_safe-fixed"))
        from pmpipe.postprocess.steps import selfcol_params
        self.assertAlmostEqual(selfcol_params(config.resolve("feasible")).clearance["hand_leg"], 0.030); self.assertAlmostEqual(selfcol_params(pl).clearance["arm_arm"], 0.045)


class TestRootDyn(unittest.TestCase):
    def test_glitch_teleport_and_tail_failure(self):
        from pmpipe.postprocess import rootdyn as RD
        tr = make_truth(n_steps=6, jump=False); rp, rq, q = tr["root_p"].copy(), tr["root_q"].copy(), tr["q"].copy(); F = len(q)
        rp[0] += [0.6, 0, -0.1]; q[0, 15] += 1.0                                       # frame-0 glitch (first frame of a clip)
        rp[100] += [0.3, 0.2, 0]                                                        # isolated interior glitch
        tail = F - 60; rp[tail:, 0] += np.cumsum(np.full(F - tail, 0.2)); rp[tail:, 2] += np.linspace(0.3, 3.0, F - tail)   # tracker lost: drift + rise
        R = RD.repair(rp, rq, q, FPS, log=lambda *a: None)
        acts = {a["action"] for a in R["info"]["actions"]}; self.assertIn("glitch", acts); self.assertIn("crop", acts)
        a, b = R["crop"]; self.assertEqual(a, 0); self.assertLessEqual(b, tail); self.assertGreater(b, tail - 40)
        v, w, j, m = RD.transitions(R["root_p"], R["root_q"], R["q"], FPS); self.assertLess(v.max(), 2.0); self.assertLess(j[0], 1e-9)
        self.assertLess(abs(R["root_p"][100, 0] - tr["root_p"][100, 0]), 0.02)       # interior glitch interpolated back
        clean = RD.repair(tr["root_p"], tr["root_q"], tr["q"], FPS, log=lambda *a: None); self.assertEqual(clean["info"]["actions"], []); self.assertIsNone(clean["crop"])


class TestBalance(unittest.TestCase):
    def test_zmp_pulled_into_support(self):
        from pmpipe.contact_refine import geometry as Gm
        from pmpipe.postprocess import contact as CT
        tr = make_truth(n_steps=3, jump=False); rp = tr["root_p"].copy(); T = len(rp)
        rp[:, 0] += 0.06 * np.sin(2 * np.pi * np.arange(T) / FPS * 1.5)                 # a root sway that throws the cart-table ZMP out of the feet
        M = dict(root_p=rp, root_q=tr["root_q"], q=tr["q"], jv=np.gradient(tr["q"], 1 / FPS, axis=0), fps=FPS)
        A = CT.analyze(M); p = FE.FeasParams(balance=True)
        R = FE.balance_reconstruct(rp, tr["root_q"], tr["q"], FPS, A["g"], A["ident"]["stance"], p=p, log=lambda *a: None)
        i = R["info"]; self.assertGreater(i["zmp_before"]["frac_out_2cm"], 0.2); self.assertLess(i["zmp_after"]["frac_out_2cm"], 0.5 * i["zmp_before"]["frac_out_2cm"])
        self.assertTrue(np.allclose(R["root_p"][:, 2], rp[:, 2]))                        # root height untouched
        F0 = Gm.fk(rp, tr["root_q"], tr["q"]); F1 = Gm.fk(R["root_p"], tr["root_q"], R["q"]); st = A["ident"]["stance"]
        d = np.linalg.norm(F1["ank_p"] - F0["ank_p"], axis=-1)[st]; self.assertLess(np.percentile(d, 95), 0.01)   # planted feet stay


if __name__ == "__main__":
    unittest.main()

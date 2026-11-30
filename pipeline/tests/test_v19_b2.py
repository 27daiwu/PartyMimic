"""V1.9 B2 tests: training-side constraint terms (src/partymimic/v19.py) are OFF by default and bit-identical to the V1.8 reward (golden hashes recorded from
`git show HEAD:src/partymimic/mdp.py` before the change); behaviour of each term; config files; train.py defaults.  CPU only (no GPU lock needed)."""
import hashlib
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "pipeline"))
MOT = REPO / "results/shuo_ai_ni/motions/shuo_ai_ni_padded"
# golden hashes of reward(eval) / reward(w_contact=0.5) / obs / termination on seeded random states, computed with the HEAD (pre-B2) mdp.py (results/shuo_ai_ni/v19/B_train/equiv_check.py head)
GOLD = {"eval": "9b41f6d020f3bfa8", "train": "7100e29c014ed2bc", "obs": "62f1d7520768a4bc", "term": "36db23aabf91b07e"}
V1_SHA = "eaf28c178d21f6b47a89a69e8f20d93aa18989a57ad8a959e17ca4dd56106ce1"


def _h(ts):
    m = hashlib.sha256()
    for t in ts:
        m.update(np.ascontiguousarray(t.detach().numpy()).tobytes())
    return m.hexdigest()[:16]


def _build():
    import partymimic.mdp as M
    from partymimic.dr import XiLayout
    from partymimic.kinematics import Kinematics
    from partymimic.motion import MotionLib
    from partymimic.robot import get_robot
    robot = get_robot("g1mj_ythn"); kin = Kinematics(robot, "cpu")
    motion = MotionLib.from_dir(str(MOT), robot, kin, "cpu"); motion.set_interface("joint", robot.tracked_bodies, "kp")
    layout = XiLayout(robot, "cpu"); s = 0.35; rc = M.RewardCfg()
    mdp = M.MDP(kin, motion, torch.tensor(robot.default_joint_pos_list()), layout.dim, robot.sensing,
                M.RewardCfg(body_pos_std=rc.body_pos_std * s, body_ori_std=rc.body_ori_std * s, root_pos_std=rc.root_pos_std * s, root_ori_std=rc.root_ori_std * s,
                            w_wrist=0.5, wrist_std=rc.body_pos_std * s * 0.5, w_target_limit=-1.0))
    mdp.action_alpha = torch.tensor(robot.action_scale_list())
    feet = [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    mdp.feet = feet; motion.set_ref_contact(feet)
    return robot, kin, motion, layout, mdp


@unittest.skipUnless(MOT.exists(), "shuo_ai_ni padded motion missing")
class TestV19(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot, cls.kin, cls.motion, cls.layout, cls.mdp = _build()
        g = torch.Generator().manual_seed(0); B = 64; m = cls.motion
        f = torch.randint(0, m.num_frames - 2, (B,), generator=g)
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(f))
        q = q + 0.1 * torch.randn(q.shape, generator=g); qd = qd + 0.5 * torch.randn(qd.shape, generator=g)
        p = p + 0.05 * torch.randn(p.shape, generator=g); v = v + 0.1 * torch.randn(v.shape, generator=g)
        cls.S, cls.f = (p, R, v, w, q, qd), f
        J = q.shape[-1]; cls.a = torch.randn(B, J, generator=g); cls.ap = torch.randn(B, J, generator=g)
        from partymimic.contact import sole_points
        loc, r = sole_points(cls.robot.mjcf_path); cls.sole = (torch.tensor(loc, dtype=torch.float32), r)

    def _terms(self, **kw):
        from partymimic import v19 as V
        mdp = self.mdp; mdp.sole_loc, mdp.sole_r = self.sole
        return V.V19Terms(V.V19Cfg(**kw), self.robot.joint_names, mdp)

    def test_default_off_bitwise_equal_to_v18(self):
        mdp, S, f, a, ap = self.mdp, self.S, self.f, self.a, self.ap
        self.assertIsNone(mdp.v19)
        xi = torch.zeros(len(f), self.layout.dim)
        r, terms = mdp.reward(S, f + 1, a, ap, terms=True)
        self.assertEqual(_h([r] + [terms[k] for k in sorted(terms)]), GOLD["eval"])
        r2, t2 = mdp.reward(S, f + 1, a, ap, terms=True, w_contact=0.5)
        self.assertEqual(_h([r2] + [t2[k] for k in sorted(t2)]), GOLD["train"])
        r3, t3 = mdp.reward(S, f + 1, a, ap, terms=True, w_contact=0.5, train=True)  # the train.py path with v19 = None
        self.assertEqual(_h([r3] + [t3[k] for k in sorted(t3)]), GOLD["train"])
        self.assertEqual(_h([mdp.obs(S, ap, xi, f)]), GOLD["obs"])
        self.assertEqual(_h([mdp.termination(S, f + 1).float(), mdp.soft_termination(S, f + 1)]), GOLD["term"])

    def test_all_zero_weights_add_nothing_and_not_in_eval_reward(self):
        mdp, S, f, a, ap = self.mdp, self.S, self.f, self.a, self.ap
        r0 = mdp.reward(S, f + 1, a, ap, w_contact=0.5)
        mdp.v19 = self._terms(soft_pos_w=1.0, slip_w=1.0, root_drift_w=1.0, pen_w=1.0, swing_w=1.0, vel_w=1.0)
        try:
            self.assertTrue(torch.equal(mdp.reward(S, f + 1, a, ap, w_contact=0.5), r0))  # train=False: evaluation / simulator reward untouched
            r1 = mdp.reward(S, f + 1, a, ap, w_contact=0.5, train=True)
            self.assertTrue((r1 <= r0 + 1e-9).all() and (r1 < r0).any())  # penalties only
            mdp.v19 = self._terms()
            self.assertTrue(torch.equal(mdp.reward(S, f + 1, a, ap, w_contact=0.5, train=True), r0))  # all weights 0
        finally:
            mdp.v19 = None

    def test_each_term_penalty_nonpositive_and_gradient_finite(self):
        mdp, S, f, a, ap = self.mdp, self.S, self.f, self.a.clone().requires_grad_(True), self.ap
        r0 = mdp.reward(S, f + 1, a, ap, w_contact=0.5)
        for kw in (dict(soft_pos_w=1.0), dict(slip_w=1.0), dict(root_drift_w=1.0), dict(pen_w=1.0), dict(swing_w=1.0), dict(vel_w=1.0)):
            mdp.v19 = self._terms(**kw)
            try:
                r1 = mdp.reward(S, f + 1, a, ap, w_contact=0.5, train=True)
                self.assertTrue(bool((r1 <= r0 + 1e-9).all()), kw)
                g = torch.autograd.grad(r1.sum(), a, allow_unused=True)[0]
                self.assertTrue(g is None or bool(torch.isfinite(g).all()), kw)
            finally:
                mdp.v19 = None

    def test_soft_pos_zone_shape(self):
        T = self._terms(soft_pos_w=1.0, soft_pos_margin=0.08)
        ia = T.idx.tolist(); self.assertEqual([self.robot.joint_names[i] for i in ia], ["left_ankle_roll_joint", "right_ankle_roll_joint"])
        q = self.mdp.default_q.clone().unsqueeze(0).repeat(5, 1)
        for k, x in enumerate((0.0, 0.17, 0.2018, 0.2418, 0.2618)):  # inside, just outside the zone (0.2618-0.08=0.1818), mid, at the limit...
            q[k, ia[0]] = x
        z = T._zone(q)
        self.assertAlmostEqual(float(z[0]), 0.0, places=7); self.assertAlmostEqual(float(z[1]), 0.0, places=7)  # nothing outside [limit - margin, limit]
        self.assertTrue(float(z[2]) > 0 and float(z[2]) < float(z[3]) < float(z[4]))
        self.assertAlmostEqual(float(z[4]), 1.0, places=5)  # d = 1 at the limit
        q2 = q.clone(); q2[0, ia[1]] = -0.2618; self.assertAlmostEqual(float(T._zone(q2)[0]), 1.0, places=5)  # mirrored at the lower limit

    def test_soft_saturate(self):
        from partymimic import v19 as V
        lo, hi = torch.tensor(-0.2618), torch.tensor(0.2618); t = torch.linspace(-0.6, 0.6, 241)
        y = V.soft_saturate(t, lo, hi, 0.08)
        self.assertTrue(torch.equal(y[(t > -0.18) & (t < 0.18)], t[(t > -0.18) & (t < 0.18)]))
        self.assertTrue(bool((y.abs() <= 0.2618 + 1e-6).all()) and bool((y[1:] >= y[:-1]).all()))  # bounded by the hard limit and monotone
        self.assertTrue(bool((torch.autograd.functional.jacobian(lambda x: V.soft_saturate(x, lo, hi, 0.08).sum(), t) > 0).all()))  # never flat: gradient survives
        self.assertIsNone(V.make_soft_sat(V.V19Cfg(), list(self.robot.joint_names), self.kin.q_lo, self.kin.q_hi))
        fn = V.make_soft_sat(V.V19Cfg(soft_sat_margin=0.08), list(self.robot.joint_names), self.kin.q_lo, self.kin.q_hi)
        tg = self.mdp.default_q.clone().unsqueeze(0); tg[0, 5] = 0.5; out = fn(tg)
        self.assertTrue(float(out[0, 5]) <= 0.2618 and torch.equal(out[0, :5], tg[0, :5]))  # only the selected joint changes

    def test_velocity_term_threshold(self):
        T = self._terms(vel_w=1.0, vel_factor=0.9)
        S = list(self.S); qd = torch.zeros_like(S[5]); S[5] = qd.clone()
        B = self.mdp.kin.forward(*S)
        r = lambda s: float(T(self.mdp, tuple(s), B, self.f, self.a)[0])
        self.assertEqual(r(S), 0.0)
        S2 = list(S); q2 = qd.clone(); q2[:, self.robot.joint_names.index("left_knee_joint")] = 0.89 * 20; S2[5] = q2; self.assertEqual(r(S2), 0.0)  # below 0.9 x vel limit
        q3 = qd.clone(); q3[:, self.robot.joint_names.index("left_knee_joint")] = 20.0; S3 = list(S); S3[5] = q3; self.assertLess(r(S3), 0.0)

    def test_penetration_term_only_below_floor(self):
        T = self._terms(pen_w=1.0, pen_tol=0.001)
        S = tuple(x.clone() for x in self.motion.ref_state(torch.arange(60, 80)))
        f = torch.arange(60, 80); a = (self.motion.q[f + 1] - self.mdp.default_q) / self.mdp.action_alpha
        B = self.mdp.kin.forward(*S)
        self.assertEqual(float(T(self.mdp, S, B, f, a).abs().max()), 0.0)  # the reference does not penetrate
        p = S[0].clone(); p[:, 2] -= 0.06  # sink the whole robot 6 cm (the reference feet float 2-3 cm in the padded standing frames)
        S2 = (p,) + S[1:]; B2 = self.mdp.kin.forward(*S2)
        self.assertLess(float(T(self.mdp, S2, B2, f, a).max()), 0.0)

    def test_configs(self):
        base = yaml.safe_load((REPO / "pipeline/configs/train/robust_d_v1.yaml").read_text())
        self.assertEqual(hashlib.sha256((REPO / "pipeline/configs/train/robust_d_v1.yaml").read_bytes()).hexdigest(), V1_SHA)  # v1 is never edited in place
        for k in ("ankle", "slip", "pen", "vel", "all", "ctrl", "sat"):
            c = yaml.safe_load((REPO / f"pipeline/configs/train/robust_d_v19_{k}.yaml").read_text())
            self.assertEqual(c["name"], f"robust_d_v19_{k}")
            self.assertEqual(c["train_args"][:len(base["train_args"])], base["train_args"])  # every v1 argument unchanged, same order
            extra = c["train_args"][len(base["train_args"]):]
            self.assertTrue(all(e.startswith("--v19_") for e in extra), extra)
            for key in ("robot", "seed", "num_envs", "init", "iterations"):
                self.assertEqual(c[key], base[key])
        self.assertEqual(yaml.safe_load((REPO / "pipeline/configs/train/robust_d_v19_ctrl.yaml").read_text())["train_args"], base["train_args"])

    def test_train_defaults_off(self):
        src = (REPO / "src/partymimic/train.py").read_text()
        for m in re.finditer(r'add_argument\("--v19_(\w+)",\s*type=float,\s*default=([^,\)]+)', src):
            if m.group(1).endswith("_w") or m.group(1) == "soft_sat_margin":
                self.assertEqual(float(m.group(2)), 0.0, m.group(0))
        self.assertGreaterEqual(len(re.findall(r'"--v19_\w+_w"', src)), 6)


if __name__ == "__main__":
    unittest.main()

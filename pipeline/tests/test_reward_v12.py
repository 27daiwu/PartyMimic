"""V2.12 reward ablations (src/partymimic/mdp.py RewardCfg.w_target_lead / w_target_lead_rate / w_wrist_ori / w_wrist_joint, train.py --w_action_rate):
all OFF by default = the robust_d_v1 reward bit for bit (golden hashes of test_v19, recorded before the change); each term's formula and sign;
the terms dict; the ablation configs and their automatic EXPERIMENTAL run id.  CPU only (no GPU lock needed)."""
import dataclasses
import hashlib
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "pipeline"))
MOT = REPO / "pipeline/tests/fixtures/shuo_ai_ni_padded"  # reference clip fixture (1.8 MB), as test_v19
GOLD = {"eval": "9b41f6d020f3bfa8", "train": "7100e29c014ed2bc"}  # robust_d_v1 reward (std_scale 0.35, wrist kernel 0.5, w_target_limit -1) on the seeded states below: test_v19
OLD_KEYS = ["action_rate", "e_body_ori", "e_body_pos", "e_root_pos", "joint_limit", "track"]
ARMS = {  # config name -> train_args appended after the robust_d_v1 recipe (the only changed keys)
    "v12_lead": ["--w_target_lead=-0.5", "--w_target_lead_rate=-0.1"],
    "v12_rate": ["--w_action_rate=-0.3"],
    "v12_rate_hi": ["--w_action_rate=-1.0"],
    "v12_wrist": ["--w_wrist_ori=0.5", "--w_wrist_joint=0.3"],
}


def _h(ts):
    m = hashlib.sha256()
    for t in ts:
        m.update(np.ascontiguousarray(t.detach().numpy()).tobytes())
    return m.hexdigest()[:16]


def _flags(d):
    """train_args '--k=v' -> {k: v} (strings: --motion_prior= has an empty value); later flags win like argparse."""
    return {kv[0]: (kv[1] if len(kv) == 2 else None) for kv in (s[2:].split("=", 1) for s in d["train_args"])}


_PREV_DTYPE = None


def setUpModule():
    global _PREV_DTYPE
    _PREV_DTYPE = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)  # another test module may have set the global default to float64 (see test_v19)


def tearDownModule():
    torch.set_default_dtype(_PREV_DTYPE)    # restore: later modules (dynfeas / contactret solvers) rely on the global default they expect


class TestRewardV12(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import partymimic.mdp as M
        from partymimic.dr import XiLayout
        from partymimic.kinematics import Kinematics
        from partymimic.motion import MotionLib
        from partymimic.robot import get_robot
        robot = get_robot("g1mj_ythn"); kin = Kinematics(robot, "cpu")
        motion = MotionLib.from_dir(str(MOT), robot, kin, "cpu"); motion.set_interface("joint", robot.tracked_bodies, "kp")
        layout = XiLayout(robot, "cpu"); s = 0.35; rc = M.RewardCfg()
        cfg = M.RewardCfg(body_pos_std=rc.body_pos_std * s, body_ori_std=rc.body_ori_std * s, root_pos_std=rc.root_pos_std * s, root_ori_std=rc.root_ori_std * s,
                          w_wrist=0.5, wrist_std=rc.body_pos_std * s * 0.5, w_target_limit=-1.0)  # = robust_d_v1.yaml through train.py (new weights at their defaults)
        mdp = M.MDP(kin, motion, torch.tensor(robot.default_joint_pos_list()), layout.dim, robot.sensing, cfg)
        mdp.action_alpha = torch.tensor(robot.action_scale_list())
        feet = [robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
        mdp.feet = feet; motion.set_ref_contact(feet)
        cls.M, cls.ControlDt, cls.mdp, cls.motion, cls.cfg0 = M, M.CONTROL_DT, mdp, motion, cfg
        g = torch.Generator().manual_seed(0); B = 64; m = motion
        f = torch.randint(0, m.num_frames - 2, (B,), generator=g)
        p, R, v, w, q, qd = (x.clone() for x in m.ref_state(f))
        q = q + 0.1 * torch.randn(q.shape, generator=g); qd = qd + 0.5 * torch.randn(qd.shape, generator=g)
        p = p + 0.05 * torch.randn(p.shape, generator=g); v = v + 0.1 * torch.randn(v.shape, generator=g)
        cls.S, cls.f = (p, R, v, w, q, qd), f
        J = q.shape[-1]; cls.a = torch.randn(B, J, generator=g); cls.ap = torch.randn(B, J, generator=g)
        cls.q, cls.qd = q, qd
        cls.wj = mdp.wrist_j; cls.wrists = mdp.wrists
        cls.p0, cls.R0, cls.v0, cls.w0, cls.q0, cls.qd0 = m.ref_state(f)  # the reference itself: zero wrist error

    def _with(self, **kw):
        """reward(terms) of the current self.S with the given RewardCfg fields overridden (train.py path: w_contact 0.5, train=True)."""
        mdp = self.mdp; keep = mdp.cfg
        mdp.cfg = dataclasses.replace(keep, **kw)
        try:
            return mdp.reward(self.S, self.f + 1, self.a, self.ap, terms=True, w_contact=0.5, train=True)
        finally:
            mdp.cfg = keep

    # ---- (i) default OFF = robust_d_v1 bit for bit ----
    def test_default_off_bitwise_equal_to_robust_d_v1(self):
        mdp, S, f, a, ap = self.mdp, self.S, self.f, self.a, self.ap
        c = mdp.cfg
        for k in ("w_target_lead", "w_target_lead_rate", "w_wrist_ori", "w_wrist_joint"):
            self.assertEqual(getattr(c, k), 0.0, k)
        self.assertEqual(c.w_action_rate, -0.1)
        r, terms = mdp.reward(S, f + 1, a, ap, terms=True)
        self.assertEqual(_h([r] + [terms[k] for k in sorted(terms)]), GOLD["eval"])
        r2, t2 = mdp.reward(S, f + 1, a, ap, terms=True, w_contact=0.5, train=True)  # the train.py path of robust_d_v1
        self.assertEqual(_h([r2] + [t2[k] for k in sorted(t2)]), GOLD["train"])
        self.assertEqual(sorted(t2), OLD_KEYS)
        self.assertTrue(torch.equal(r, mdp.reward(S, f + 1, a, ap)))

    # ---- (ii) each term: formula, reported, and its effect grows with its error (term on vs. off on identical inputs) ----
    def _pair(self, **kw):
        """((r, terms) with the term on, (r, terms) baseline without it) on the current inputs: r_on - r_base is the term's contribution."""
        return self._with(**kw), self._with()

    def test_target_lead_l1_same_tick(self):
        mdp, S, a, dt = self.mdp, self.S, self.a, self.ControlDt
        lead = (mdp.default_q + mdp.action_alpha * a) - S[4]  # PD setpoint of THIS tick minus the measured joint position
        (r0, t0), (b0, _) = self._pair(w_target_lead=-0.5)
        self.assertTrue(torch.allclose(t0["target_lead"], lead.abs().mean(-1)))
        self.assertTrue(torch.allclose(b0 - r0, 0.5 * t0["target_lead"] * dt, atol=1e-7) and torch.all(r0 < b0))
        keep = self.a; self.a = a + torch.sign(lead) / mdp.action_alpha  # the target 1 rad further from the same measured q, every joint
        try:
            (r1, t1), (b1, _) = self._pair(w_target_lead=-0.5)
        finally:
            self.a = keep
        self.assertTrue(torch.all(t1["target_lead"] > t0["target_lead"]))
        self.assertTrue(torch.all((b1 - r1) > (b0 - r0)))  # the penalty grows with the lead

    def test_target_lead_rate_first_difference(self):
        mdp, S, a, ap, dt = self.mdp, self.S, self.a, self.ap, self.ControlDt
        d_lead = mdp.action_alpha * (a - ap) - S[5] * dt  # d q_target - d q over one tick (q_t - q_{t-1} ~ qd * dt)
        (r0, t0), (b0, _) = self._pair(w_target_lead_rate=-0.1)
        self.assertTrue(torch.allclose(t0["target_lead_rate"], (d_lead**2).mean(-1)))
        self.assertTrue(torch.allclose(b0 - r0, 0.1 * t0["target_lead_rate"] * dt, atol=1e-7) and torch.all(r0 < b0))
        keep = self.ap; self.ap = a - (d_lead + 0.5 * torch.sign(d_lead) + S[5] * dt) / mdp.action_alpha  # |d lead| + 0.5 rad, every joint
        try:
            (r1, t1), (b1, _) = self._pair(w_target_lead_rate=-0.1)
        finally:
            self.ap = keep
        self.assertTrue(torch.all(t1["target_lead_rate"] > t0["target_lead_rate"]) and torch.all((b1 - r1) > (b0 - r0)))

    def _perturb_wrists(self, dq):
        S = list(self.motion.ref_state(self.f)); S[4] = S[4].clone(); S[4][:, self.wj] += dq  # the reference itself, wrists dq rad off
        return tuple(S)

    def _wrist_pair(self, **kw):
        out = []
        for dq in (0.0, 0.8):  # wrists 0.8 rad off the reference (the real-robot range)
            keep = self.S; self.S = self._perturb_wrists(dq)
            try:
                e = ((self.motion.q[self.f + 1][..., self.wj] - self.S[4][..., self.wj]) ** 2).mean(-1)
                out.append((self._pair(**kw), e))
            finally:
                self.S = keep
        return out

    def test_wrist_ori_kernel(self):
        dt = self.ControlDt
        self.assertEqual(len(self.wrists), 2)
        ((r0, t0), (b0, k0)), _ = self._wrist_pair(w_wrist_ori=0.5)[0]
        ((r1, t1), (b1, k1)), _ = self._wrist_pair(w_wrist_ori=0.5)[1]
        self.assertTrue(torch.all(t1["e_wrist_ori"] > t0["e_wrist_ori"]))
        self.assertTrue(torch.all(r0 > b0) and torch.all(r1 >= b1) and torch.all((r1 - b1) < (r0 - b0)))  # a kernel: adds reward, less so with the larger error (float32: the 0.8 rad kernel underflows to ==)
        self.assertTrue(torch.allclose(r0 - b0, 0.5 * torch.exp(-t0["e_wrist_ori"] / 0.3**2) * dt, atol=1e-7))
        self.assertTrue(torch.allclose(r1 - b1, 0.5 * torch.exp(-t1["e_wrist_ori"] / 0.3**2) * dt, atol=1e-7))
        self.assertNotIn("e_wrist_ori", k0)

    def test_wrist_joint_kernel(self):
        dt = self.ControlDt
        self.assertEqual(sorted(self.wj), [19, 20, 21, 26, 27, 28])  # roll / pitch / yaw of each arm
        ((r0, t0), (b0, k0)), e0 = self._wrist_pair(w_wrist_joint=0.3)[0]
        ((r1, t1), (b1, k1)), e1 = self._wrist_pair(w_wrist_joint=0.3)[1]
        self.assertTrue(torch.allclose(t0["e_wrist_joint"], e0) and torch.allclose(t1["e_wrist_joint"], e1) and torch.all(e1 > e0))
        self.assertTrue(torch.all(r0 > b0) and torch.all(r1 >= b1) and torch.all((r1 - b1) < (r0 - b0)))
        self.assertTrue(torch.allclose(r1 - b1, 0.3 * torch.exp(-e1 / 0.3**2) * dt, atol=1e-7))
        self.assertNotIn("e_wrist_joint", k0)

    def test_action_rate_ablation_weights(self):
        for w in (-0.3, -1.0):
            rw, tw = self._with(w_action_rate=w)
            rb, tb = self._with()
            self.assertTrue(torch.allclose(rb - rw, (-0.1 - w) * tb["action_rate"] * self.ControlDt, atol=1e-7) and torch.all(rw < rb), w)  # r = base + w * action_rate * dt
            self.assertEqual(sorted(tw), OLD_KEYS)  # the existing term, only re-weighted


# ---- (iii) configs: matched copies of robust_d_v1 + automatic EXPERIMENTAL run id ----
class TestConfigsV12(unittest.TestCase):
    def test_configs_differ_only_in_expected_keys(self):
        from pmpipe.core import load_cfg
        base = load_cfg("train", "robust_d_v1")
        bf = _flags(base)
        for name, extra in ARMS.items():
            c = load_cfg("train", name)
            self.assertEqual(c["name"], name)
            self.assertEqual({k: v for k, v in c.items() if k not in ("name", "description", "train_args", "_path", "_sha256")},
                             {k: v for k, v in base.items() if k not in ("name", "description", "train_args", "_path", "_sha256")}, name)
            self.assertEqual(c["train_args"][: len(base["train_args"])], base["train_args"], name)  # byte-identical recipe, flags appended (argparse: later wins)
            self.assertEqual([s[2:].split("=")[0] for s in c["train_args"][len(base["train_args"]):]], [s[2:].split("=")[0] for s in extra], name)
            cf = _flags(c)
            self.assertEqual({k: float(v) for k, v in cf.items() if bf.get(k) != v}, {k[2:].split("=")[0]: float(k.split("=")[1]) for k in extra}, name)  # exactly the arm's keys changed
            self.assertEqual(set(k for k in bf if k not in cf), set(), name)
        self.assertNotIn("w_action_rate", bf)  # robust_d_v1 relies on the train.py default (-0.1): v12_rate / v12_rate_hi are the only arms that set it
        self.assertEqual({k: float(v) for k, v in _flags(load_cfg("train", "v12_lead")).items() if k.startswith("w_")}, {"w_target_limit": -1.0, "w_target_lead": -0.5, "w_target_lead_rate": -0.1})

    def test_run_id_deviates_by_name(self):
        from pmpipe.core import load_cfg
        from pmpipe.oneclick import resolve_run_id
        from pmpipe.package import FORMAL_TRAIN_CFG
        a = SimpleNamespace(iters=None, smoke=False, init_from=None, no_gate=False, num_envs=None, run_id=None, allow_qa_fail=False)
        self.assertEqual(resolve_run_id(a, load_cfg("train", "robust_d_v1")), (FORMAL_TRAIN_CFG, False))
        for name in ARMS:
            self.assertEqual(resolve_run_id(a, load_cfg("train", name)), (f"exp_{name}", True), name)

    def test_train_py_flags(self):
        src = (REPO / "src/partymimic/train.py").read_text()
        for flag, default in (("--w_action_rate", "-0.1"), ("--w_target_lead", "0.0"), ("--w_target_lead_rate", "0.0"), ("--w_wrist_ori", "0.0"), ("--w_wrist_joint", "0.0")):
            m = re.search(r'add_argument\("%s",\s*type=float,\s*default=([^,\n]+)' % re.escape(flag), src)
            self.assertIsNotNone(m, flag); self.assertEqual(float(m.group(1)), float(default), flag)
            self.assertIn(f"args.{flag[2:]}", src.split("RewardCfg(body_pos_std")[1].split("))")[0], flag)  # passed to RewardCfg


if __name__ == "__main__":
    unittest.main()

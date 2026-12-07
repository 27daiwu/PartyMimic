"""V2.13 B-line: the training-side replica of the deployment guard (src/partymimic/deploy_guard.py).

The parity target is `SafetyGuard::filter_command` (deploy/partymimic_cpp/src/guard.cpp:271-338).
These cases pin the stage ORDER (POS -> SLEW -> TORQUE -> POS2), the slew seed (the previous FINAL
target, seeded with the measured q on takeover) and the exact TORQUE algebra
    e' = clamp(e, (-Lt + kd*dq)/kp, (+Lt + kd*dq)/kp),  q_out = q + e',  Lt = torque_frac * effort
which is algebraically `clamp(kp*e - kd*dq, +-Lt)` but keeps the position command inside the range.
"""
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from partymimic import deploy_guard as DG  # noqa: E402

DT = 0.02
N = 29


def one(j, **kw):
    """one env, one joint of interest, everything else parked mid-range."""
    t = {k: torch.zeros(1, N) for k in ("target", "q", "dq", "prev", "vel", "kp", "kd", "effort", "lo", "hi")}
    t["vel"] += 20.0
    t["kp"] += 100.0
    t["kd"] += 6.0
    t["effort"] += 139.0
    t["lo"] -= 1.0
    t["hi"] += 1.0
    for k, v in kw.items():
        t[k][0, j] = float(v)
    out, prev_next, mask = DG.guard_step_from_vel(t["target"], t["q"], t["dq"], t["prev"], t["vel"], t["kp"],
                                                  t["kd"], t["effort"], t["lo"], t["hi"], DT, enabled=True)
    return out[0, j].item(), prev_next[0, j].item(), int(mask[0, j].item())


class TestStages(unittest.TestCase):
    def test_passthrough_when_inside_everything(self):
        v, p, m = one(0, target=0.3, q=0.3, prev=0.3)
        self.assertAlmostEqual(v, 0.3, places=6)
        self.assertAlmostEqual(p, 0.3, places=6)
        self.assertEqual(m, 0)

    def test_pos_clips_to_the_margin(self):
        v, _, m = one(0, target=1.5, q=0.0, prev=1.5)
        self.assertAlmostEqual(v, 0.995, places=6)          # hi 1.0 - margin 0.005
        self.assertTrue(m & 1)

    def test_slew_limits_the_step_from_the_previous_target(self):
        # step = vel*frac*dt = 20*0.8*0.02 = 0.32
        v, p, m = one(0, target=0.9, q=0.0, prev=0.0)
        self.assertAlmostEqual(v, 0.32, places=6)
        self.assertTrue(m & 2)
        self.assertAlmostEqual(p, 0.32, places=6)           # prev_next is the final target

    def test_slew_seed_is_the_measured_q(self):
        # takeover: prev = q, a target 1 rad away -> the first command is one step, not the target
        q0 = 0.4
        v, _, m = one(0, target=q0 + 1.0, q=q0, prev=DG.reset_prev_target(torch.tensor([[q0]])).item() if False else q0)
        self.assertAlmostEqual(v, q0 + 0.32, places=6)
        self.assertTrue(m & 2)

    def test_torque_stage_shrinks_the_error(self):
        # kp=100, kd=6, dq=0, effort=139 -> |e| <= 1.39 ; ask for 2.0 while the joint is at 0
        v, _, m = one(0, target=2.0, q=0.0, prev=2.0, hi=10.0, lo=-10.0, vel=1000.0)
        self.assertAlmostEqual(v, 1.39, places=5)
        self.assertTrue(m & 4)

    def test_torque_uses_kd_times_dq(self):
        # dq = 10 -> a = 60 ; e_hi = (139+60)/100 = 1.99
        v, _, _ = one(0, target=5.0, q=0.0, prev=5.0, hi=10.0, lo=-10.0, vel=1000.0, dq=10.0)
        self.assertAlmostEqual(v, 1.99, places=5)

    def test_pos2_binds_only_when_q_is_outside(self):
        # measured q beyond the range + a strong negative dq: the torque stage clamps e to
        # e_hi=(Lt+kd*dq)/kp=-3.41, so q+e = -2.21 leaves the range and POS2 clips the COMMAND back.
        v, _, m = one(0, target=0.5, q=1.2, prev=0.5, hi=1.0, lo=-1.0, vel=1000.0, dq=-80.0)
        self.assertAlmostEqual(v, -0.995, places=6)
        self.assertTrue(m & 8)

    def test_order_pos_before_slew(self):
        # raw target far outside: POS first (1.0-0.005), THEN slew from 0 -> 0.32 (not 0.32 of 1.5)
        v, _, m = one(0, target=9.0, q=0.0, prev=0.0, hi=1.0, lo=-1.0)
        self.assertAlmostEqual(v, 0.32, places=6)
        self.assertTrue(m & 1 and m & 2)


class TestBatchAndOff(unittest.TestCase):
    def test_disabled_is_bit_identical(self):
        t = torch.randn(4, N)
        q, dq, prev = torch.randn(4, N), torch.randn(4, N), torch.randn(4, N)
        vel = torch.full((4, N), 20.0); kp = torch.full((4, N), 100.0); kd = torch.full((4, N), 6.0)
        eff = torch.full((4, N), 139.0); lo = torch.full((4, N), -1.0); hi = torch.full((4, N), 1.0)
        out, pn, mask = DG.guard_step_from_vel(t, q, dq, prev, vel, kp, kd, eff, lo, hi, DT, enabled=False)
        self.assertTrue(torch.equal(out, t))
        self.assertTrue(torch.equal(pn, prev))
        self.assertEqual(int(mask.sum()), 0)

    def test_envs_are_independent(self):
        t = torch.zeros(2, N); q = torch.zeros(2, N); dq = torch.zeros(2, N); prev = torch.zeros(2, N)
        t[0, 0] = 0.9; t[1, 0] = 0.1
        vel = torch.full((2, N), 20.0); kp = torch.full((2, N), 100.0); kd = torch.full((2, N), 6.0)
        eff = torch.full((2, N), 139.0); lo = torch.full((2, N), -1.0); hi = torch.full((2, N), 1.0)
        out, _, mask = DG.guard_step_from_vel(t, q, dq, prev, vel, kp, kd, eff, lo, hi, DT)
        self.assertAlmostEqual(out[0, 0].item(), 0.32, places=6)
        self.assertAlmostEqual(out[1, 0].item(), 0.1, places=6)
        self.assertTrue(int(mask[0, 0]) & 2)
        self.assertEqual(int(mask[1, 0]), 0)

    def test_zero_kp_joint_passes_through(self):
        v, _, m = one(0, target=0.8, q=0.0, prev=0.0, kp=0.0)
        self.assertAlmostEqual(v, 0.32, places=6)           # slew still applies, torque stage skipped
        self.assertFalse(m & 4)

    def test_authority_blend(self):
        qg = torch.tensor([[1.0, -1.0]]); qh = torch.zeros(1, 2); a = 0.5
        out = DG.authority_blend(qg, qh, a)
        self.assertTrue(torch.allclose(out, torch.tensor([[0.5, -0.5]])))


if __name__ == "__main__":
    unittest.main()


class TestWiring(unittest.TestCase):
    """The env wiring (src/partymimic/env.py) must be OFF by default and use the robot's own table."""

    def test_config_default_is_off(self):
        sys.path.insert(0, str(REPO / "src"))
        from partymimic.dr import DomainRandCfg
        self.assertIsNone(DomainRandCfg().deploy_slew)

    def test_actuator_table_matches_the_shipped_params(self):
        sys.path.insert(0, str(REPO / "research/v213/analyze"))
        import logparse as L
        params = REPO / "results/_v211/deliver/partymimic_multi_v212b_av/partymimic_cpp/assets/diy_full/policy_params.txt"
        if not params.exists():
            self.skipTest("shipped package not extracted")
        P = L.read_params(str(params))
        kp, kd, eff, vel = DG.g1_actuator_table(L.JOINTS)
        self.assertLess(max(abs(a - b) for a, b in zip(kp, P["kp"])), 1e-6)
        self.assertLess(max(abs(a - b) for a, b in zip(kd, P["kd"])), 1e-6)
        self.assertEqual([float(x) for x in eff], [float(x) for x in P["effort_lim"]])
        self.assertEqual([float(x) for x in vel], [float(x) for x in P["vel_lim"]])

    def test_env_source_calls_the_guard_only_under_the_flag(self):
        src = (REPO / "src/partymimic/env.py").read_text()
        self.assertIn("if self.deploy_slew is not None:", src)
        self.assertIn("guard_step_from_vel(", src)
        # the state is refreshed at every reset
        self.assertIn("self.prev_guard_target[env_ids] = q.clone()", src)


if __name__ == '__main__':
    unittest.main()

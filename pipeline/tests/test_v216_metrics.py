"""V2.16 additive metric tests (pmpipe.unieval): data-free, synthetic arrays only, CPU only, no MuJoCo / no GPU.

The V2.16 keys mirror pmpipe.evaluator and must be exact on known deviations:
  identical run                       -> every new key 0
  whole run yawed +3 deg about z      -> yaw / SO(3) root error 3 deg, yaw_cum_err ~ 0, XY/yaw-anchored MPJPE unchanged
  whole run shifted +0.5 m in x       -> drift end/max 0.5 m, drift_cum = 0.5 m x dance duration, anchored MPJPE unchanged
"""
import sys
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline"))
sys.path.insert(0, str(REPO / "src"))

from pmpipe import unieval as U  # noqa: E402

NEW_KEYS = ("mpjpe_residual_mm", "drift_cum_ms", "yaw_err_mean_deg", "yaw_err_p95_deg", "yaw_net_err_deg",
            "yaw_cum_err_deg", "rot_err_mean_deg", "rot_err_p95_deg")


def synth_ref(T=300, seed=0):
    r = np.random.default_rng(seed)
    root = np.stack([np.linspace(0, 0.5, T), np.zeros(T), np.full(T, 0.75)], 1)
    body = root[:, None, :] + r.normal(0, 0.3, (1, 14, 3))
    root_q = np.tile(np.array([1.0, 0, 0, 0]), (T, 1))
    return dict(body_p=body, root_p=root, root_q=root_q, q=r.normal(0, 0.2, (T, 29)))


def synth_run(ref, steps=299):
    """raw arrays the worker writes, for a perfect tracking run (sim == reference at the end of every tick)."""
    f = np.arange(1, steps + 1)
    R = dict(root_p=ref["root_p"][f].copy(), root_q=ref["root_q"][f].copy(), q=ref["q"][f].copy(), body=ref["body_p"][f].copy(),
             tilt=np.full(steps, 0.1), sat=np.zeros((steps, 29)), tau_peak=np.full((steps, 29), 0.5), guard_dev=np.zeros(steps),
             pen_a=np.zeros((steps, 4)), pen_b=np.zeros((steps, 4)), clr=np.full((steps, 4, 14), 0.05, np.float32),
             pxy=np.zeros((steps, 4, 14, 2), np.float32), clr50=np.full((steps, 14), 0.05, np.float32), pxy50=np.zeros((steps, 14, 2), np.float32))
    meta = dict(n=steps, steps=steps, T=steps + 1, fell_t=None, start_pose=np.concatenate([ref["root_p"][0], ref["root_q"][0]]),
                attrib=None, joint_names=[f"j{i}_ankle" if i < 2 else (f"j{i}_hip_roll" if i < 4 else f"j{i}") for i in range(29)])
    return R, meta


def qmul(a, b):
    """wxyz quaternion product a * b."""
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


class TestV216Metrics(unittest.TestCase):
    rec0 = dict(cond="nominal", kind="env", start="ref", idx=0, seed=1)

    def test_identical_run_is_zero(self):
        ref = synth_ref()
        R, meta = synth_run(ref)
        m = U.run_metrics(dict(self.rec0), R, meta, ref)
        for k in NEW_KEYS:
            self.assertAlmostEqual(float(m[k]), 0.0, places=6, msg=k)
        self.assertAlmostEqual(float(m["mpjpe_anchored_zfree_mm"]), 0.0, places=6)

    def test_global_yaw_is_three_degrees_everywhere(self):
        ref = synth_ref()
        R, meta = synth_run(ref)
        a = np.radians(3.0)
        Ry = U.rz(a)
        qy = np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])
        Rb = dict(R)
        Rb["body"] = R["body"] @ Ry.T                     # the whole run rotates rigidly about the world origin
        Rb["root_p"] = R["root_p"] @ Ry.T
        Rb["root_q"] = np.stack([qmul(qy, q) for q in R["root_q"]])
        m = U.run_metrics(dict(self.rec0), Rb, meta, ref)
        self.assertAlmostEqual(float(m["yaw_err_mean_deg"]), 3.0, places=3)
        self.assertAlmostEqual(float(m["rot_err_mean_deg"]), 3.0, places=3)
        self.assertAlmostEqual(float(m["yaw_net_err_deg"]), 3.0, places=3)
        self.assertLess(abs(float(m["yaw_cum_err_deg"])), 1e-3)        # a constant yaw error is not an accumulated one
        self.assertLess(float(m["mpjpe_anchored_mm"]), 1e-3)           # XY/yaw-anchored MPJPE is invariant to a global yaw
        self.assertGreater(float(m["mpjpe_global_mm"]), 1.0)           # the global trajectory error is not

    def test_constant_xy_offset_is_drift_not_tracking_error(self):
        ref = synth_ref()
        R, meta = synth_run(ref)
        Rc = dict(R)
        Rc["root_p"] = R["root_p"] + np.array([0.5, 0.0, 0.0])
        Rc["body"] = R["body"] + np.array([0.5, 0.0, 0.0])
        m = U.run_metrics(dict(self.rec0), Rc, meta, ref)
        self.assertAlmostEqual(float(m["drift_end_m"]), 0.5, places=5)
        self.assertAlmostEqual(float(m["drift_max_m"]), 0.5, places=5)
        # dance span is inclusive: F in [PAD, T-PAD] -> T - 2*PAD + 1 samples at 50 Hz
        self.assertAlmostEqual(float(m["drift_cum_ms"]), 0.5 * (meta["T"] - 2 * U.PAD + 1) / 50.0, places=4)
        self.assertLess(abs(float(m["mpjpe_anchored_mm"])), 1e-6)      # XY-anchored MPJPE removes the offset
        self.assertLess(abs(float(m["yaw_err_mean_deg"])), 1e-6)


if __name__ == "__main__":
    unittest.main()

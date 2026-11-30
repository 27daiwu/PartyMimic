"""V1.9 A: clip builder invariants (synthetic motion; no GPU, no robot)."""
import unittest
import numpy as np
from pmpipe import clip as C


def synth(T=600, fps=50.0):
    t = np.arange(T) / fps
    jp = np.zeros((T, 29))
    jp[:, 15] = 0.8 * np.sin(2 * np.pi * 0.5 * t)              # left shoulder pitch
    jp[:, 5] = 0.30 * np.sin(2 * np.pi * 0.3 * t)              # left ankle roll: exceeds +-0.2618 (pinned by retargeting)
    jp[:, 11] = 0.2 * np.sin(2 * np.pi * 0.3 * t + 1)
    jp[250, 17] += 1.0                                         # one-frame spike on left shoulder yaw
    rp = np.stack([0.01 * t, np.zeros(T), 0.78 + 0.01 * np.sin(t)], 1)
    rq = np.tile([1.0, 0, 0, 0], (T, 1))
    return dict(fps=fps, jp=jp, rp=rp, rq=rq)


class TestClip(unittest.TestCase):
    def test_ankle_soft_limit_is_smooth_and_bounded(self):
        M = synth(); out, rep = C.soft_limit_ankle_roll(M["jp"], 0.08)
        for i in C.ANKLE_ROLL:
            self.assertLessEqual(np.abs(out[:, i]).max(), C.ANKLE_LIM - 0.08 + 1e-9)
        self.assertGreaterEqual(rep["left_ankle_roll_joint"]["after_min_margin"], 0.08 - 1e-9)
        self.assertTrue(np.array_equal(np.delete(out, C.ANKLE_ROLL, 1), np.delete(M["jp"], C.ANKLE_ROLL, 1)))   # other joints bit-identical
        v0 = np.abs(C.fd_speed(M["jp"][:, 5:6])).max(); v1 = np.abs(C.fd_speed(out[:, 5:6])).max()
        self.assertLessEqual(v1, v0 + 1e-9)                       # compression never creates a velocity spike
        small = np.abs(M["jp"][:, 5]) < 0.09
        self.assertTrue(np.allclose(out[small, 5], M["jp"][small, 5]))   # identity well inside the range

    def test_velocity_limit_touches_only_the_offender(self):
        M = synth(); before = np.abs(C.fd_speed(M["jp"][:, 17:18])).max()
        out, rep = C.limit_velocity(M["jp"], 0.8)
        after = np.abs(C.fd_speed(out[:, 17:18])).max()
        self.assertGreater(before, 0.8 * 37); self.assertLessEqual(after, 0.8 * 37 + 1e-6)
        self.assertIn("left_shoulder_yaw_joint", rep)
        self.assertTrue(np.array_equal(out[:, 0:15], M["jp"][:, 0:15]))
        self.assertTrue(np.array_equal(out[:, 18:], M["jp"][:, 18:]))

    def test_clip_layout_and_continuity(self):
        M = synth(); clip, info = C.build_clip(M, 4.0, 8.0, None, None, 0, 0.08, 0.8)  # window frames 200..400 contain the spike (frame 250)
        J = clip["jp"]; nin, nout = info["blend_in_frames"], info["blend_out_frames"]
        self.assertEqual(len(J), nin + 200 + nout); self.assertEqual(info["total_frames"], len(J))
        self.assertGreaterEqual(nin, 50); self.assertGreaterEqual(nout, 50)
        np.testing.assert_allclose(J[0], M["jp"][0]); np.testing.assert_allclose(J[-1], M["jp"][0], atol=0.05)   # starts at / returns to the stance (dance frame 0)
        step = np.abs(np.diff(J, axis=0)).max(); self.assertLessEqual(step * 50, 0.8 * 37 + 1e-6)                        # no jump anywhere (incl. the seams)
        self.assertGreaterEqual(info["ankle_roll_min_margin"], 0.08 - 1e-6)
        qn = np.linalg.norm(clip["rq"], axis=1); np.testing.assert_allclose(qn, 1.0, atol=1e-9)

    def test_clip_from_start_has_no_blend_in(self):
        M = synth(); clip, info = C.build_clip(M, 0.0, 3.0, 0.0, None, 0)
        self.assertEqual(info["blend_in_frames"], 0); np.testing.assert_allclose(clip["jp"][0], M["jp"][0])
        np.testing.assert_array_equal(clip["jp"][:150], M["jp"][:150])        # unconditioned: the clip frames are the source frames, bit for bit

    def test_padded_layout(self):
        import tempfile, os
        M = synth(T=300)
        with tempfile.TemporaryDirectory() as d:
            C.write_npz(*C.build_clip(M, 0.0, 3.0, 0.0, 0.0, 0)[:1], os.path.join(d, "c.npz"))
            shp = C.make_padded(os.path.join(d, "c.npz"), os.path.join(d, "p.npz"), 50, 25)
            self.assertEqual(shp[0], 150 + 75)
            z = np.load(os.path.join(d, "p.npz")); self.assertTrue((z["joint_vel"][:50] == 0).all()); self.assertTrue((z["joint_vel"][-25:] == 0).all())
            self.assertEqual([str(n) for n in z["joint_names"]], C.JOINTS)


if __name__ == "__main__":
    unittest.main()

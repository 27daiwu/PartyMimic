"""Data-free regression tests of the contact-label code paths of the trainer (mirror augmentation must not touch reference contact labels)."""
import sys
import unittest
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "pipeline"))


class TestContactLabels(unittest.TestCase):
    def test_wm_mirror_does_not_touch_reference_contact(self):
        """audit: train.py's wm_mirror acts on world-model windows only (s, s1, a, a_prev, xi); ref_contact / reward never see it."""
        src = (REPO / "src/partymimic/train.py").read_text()
        i = src.index("def _mirror_windows"); body = src[i:src.index("def wm_update")]
        self.assertIn('("s", ms), ("s1", ms), ("a", mirror.joints), ("a_prev", mirror.joints), ("xi", mirror.xi)', body)
        self.assertNotIn("contact", body)

    def test_legacy_label_is_mirror_equivariant(self):
        """set_ref_contact uses only heights and horizontal speeds -> labels of a y-mirrored clip == foot-swapped labels."""
        from types import SimpleNamespace
        from partymimic.motion import MotionLib
        T = 200; g = torch.Generator().manual_seed(0)
        bp = torch.rand(T, 2, 3, generator=g) * 0.1; bv = torch.randn(T, 2, 3, generator=g) * 0.4
        # set_ref_contact reads the frames through MotionLib.bodies() in 65536-frame chunks (upstream: lazy FK / terrain aware),
        # so the stub has to provide num_frames / device / clip_start / clip_len / terrain_boxes and a bodies() accessor
        def mk(p, v):
            ns = SimpleNamespace(body_p=p, body_v=v, clip_id=torch.zeros(T, dtype=torch.long), names=["c"],
                                 num_frames=T, device="cpu", clip_start=torch.tensor([0]), clip_len=torch.tensor([T]),
                                 terrain_boxes=None)
            ns.bodies = lambda f: (ns.body_p[f], None, ns.body_v[f], None)
            return ns
        A, B = mk(bp, bv), mk(bp.flip(1) * torch.tensor([1., -1., 1.]), bv.flip(1) * torch.tensor([1., -1., 1.]))
        MotionLib.set_ref_contact(A, [0, 1]); MotionLib.set_ref_contact(B, [0, 1])
        self.assertTrue(torch.equal(A.ref_contact.flip(1), B.ref_contact))


if __name__ == "__main__":
    unittest.main()

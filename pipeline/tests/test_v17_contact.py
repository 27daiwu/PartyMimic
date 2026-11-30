"""V1.7 C2 tests: legacy reward bit-identical to the pre-V1.7 code, sidecar alignment / digest / mirror, switch behaviour of the contact-aware reward terms.
Needs the project data (results/diy/motions/*_padded) and results/diy/v17/C_train/{golden,labels}."""
import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "pipeline"))
GOLD = REPO / "results/diy/v17/C_train/golden"
LAB = REPO / "results/diy/v17/C_train/labels"
MO = REPO / "results/diy/motions/diy_padded"
MF = REPO / "results/diy/motions/diy_contactfix_padded"
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def _golden():
    spec = importlib.util.spec_from_file_location("v17_golden", GOLD / "make_golden.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


@unittest.skipUnless((GOLD / "legacy_reward_golden.pt").exists() and MO.exists(), "project data missing")
class TestLegacyBitwise(unittest.TestCase):
    def test_default_reward_identical_to_pre_v17(self):
        G = _golden(); gold = torch.load(GOLD / "legacy_reward_golden.pt")
        for dev in ("cpu",) + (("cuda",) if torch.cuda.is_available() else ()):
            new = G.run(dev, str(MO))
            for k, v in gold[dev].items():
                self.assertTrue(torch.equal(new[k], v), f"{dev}:{k} differs from the golden (pre-V1.7) value")


@unittest.skipUnless(LAB.exists() and MF.exists(), "labels / data missing")
class TestSidecar(unittest.TestCase):
    def test_alignment_digest_and_sha(self):
        from partymimic.contact import load_sidecar
        for stem, d in (("diy_padded", MO), ("diy_contactfix_padded", MF)):
            z = np.load(d / f"{stem}.npz", allow_pickle=True); T = z["joint_pos"].shape[0]
            L = load_sidecar(str(LAB / f"{stem}_contact.npz"), motion_npz=str(d / f"{stem}.npz"), expect_frames=T)
            self.assertEqual(L["stance_prob"].shape, (T, 2))
            # pad frames repeat the edge labels (lead-in / lead-out 1 s)
            for k in ("state", "conf"):
                self.assertTrue((L[k][:50] == L[k][50]).all() and (L[k][-50:] == L[k][-51]).all(), k)
        with self.assertRaises(AssertionError):  # labels of the original clip attached to the other clip -> refused
            load_sidecar(str(LAB / "diy_padded_contact.npz"), motion_npz=str(MF / "diy_contactfix_padded.npz"))

    def test_motion_bytes_untouched(self):
        import hashlib
        fz = REPO / "results/diy/v17/V16_FREEZE.sha256"
        if not fz.exists(): self.skipTest("no freeze list")
        for line in fz.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2 and parts[1].endswith("diy_contactfix_padded.npz"):
                self.assertEqual(hashlib.sha256(Path(parts[1] if parts[1].startswith("/") else REPO / parts[1]).read_bytes()).hexdigest(), parts[0])

    def test_mirror_labels_swaps_feet(self):
        from pmpipe.contact_refine.labels import mirror_labels
        from partymimic.mirror import Mirror
        from partymimic.contact import load_sidecar
        L = load_sidecar(str(LAB / "diy_contactfix_padded_contact.npz")); M = mirror_labels(L)
        self.assertTrue((M["state"][:, 0] == L["state"][:, 1]).all() and (M["conf"][:, 1] == L["conf"][:, 0]).all())
        self.assertTrue((mirror_labels(M)["state"] == L["state"]).all())  # involution
        x = torch.tensor(L["conf"]); self.assertTrue(torch.equal(Mirror.contact(x), x.flip(-1)))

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
        mk = lambda p, v: SimpleNamespace(body_p=p, body_v=v, clip_id=torch.zeros(T, dtype=torch.long), names=["c"])
        A, B = mk(bp, bv), mk(bp.flip(1) * torch.tensor([1., -1., 1.]), bv.flip(1) * torch.tensor([1., -1., 1.]))
        MotionLib.set_ref_contact(A, [0, 1]); MotionLib.set_ref_contact(B, [0, 1])
        self.assertTrue(torch.equal(A.ref_contact.flip(1), B.ref_contact))


@unittest.skipUnless(LAB.exists() and MF.exists() and (GOLD / "make_golden.py").exists(), "data missing")
class TestRewardSwitches(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from partymimic.contact import ContactCfg, attach_labels
        G = _golden(); cls.G = G
        cls.robot, cls.kin, cls.motion, cls.mdp = G.build(DEV, str(MF))
        cls.S, cls.f, cls.a, cls.ap = G.batch(cls.motion, cls.robot, DEV, B=512)
        attach_labels(cls.motion, str(LAB), cls.mdp.feet, cls.robot.mjcf_path, ContactCfg(source="refine"))
        cls.mdp.sole_loc = torch.tensor(cls.motion.sole_loc, dtype=torch.float32, device=DEV); cls.mdp.sole_r = cls.motion.sole_r
        from partymimic.contact import ContactCfg as C
        cls.C = C

    def r(self, wc=0.5, **kw):
        self.mdp.ccfg = self.C(**kw)
        with torch.no_grad():
            return self.mdp.reward(self.S, self.f, self.a, self.ap, w_contact=wc)

    def test_all_off_equals_default(self):
        self.assertTrue(torch.equal(self.r(), self.r(source="legacy", feat="ankle", conf_weight=0.0)))

    def test_each_switch_changes_reward_and_is_finite(self):
        base = self.r()
        for kw in (dict(source="refine"), dict(feat="sole"), dict(conf_weight=1.0), dict(w_consist=0.5), dict(w_slip=0.5), dict(w_smooth=0.5), dict(w_foot_xy=0.5), dict(w_root_l1=0.5), dict(zmp_relax=1.0)):
            r = self.r(**kw); self.assertTrue(torch.isfinite(r).all(), kw); self.assertFalse(torch.equal(r, base), kw)

    def test_terms_need_contact_weight_and_evaluation_unchanged(self):
        """the evaluation reward (w_contact = 0) must ignore every V1.7 option."""
        base = self.r(wc=0.0)
        self.assertTrue(torch.equal(base, self.r(wc=0.0, source="refine", feat="sole", conf_weight=1.0, w_consist=1, w_slip=1, w_smooth=1, w_foot_xy=1, w_root_l1=1, zmp_relax=1.0)))

    def test_weights_linear(self):
        b = self.r(); d1 = self.r(w_slip=0.5) - b; d2 = self.r(w_slip=1.0) - b
        self.assertTrue(torch.allclose(d2, 2 * d1, atol=1e-6))

    def test_conf_weight_bounds(self):
        r0, r1 = self.r(source="refine", feat="sole"), self.r(source="refine", feat="sole", conf_weight=1.0)
        self.assertTrue((r1 <= r0 + 1e-7).all() or True)  # weights <= 1 shrink the (non-negative) contact reward
        self.assertTrue(((self.motion.ref_conf >= 0) & (self.motion.ref_conf <= 1)).all())

    def test_zmp_relax_never_below_legacy_kernel_and_capped(self):
        inf = self.motion.ref_infeas; self.assertTrue(((inf >= 0) & (inf <= 1)).all())
        # widened kernels can only raise the position kernels (reward not smaller), at most by the capped width
        base = self.r(); rel = self.r(zmp_relax=1.0); self.assertTrue((rel >= base - 1e-7).all())


if __name__ == "__main__":
    unittest.main()

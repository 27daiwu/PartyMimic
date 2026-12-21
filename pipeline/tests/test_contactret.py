""" contact-consistent retarget (postprocess.contactret): a gliding reference becomes a planted, on-the-floor, in-place dance."""
import sys, unittest
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "src"))
from pmpipe.contact_refine import geometry as Gm  # noqa: E402
from pmpipe.postprocess import contactret as CR, config as C, steps as ST  # noqa: E402


def glide_clip(T=60, fps=50.0, v=0.4):
    """a 'dance-in-place + translating root' clip: both legs in the stand pose (soles 4 mm above the floor), the pelvis glides at v m/s."""
    ji = Gm.joint_index()
    q0 = np.zeros(29)
    for s in ("left", "right"):                       # a neutral, slightly bent-knee stand (synthetic; no result files needed)
        q0[ji[f"{s}_hip_pitch_joint"]] = -0.31; q0[ji[f"{s}_knee_joint"]] = 0.67; q0[ji[f"{s}_ankle_pitch_joint"]] = -0.36
    F = Gm.fk(np.zeros((1, 3)), np.array([[1.0, 0, 0, 0]]), q0[None])
    zstand = float(-(F["sole"][..., 2] - F["radius"]).min()) + 0.004
    t = np.arange(T) / fps; rp = np.c_[v * t, np.zeros(T), np.full(T, zstand)]
    return dict(q=np.repeat(q0[None], T, 0), root_p=rp, root_q=np.tile(np.array([1.0, 0, 0, 0]), (T, 1)), fps=fps, joint_names=list(Gm.model()["joint_names"]), jv=np.zeros((T, 29)))


class TestContactRet(unittest.TestCase):
    def test_glide_removed_feet_planted(self):
        M = glide_clip(); p = CR.CParams(root_mode="feet")
        R = CR.reconstruct(M, None, p, log=lambda *a: None); i = R["info"]
        self.assertLess(i["root_path_m"][1], 0.15, "the pelvis no longer glides")
        self.assertLess(i["slip_mean_mps"][1], 0.05); self.assertLess(i["slip_p95_mps"][1], 0.15)
        self.assertGreater(i["flat_frac"][1], 0.95, "soles on the floor during stance")
        self.assertGreater(i["min_clearance_mm"][1], 0.008, "self-collision clearance kept")
        self.assertLess(i["max_dq_deg"], 60)
        self.assertEqual(R["q"].shape, M["q"].shape)
        Fv = Gm.fk(R["root_p"], R["root_q"], R["q"]); H = (Fv["sole"][..., 2] - Fv["radius"]).min(-1)
        self.assertGreater(H.min(), -0.004, "no sole below the floor"); self.assertLess(np.abs(H).max(), 0.012, "both soles on the floor")

    def test_reference_mode_keeps_the_root_path(self):
        M = glide_clip(); R = CR.reconstruct(M, None, CR.CParams(root_mode="reference"), log=lambda *a: None)
        self.assertLess(R["info"]["root_xy_max_dev_mm"], 0.5); self.assertGreater(R["info"]["root_path_m"][1], 0.4)

    def test_contact_classification(self):
        H = np.full((10, 2, 14), 0.05); H[2:6, 0, CR.TOE_S] = 0.0; H[2:6, 0, CR.HEEL] = 0.06          # left foot: toe stand
        H[4, 1] = 0.0; H[5, 1] = 0.0                                                                 # right: a 2-frame flicker inside SWING -> hysteresis keeps SWING
        st, hh = CR.classify(H, np.zeros(10, bool), CR.CParams())
        self.assertEqual(st[2:6, 0].tolist(), [CR.TOE] * 4); self.assertEqual(st[0, 0], CR.SWING); self.assertEqual(st[4:6, 1].tolist(), [CR.SWING] * 2)
        self.assertEqual(st[0, 1], CR.SWING)
        st2, _ = CR.classify(H, np.ones(10, bool), CR.CParams()); self.assertTrue((st2 == CR.FLIGHT).all())

    def test_step_registered(self):
        self.assertIn("contactret", C.STEPS); self.assertIn("contactret", C.PROFILES)
        pl = C.Plan(profile="contactret", steps=C.PROFILES["contactret"]["steps"]); self.assertEqual(pl.cr_mode, "feet"); self.assertTrue(pl.experimental_reasons)
        self.assertIn("contactret", C.STEP_DOC); self.assertIn("contactret", C.VALIDATION)
        self.assertTrue(callable(getattr(ST, "process")))


if __name__ == "__main__":
    unittest.main()

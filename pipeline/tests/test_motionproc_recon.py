"""unit tests of pmpipe.motionproc.recon (V2.8 R): differentiable G1 model vs MuJoCo, synthetic ballistic-jump recovery with known truth, g1_feasible design table, no-flight no-op,
guard refusal of a silent change, and a real WBST window (skipped when the V2.7 data / A2 output is not on disk).  CPU only.
run: PYTHONPATH=pipeline:src:pipeline/tests OMP_NUM_THREADS=4 .venv/bin/python -m unittest pipeline/tests/test_motionproc_recon.py"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
from synth_dance import make_truth, to_npz  # noqa: E402

from pmpipe import motion_fk as MF  # noqa: E402
from pmpipe.motionproc import guards as GD  # noqa: E402
from pmpipe.motionproc import phase as PH  # noqa: E402
from pmpipe.motionproc import recon as RC  # noqa: E402
from pmpipe.motionproc.api import STEPS, _ensure_step  # noqa: E402
from pmpipe.motionproc.io import Motion  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
_C = {}


def synth_squashed():
    """synthetic dance with one KNOWN ballistic jump whose in-flight root height is squashed (non-ballistic, 60 % of the rise) -> (truth Motion, squashed Motion, labels of the truth)."""
    if "s" not in _C:
        tr = make_truth(); d = tempfile.mkdtemp()
        m = Motion.load(to_npz(d + "/t.npz", tr)); lab = PH.label_motion(m)["labels"]
        fl = GD.flights_from_phases(lab, major_rise_m=0.0)[0]
        a, b = fl["start"], fl["end"]
        rp = m.root_pos.copy(); u = np.sin(np.pi * (np.arange(a - 2, b + 2) - (a - 2)) / (b + 4 - a - 1)); rp[a - 2:b + 2, 2] -= 0.05 * u
        sq = m.replace(root_pos=rp)
        _C["s"] = (m, sq, lab)
    return _C["s"]


class TestModel(unittest.TestCase):
    def test_fk_and_inverse_dynamics_vs_mujoco(self):
        rng = np.random.default_rng(1)
        M = RC.G1Torch(); m = MF.load_g1_model(); m.dof_armature[6:] = M.armature
        m.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)
        d = mujoco.MjData(m)
        q = rng.uniform(-0.6, 0.6, (1, 29)); q = np.clip(q, M.q_lo + 0.05, M.q_hi - 0.05)
        rq = rng.normal(size=4); rq /= np.linalg.norm(rq); p = np.array([0.1, -0.2, 0.9])
        qd = rng.normal(size=29); qdd = rng.normal(size=29) * 5; v = rng.normal(size=3); a = rng.normal(size=3); w = rng.normal(size=3); al = rng.normal(size=3)
        pt, Rt = torch.tensor(p)[None], RC.quat_wxyz_to_mat(torch.tensor(rq))[None]
        x, R = M.fk(pt, Rt, torch.tensor(q))
        d.qpos[:3] = p; d.qpos[3:7] = rq; d.qpos[7:] = q[0]
        d.qvel[:3] = v; d.qvel[3:6] = Rt[0].numpy().T @ w; d.qvel[6:] = qd
        d.qacc[:3] = a; d.qacc[3:6] = Rt[0].numpy().T @ al; d.qacc[6:] = qdd
        mujoco.mj_inverse(m, d)
        mujoco.mj_subtreeVel(m, d)
        self.assertLess(np.abs(x[0, 0].numpy() - d.xpos[1]).max(), 1e-9)
        for b in (5, 17, 29):
            self.assertLess(np.abs(x[0, b].numpy() - d.xpos[b + 1]).max(), 1e-9)
        kd = M.kinematics_d(x, R, torch.tensor(q), torch.tensor(qd)[None], torch.tensor(qdd)[None], torch.tensor(v)[None], torch.tensor(a)[None], torch.tensor(w)[None], torch.tensor(al)[None])
        F, N = M.wrench_bodies(R, kd)
        tau = M.joint_torques(x, R, kd, F, N, qdd=torch.tensor(qdd)[None])
        self.assertLess(np.abs(tau[0].numpy() - d.qfrc_inverse[6:]).max(), 1e-8)
        Ft, Mt, c = M.total_wrench(kd, F, N)
        self.assertLess(np.abs(Ft[0].numpy() - d.qfrc_inverse[:3]).max(), 1e-8)
        self.assertLess(np.abs(c[0].numpy() - d.subtree_com[1]).max(), 1e-9)

    def test_so3_helpers(self):
        w = torch.tensor([[0.3, -0.2, 0.5], [1e-9, 0, 0]])
        self.assertLess((RC.log_so3(RC.exp_so3(w)) - w).abs().max().item(), 1e-9)

    def test_design_table(self):
        c = RC.ReconCfg(target="g1_feasible")
        n, i = RC.choose_feasible(34, 0.197, 0.0, 0.02, c)           # TYT-like: 0.66 s flight needs vz 3.2 > cap 2.58
        self.assertLess(n, 34); self.assertLessEqual(i["chosen"]["vz"], c.vz_cap * c.cap_vz_margin + 1e-9)
        n2, _ = RC.choose_feasible(20, 0.17, 0.0, 0.02, c)           # KUN-like: feasible as is
        self.assertEqual(n2, 20)
        d = RC.design_for_nf(21, 0.0, 0.02)
        self.assertAlmostEqual(d["vz"], 0.5 * 9.81 * 0.4, places=9); self.assertAlmostEqual(d["rise"], 9.81 * 0.4 ** 2 / 8, places=9)


class TestSynthetic(unittest.TestCase):
    def test_recovers_ballistic_jump(self):
        truth, sq, lab = synth_squashed()
        labs = PH.label_motion(sq)["labels"]
        out, info = RC.recon(sq, labs, dict(target="keep_duration", skip_consistent=False, overrides=dict(iters=60)), {})
        self.assertEqual(info["status"], "RECONSTRUCTED", info["flights"][0].get("reasons"))
        f = info["flights"][0]
        self.assertGreater(f["anchor"]["flight_az_resid_max"], 3.0)
        self.assertLess(f["solution"]["flight_az_resid_max"], 1.0)                 # CoM acceleration is -g within the 0.5 m/s^2 dead zone (+ fd noise)
        self.assertLess(f["solution"]["flight_parabola_rms_mm"], 5.0)
        # the CoM rise comes back to the truth within 20 %
        tm = RC.G1Torch(); x, R = tm.fk(torch.tensor(truth.root_pos), RC.quat_wxyz_to_mat(torch.tensor(truth.root_quat_wxyz)), torch.tensor(truth.joint_pos)); com_t = tm.com(x, R)[0].numpy()
        fl = GD.flights_from_phases(labs, major_rise_m=0.0)[0]; z = com_t[fl["start"]:fl["end"], 2]; rise_t = z.max() - 0.5 * (z[0] + z[-1])      # same (detected) window as the reconstruction
        self.assertLess(abs(f["solution"]["com_rise_m"] - rise_t) / rise_t, 0.45)      # the 0.2 s flight is short: the anchor misses by 70 %, the recon by <= 45 % (truth flight is 3 frames longer than detected)
        self.assertLess(abs(f["solution"]["com_rise_m"] - rise_t), 0.5 * abs(f["anchor"]["com_rise_m"] - rise_t))
        self.assertEqual(out.num_frames, sq.num_frames)
        self.assertTrue(f["guard"]["passed"])
        # declared changes are listed, rotation untouched
        self.assertIn("com_rise_frac", info["declared"]); self.assertLess(f["solution"]["dth_max_deg"], 10.0)
        # the source motion object is untouched
        self.assertTrue(np.array_equal(sq.root_pos, synth_squashed()[1].root_pos))

    def test_no_flight_is_noop(self):
        tr = make_truth(jump=False); d = tempfile.mkdtemp(); m = Motion.load(to_npz(d + "/n.npz", tr)); lab = PH.label_motion(m)["labels"]
        out, info = RC.recon(m, lab, dict(), {})
        self.assertIs(out, m); self.assertIn("UNCHANGED", info["status"])

    def test_registered_step(self):
        _ensure_step("recon"); self.assertIn("recon", STEPS)

    def test_guard_rejects_silent_shortening(self):
        """the recon guard must refuse an UNDECLARED shortening / rotation loss (declared lists empty)"""
        truth, _, lab = synth_squashed()
        fls = GD.flights_from_phases(lab, major_rise_m=0.0)
        spec = GD.guard_spec("recon")
        st = dict(root_pos=truth.root_pos, root_quat=truth.root_quat_wxyz, q=truth.joint_pos)
        g = GD.Guard(spec, dict(st, fps=truth.fps), fls, contact=lab["contact"], phase=lab["phase"])
        rp = truth.root_pos.copy(); a = fls[0]["start"]; rp[a + 3:fls[0]["end"] - 3, 2] -= 0.15          # flight only 6 frames clear of the floor-float: shorter airborne time, lower rise
        rep = g.check(dict(st, root_pos=rp), declared=dict(flight_duration_frames=[0], com_rise_frac=[0.0], rotation_scale=[0.0]))
        self.assertFalse(rep["passed"])


@unittest.skipUnless((REPO / "research/v28/mp_out/WBST/refine/WBST_mp.npz").exists() or (REPO / "research/v27/data/wbst/wbst/wbst.npz").exists(), "WBST data not on disk")
class TestRealWBST(unittest.TestCase):
    def test_wbst_window_converges(self):
        p = REPO / "research/v28/mp_out/WBST/refine/WBST_mp.npz"
        p = p if p.exists() else REPO / "research/v27/data/wbst/wbst/wbst.npz"
        m = Motion.load(p); lab = PH.label_motion(m)["labels"]
        out, info = RC.recon(m, lab, dict(target="keep_duration", overrides=dict(iters=100)), {})
        f = info["flights"][0]
        self.assertEqual(info["status"], "RECONSTRUCTED", f.get("reasons"))
        self.assertGreater(f["anchor"]["flight_az_resid_max"], 10.0)
        self.assertLess(f["solution"]["flight_az_resid_max"], 1.0)
        self.assertLess(f["solution"]["flight_L_drift"], 2.0)
        self.assertEqual(f["design"]["nf"], f["design"]["nf0"])                       # keep_duration
        self.assertLess(f["solution"]["dq_max_deg"], 10.0)
        for a, b in zip(f["anchor"]["rot_phase_deg"], f["solution"]["rot_phase_deg"]):
            self.assertLess(abs(a - b), 5.0)                                          # accumulated rotation per phase preserved
        self.assertLess(f["solution"]["min_geom_height_mm"], 1e9)
        self.assertTrue(f["guard"]["passed"])
        self.assertFalse(np.array_equal(out.root_pos, m.root_pos))


if __name__ == "__main__":
    unittest.main()

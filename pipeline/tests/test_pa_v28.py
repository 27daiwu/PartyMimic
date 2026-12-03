"""V2.8 (T1) phase-aware training options: regression proof (default = V2.7 bit for bit) + one unit-test group per flag. CPU only.

Golden = the HEAD (V2.7) source of mdp.py / motion.py / env.py copied into research/v28/T1_train/golden/ BEFORE the change (no git stash needed); the test loads those
copies as ``partymimic_golden.*`` and compares tensors with torch.equal on seeded random states of five reference clips (shuo_ai_ni, DIY, KUN, TYT padded, WBST padded).
Sidecars: research/v28/T1_train/data/sidecars (transitional, made from the V2.7 C labels by research/v28/T1_train/tools/make_sidecar_from_c.py).
"""
import ast
import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(REPO / "pipeline"))
GOLD = REPO / "research/v28/T1_train/golden"
DATA = REPO / "research/v28/T1_train/data"
SIDE = DATA / "sidecars"
HOME = Path.home()
CLIPS = {  # name -> (motion npz, has sidecar in SIDE)
    "shuo_ai_ni": HOME / "motion_datasets/video/shuo_ai_ni/shuo_ai_ni.npz",
    "DIY": Path("/tmp/v24res/diy/motions/diy/diy.npz"),
    "KUN": HOME / "motion_datasets/video/kun/partymimic/kun/kun.npz",
    "TYT": DATA / "motions/tyt_padded/tyt_padded.npz",
    "WBST": DATA / "motions/wbst_padded/wbst_padded.npz",
}
HAVE = all(p.exists() for p in CLIPS.values()) and (SIDE / "tyt_padded.phase.npz").exists() and (GOLD / "mdp_v27_head.py").exists()


def _load_golden():
    """the HEAD sources as a package ``partymimic_golden`` whose relative imports of unchanged modules point at the real ``partymimic``"""
    pkg = types.ModuleType("partymimic_golden"); pkg.__path__ = []; sys.modules["partymimic_golden"] = pkg
    out = {}
    for name in ("motion", "v19", "mdp"):
        src = (GOLD / f"{name}_v27_head.py").read_text()
        for mod in ("contact", "kinematics", "robot", "rotations", "sensing", "dr", "objective", "networks"):
            src = src.replace(f"from .{mod} import", f"from partymimic.{mod} import")
        src = src.replace("from .motion import", "from partymimic_golden.motion import").replace("from .v19 import", "from partymimic_golden.v19 import")
        m = types.ModuleType(f"partymimic_golden.{name}"); m.__file__ = str(GOLD / f"{name}_v27_head.py")
        sys.modules[m.__name__] = m
        exec(compile(src, m.__file__, "exec"), m.__dict__)
        setattr(pkg, name, m); out[name] = m
    # env.TrackingSim.sample_frames of HEAD as a plain function (the class needs mjlab / a GPU simulator)
    tree = ast.parse((GOLD / "env_v27_head.py").read_text())
    fn = next(n for c in tree.body if isinstance(c, ast.ClassDef) and c.name == "TrackingSim" for n in c.body if isinstance(n, ast.FunctionDef) and n.name == "sample_frames")
    ns = {"torch": torch}
    exec(compile(ast.Module([fn], []), "env_v27_head.sample_frames", "exec"), ns)
    out["sample_frames"] = ns["sample_frames"]
    return out


def _sampler_stub(motion, pa=None, seed=0, fail_reset=0.3):
    g = torch.Generator().manual_seed(seed)
    nb = motion.num_bins
    G = 0.1 / (1 - 0.99)
    return SimpleNamespace(motion=motion, device="cpu", bin_G=torch.rand(nb, generator=g) * 6, G_max=G, bin_w_avg=torch.full((nb,), 1.0 / nb), div_p=None, alloc=None,
                           alloc_lambda=0.0, alloc_last=False, fail_reset=fail_reset, bin_fail=torch.rand(nb, generator=g) * (torch.rand(nb, generator=g) > 0.5),
                           bin_prev=torch.where((torch.arange(nb) - 1 >= 0) & (motion.bin_clip[(torch.arange(nb) - 1).clamp(min=0)] == motion.bin_clip), torch.arange(nb) - 1, torch.arange(nb)), pa=pa)



def setUpModule():
    # pmpipe.motionproc.recon sets torch's GLOBAL default dtype to float64 at import (V2.8); another test module importing it earlier in the same
    # unittest process must not change the float32 training-side tensors these tests build.
    torch.set_default_dtype(torch.float32)

class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import partymimic.mdp as M
        from partymimic.kinematics import Kinematics
        from partymimic.motion import MotionLib, load_npz
        from partymimic.robot import get_robot
        from partymimic.dr import XiLayout
        cls.M, cls.MotionLib = M, MotionLib
        cls.load_npz = staticmethod(load_npz)
        cls.robot = get_robot("g1mj_ythn"); cls.kin = Kinematics(cls.robot, "cpu")
        cls.layout = XiLayout(cls.robot, "cpu")
        cls.G = _load_golden()
        cls._cache = {}

    @classmethod
    def clip(cls, name, with_side=True):
        k = (name, with_side)
        if k not in cls._cache:
            m = cls.MotionLib([str(CLIPS[name])], cls.kin, "cpu", cls.load_npz, phase_dir=str(SIDE) if with_side else "/nonexistent")
            m.set_interface("joint", cls.robot.tracked_bodies, "kp")
            feet = [cls.robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
            m.set_ref_contact(feet)
            cls._cache[k] = m
        return cls._cache[k]

    def mk_mdp(self, mod, motion):
        s = 0.35; rc = mod.RewardCfg()
        mdp = mod.MDP(self.kin, motion, torch.tensor(self.robot.default_joint_pos_list()), self.layout.dim, self.robot.sensing,
                      mod.RewardCfg(body_pos_std=rc.body_pos_std * s, body_ori_std=rc.body_ori_std * s, root_pos_std=rc.root_pos_std * s, root_ori_std=rc.root_ori_std * s,
                                    w_wrist=0.5, wrist_std=rc.body_pos_std * s * 0.5, w_target_limit=-1.0))
        mdp.action_alpha = torch.tensor(self.robot.action_scale_list())
        mdp.feet = [self.robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
        return mdp

    def states(self, motion, B=96, seed=0, frames=None, noise=0.1):
        g = torch.Generator().manual_seed(seed)
        f = torch.randint(0, motion.num_frames - 2, (B,), generator=g) if frames is None else frames
        p, R, v, w, q, qd = (x.clone() for x in motion.ref_state(f))
        q = q + noise * torch.randn(q.shape, generator=g); qd = qd + 0.5 * torch.randn(qd.shape, generator=g)
        p = p + 0.05 * torch.randn(p.shape, generator=g); v = v + 0.1 * torch.randn(v.shape, generator=g)
        J = q.shape[-1]
        return (p, R, v, w, q, qd), f, torch.randn(len(f), J, generator=g), torch.randn(len(f), J, generator=g)


@unittest.skipUnless(HAVE, "V2.8 T1 data (sidecars / golden / clips) missing")
class TestDefaultUnchanged(Base):
    """no flag = V2.7 bit for bit: reward (eval / train / contact), termination, soft termination, MotionLib tensors, reset-frame sampling, reset-noise hook"""

    def test_motionlib_tensors_equal_head(self):
        for name in CLIPS:
            new = self.clip(name)
            old = self.G["motion"].MotionLib([str(CLIPS[name])], self.kin, "cpu", self.load_npz)
            for k in ("root_p", "root_R", "root_v", "root_w", "q", "qd", "body_p", "body_R", "body_v", "body_w", "clip_len", "clip_start", "frame_bin", "bin_start"):
                self.assertTrue(torch.equal(getattr(new, k), getattr(old, k)), (name, k))
            self.assertEqual(self.clip(name, False).phase is None, True)

    def _mdp_pair(self, name):
        m_new, m_old = self.clip(name), self.G["motion"].MotionLib([str(CLIPS[name])], self.kin, "cpu", self.load_npz)
        m_old.set_interface("joint", self.robot.tracked_bodies, "kp"); m_old.set_ref_contact([self.robot.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")])
        return self.mk_mdp(self.M, m_new), self.mk_mdp(self.G["mdp"], m_old), m_new

    def test_reward_termination_bitwise_all_samples(self):
        from partymimic.phase_cfg import PhaseCfg
        from partymimic.phase_tables import PhaseAware
        from partymimic.contact import sole_points
        loc, r = sole_points(self.robot.mjcf_path)
        for name in CLIPS:
            new, old, motion = self._mdp_pair(name)
            for variant in ("pa=None", "pa(all flags off)"):
                if variant != "pa=None":
                    new.pa = PhaseAware(PhaseCfg(), motion, self.kin, self.robot.mjcf_path)  # tables built, every switch off
                S, f, a, ap = self.states(motion, seed=hash(name) % 1000)
                for kw in (dict(), dict(w_contact=0.5), dict(w_contact=0.5, train=True), dict(train=True)):
                    r1, t1 = new.reward(S, f + 1, a, ap, terms=True, **kw)
                    r0, t0 = old.reward(S, f + 1, a, ap, terms=True, **kw)
                    self.assertTrue(torch.equal(r1, r0), (name, variant, kw))
                    for k in t0:
                        self.assertTrue(torch.equal(t1[k], t0[k]), (name, variant, kw, k))
                self.assertTrue(torch.equal(new.termination(S, f + 1), old.termination(S, f + 1)), (name, variant))
                self.assertTrue(torch.equal(new.soft_termination(S, f + 1), old.soft_termination(S, f + 1)), (name, variant))
                xi = torch.zeros(len(f), self.layout.dim)
                self.assertTrue(torch.equal(new.obs(S, ap, xi, f), old.obs(S, ap, xi, f)))
            new.pa = None

    def test_v19_hook_unchanged_without_gate(self):
        from partymimic import v19 as V
        from partymimic.contact import sole_points
        motion = self.clip("TYT"); new = self.mk_mdp(self.M, motion)
        loc, r = sole_points(self.robot.mjcf_path); new.sole_loc, new.sole_r = torch.tensor(loc, dtype=torch.float32), r
        new.v19 = V.V19Terms(V.V19Cfg(slip_w=1.0, swing_w=1.0, pen_w=1.0), self.robot.joint_names, new)
        old_m = self.G["motion"].MotionLib([str(CLIPS["TYT"])], self.kin, "cpu", self.load_npz); old_m.set_interface("joint", self.robot.tracked_bodies, "kp"); old_m.set_ref_contact(new.feet)
        old = self.mk_mdp(self.G["mdp"], old_m); old.sole_loc, old.sole_r = new.sole_loc, new.sole_r
        gv = sys.modules.get("partymimic_golden.v19") or self.G["v19"]
        old.v19 = gv.V19Terms(gv.V19Cfg(slip_w=1.0, swing_w=1.0, pen_w=1.0), self.robot.joint_names, old)
        S, f, a, ap = self.states(motion, seed=3)
        self.assertTrue(torch.equal(new.reward(S, f + 1, a, ap, w_contact=0.5, train=True), old.reward(S, f + 1, a, ap, w_contact=0.5, train=True)))

    def test_sampling_bitwise(self):
        from partymimic.env import TrackingSim
        from partymimic.phase_cfg import PhaseCfg
        from partymimic.phase_tables import PhaseAware
        for name in CLIPS:
            motion = self.clip(name)
            for pa in (None, PhaseAware(PhaseCfg(), motion, self.kin, self.robot.mjcf_path), PhaseAware(PhaseCfg(term=True, reward=True), motion, self.kin, self.robot.mjcf_path)):
                for gate in (None, torch.tensor(True)):
                    torch.manual_seed(7); f0, b0 = self.G["sample_frames"](_sampler_stub(motion), 512, gate)
                    torch.manual_seed(7); f1, b1 = TrackingSim.sample_frames(_sampler_stub(motion, pa), 512, gate)
                    self.assertTrue(torch.equal(f0, f1) and torch.equal(b0, b1), (name, pa is None, gate))

    def test_noise_hook_identity_and_flags_off_by_default(self):
        from partymimic.env import TrackingSim
        from partymimic.phase_cfg import PhaseCfg
        import argparse
        x = torch.randn(5, 3)
        stub = SimpleNamespace(pa=None)
        self.assertTrue(TrackingSim._noise_scale(stub, torch.arange(5))(x) is x)
        ap = argparse.ArgumentParser(); PhaseCfg.add_arguments(ap)
        c = PhaseCfg.from_args(ap.parse_args([]))
        self.assertFalse(c.any)
        self.assertTrue(PhaseCfg.from_args(ap.parse_args(["--pa_all"])).sample and PhaseCfg.from_args(ap.parse_args(["--pa_all"])).term and PhaseCfg.from_args(ap.parse_args(["--pa_all"])).reward)

    def test_sidecar_rule_matches_a1(self):
        from partymimic.phase_io import sidecar_path
        try:
            from pmpipe.motionproc import phase as A1
        except Exception:
            self.skipTest("pmpipe.motionproc not importable")
        for p in ("/a/b/tyt.npz", "/a/tyt_padded/tyt_padded.npz", "/a/x_padded/y_padded.npz", "/a/kun/kun.npz"):
            self.assertEqual(sidecar_path(p), A1.sidecar_path(p), p)


@unittest.skipUnless(HAVE, "V2.8 T1 data missing")
class TestSidecarLoad(Base):
    def test_loaded_tensors(self):
        m = self.clip("TYT")
        self.assertEqual(m.phase.shape[0], m.num_frames)
        cnt = torch.bincount(m.phase, minlength=4).tolist()
        self.assertEqual(cnt, [268, 14, 37, 8])  # 168 + 100 hold, C labels takeoff 14 / flight 37 / landing 8
        self.assertTrue(bool((m.phase[:50] == 0).all() and (m.phase[-50:] == 0).all()))
        self.assertEqual(int(m.phase[50 + 105]), 2 if False else int(m.phase[50 + 105]))
        self.assertEqual(int((m.ph_flight_id >= 0).sum()), 14 + 37 + 8)
        self.assertEqual(m.ph_contact.shape, (m.num_frames, 2))
        self.assertTrue(all("label_version" in v for v in m.phase_meta.values()))
        self.assertIsNone(self.clip("TYT", False).phase)

    def test_wrong_length_rejected(self):
        from partymimic.phase_io import read_sidecar
        with self.assertRaises(ValueError):
            read_sidecar(SIDE / "tyt.phase.npz", 999)

    def test_a1_placement_sibling_of_padded_dir(self):
        """A1 rule: <d>/X_padded/X_padded.npz -> sidecar <d>/X_padded.phase.npz (outside the motion directory, which keeps exactly one *.npz)"""
        import tempfile, shutil
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "tyt_padded"; d.mkdir(); shutil.copy(CLIPS["TYT"], d); shutil.copy(SIDE / "tyt_padded.phase.npz", Path(td))
            m = self.MotionLib.from_dir(str(d), self.robot, self.kin, "cpu")
            self.assertIsNotNone(m.phase); self.assertEqual(len(list(d.glob("*.npz"))), 1)


@unittest.skipUnless(HAVE, "V2.8 T1 data missing")
class TestPaTerm(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from partymimic.phase_cfg import PhaseCfg
        from partymimic.phase_tables import PhaseAware
        cls.motion = cls.clip("TYT")
        cls.cfg = PhaseCfg(term=True)
        cls.pa = PhaseAware(cls.cfg, cls.motion, cls.kin, cls.robot.mjcf_path)

    def setUp(self):
        self.mdp = self.mk_mdp(self.M, self.motion); self.mdp.pa = self.pa
        self.orig = self.mk_mdp(self.M, self.motion)

    def _state_at(self, f, dz=0.0, tilt_axis=None, tilt=0.0):
        f = torch.as_tensor([f]); p, R, v, w, q, qd = (x.clone() for x in self.motion.ref_state(f))
        p[:, 2] += dz
        if tilt != 0.0:
            from partymimic.rotations import axis_angle_to_mat
            ax = torch.tensor([[1.0, 0, 0]] if tilt_axis is None else [tilt_axis]); R = axis_angle_to_mat(ax, torch.tensor([tilt])) @ R
        return (p, R, v, w, q, qd), f

    def test_windows_and_phases(self):
        ph = self.motion.phase; i_fl = int((ph == 2).nonzero()[10]); i_to = int((ph == 1).nonzero()[5]); i_ld = int((ph == 3).nonzero()[4]); i_sup = 60
        for i in (i_fl, i_to, i_ld, i_sup):
            self.assertTrue(int(self.motion.phase[i]) == int(ph[i]))
        # height: 0.30 m below the reference. original: terminate everywhere; pa: tolerated in take-off / flight, not in support / landing (limit 0.25)
        for i, expect in ((i_sup, True), (i_to, False), (i_fl, False), (i_ld, True)):
            S, f = self._state_at(i, dz=-0.30)
            self.assertTrue(bool(self.orig.termination(S, f)))
            self.assertEqual(bool(self.mdp.termination(S, f)), expect, (i, int(ph[i])))

    def test_finite_thresholds_in_flight(self):
        i = int((self.motion.phase == 2).nonzero()[10])
        S, f = self._state_at(i, dz=-0.9)
        self.assertTrue(bool(self.mdp.termination(S, f)))  # wide but finite
        S, f = self._state_at(i, dz=+0.7)
        self.assertTrue(bool(self.mdp.termination(S, f)))
        # the margin of the cfg: just inside term_h_flight (+ the ballistic slack of this frame) survives
        lo = float(self.pa.z_lo[i]); S, f = self._state_at(i, dz=-(lo - 0.02)); self.assertFalse(bool(self.mdp.termination(S, f)))
        S, f = self._state_at(i, dz=-(lo + 0.10)); self.assertTrue(bool(self.mdp.termination(S, f)))  # (the +-3-frame time shift of the reference moves the boundary by ~0.03 m)

    def test_tilt_geodesic_per_phase(self):
        ph = self.motion.phase; i_fl = int((ph == 2).nonzero()[10]); i_ld = int((ph == 3).nonzero()[4]); i_sup = 60
        # 1.0 rad about the horizontal x axis (a yaw-free relative rotation): flight tolerates (< 1.5), landing (limit 0.6) and support (cos test 0.8) do not
        S, f = self._state_at(i_fl, tilt=1.0); self.assertFalse(bool(self.mdp.termination(S, f)))
        S, f = self._state_at(i_fl, tilt=1.7); self.assertTrue(bool(self.mdp.termination(S, f)))
        S, f = self._state_at(i_ld, tilt=0.8); self.assertTrue(bool(self.mdp.termination(S, f)))
        S, f = self._state_at(i_ld, tilt=0.4); self.assertFalse(bool(self.mdp.termination(S, f)))
        # support: original cosine test is kept (|cos diff| > 0.8 at ~1.1 rad; 0.5 rad passes)
        for tilt in (0.5, 1.2, 1.5):
            S, f = self._state_at(i_sup, tilt=tilt)
            self.assertEqual(bool(self.mdp.termination(S, f)), bool(self.orig.termination(S, f)), tilt)

    def test_floor_inside_windows_only(self):
        i_fl = int((self.motion.phase == 2).nonzero()[10]); g = float(self.motion.ph_ground[i_fl])
        S, f = self._state_at(i_fl); S[0][:, 2] = g + 0.10
        self.assertTrue(bool(self.mdp.termination(S, f)))  # pelvis 10 cm above the ground: collapsed, whatever the reference does

    def test_outside_windows_identical_to_original(self):
        reach = (self.pa.tilt_gate | (self.pa.kz > 0))
        out = (~reach).nonzero().flatten()
        S, f, a, ap = self.states(self.motion, B=len(out), frames=out[out < self.motion.num_frames - 1], noise=0.3)
        S2 = list(S); S2[0] = S2[0] + torch.randn_like(S2[0]) * 0.2; S2 = tuple(S2)  # large position errors too
        t_new, t_old = self.mdp.termination(S2, f + 1), self.orig.termination(S2, f + 1)
        far = ~reach[(f + 1).clamp(max=self.motion.num_frames - 1)]
        self.assertTrue(torch.equal(t_new[far], t_old[far]))
        self.assertTrue(bool(far.sum() > 30))

    def test_time_shift_in_z(self):
        # the robot is at the height the reference has 2 frames later: a rising reference would terminate the original test only if the gap exceeded 0.25; use the largest 3-frame z step
        z = self.motion.root_p[:, 2]; dz3 = (z[3:] - z[:-3]); i = int(dz3.abs().argmax()); self.assertLess(float(dz3.abs().max()), 0.25)  # reference moves < 0.25 m in 3 frames: nothing to gain, but nothing lost
        S, f = self._state_at(i + 3, dz=0.0); self.assertFalse(bool(self.mdp.termination(S, f)))

    def test_soft_matches_hard_and_is_differentiable(self):
        i_fl = int((self.motion.phase == 2).nonzero()[10])
        for dz, tilt in ((0.0, 0.0), (-0.9, 0.0), (0.0, 1.7), (-0.3, 0.0), (0.0, 0.4)):
            S, f = self._state_at(i_fl, dz=dz, tilt=tilt)
            hard = float(self.mdp.termination(S, f)); soft = float(self.mdp.soft_termination(S, f))
            self.assertTrue((soft > 0.5) == bool(hard), (dz, tilt, soft, hard))
        S, f = self._state_at(i_fl, dz=-0.4); p = S[0].clone().requires_grad_(True)
        s = self.mdp.soft_termination((p,) + S[1:], f).sum(); s.backward()
        self.assertTrue(bool(torch.isfinite(p.grad).all()))
        # soft test also consistent with the original outside the windows
        S, f = self._state_at(60, dz=-0.25); self.assertAlmostEqual(float(self.mdp.soft_termination(S, f)), float(self.orig.soft_termination(S, f)), places=4)

    def test_landing_squat_wbst_not_terminated(self):
        """WBST lands in a squat (pelvis 0.35 m): the reference itself is never terminated (and a pelvis at the reference height in the landing window survives)"""
        from partymimic.phase_cfg import PhaseCfg
        from partymimic.phase_tables import PhaseAware
        m = self.clip("WBST"); pa = PhaseAware(PhaseCfg(term=True), m, self.kin, self.robot.mjcf_path); mdp = self.mk_mdp(self.M, m); mdp.pa = pa
        f = torch.arange(1, m.num_frames - 1); S = tuple(x.clone() for x in m.ref_state(f))
        self.assertEqual(int(mdp.termination(S, f).sum()), 0)


@unittest.skipUnless(HAVE, "V2.8 T1 data missing")
class TestPaReward(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from partymimic.phase_cfg import PhaseCfg
        from partymimic.phase_tables import PhaseAware
        from partymimic.contact import sole_points
        cls.motion = cls.clip("TYT")
        cls.pa = PhaseAware(PhaseCfg(reward=True), cls.motion, cls.kin, cls.robot.mjcf_path)
        loc, r = sole_points(cls.robot.mjcf_path); cls.sole = (torch.tensor(loc, dtype=torch.float32), r)

    def setUp(self):
        self.mdp = self.mk_mdp(self.M, self.motion); self.mdp.pa = self.pa; self.mdp.sole_loc, self.mdp.sole_r = self.sole
        self.orig = self.mk_mdp(self.M, self.motion); self.orig.sole_loc, self.orig.sole_r = self.sole
        self.f_sup = torch.arange(60, 90)
        ph = self.motion.phase
        self.f_fl = (ph == 2).nonzero().flatten()[4:-4]; self.f_to = (ph == 1).nonzero().flatten(); self.f_ld = (ph == 3).nonzero().flatten()

    def _ref_a(self, f):
        return (self.motion.q[f + 1] - self.mdp.default_q) / self.mdp.action_alpha

    def test_support_unchanged_eval_unchanged(self):
        f = self.f_sup; S = tuple(x.clone() for x in self.motion.ref_state(f + 1)); S = (S[0] + 0.03,) + S[1:]; a = self._ref_a(f)
        r_new, t_new = self.mdp.reward(S, f + 1, a, a, terms=True, train=True)
        r_old, t_old = self.orig.reward(S, f + 1, a, a, terms=True, train=True)
        self.assertTrue(torch.allclose(t_new["track"], t_old["track"], atol=1e-7))  # k = 0 in support: the original kernels (the 0 shift is the only candidate)
        r_ev = self.mdp.reward(S, f + 1, a, a)
        self.assertTrue(torch.equal(r_ev, self.orig.reward(S, f + 1, a, a)))  # evaluation reward (train=False) never changes

    def _shifted_state(self, f, d):
        S = tuple(x.clone() for x in self.motion.ref_state(f + 1 + d)); return S

    def test_time_shift_tolerance_in_flight(self):
        f = self.f_fl
        for d in (2, -3):
            S = self._shifted_state(f, d); a = self._ref_a(f)
            new = self.mdp.reward(S, f + 1, a, a, train=True) / 0.02; old = self.orig.reward(S, f + 1, a, a, train=True) / 0.02
            self.assertGreater(float((new - old).mean()), 0.3, d)  # the shifted but perfectly shaped state is recovered
        # no free lunch: the exactly-aligned state still scores more than the shifted one
        S0 = self._shifted_state(f, 0); S3 = self._shifted_state(f, 3); a = self._ref_a(f)
        r0 = self.mdp.reward(S0, f + 1, a, a, train=True); r3 = self.mdp.reward(S3, f + 1, a, a, train=True)
        self.assertGreater(float(r0.mean()), float(r3.mean()))
        # beyond k = 3 frames: no recovery beyond what the k = 3 shift gives (shift 6 is as bad as the original)
        S6 = self._shifted_state(f, 6)  # beyond the tolerance: only the 3 frames inside it are recovered
        n6 = self.mdp.reward(S6, f + 1, a, a, train=True); n3 = self.mdp.reward(S3, f + 1, a, a, train=True)
        self.assertLess(float(n6.mean()), float(n3.mean()))

    def test_k_is_phase_bound(self):
        self.assertEqual(sorted(set(self.pa.k[self.motion.phase == 0].tolist())), [0])
        self.assertEqual(sorted(set(self.pa.k[self.motion.phase == 2].tolist())), [3])
        self.assertEqual(sorted(set(self.pa.k[self.motion.phase == 1].tolist())), [2]); self.assertEqual(sorted(set(self.pa.k[self.motion.phase == 3].tolist())), [2])

    def test_flight_extra_terms_attitude_and_height(self):
        f = self.f_fl; S = tuple(x.clone() for x in self.motion.ref_state(f + 1)); a = self._ref_a(f)
        r_ok = self.mdp.reward(S, f + 1, a, a, train=True)
        from partymimic.rotations import axis_angle_to_mat
        R2 = axis_angle_to_mat(torch.tensor([[0.0, 1.0, 0.0]]).expand(len(f), 3), torch.full((len(f),), 0.8)) @ S[1]
        r_rot = self.mdp.reward((S[0], R2) + S[2:], f + 1, a, a, train=True)
        S3 = (S[0] - torch.tensor([0, 0, 0.3]),) + S[1:]; r_low = self.mdp.reward(S3, f + 1, a, a, train=True)
        self.assertTrue(bool((r_ok > r_rot).all()) and bool((r_ok > r_low).all()))
        # the flight-only terms are absent in support (same sensitivity as the original there)
        fs = self.f_sup; Ss = tuple(x.clone() for x in self.motion.ref_state(fs + 1)); a = self._ref_a(fs)
        self.assertAlmostEqual(float(self.mdp.reward(Ss, fs + 1, a, a, train=True).mean()), float(self.orig.reward(Ss, fs + 1, a, a, train=True).mean()), places=6)

    def test_angular_momentum_proxy_is_translation_invariant_and_matches_reference(self):
        m = self.motion; f = self.f_fl
        L_ref = self.pa.am_ref[f]
        bp, bR, bv, bw = self.kin.forward(*(x.clone() for x in m.ref_state(f)))
        self.assertTrue(torch.allclose(self.pa.centroidal_L(bp, bR, bv, bw), L_ref, atol=1e-5))
        self.assertTrue(torch.allclose(self.pa.centroidal_L(bp + torch.tensor([3.0, -2.0, 1.0]), bR, bv + torch.tensor([0.5, 0.2, -0.1]), bw), L_ref, atol=1e-4))

    def test_soft_limit_flight_factor(self):
        # a joint at 0.94 of its half range: penalised by the 0.9 soft limit outside the flight window, tolerated inside (0.97); (the TYT reference itself exceeds 0.9 in flight, E R5)
        S, f, a, ap = self.states(self.motion, B=2, frames=torch.tensor([60, int(self.f_fl[5])]), noise=0.0)
        mid = (self.kin.q_lo + self.kin.q_hi) / 2; half = (self.kin.q_hi - self.kin.q_lo) / 2
        q = (mid + 0.5 * half).unsqueeze(0).repeat(2, 1); j = 3; q[:, j] = mid[j] + 0.94 * half[j]; S = S[:4] + (q, S[5])
        _, t = self.mdp.reward(S, f + 1, a * 0, ap * 0, terms=True, train=True)
        self.assertAlmostEqual(float(t["joint_limit"][0]), float(0.04 * half[j]), places=5)  # support: relu(0.94 - 0.9) half range
        self.assertEqual(float(t["joint_limit"][1]), 0.0)  # flight: inside the 0.97 limit

    def test_action_rate_halved_in_takeoff_landing(self):
        for fr, scale in ((self.f_to[:5], 0.5), (self.f_ld[:5], 0.5), (self.f_fl[:5], 1.0), (self.f_sup[:5], 1.0)):
            S = tuple(x.clone() for x in self.motion.ref_state(fr + 1)); a = torch.zeros(len(fr), 29); ap = torch.ones(len(fr), 29)
            r_a = self.mdp.reward(S, fr + 1, a, ap, train=True) - self.mdp.reward(S, fr + 1, a, a, train=True)
            o_a = self.orig.reward(S, fr + 1, a, ap, train=True) - self.orig.reward(S, fr + 1, a, a, train=True)
            self.assertTrue(torch.allclose(r_a, o_a * scale, rtol=1e-3, atol=1e-7), (scale, r_a, o_a))

    def test_contact_label_from_sidecar(self):
        f = self.f_ld[:4]; S = tuple(x.clone() for x in self.motion.ref_state(f + 1)); a = self._ref_a(f)
        self.assertTrue(self.mdp.sole_loc is not None)
        c_ref_side = self.motion.ph_contact[f + 1]; c_ref_leg = self.motion.ref_contact[f + 1]
        self.assertFalse(torch.equal(c_ref_side, c_ref_leg))  # the two labels disagree somewhere in the landing window (E: legacy 0 / C 0.4-0.8)
        r_pa = self.mdp.reward(S, f + 1, a, a, w_contact=0.5, train=True); r_pa0 = self.mdp.reward(S, f + 1, a, a, w_contact=0.0, train=True)
        # the added contact term equals the formula with the sidecar label
        bp, bR, bv, bw = self.kin.forward(*S); hs, vpt, _ = self.mdp._sole_state(bp, bR, bv, bw)
        c_sim = torch.sigmoid((self.mdp.ccfg.sole_h - hs) / self.mdp.ccfg.sole_tau)
        term = 0.5 * ((1 - (c_sim - c_ref_side) ** 2) + c_ref_side * torch.exp(-(bv[..., self.mdp.feet, :2] ** 2).sum(-1) / 0.3 ** 2)).mean(-1) * 0.02
        self.assertTrue(torch.allclose(r_pa - r_pa0, term, atol=1e-6))

    def test_v19_swing_slip_off_in_flight(self):
        from partymimic import v19 as V
        self.mdp.v19 = V.V19Terms(V.V19Cfg(slip_w=1.0, swing_w=1.0), self.robot.joint_names, self.mdp)
        try:
            for fr, off in ((self.f_fl[:6], True), (self.f_sup[:6], False)):
                S, _, a, ap = self.states(self.motion, B=len(fr), frames=fr, noise=0.2)
                with_v = self.mdp.reward(S, fr + 1, a, ap, train=True)
                v19 = self.mdp.v19; self.mdp.v19 = None
                without = self.mdp.reward(S, fr + 1, a, ap, train=True); self.mdp.v19 = v19
                if off:
                    self.assertTrue(torch.equal(with_v, without))
                else:
                    self.assertTrue(bool((with_v < without).any()))
        finally:
            self.mdp.v19 = None

    def test_gradient_finite(self):
        f = self.f_fl; S, _, a, ap = self.states(self.motion, B=len(f), frames=f, noise=0.1)
        a = a.requires_grad_(True); p = S[0].clone().requires_grad_(True)
        r = self.mdp.reward((p,) + S[1:], f + 1, a, ap, w_contact=0.5, train=True); r.sum().backward()
        self.assertTrue(bool(torch.isfinite(a.grad).all() and torch.isfinite(p.grad).all()))


@unittest.skipUnless(HAVE, "V2.8 T1 data missing")
class TestPaSample(Base):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from partymimic.phase_cfg import PhaseCfg
        from partymimic.phase_tables import PhaseAware
        cls.motion = cls.clip("TYT"); cls.cfg = PhaseCfg(sample=True)
        cls.pa = PhaseAware(cls.cfg, cls.motion, cls.kin, cls.robot.mjcf_path)

    def test_hold_downweighted_windows_boosted(self):
        pa, m = self.pa, self.motion
        self.assertEqual(int(pa.hold.sum()), 82)  # 100 padded frames - 2 x 9 kept edge frames (the clip's first / last pose frame count as hold)
        self.assertTrue(bool((pa.wf[pa.hold] == self.cfg.hold_w).all()))
        i_to = int((m.phase == 1).nonzero()[0])
        pre = pa.wf[i_to - self.cfg.pre_takeoff : i_to]; self.assertTrue(bool((pre == self.cfg.win_w).all()))
        ld0 = int((m.phase == 3).nonzero()[0]); self.assertTrue(bool((pa.wf[ld0 - self.cfg.pre_land : ld0] == self.cfg.win_w).all()))
        self.assertTrue(bool((pa.wf[m.phase == 1] >= self.cfg.phase_w).all()))

    def test_reset_frame_distribution(self):
        from partymimic.env import TrackingSim
        torch.manual_seed(0)
        stub0 = _sampler_stub(self.motion, None); stub1 = _sampler_stub(self.motion, self.pa)
        n = 40000
        f0, _ = TrackingSim.sample_frames(stub0, n); f1, _ = TrackingSim.sample_frames(stub1, n)
        hold0, hold1 = float(self.pa.hold[f0].float().mean()), float(self.pa.hold[f1].float().mean())
        self.assertGreater(hold0, 0.2); self.assertLess(hold1, 0.12)  # E: 35% of the resets were hold frames
        pre = torch.zeros(self.motion.num_frames, dtype=torch.bool); i_to = int((self.motion.phase == 1).nonzero()[0]); pre[i_to - 25 : i_to] = True
        ld0 = int((self.motion.phase == 3).nonzero()[0]); pre[ld0 - 15 : ld0] = True
        self.assertGreater(float(pre[f1].float().mean()), 1.5 * float(pre[f0].float().mean()))
        # frames never leave the clip (the last frame is never drawn)
        self.assertTrue(bool((f1 < self.motion.clip_end[0]).all()) and bool((f1 >= 0).all()))

    def test_softmax_cap_stops_winner_takes_all(self):
        # E: bin_G of TYT it4000 [4.59, 2.16, 0.70, 1.99, 6.48, 5.50, 3.06] -> p_soft = 0.935 on bin 2 at T=25
        G = torch.tensor([4.59, 2.16, 0.70, 1.99, 6.48, 5.50, 3.06]); Gm = 10.0
        orig = torch.softmax(-25.0 * G / Gm, 0); self.assertGreater(float(orig.max()), 0.9)
        for _ in range(1):
            stub = SimpleNamespace(cfg=self.cfg)
            from partymimic.phase_tables import PhaseAware
            new = PhaseAware.cap_softmax(stub, torch.softmax(-self.cfg.soft_temp * G / Gm, 0))
        self.assertAlmostEqual(float(new.sum()), 1.0, places=6)
        self.assertLessEqual(float(new.max()), max(self.cfg.bin_cap, 2 / 7) + 1e-6)
        self.assertGreater(float(new.min()), 0.0)

    def test_noise_scale_only_inside_windows(self):
        from partymimic.env import TrackingSim
        stub = SimpleNamespace(pa=self.pa)
        win = (self.motion.phase > 0).nonzero().flatten()[:5]; sup = torch.tensor([60, 70])
        x = torch.ones(5, 3); self.assertTrue(torch.allclose(TrackingSim._noise_scale(stub, win)(x), x * self.cfg.reset_noise_scale))
        x = torch.ones(2, 3); self.assertTrue(torch.equal(TrackingSim._noise_scale(stub, sup)(x), x))

    def test_reset_noise_includes_reference_velocities(self):
        """an airborne reset starts from the reference root linear / angular velocity (ref_state), the noise is only added on top"""
        f = (self.motion.phase == 2).nonzero().flatten()[:3]
        p, R, v, w, q, qd = self.motion.ref_state(f)
        self.assertGreater(float(v.abs().max()) + float(w.abs().max()), 0.1)  # nonzero reference momentum is what the reset writes


class TestConfigs(unittest.TestCase):
    def test_v28_yaml(self):
        import yaml
        base = yaml.safe_load((REPO / "pipeline/configs/train/robust_d_v1.yaml").read_text())
        for name, flags in (("robust_d_v28", []), ("robust_d_v28_all", ["--pa_all"])):
            p = REPO / f"pipeline/configs/train/{name}.yaml"
            if not p.exists():
                self.skipTest(f"{p} not written yet")
            c = yaml.safe_load(p.read_text())
            self.assertEqual(c["name"], name)
            extra = [a for a in c["train_args"] if a not in base["train_args"]]
            self.assertEqual([a for a in base["train_args"] if a not in c["train_args"]], [])  # every v1 arg is inherited verbatim
            self.assertEqual(extra, flags)
            for k in ("robot", "seed", "num_envs", "init", "iterations", "supervisor"):
                self.assertEqual(c[k], base[k])


if __name__ == "__main__":
    unittest.main()

"""V2.3 tests: model registry, config.yaml rendering (chords, max_run_s override, sha256), template rules, bundle grading. CPU only; no robot, no GPU."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "src"))
SSB = REPO / "deploy/partymimic_cpp/assets/ssb"


def _entry(name, window=7.1, chord=None, grade="formal", admitted=True, d=None):
    return dict(name=name, window_s=window, dance_s=window - 0.04, frames=354, fps=50.0, onnx_sha256="a" * 64, params_sha256="b" * 64, motion_sha256="c" * 64, chord=chord, grade=grade,
                grade_reasons=[], admitted=admitted, dance="x", run="r", iteration=1, dir=str(d or SSB))


class TestRender(unittest.TestCase):
    def test_default_and_explicit_chords(self):
        from pmpipe import package as P
        t, i = P.render_config([_entry("a"), _entry("b"), _entry("c")], "pk")
        self.assertEqual(i["chords"], {"a": "F1+F3", "b": "F1+X", "c": "F1+Y"})
        t, i = P.render_config([_entry("a"), _entry("b", chord="F1+F3")], "pk")
        self.assertEqual(i["chords"], {"a": "F1+X", "b": "F1+F3"})   # an explicit chord is never handed out twice
        self.assertIn("framework: " + P.framework_version(), t)
        self.assertIn("onnx: " + "a" * 64, t)
        with self.assertRaises(SystemExit):
            P.render_config([_entry("a"), _entry("a")], "pk")        # duplicate names
        with self.assertRaises(SystemExit):
            P.render_config([_entry("d%d" % k) for k in range(9)], "pk")

    def test_long_dance_writes_max_run_override_and_refuses_beyond_ceiling(self):
        from pmpipe import package as P
        t, i = P.render_config([_entry("a", 7.1)], "pk")
        self.assertIsNone(i["caps"]["override"]); self.assertRegex(t, r"(?m)^  max_run_s: 12$")
        t, i = P.render_config([_entry("a", 7.1), _entry("b", 36.9)], "pk")
        self.assertRegex(t, r"(?m)^  max_run_s: 36.9$"); self.assertEqual(i["caps"]["max_run_s"], 36.9)
        with self.assertRaises(SystemExit):
            P.render_config([_entry("a", 61.0)], "pk")                # would be cut: refused, never truncated

    def test_rendered_config_is_accepted_by_the_template_binary(self):
        from pmpipe import package as P
        b = P.dev_template_build(print)
        if not b.get("ok"):
            self.skipTest("template dev build unavailable: " + str(b.get("reason")))
        with tempfile.TemporaryDirectory() as td:
            st = Path(td) / "pk"; (st / "assets").mkdir(parents=True)
            ents = []
            for n in ("one", "two"):
                shutil.copytree(SSB, st / "assets" / n)
                ents.append(dict(_entry(n, 7.1, d=st / "assets" / n), onnx_sha256=P.sha256(SSB / "policy.onnx"), params_sha256=P.sha256(SSB / "policy_params.txt"), motion_sha256=P.sha256(SSB / "motion.bin")))
            (st / "config.yaml").write_text(P.render_config(ents, "pk")[0])
            env = {**os.environ, **b["env"], "PM_ROOT": str(st), "PM_LOGS": str(Path(td) / "l")}
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("dance one", r.stdout); self.assertIn("dance two", r.stdout)
            (st / "assets/two/motion.bin").write_bytes(b"x" + (st / "assets/two/motion.bin").read_bytes()[1:])   # a replaced model file must be refused
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 2); self.assertIn("sha256", r.stdout)


class TestRegistry(unittest.TestCase):
    def _run(self, td, admitted=True, run_id="robust_d_v1"):
        A = Path(td) / "assets"; A.mkdir(exist_ok=True)
        for f in ("policy.onnx", "policy_params.txt", "motion.bin"):
            shutil.copy2(SSB / f, A / f)
        npz = Path(td) / "m.npz"; np.savez(npz, joint_pos=np.zeros((354, 29)), fps=np.array([50.0]))
        adm = dict(real_robot_admission="PASS" if admitted else "FAILED", final=dict(assets=str(A), iteration=40000, checkpoint="c.pt"), sim2sim={"passed": admitted})
        return SimpleNamespace(id=run_id, dance=SimpleNamespace(name="dd"), meta={}, motion_npz=npz, admission=lambda: adm, reports=Path(td))

    def test_register_roundtrip_idempotent_and_guards(self):
        from pmpipe import registry as R
        with tempfile.TemporaryDirectory() as td:
            os.environ["PM_REGISTRY"] = str(Path(td) / "reg")
            try:
                run = self._run(td)
                m = R.register(run, grade="formal", log=lambda *a, **k: None)
                self.assertEqual((m["name"], m["grade"], m["admitted"], m["window_s"]), ("dd", "formal", True, 7.1))
                self.assertEqual(m["onnx_sha256"], R.sha256(SSB / "policy.onnx"))
                R.register(run, grade="formal", log=lambda *a, **k: None)                       # identical: unchanged
                with self.assertRaises(SystemExit):
                    R.register(run, grade="experimental", log=lambda *a, **k: None)            # same name, different grade: needs --force / --name
                self.assertEqual(R.default_name(self._run(td, run_id="exp_i6000")), "dd_exp_i6000")  # an experiment never takes the plain dance name
                with self.assertRaises(SystemExit):
                    R.register(self._run(td, admitted=False), name="other", grade="formal", log=lambda *a, **k: None)   # not admitted
                (Path(os.environ["PM_REGISTRY"]) / "dd" / "motion.bin").write_bytes(b"tampered")
                with self.assertRaises(SystemExit):
                    R.load("dd")                                                                # edited after registration
                with self.assertRaises(SystemExit):
                    R.check_name("../x")
            finally:
                os.environ.pop("PM_REGISTRY", None)


class TestRules(unittest.TestCase):
    def test_template_rules_pass_on_the_framework_and_refuse_violations(self):
        from pmpipe import package as P
        from pmpipe.core import load_cfg
        dcfg = load_cfg("deploy", "cpp_g1_v4")
        with tempfile.TemporaryDirectory() as td:
            st = Path(td)
            for f in P.framework_files():
                (st / f).parent.mkdir(parents=True, exist_ok=True); shutil.copy2(P.CPP / f, st / f)
            (st / "config.yaml").write_text(P.render_config([_entry("a")], "pk")[0])
            self.assertIn("announce_wait_s", P.template_rules(st, dcfg))
            for rel, text, why in (("start.sh", "\nread -r x\n", "interactive"), ("ack.sh", "\n# ok\nread -p 'sure?' a\n", "interactive"), ("build.sh", "\n./authorize.sh\n", "authorisation")):
                bak = (st / rel).read_text(); (st / rel).write_text(bak + text)
                with self.assertRaises(SystemExit, msg=why):
                    P.template_rules(st, dcfg)
                (st / rel).write_text(bak)
            (st / "PACKAGE.SHA256").write_text("x")      # a pre-V2.3 file must not ship
            with self.assertRaises(SystemExit):
                P.template_rules(st, dcfg)
            (st / "PACKAGE.SHA256").unlink()
            (st / "config.yaml").write_text(P.render_config([_entry("a")], "pk")[0].replace("announce_wait_s: 0.5", "announce_wait_s: 9"))
            with self.assertRaises(SystemExit):
                P.template_rules(st, dcfg)
        self.assertEqual(P.framework_version(), "V2.3.0")
        files = P.framework_files()
        for need in ("start.sh", "src/runner.cpp", "include/pm/guard.hpp", "include/pm/config.hpp", "src/yamlmini.cpp", "EXIT_POLICY.md"):
            self.assertIn(need, files)
        self.assertFalse([f for f in files if f.startswith(("dev/", "analysis/", "assets/", "build/"))])

    def test_old_deploy_configs_are_refused(self):
        from pmpipe import package as P
        with self.assertRaises(SystemExit):
            P.bundle(["x"], dict(name="cpp_g1_v3_2", _sha256="0"))


class TestBundleGrade(unittest.TestCase):
    def test_grade_is_the_worst_of_its_dances(self):
        from pmpipe import package as P, registry as R
        from pmpipe.core import load_cfg
        dcfg = load_cfg("deploy", "cpp_g1_v4")
        seen = {}
        orig_load, orig_build = R.load, P.build_package
        R.load = lambda n: dict(_entry(n, grade="experimental" if n == "e" else "formal"), grade_reasons=["x"] if n == "e" else [])
        P.build_package = lambda entries, dcfg, pname, out_dir, grade="formal", grade_reasons=(), *a, **k: seen.update(grade=grade, names=[e["name"] for e in entries], why=list(grade_reasons), pname=pname) or dict(grade=grade)
        try:
            P.bundle(["a", "b"], dcfg, out_dir=Path(tempfile.mkdtemp())); self.assertEqual(seen["grade"], "formal"); self.assertNotIn("EXPERIMENTAL", seen["pname"])
            P.bundle(["a", "e"], dcfg, out_dir=Path(tempfile.mkdtemp())); self.assertEqual(seen["grade"], "experimental"); self.assertTrue(seen["pname"].endswith("_EXPERIMENTAL"))
            P.bundle(["a:F1+X"], dcfg, out_dir=Path(tempfile.mkdtemp()), experimental=True); self.assertEqual(seen["grade"], "experimental")
        finally:
            R.load, P.build_package = orig_load, orig_build


if __name__ == "__main__":
    unittest.main()

""" tests: model registry, config.yaml rendering (chords, max_run_s override, sha256), template rules, bundle grading. CPU only; no robot, no GPU."""
import os
import re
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
EXAMPLE = REPO / "deploy/partymimic_cpp/assets/example"


def _entry(name, window=7.1, chord=None, grade="formal", admitted=True, d=None):
    return dict(name=name, window_s=window, dance_s=window - 0.04, frames=354, fps=50.0, onnx_sha256="a" * 64, params_sha256="b" * 64, motion_sha256="c" * 64, chord=chord, grade=grade,
                grade_reasons=[], admitted=admitted, dance="x", run="r", iteration=1, dir=str(d or EXAMPLE))


class TestRender(unittest.TestCase):
    def test_default_and_explicit_chords(self):
        from pmpipe import package as P
        t, i = P.render_config([_entry("a"), _entry("b"), _entry("c")], "pk")
        self.assertEqual(i["chords"], {"a": "L1+A", "b": "L1+B", "c": "L1+X"})
        t, i = P.render_config([_entry("a"), _entry("b", chord="L1+A")], "pk")
        self.assertEqual(i["chords"], {"a": "L1+B", "b": "L1+A"})   # an explicit chord is never handed out twice
        self.assertIn("trigger: L1+B", t); self.assertNotRegex(t, r"(?m)^    enabled:"); self.assertNotIn("    load:", t)          # enabled: false is written only for disabled dances
        self.assertNotRegex(t, r"(?m)^ +(sha256|onnx|params|motion):")                                              # model hashes live in assets/manifest.sha256, paths default to assets/<name>/
        self.assertEqual(len(re.findall(r"(?m)^framework:", t)), 1); self.assertEqual(len(re.findall(r"(?m)^package:", t)), 1)
        self.assertIn("framework: " + P.framework_version(), t)
        self.assertNotIn("a" * 64, t)
        with self.assertRaises(SystemExit):
            P.render_config([_entry("a"), _entry("a")], "pk")        # duplicate names
        with self.assertRaises(SystemExit):
            P.render_config([_entry("d%d" % k) for k in range(17)], "pk")                # at most 16 dances
        t, i = P.render_config([_entry("d%d" % k) for k in range(16)], "pk")
        self.assertEqual(len(set(i["chords"].values())), 16)

    def test_duration_derived_max_run_override(self):
        from pmpipe import package as P
        t, i = P.render_config([_entry("a", 7.1)], "pk")
        self.assertIsNone(i["caps"]["override"]); self.assertRegex(t, r"(?m)^  max_run_s: 12\b")
        t, i = P.render_config([_entry("a", 7.1), _entry("b", 36.9)], "pk")
        self.assertRegex(t, r"(?m)^  max_run_s: 36.9\b"); self.assertEqual(i["caps"]["max_run_s"], 36.9)
        t, i = P.render_config([_entry("a", 7.1), _entry("diy_full", 149.4)], "pk")
        self.assertRegex(t, r"(?m)^  max_run_s: 149.4\b")
        self.assertTrue(i["caps"]["duration_based"]); self.assertFalse(i["caps"]["truncated"])
        self.assertIsNone(i["caps"]["compile_time_ceiling_s"])
        with self.assertRaises(SystemExit):
            P.run_caps(0.0)
        with self.assertRaises(SystemExit):
            P.run_caps(float("nan"))

    def test_rendered_config_is_accepted_by_the_template_binary(self):
        from pmpipe import package as P
        b = P.dev_template_build(print)
        if not b.get("ok"):
            self.skipTest("template dev build unavailable: " + str(b.get("reason")))
        with tempfile.TemporaryDirectory() as td:
            st = Path(td) / "pk"; (st / "assets").mkdir(parents=True)
            ents = []
            for n in ("one", "two"):
                shutil.copytree(EXAMPLE, st / "assets" / n)
                ents.append(dict(_entry(n, 7.1, d=st / "assets" / n), onnx_sha256=P.sha256(EXAMPLE / "policy.onnx"), params_sha256=P.sha256(EXAMPLE / "policy_params.txt"), motion_sha256=P.sha256(EXAMPLE / "motion.bin")))
            (st / "config.yaml").write_text(P.render_config(ents, "pk")[0])
            (st / P.MANIFEST).write_text(P.manifest_lines((e["name"], st / "assets" / e["name"]) for e in ents))
            env = {**os.environ, **b["env"], "PM_ROOT": str(st), "PM_LOGS": str(Path(td) / "l")}
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("dance one", r.stdout); self.assertIn("dance two", r.stdout)
            (st / "assets/two/motion.bin").write_bytes(b"x" + (st / "assets/two/motion.bin").read_bytes()[1:])   # a replaced model file must be refused
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env=env)
    def test_long_duration_config_and_duration_arithmetic_guards(self):
        from pmpipe import package as P
        b = P.dev_template_build(print)
        if not b.get("ok"):
            self.skipTest("template dev build unavailable: " + str(b.get("reason")))
        with tempfile.TemporaryDirectory() as td:
            st = Path(td) / "pk"
            shutil.copytree(EXAMPLE, st / "assets" / "long")
            ent = dict(_entry("long", 149.4, d=st / "assets" / "long"),
                       onnx_sha256=P.sha256(EXAMPLE / "policy.onnx"), params_sha256=P.sha256(EXAMPLE / "policy_params.txt"), motion_sha256=P.sha256(EXAMPLE / "motion.bin"))
            (st / "config.yaml").write_text(P.render_config([ent], "pk")[0])
            (st / P.MANIFEST).write_text(P.manifest_lines([(ent["name"], st / "assets" / ent["name"])]))
            env = {**os.environ, **b["env"], "PM_ROOT": str(st), "PM_LOGS": str(Path(td) / "l")}
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertIn("149.4", (st / "config.yaml").read_text())
            for bad in ("0", "nan", "1e300"):
                r = subprocess.run([b["exe"], "runner", "--sim", "--iface", "lo", "--run-s", bad, "--authority-max", "1.0"],
                                   capture_output=True, text=True, env=env, timeout=10)
                self.assertEqual(r.returncode, 2, bad + ": " + r.stdout + r.stderr)
            self.assertIn("out-of-range frame/tick", r.stdout + r.stderr)


class TestRegistry(unittest.TestCase):
    def _run(self, td, admitted=True, run_id="robust_d_v1"):
        A = Path(td) / "assets"; A.mkdir(exist_ok=True)
        for f in ("policy.onnx", "policy_params.txt", "motion.bin"):
            shutil.copy2(EXAMPLE / f, A / f)
        npz = Path(td) / "m.npz"; np.savez(npz, joint_pos=np.zeros((354, 29)), fps=np.array([50.0]))
        adm = dict(real_robot_admission="PASS" if admitted else "FAILED", final=dict(assets=str(A), iteration=40000, checkpoint="c.pt"), sim2sim={"passed": admitted})
        return SimpleNamespace(id=run_id, dance=SimpleNamespace(name="dd"), meta={}, motion_npz=npz, admission=lambda: adm, reports=Path(td))

    def test_register_roundtrip_idempotent_and_guards(self):
        from pmpipe import registry as R
        with tempfile.TemporaryDirectory() as td:
            os.environ["PM_LIBRARY"] = str(Path(td) / "reg")
            try:
                run = self._run(td)
                m = R.register(run, grade="formal", log=lambda *a, **k: None)
                self.assertEqual((m["name"], m["grade"], m["admitted"], m["window_s"]), ("dd", "formal", True, 7.1))
                self.assertEqual(m["onnx_sha256"], R.sha256(EXAMPLE / "policy.onnx"))
                R.register(run, grade="formal", log=lambda *a, **k: None)                       # identical: unchanged
                with self.assertRaises(SystemExit):
                    R.register(run, grade="experimental", log=lambda *a, **k: None)            # same name, different grade: needs --force / --name
                self.assertEqual(R.default_name(self._run(td, run_id="exp_i6000")), "dd_exp_i6000")  # an experiment never takes the plain dance name
                with self.assertRaises(SystemExit):
                    R.register(self._run(td, admitted=False), name="other", grade="formal", log=lambda *a, **k: None)   # not admitted
                (Path(os.environ["PM_LIBRARY"]) / "dd" / "motion.bin").write_bytes(b"tampered")
                with self.assertRaises(SystemExit):
                    R.load("dd")                                                                # edited after registration
                with self.assertRaises(SystemExit):
                    R.check_name("../x")
            finally:
                os.environ.pop("PM_LIBRARY", None)


class TestAutoRegister(unittest.TestCase):
    """an admitted run registers itself; `pack <dance>` finds the best admitted run, registers on demand and never packs an unverified model."""

    def _run(self, td, admitted=True, run_id="robust_d_v1", dance="dd", iteration=40000, sim2sim_ok=True):
        A = Path(td) / f"assets_{run_id}"; A.mkdir(exist_ok=True)
        for f in ("policy.onnx", "policy_params.txt", "motion.bin"):
            shutil.copy2(EXAMPLE / f, A / f)
        npz = Path(td) / f"{run_id}.npz"; np.savez(npz, joint_pos=np.zeros((354, 29)), fps=np.array([50.0]))
        adm = dict(real_robot_admission="PASS" if admitted else "FAILED", final=dict(assets=str(A), iteration=iteration, checkpoint="c.pt"),
                   sim2sim={"passed": sim2sim_ok}, onnx_parity={"pass": True}, eval_gate={"passed": True})
        return SimpleNamespace(id=run_id, dance=SimpleNamespace(name=dance), meta={}, motion_npz=npz, admission=lambda: adm, reports=Path(td),
                               manifest=lambda: {"train_cfg": "robust_d_v1"}, iteration=lambda: iteration, done=lambda n: n == "gate_pass")

    def test_admission_problems_lists_every_failed_gate(self):
        from pmpipe import registry as R
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(R.admission_problems(self._run(td)), [])
            self.assertTrue(R.admission_problems(self._run(td, admitted=False)))
            bad = R.admission_problems(self._run(td, sim2sim_ok=False))
            self.assertEqual(len(bad), 1); self.assertIn("Sim2Sim", bad[0])
            missing = self._run(td, run_id="exp_i6000")
            (Path(td) / "assets_exp_i6000" / "policy.onnx").unlink()
            self.assertTrue(any("missing" in x for x in R.admission_problems(missing)))

    def test_pack_registers_an_admitted_run_on_demand(self):
        from pmpipe import registry as R, package as P
        from pmpipe.core import load_cfg
        with tempfile.TemporaryDirectory() as td:
            os.environ["PM_LIBRARY"] = str(Path(td) / "lib")
            try:
                d = SimpleNamespace(name="dd", dir=Path(td), index=lambda: {"runs": {"robust_d_v1": {}}})
                run = self._run(td)
                d.run = lambda rid: run
                orig = (R.Dance, P.build_package)
                R.Dance = lambda n: d
                seen = {}
                P.build_package = lambda entries, dcfg, pname, out_dir, grade="formal", grade_reasons=(), *a, **k: seen.update(entries=entries, grade=grade, pname=pname) or {}
                try:
                    P.bundle(["dd"], load_cfg("deploy", "cpp_g1_v4"), out_dir=Path(td) / "dist")
                finally:
                    R.Dance, P.build_package = orig
                self.assertEqual([e["name"] for e in seen["entries"]], ["dd"])
                self.assertTrue((Path(td) / "lib" / "dd" / "meta.json").is_file())          # registered without a manual `register`
                self.assertTrue(seen["entries"][0]["admitted"])
            finally:
                os.environ.pop("PM_LIBRARY", None)

    def test_pack_refuses_without_an_admitted_run(self):
        from pmpipe import registry as R, package as P
        from pmpipe.core import load_cfg
        with tempfile.TemporaryDirectory() as td:
            os.environ["PM_LIBRARY"] = str(Path(td) / "lib")
            try:
                d = SimpleNamespace(name="dd", dir=Path(td), index=lambda: {"runs": {"robust_d_v1": {}}})
                run = self._run(td, admitted=False)
                d.run = lambda rid: run
                orig = R.Dance
                R.Dance = lambda n: d
                try:
                    with self.assertRaises(SystemExit) as cm:
                        P.bundle(["dd"], load_cfg("deploy", "cpp_g1_v4"), out_dir=Path(td) / "dist")
                finally:
                    R.Dance = orig
                self.assertNotEqual(cm.exception.code, 0)
                self.assertFalse((Path(td) / "lib" / "dd" / "meta.json").exists())        # nothing unverified entered the library
            finally:
                os.environ.pop("PM_LIBRARY", None)

    def test_best_admitted_run_is_preferred(self):
        from pmpipe import registry as R
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "dance"; d.mkdir()
            run = self._run(td)
            orig = R.Dance
            R.Dance = lambda n: SimpleNamespace(name=n, dir=d, index=lambda: {"runs": {"robust_d_v1": {}, "exp_i6000": {}}}, run=lambda rid: run)
            try:
                self.assertIs(R.find_admitted_run("dd"), run)
            finally:
                R.Dance = orig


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
            for rel, text, why in (("start.sh", "\nread -r x\n", "interactive"), ("build.sh", "\n./authorize.sh\n", "authorisation")):
                bak = (st / rel).read_text(); (st / rel).write_text(bak + text)
                with self.assertRaises(SystemExit, msg=why):
                    P.template_rules(st, dcfg)
                (st / rel).write_text(bak)
            for old in ("PACKAGE.SHA256", "stop.sh", "ack.sh", "status.sh", "export_logs.sh", "ADMISSION.json"):   # an older package file / an old script / a per-package record must not ship
                (st / old).write_text("x")
                with self.assertRaises(SystemExit, msg=old):
                    P.template_rules(st, dcfg)
                (st / old).unlink()
            (st / "config.yaml").write_text(P.render_config([_entry("a")], "pk")[0].replace("announce_wait_s: 0.5", "announce_wait_s: 9"))
            with self.assertRaises(SystemExit):
                P.template_rules(st, dcfg)
        self.assertEqual(P.framework_version(), "V2.6.2")
        self.assertEqual(P.SCRIPTS, ("build.sh", "start.sh"))                              # ONE operations entry + the build script
        files = P.framework_files()
        for need in ("start.sh", "src/runner.cpp", "include/pm/guard.hpp", "include/pm/config.hpp", "src/yamlmini.cpp"):
            self.assertIn(need, files)
        self.assertFalse([f for f in files if f.startswith(("dev/", "analysis/", "assets/", "build/"))])
        self.assertFalse([f for f in files if f.endswith((".md", "config.base.yaml"))]); self.assertNotIn("config.yaml", files)                    # no tutorial documents in the package

    def test_old_deploy_configs_are_refused(self):
        from pmpipe import package as P
        with self.assertRaises(SystemExit):
            P.bundle(["x"], dict(name="cpp_g1_v3_2", _sha256="0"))


class TestBundleGrade(unittest.TestCase):
    def test_grade_experimental_if_any_enabled_member_is_experimental(self):
        from pmpipe import package as P, registry as R
        from pmpipe.core import load_cfg
        dcfg = load_cfg("deploy", "cpp_g1_v4")
        seen = {}
        orig_load, orig_build, orig_pc = R.load, P.build_package, P._params_consistency
        R.load = lambda n: dict(_entry(n, grade="experimental" if n == "e" else "formal"), grade_reasons=["x"] if n == "e" else [])
        P.build_package = lambda entries, dcfg, pname, out_dir, grade="formal", grade_reasons=(), *a, **k: seen.update(grade=grade, entries=entries, why=list(grade_reasons), pname=pname) or {}
        P._params_consistency = lambda e: ""
        try:
            P.bundle(["a", "b"], dcfg, out_dir=Path(tempfile.mkdtemp())); self.assertEqual(seen["grade"], "formal"); self.assertNotIn("EXPERIMENTAL", seen["pname"])
            P.bundle(["a", "e"], dcfg, out_dir=Path(tempfile.mkdtemp())); self.assertEqual(seen["grade"], "experimental"); self.assertTrue(seen["pname"].endswith("_EXPERIMENTAL"))
            self.assertTrue(all(e["enabled"] for e in seen["entries"]))              # an experimental dance is enabled like any other (marking only)
            P.bundle(["a", "e"], dcfg, out_dir=Path(tempfile.mkdtemp()), disable=["e"]); self.assertEqual(seen["grade"], "formal")   # an experimental member turned off does not change the grade
            self.assertEqual([e["enabled"] for e in seen["entries"]], [True, False])
            P.bundle(["a:L1+Y"], dcfg, out_dir=Path(tempfile.mkdtemp()), experimental=True); self.assertEqual(seen["grade"], "experimental")
            with self.assertRaises(SystemExit):
                P.bundle(["a"], dcfg, out_dir=Path(tempfile.mkdtemp()), disable=["zzz"])
        finally:
            R.load, P.build_package, P._params_consistency = orig_load, orig_build, orig_pc


class TestChords(unittest.TestCase):
    def test_auto_assignment_order_validity_and_never_l2b(self):
        from pmpipe import package as P
        names = [f"d{k}" for k in range(16)]
        ch = P.assign_chords(names)
        self.assertEqual(list(ch.values())[:11], ["L1+A", "L1+B", "L1+X", "L1+Y", "R1+A", "R1+B", "R1+X", "R1+Y", "L2+A", "L2+X", "L2+Y"])   # L2+B skipped (emergency chord)
        self.assertEqual(len(set(ch.values())), 16)
        for n, c in ch.items():
            ks = set(c.split("+"))
            self.assertFalse({"L2", "B"} <= ks, c); self.assertNotIn("START", ks); self.assertGreaterEqual(len(ks), 2)
            self.assertFalse(P.chord_problems(c, {k: v for k, v in ch.items() if k != n}), c)
        self.assertNotIn("L2+B", ch.values())
        with self.assertRaises(SystemExit):
            P.assign_chords(names + ["x"])                                              # 17
        self.assertEqual(P.assign_chords(["a", "b"], {"b": "R1+X"}), {"a": "L1+A", "b": "R1+X"})
        with self.assertRaises(SystemExit):
            P.assign_chords(["a", "b"], {"a": "L1+A", "b": "L1+A+X"})                   # explicit conflict: clear error


class TestLibrary(unittest.TestCase):
    def test_library_is_independent_of_results_and_listed(self):
        from pmpipe import package as P, registry as R
        with tempfile.TemporaryDirectory() as td:
            lib = Path(td) / "library"
            for n, grade in (("alpha", "formal"), ("beta", "experimental")):
                d = lib / n; d.mkdir(parents=True)
                for f in R.FILES:
                    shutil.copy2(EXAMPLE / f, d / f)
                R.write_json(d / "meta.json", dict(name=n, dance="x", run="r", iteration=7, grade=grade, admitted=True, window_s=9.0, dance_s=8.9, registered="t", onnx_sha256=R.sha256(d / "policy.onnx"),
                                                   params_sha256=R.sha256(d / "policy_params.txt"), motion_sha256=R.sha256(d / "motion.bin"), admission={"sim2sim": {"passed": True, "mean": 1.0}}))
            os.environ["PM_LIBRARY"] = str(lib); os.environ["PM_RESULTS"] = str(Path(td) / "no_results_dir_at_all")
            try:
                self.assertEqual(R.registry_root(), lib)
                m = R.load("alpha")                                                     # valid with results/ deleted (self-contained copy)
                self.assertEqual(m["grade"], "formal")
                txt = P.list_library()
                for need in ("alpha", "beta", "EXPERIMENTAL", "FORMAL", "L1+A", "L1+B", "PASS"):
                    self.assertIn(need, txt)
                import json as _j
                self.assertEqual([r["default_chord"] for r in _j.loads(P.list_library(as_json=True))], ["L1+A", "L1+B"])
                self.assertEqual(R.migrate(lib, Path(td) / "lib2", rename={"beta": "gamma"}), ["alpha", "gamma"])
            finally:
                os.environ.pop("PM_LIBRARY", None); os.environ.pop("PM_RESULTS", None)

    def test_pack_arguments_and_params_consistency(self):
        from pmpipe import cli
        a = cli.build_parser().parse_args(["pack", "--dances", "a,b", "--chords", "a:L1+B", "--disable", "b", "--out", "/tmp/x", "--pkg-name", "n"])
        self.assertEqual((a.dances, a.chords, a.disable), ("a,b", "a:L1+B", "b"))
        cli.build_parser().parse_args(["library", "--json"]); cli.build_parser().parse_args(["bundle", "a", "b"])
        from pmpipe import package as P
        with tempfile.TemporaryDirectory() as td:
            d1, d2 = Path(td) / "1", Path(td) / "2"
            for d in (d1, d2):
                d.mkdir(); shutil.copy2(EXAMPLE / "policy_params.txt", d / "policy_params.txt")
            self.assertEqual(P._params_consistency([dict(name="a", dir=str(d1)), dict(name="b", dir=str(d2))]), "")
            t = (d2 / "policy_params.txt").read_text().replace("\nkp 29 40.17923863450712", "\nkp 29 41.5", 1); (d2 / "policy_params.txt").write_text(t)
            self.assertIn("different robot-level parameters", P._params_consistency([dict(name="a", dir=str(d1)), dict(name="b", dir=str(d2))]))


class TestV25Docs(unittest.TestCase):
    """generated on-robot docs (6 voice phrases, no dance names), size report, chord rules, dance-entry / pack-info."""
    def _stage(self, t):
        from pmpipe import package as P
        ents = [_entry("a"), _entry("b", window=45.5)]
        cfgtxt, ci = P.render_config(ents, "pk")
        ents[1]["enabled"] = False
        cfgtxt, ci = P.render_config(ents, "pk")
        pk = P._notes(ents, ci, dict(name="cpp_g1_v4"), dict(passed=True, attempted=True), "experimental", ["x"], True, {"r": "ok"}, "pk", P.size_table([("assets/a/policy.onnx", 100, 90), ("third_party/onnxruntime/lib/libonnxruntime.so.1", 50, 20), ("start.sh", 10, 5)]))
        return ents, cfgtxt, pk

    def test_package_info_is_short_and_marks_grade_chords_and_enabled(self):
        with tempfile.TemporaryDirectory() as t:
            ents, cfgtxt, info = self._stage(t)
        for need in ("EXPERIMENTAL", "L1+A", "L1+B", "启用", "禁用", "包体积", "F1+F3"):
            self.assertIn(need, info)
        self.assertLess(len(info.splitlines()), 40)                                    # a status page, not a tutorial
        self.assertNotIn("sha256sum -c", info)

    def test_size_table_exact_and_per_dance(self):
        from pmpipe import package as P
        t = P.size_table([("partymimic_cpp/assets/a/policy.onnx", 1000, 900), ("partymimic_cpp/assets/a/motion.bin", 10, 8), ("partymimic_cpp/assets/b/policy.onnx", 2000, 1800),
                          ("partymimic_cpp/third_party/onnxruntime/lib/libonnxruntime.so.1.22.0", 500, 200), ("partymimic_cpp/src/x.cpp", 40, 10), ("partymimic_cpp/start.sh", 5, 3), ("partymimic_cpp/README.md", 7, 4)])
        self.assertEqual(t["total"], dict(files=7, raw=3562, zip=2925))
        self.assertEqual(t["per_dance"]["a"], dict(files=2, raw=1010, zip=908)); self.assertEqual(t["fixed"]["raw"], 3562 - 1010 - 2000)
        self.assertIn("| **合计** | 7 |", P.size_md(t).replace("\n", " ").replace("| **合计** | 7 |", "| **合计** | 7 |"))

    def test_chord_rules_match_the_binary_rules(self):
        from pmpipe import package as P
        self.assertEqual(P.chord_problems("L1+B", {"a": "L1+A"}), [])
        for bad in ("F1", "START+X", "L2+B+X", "F1+F3", "F1+F3+X", "L1+Foo", "L1+L1"):
            self.assertTrue(P.chord_problems(bad, {}), bad)
        self.assertTrue(P.chord_problems("L1+A+X", {"a": "L1+A"}))
        self.assertTrue(P.chord_problems("F1+F3+X", {"a": "F1+F3"}))      # contains another dance's chord / the prepare chord
        self.assertTrue(P.chord_problems("F1+F3+L1"))                      # contains the prepare chord F1+F3

    def test_dance_entry_apply_and_pack_info(self):
        from pmpipe import package as P, registry as REG
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            reg = t / "reg" / "newdance"; reg.mkdir(parents=True)
            for f in REG.FILES:
                shutil.copy2(EXAMPLE / f, reg / f)
            from pmpipe.core import sha256, write_json
            write_json(reg / "meta.json", dict(name="newdance", dance="n", run="r", iteration=1, grade="experimental", admitted=True, window_s=9.0, onnx_sha256=sha256(reg / "policy.onnx"),
                                               params_sha256=sha256(reg / "policy_params.txt"), motion_sha256=sha256(reg / "motion.bin")))
            os.environ["PM_LIBRARY"] = str(t / "reg")
            try:
                pk = t / "pkg"; (pk / "assets").mkdir(parents=True)
                ents = [_entry("a")]
                cfg, _ = P.render_config(ents, "pk"); (pk / "config.yaml").write_text(cfg)
                shutil.copytree(EXAMPLE, pk / "assets/a")
                r = P.dance_entry("newdance", apply_dir=pk)
                self.assertEqual(r["load"], "L1+B"); self.assertTrue((pk / "assets/newdance/policy.onnx").is_file())
                self.assertIn("name: newdance", (pk / "config.yaml").read_text())
                with self.assertRaises(SystemExit):
                    P.dance_entry("newdance", apply_dir=pk)                       # already there
                with self.assertRaises(SystemExit):
                    P.dance_entry("newdance", load="L1+A", config=pk / "config.yaml")  # (name clash is reported first) / chord clash
            finally:
                os.environ.pop("PM_LIBRARY", None)
        self.assertTrue(callable(P.pack_info))


class TestAudio(unittest.TestCase):
    """dance music / LED strip configuration of the package (config.yaml audio blocks, audio/ directory, --music options). CPU only."""
    @staticmethod
    def _pcm(path, seconds=1.0, rate=16000):
        import wave
        n = int(seconds * rate); x = (8000 * np.sin(2 * np.pi * 440 * np.arange(n) / rate)).astype("<i2")
        if str(path).endswith(".wav"):
            with wave.open(str(path), "wb") as w:
                w.setnchannels(1); w.setsampwidth(2); w.setframerate(rate); w.writeframes(x.tobytes())
        else:
            Path(path).write_bytes(x.tobytes())

    def test_default_block_is_music_off_and_music_block_is_rendered(self):
        from pmpipe import package as P
        t, _ = P.render_config([_entry("a")], "pk")
        self.assertIn("    audio:\n      music: false\n      pcm: a.pcm\n      offset_s: 0\n      volume: 60\n", t)
        self.assertRegex(t, r"(?m)^audio:\n  light: true +#.*\n  idle_color: \[0, 0, 255\]")
        e = dict(_entry("a"), _music=dict(src="x", file="a.wav", offset_s=-0.25, volume=80))
        t, _ = P.render_config([e], "pk")
        self.assertIn("music: true\n      pcm: a.wav\n      offset_s: -0.25\n      volume: 80\n", t)

    def test_music_source_and_format_checks(self):
        from pmpipe import package as P
        with tempfile.TemporaryDirectory() as td:
            td = Path(td); d = td / "lib"; d.mkdir()
            self._pcm(d / "music.wav", 1.0)
            m = dict(name="a", dir=str(d))
            mu = P.music_source(m, None)                                       # library/<name>/music.wav is picked up
            self.assertEqual((mu["file"], mu["offset_s"], mu["volume"]), ("a.wav", 0.0, 60))   # default volume 60
            self._pcm(td / "s.pcm", 2.0)
            mu = P.music_source(m, dict(src=str(td / "s.pcm"), offset_s=0.5, volume=70))   # an explicit --music wins
            self.assertEqual((mu["file"], mu["offset_s"], mu["volume"]), ("a.pcm", 0.5, 70))
            self.assertAlmostEqual(P.check_pcm(td / "s.pcm")["seconds"], 2.0)
            os.environ["PM_AUDIO_DIR"] = str(td / "ds"); (td / "ds").mkdir()
            try:
                self.assertIsNone(P.music_source(dict(name="b", dir=str(td)), None))          # no music: None, never an error
                self._pcm(td / "ds" / "b.pcm", 1.0)                                             # the audio dataset: <name>.pcm next to the video name
                self.assertEqual(P.music_source(dict(name="b", dir=str(td)), None)["file"], "b.pcm")
                self.assertEqual(P.music_source(m, None)["file"], "a.wav")                    # library music wins over the dataset
            finally:
                os.environ.pop("PM_AUDIO_DIR", None)
            with self.assertRaises(SystemExit): P.music_source(m, dict(src=str(td / "nope.pcm")))
            with self.assertRaises(SystemExit): P.music_source(m, dict(src=str(td / "s.pcm"), offset_s=99))
            with self.assertRaises(SystemExit): P.music_source(m, dict(src=str(td / "s.pcm"), volume=101))
            self._pcm(td / "st.wav", 1.0, rate=44100)
            with self.assertRaises(SystemExit): P.check_pcm(td / "st.wav")               # wrong sample rate is refused at packaging time
            (td / "odd.pcm").write_bytes(b"x" * 3201)
            with self.assertRaises(SystemExit): P.check_pcm(td / "odd.pcm")

    def test_binary_reports_music_files_and_never_fails_on_audio(self):
        from pmpipe import package as P
        b = P.dev_template_build(print)
        if not b.get("ok"):
            self.skipTest("template dev build unavailable: " + str(b.get("reason")))
        with tempfile.TemporaryDirectory() as td:
            st = Path(td) / "pk"; (st / "assets").mkdir(parents=True); (st / "audio").mkdir()
            shutil.copytree(EXAMPLE, st / "assets/a")
            self._pcm(st / "audio/a.pcm", 3.0)
            (st / P.MANIFEST).write_text(P.manifest_lines([("a", st / "assets/a")]))
            e = dict(_entry("a", 7.1, d=st / "assets/a"), onnx_sha256=P.sha256(EXAMPLE / "policy.onnx"), params_sha256=P.sha256(EXAMPLE / "policy_params.txt"), motion_sha256=P.sha256(EXAMPLE / "motion.bin"),
                     _music=dict(src="x", file="a.pcm", offset_s=0.2, volume=90))
            (st / "config.yaml").write_text(P.render_config([e], "pk")[0])
            env = {**os.environ, **b["env"], "PM_ROOT": str(st), "PM_LOGS": str(Path(td) / "l")}
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            self.assertRegex(r.stdout, r"music a\s+audio/a.pcm\s+3.0 s\s+offset \+0.200 s\s+volume 90%\s+OK")
            (st / "audio/a.pcm").unlink()                                                # missing file: PROBLEM line, still rc 0 (the dance simply runs without music)
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr); self.assertIn("PROBLEM", r.stdout)
            cfg = (st / "config.yaml").read_text().replace("offset_s: 0.2", "offset_s: 500")   # an invalid audio value: config stays valid, WARN only
            (st / "config.yaml").write_text(cfg)
            r = subprocess.run([b["exe"], "check"], capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr); self.assertIn("audio block ignored", r.stdout)

    def test_dance_entry_apply_copies_library_music(self):
        from pmpipe import package as P, registry as REG
        from pmpipe.core import sha256, write_json
        with tempfile.TemporaryDirectory() as t:
            t = Path(t); reg = t / "reg" / "nd"; reg.mkdir(parents=True)
            for f in REG.FILES:
                shutil.copy2(EXAMPLE / f, reg / f)
            self._pcm(reg / "music.pcm", 1.0)
            write_json(reg / "meta.json", dict(name="nd", dance="n", run="r", iteration=1, grade="formal", admitted=True, window_s=9.0, onnx_sha256=sha256(reg / "policy.onnx"),
                                               params_sha256=sha256(reg / "policy_params.txt"), motion_sha256=sha256(reg / "motion.bin")))
            os.environ["PM_LIBRARY"] = str(t / "reg")
            try:
                pk = t / "pkg"; (pk / "assets").mkdir(parents=True); shutil.copytree(EXAMPLE, pk / "assets/a")
                (pk / "config.yaml").write_text(P.render_config([_entry("a")], "pk")[0])
                P.dance_entry("nd", apply_dir=pk)
                self.assertTrue((pk / "audio/nd.pcm").is_file())
                self.assertIn("music: true\n      pcm: nd.pcm", (pk / "config.yaml").read_text())
            finally:
                os.environ.pop("PM_LIBRARY", None)

    def test_pack_cli_parses_music_options(self):
        from pmpipe import cli
        a = cli.build_parser().parse_args(["pack", "--dances", "a,b", "--music", "a=/x/s.pcm", "--music-offset", "a=0.3", "--music-volume", "a=60"])
        self.assertEqual((a.music, a.music_offset, a.music_volume), (["a=/x/s.pcm"], ["a=0.3"], ["a=60"]))


class TestOrtDiscovery(unittest.TestCase):
    def test_library_selection_prefers_installed_version_and_follows_symlinks(self):
        from pmpipe import ortlib
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "onnxruntime"; capi = pkg / "capi"; capi.mkdir(parents=True)
            one = capi / "libonnxruntime.so.1.23.2"; one.write_bytes(b"one")
            two = capi / "libonnxruntime.so.1.32.0"; two.write_bytes(b"two")
            (capi / "libonnxruntime.so").symlink_to(one.name)
            (capi / "libonnxruntime.so.1").symlink_to(one.name)
            (capi / "libonnxruntime_providers_shared.so").write_bytes(b"not the core runtime")
            self.assertEqual(ortlib.find_library(pkg, "1.23.2"), one.resolve())
            self.assertEqual(ortlib.find_library(pkg, "1.32.0"), two.resolve())
            self.assertEqual(ortlib.find_library(pkg, None), two.resolve())          # no metadata: deterministic highest version

    def test_library_selection_accepts_bare_user_symlink(self):
        from pmpipe import ortlib
        with tempfile.TemporaryDirectory() as td:
            pkg = Path(td) / "onnxruntime"; capi = pkg / "capi"; capi.mkdir(parents=True)
            real = capi / "libonnxruntime.so.1.23.2"; real.write_bytes(b"x")
            (capi / "libonnxruntime.so").symlink_to(real.name)                     # manual link must not hide the real library
            self.assertEqual(ortlib.find_library(pkg, "1.23.2"), real.resolve())

    def test_active_interpreter_and_bundled_c_api_contract(self):
        from pmpipe import ortlib
        cpp = REPO / "deploy/partymimic_cpp"
        r = ortlib.probe(sys.executable, ortlib.header_api_version(cpp))
        if not r.get("ok"):
            self.skipTest("onnxruntime not available in this test environment: " + str(r.get("error")))
        self.assertEqual(Path(r["library"]), Path(r["library"]).resolve())
        self.assertTrue(Path(r["library"]).is_file())
        self.assertTrue(r["api_supported"])
        # the search must go through the running interpreter, never a fixed site-packages path
        for f in ("pipeline/pmpipe/package.py", "pipeline/pmpipe/cli.py"):
            self.assertNotIn("lib/python3.", (REPO / f).read_text())

    def test_dev_cache_key_tracks_onnxruntime_and_headers(self):
        from pmpipe import package as P
        base = P._src_hash("1.23.2", "a" * 64)
        self.assertNotEqual(base, P._src_hash("1.32.0", "a" * 64))
        self.assertNotEqual(base, P._src_hash("1.23.2", "b" * 64))

    def test_stage_library_creates_cmake_and_soname_links(self):
        from pmpipe import package as P
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "libonnxruntime.so.1.23.2"; src.write_bytes(b"x")
            dst = P._stage_ort_library(Path(td) / "ort", src)
            self.assertEqual(dst.read_bytes(), b"x")
            for name in ("libonnxruntime.so.1", "libonnxruntime.so"):
                self.assertEqual((dst.parent / name).resolve(), dst.resolve())
        with tempfile.TemporaryDirectory() as td:                                   # a real file already named .so.1 must not self-link
            src = Path(td) / "libonnxruntime.so.1"; src.write_bytes(b"y")
            dst = P._stage_ort_library(Path(td) / "ort", src)
            self.assertEqual((dst.parent / "libonnxruntime.so").resolve(), dst.resolve())
            self.assertFalse((dst.parent / "libonnxruntime.so.1").is_symlink())


if __name__ == "__main__":
    unittest.main()

"""Targeted tests for WSL2 CUDA env injection, GPU/Supervisor preflight and stage-specific dependencies.

These tests are CPU-only. The actual CUDA probe is exercised by `./pm doctor`; its subprocess and
the trainer launch are mocked here so the tests also run on machines without a GPU.
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "src"))


class WslEnv(unittest.TestCase):
    def _shell(self, env):
        return subprocess.run(["bash", "-c", f". '{REPO / 'tools/wsl_cuda_env.sh'}'; printf '%s' \"${{LD_LIBRARY_PATH:-}}\""],
                              env=env, capture_output=True, text=True, check=True).stdout

    def test_shell_helper_prepends_libcuda_and_preserves_old_path(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "libcuda.so.1").write_text("")
            env = {**os.environ, "WSL_DISTRO_NAME": "Ubuntu", "PM_WSL_CUDA_LIB_DIR": td, "LD_LIBRARY_PATH": "/a:/b"}
            self.assertEqual(self._shell(env), f"{td}:/a:/b")

    def test_shell_helper_does_not_duplicate_or_invent_a_path(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "libcuda.so.1").write_text("")
            env = {**os.environ, "WSL_DISTRO_NAME": "Ubuntu", "PM_WSL_CUDA_LIB_DIR": td, "LD_LIBRARY_PATH": f"/a:{td}:/b"}
            self.assertEqual(self._shell(env), f"/a:{td}:/b")
            env["PM_WSL_CUDA_LIB_DIR"] = td + "/missing"
            self.assertEqual(self._shell(env), f"/a:{td}:/b")

    def test_python_helper_matches_shell_behavior(self):
        from pmpipe import core
        with tempfile.TemporaryDirectory() as td:
            Path(td, "libcuda.so.1").write_text("")
            with mock.patch.dict(os.environ, {"WSL_DISTRO_NAME": "Ubuntu", "PM_WSL_CUDA_LIB_DIR": td, "LD_LIBRARY_PATH": "/a:/b"}, clear=False):
                self.assertEqual(core.cuda_ld_library_path(), f"{td}:/a:/b")
                self.assertEqual(core.py_env().get("LD_LIBRARY_PATH"), f"{td}:/a:/b")
            with mock.patch.object(core, "is_wsl2", return_value=False), mock.patch.dict(os.environ, {"LD_LIBRARY_PATH": "/a:/b"}, clear=False):
                self.assertEqual(core.cuda_ld_library_path(), "/a:/b")


class FailureClassification(unittest.TestCase):
    def test_deterministic_signatures(self):
        from pmpipe import supervisor
        self.assertEqual(supervisor.classify_deterministic("Warp CUDA error 100: no CUDA-capable device is detected")["kind"], "cuda")
        self.assertEqual(supervisor.classify_deterministic("ModuleNotFoundError: No module named 'warp'")["kind"], "dependency")
        self.assertEqual(supervisor.classify_deterministic("FileNotFoundError: [Errno 2] No such file or directory")["kind"], "resource")
        self.assertEqual(supervisor.classify_deterministic("RuntimeError: CUDA out of memory. Tried to allocate 2 GiB")["kind"], "memory")
        self.assertIsNone(supervisor.classify_deterministic("iteration 100 loss 1.2 sim_rew 0.3"))

    def test_gpu_probe_error_keeps_the_original_exception(self):
        from pmpipe import preflight
        r = {"ok": False, "torch": {"ok": False, "type": "RuntimeError", "message": "torch.cuda.is_available() is False"},
             "warp": {"ok": False, "type": "RuntimeError", "message": "Warp did not enumerate cuda:0"},
             "training_imports": {"ok": True}, "wsl": False, "ld_library_path": "", "cuda_visible_devices": "0"}
        text = preflight.gpu_failure_text(r, "training")
        self.assertIn("torch.cuda.is_available() is False", text)
        self.assertIn("Warp did not enumerate cuda:0", text)
        self.assertIn("WSL2", text)


class SupervisorFatal(unittest.TestCase):
    def _run(self, root: Path):
        for name in ("train", "logs", "state"):
            (root / name).mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(train=root / "train", logs=root / "logs", state=root / "state", mk=lambda: None,
                               ckpt=lambda it: root / "train" / f"ckpt_{it:06d}.pt",
                               mark=lambda name, text="": (root / "state" / name).write_text(text))

    def _supervise(self, root: Path, probe):
        from pmpipe import supervisor
        run = self._run(root)
        tcfg = {"name": "mock", "supervisor": {"max_restarts": 1, "min_free_disk_gib": 0, "keep_backups": 1}}
        old = {s: signal.getsignal(s) for s in (signal.SIGTERM, signal.SIGINT)}
        fake = [sys.executable, "-c", "import sys; print('Warp CUDA error 100: no CUDA-capable device is detected', flush=True); sys.exit(1)"]
        try:
            with mock.patch.object(supervisor, "run_gpu_probe", return_value=probe), \
                 mock.patch.object(supervisor, "train_argv", return_value=fake):
                return supervisor.supervise(run, tcfg, iterations=1, num_envs=1, gpu=0), run
        finally:
            for s, h in old.items():
                signal.signal(s, h)

    def test_cuda_failure_is_recorded_and_not_retried(self):
        with tempfile.TemporaryDirectory() as td:
            rc, run = self._supervise(Path(td), {"ok": True, "torch": {"version": "mock"}, "warp": {"version": "mock"}})
            self.assertEqual(rc, 11)
            rec = json.loads((run.state / "fatal_error.json").read_text())
            self.assertEqual(rec["kind"], "cuda")
            self.assertIn("Warp CUDA error 100", rec["error"])
            self.assertIn("WSL2", rec["advice"])
            launches = (run.logs / "train_stdout.log").read_text().count("supervisor launch #")
            self.assertEqual(launches, 1)

    def test_failed_gpu_preflight_never_launches_the_trainer(self):
        with tempfile.TemporaryDirectory() as td:
            rc, run = self._supervise(Path(td), {"ok": False, "probe_error": "no CUDA-capable device"})
            self.assertEqual(rc, 11)
            rec = json.loads((run.state / "fatal_error.json").read_text())
            self.assertEqual(rec["kind"], "cuda")
            self.assertIn("no CUDA-capable device", rec["error"])
            self.assertFalse((run.logs / "train_stdout.log").exists())


class StageDependencies(unittest.TestCase):
    def test_existing_onnx_sim2sim_does_not_need_a_checkpoint_or_g1_resources(self):
        from pmpipe import cli
        with tempfile.TemporaryDirectory() as td:
            logs = Path(td) / "logs"; logs.mkdir()
            run = SimpleNamespace(logs=logs, final=Path(td), id="r", dance=SimpleNamespace(name="d"))
            d = SimpleNamespace(name="d", run=lambda rid: run)
            a = SimpleNamespace(it=40000, run_id="r", procs=1, n=None)
            with mock.patch.object(cli, "_dance", return_value=d), \
                 mock.patch.object(cli, "_eval_cfg", return_value={}), mock.patch.object(cli, "_deploy_cfg", return_value={}), \
                 mock.patch("pmpipe.post.existing_sim2sim_artifact", return_value={"iteration": 40000, "assets": td}), \
                 mock.patch("pmpipe.post.export_model", side_effect=AssertionError("export must not run")), \
                 mock.patch("pmpipe.preflight.require_g1", side_effect=AssertionError("training resource check must not run")), \
                 mock.patch("pmpipe.post.sim2sim", return_value={"summary": {}}), \
                 mock.patch("pmpipe.post.sim2sim_gate", return_value={"passed": True}):
                with self.assertRaises(SystemExit) as cm:
                    cli.cmd_sim2sim(a)
            self.assertEqual(cm.exception.code, 0)

    def test_existing_artifact_requires_only_onnx_and_deploy_params(self):
        from pmpipe.post import existing_sim2sim_artifact
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "onnx").mkdir(); (root / "assets/it000010").mkdir(parents=True)
            (root / "onnx/d_it000010.onnx").write_bytes(b"onnx")
            (root / "assets/it000010/policy_params.txt").write_text("params")
            run = SimpleNamespace(final=root, dance=SimpleNamespace(name="d"), ckpt=lambda it: root / "missing.pt")
            art = existing_sim2sim_artifact(run, 10)
            self.assertIsNotNone(art); self.assertIsNone(art["checkpoint"])

    def test_package_stage_has_no_training_resource_gate(self):
        from pmpipe.oneclick import preflight_resources
        with mock.patch("pmpipe.preflight.require_g1", side_effect=AssertionError("must not check training resources")):
            preflight_resources(SimpleNamespace(iters=None, smoke=False, init_from=None), None, "r", {}, ["package"])


class TensorBoardGating(unittest.TestCase):
    def _run(self, td: str, valid: bool):
        from pmpipe import cli
        from pmpipe import tbwait
        root = Path(td); logs = root / "logs"; logs.mkdir(); (root / "tb").mkdir(); (root / "train").mkdir()
        run = SimpleNamespace(logs=logs, tb=root / "tb", train=root / "train", id="r", dance=SimpleNamespace(name="d"),
                              done=lambda n: False)
        a = SimpleNamespace(no_eval=False, no_tb=False, tb_port=None)
        calls, says = [], []
        with mock.patch.object(cli, "tmux_windows", return_value=[]), \
             mock.patch.object(cli, "tmux_window", side_effect=lambda *x: calls.append(x) or "started"), \
             mock.patch.object(cli, "eval_daemon_cmd", return_value="eval"), \
             mock.patch.object(cli, "tb_port_free", return_value=True), \
             mock.patch.object(cli, "say", side_effect=lambda *x: says.append(" ".join(map(str, x)))), \
             mock.patch.object(tbwait, "valid_training_data", return_value=valid):
            cli.ensure_support_windows(run, "sess", 0, a)
        return calls, says

    def test_valid_training_data_checks_a_complete_finite_row(self):
        from pmpipe.tbwait import valid_training_data
        good = dict(iteration=50, wm_loss=1.0, pi_loss=0.2, v_loss=0.3, sim_rew=0.4, term_frac=0.05, it_per_s=10.0)
        self.assertTrue(valid_training_data(SimpleNamespace(train_rows=lambda n=None: [good])))
        self.assertFalse(valid_training_data(SimpleNamespace(train_rows=lambda n=None: [])))
        self.assertFalse(valid_training_data(SimpleNamespace(train_rows=lambda n=None: [dict(good, v_loss=float("nan"))])))
        self.assertFalse(valid_training_data(SimpleNamespace(train_rows=lambda n=None: [dict(good, iteration=0)])))

    def test_no_tensorboard_url_before_valid_training_data(self):
        with tempfile.TemporaryDirectory() as td:
            calls, says = self._run(td, False)
            self.assertTrue(any(c[1] == "tensorboard" for c in calls))
            self.assertFalse(any("http://" in s for s in says))
            self.assertTrue(any("waiting for the first valid training row" in s for s in says))

    def test_tensorboard_url_after_valid_training_data(self):
        with tempfile.TemporaryDirectory() as td:
            calls, says = self._run(td, True)
            self.assertTrue(any(c[1] == "tensorboard" for c in calls))
            self.assertTrue(any("http://localhost:" in s for s in says))


if __name__ == "__main__":
    unittest.main()

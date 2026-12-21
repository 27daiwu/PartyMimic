"""Safety tests for deploy/partymimic_cpp/start.sh --uninstall.

Runs the real deployment script against a temporary package and fake systemctl/loginctl; no
systemd unit or real deployment directory is touched. Linux-only because the uninstaller uses
the package ownership checks and readlink -f semantics of the deployment target.
"""
from __future__ import annotations

import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
START = REPO / "deploy/partymimic_cpp/start.sh"
UNIT = "partymimic"


@unittest.skipUnless(sys.platform.startswith("linux"), "deployment uninstall is Linux-only")
class DeployUninstall(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name).resolve()
        self.pkg = self.root / "partymimic_cpp"
        self.pkg.mkdir()
        for rel in ("CMakeLists.txt", "config.yaml", "src/service.cpp", "start.sh", "build.sh"):
            src = REPO / "deploy/partymimic_cpp" / rel
            dst = self.pkg / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        shutil.copytree(REPO / "deploy/partymimic_cpp/include", self.pkg / "include")
        self.home = self.root / "home"
        self.unitdir = self.home / ".config/systemd/user"
        self.unitdir.mkdir(parents=True)
        self.unit = self.unitdir / f"{UNIT}.service"
        self.unit.write_text(f"[Unit]\nDescription=test\n[Service]\nWorkingDirectory={self.pkg}\n")
        self.bindir = self.root / "bin"
        self.bindir.mkdir()
        self.systemctl_log = self.root / "systemctl.log"
        self._systemctl = self.bindir / "systemctl"
        self._systemctl.write_text(
            "#!/bin/sh\n"
            'printf "%s\\n" "$*" >> "$PM_TEST_SYSTEMCTL_LOG"\n'
            'case " $* " in\n'
            '  *" is-active "*) echo active; exit 0;;\n'
            '  *" stop "*) exit "${PM_TEST_STOP_RC:-0}";;\n'
            "esac\n"
            "exit 0\n"
        )
        self._systemctl.chmod(stat.S_IRWXU)

    def tearDown(self):
        self._td.cleanup()

    def env(self, **kw):
        e = dict(os.environ, HOME=str(self.home), PM_BIN="/bin/true", PM_AUTOSTART_UNIT=UNIT,
                 PM_TEST_SYSTEMCTL_LOG=str(self.systemctl_log), PATH=f"{self.bindir}:{os.environ.get('PATH', '')}")
        e.update({k: str(v) for k, v in kw.items()})
        return e

    def run_uninstall(self, **kw):
        return subprocess.run([str(self.pkg / "start.sh"), "--uninstall"], cwd=str(self.root), env=self.env(**kw),
                              capture_output=True, text=True)

    def test_uninstall_stops_service_removes_unit_and_package(self):
        r = self.run_uninstall()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertFalse(self.pkg.exists())
        self.assertFalse(self.unit.exists())
        self.assertIn("已卸载", r.stdout)
        self.assertIn("cd ~", r.stdout)
        calls = self.systemctl_log.read_text().splitlines()
        self.assertTrue(any("--user stop" in c for c in calls), calls)
        self.assertTrue(any("--user disable" in c for c in calls), calls)

    def test_refuses_when_not_a_package_and_keeps_files(self):
        (self.pkg / "src/service.cpp").unlink()
        r = self.run_uninstall()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertTrue(self.pkg.exists())
        self.assertIn("拒绝卸载", r.stdout)

    def test_refuses_development_tree(self):
        (self.pkg / "dev").mkdir()
        r = self.run_uninstall()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertTrue(self.pkg.exists())
        self.assertIn("拒绝卸载", r.stdout)

    def test_refuses_unit_pointing_to_another_directory(self):
        other = self.root / "other"; other.mkdir()
        self.unit.write_text(f"[Service]\nWorkingDirectory={other}\n")
        r = self.run_uninstall()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertTrue(self.pkg.exists())
        self.assertTrue(self.unit.exists())
        self.assertIn("不是本部署目录", r.stdout)
        self.assertFalse(self.systemctl_log.exists())

    def test_refuses_unit_without_working_directory(self):
        self.unit.write_text("[Service]\nExecStart=/bin/false\n")
        r = self.run_uninstall()
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertTrue(self.pkg.exists())
        self.assertTrue(self.unit.exists())
        self.assertIn("无法确认", r.stdout)

    def test_keeps_everything_when_service_cannot_stop(self):
        r = self.run_uninstall(PM_TEST_STOP_RC=1)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertTrue(self.pkg.exists())
        self.assertTrue(self.unit.exists())
        self.assertIn("卸载中止", r.stdout)


if __name__ == "__main__":
    unittest.main()

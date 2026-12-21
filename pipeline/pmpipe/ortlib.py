"""Locate the ONNX Runtime installed in the Python environment that runs the pipeline.

The C++ development build (``deploy/partymimic_cpp``) deliberately links against the
``onnxruntime`` wheel of that interpreter (the same one Sim2Sim uses), while the package
that goes to the robot keeps its bundled aarch64 runtime.  This module owns the discovery
so the packager and ``./pm doctor`` cannot drift apart.

Nothing here assumes a Python minor version, a virtualenv directory or a wheel filename:
the running interpreter reports where its onnxruntime package is, then the real shared
library is selected by package version (with a deterministic fallback for unusual
layouts).  The probe uses only the standard library and runs in a child process so that
loading ONNX Runtime cannot affect the packager process.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

PROBE = Path(__file__).with_name("ort_probe.py")
MARKER = "PM_ORT_PROBE_JSON="

# libonnxruntime.so, libonnxruntime.so.1, libonnxruntime.so.1.23.2
_LIB_RE = re.compile(r"^libonnxruntime\.so(?:\.(\d+(?:\.\d+)*))?$")


def _version_tuple(text: str | None) -> tuple[int, ...]:
    return tuple(int(x) for x in text.split(".")) if text else ()


def find_library(package_root: Path | str, version: str | None = None) -> Path | None:
    """Return the real path of the libonnxruntime shared library inside an installed package.

    Symlinks are resolved (and therefore de-duplicated) so a hand-made ``libonnxruntime.so``
    link is harmless.  When several real libraries exist, the one matching the installed
    package version wins; without version information the highest numeric version is used.
    """
    root = Path(package_root)
    if not root.is_dir():
        return None
    real: dict[str, Path] = {}
    for p in root.rglob("libonnxruntime.so*"):
        if not _LIB_RE.match(p.name):
            continue
        try:
            target = p.resolve(strict=True)
        except (FileNotFoundError, OSError, RuntimeError):
            continue
        if target.is_file():
            real[str(target)] = target

    def key(path: Path) -> tuple:
        m = _LIB_RE.match(path.name)
        file_version = _version_tuple(m.group(1) if m else None)
        exact = 1 if version and file_version == _version_tuple(version) else 0
        return (exact, file_version, path.name)

    return max(real.values(), key=key) if real else None


def header_api_version(cpp_dir: Path | str) -> int:
    """ORT_API_VERSION of the headers shipped with the C++ deployment template."""
    text = (Path(cpp_dir) / "third_party/onnxruntime/include/onnxruntime_c_api.h").read_text()
    m = re.search(r"^#define\s+ORT_API_VERSION\s+(\d+)\b", text, re.M)
    if not m:
        raise RuntimeError("ORT_API_VERSION is missing from the bundled onnxruntime_c_api.h")
    return int(m.group(1))


def probe(python: str | Path | None = None, api_version: int | None = None, timeout: float = 120.0) -> dict:
    """Inspect the onnxruntime package of ``python`` (default: this interpreter).

    The returned dict always contains ``ok``; on failure ``error`` explains the cause and
    ``python`` names the environment that was inspected.  On success it also contains
    ``version`` (runtime's own version string), ``root``, ``capi``, ``library`` (resolved
    real path), ``library_name`` and ``api_supported``.
    """
    exe = str(python or sys.executable)
    cmd = [exe, str(PROBE)]
    if api_version is not None:
        cmd.append(str(api_version))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "python": exe, "error": f"onnxruntime probe timed out after {timeout:g}s"}
    except OSError as ex:
        return {"ok": False, "python": exe, "error": f"cannot start the Python interpreter: {ex}"}
    lines = [line for line in r.stdout.splitlines() if line.startswith(MARKER)]
    if not lines:
        detail = (r.stderr or r.stdout).strip().splitlines()
        return {"ok": False, "python": exe, "error": "onnxruntime probe produced no result" + (f": {detail[-1]}" if detail else f" (rc={r.returncode})")}
    try:
        out = json.loads(lines[-1][len(MARKER):])
    except json.JSONDecodeError as ex:
        return {"ok": False, "python": exe, "error": f"onnxruntime probe JSON is invalid: {ex}"}
    if r.returncode != 0 and out.get("ok"):
        out.update(ok=False, error=f"onnxruntime probe exited with rc={r.returncode}")
    return out

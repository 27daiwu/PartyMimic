#!/usr/bin/env python3
"""Process-isolated CUDA probe for `./pm doctor` and training/evaluation preflight.

Import order mirrors src/partymimic/train.py's heavy path: torch -> partymimic.env
(which imports mujoco_warp -> warp -> mjlab) -> actual CUDA initialization. This matters on
WSL2, where Warp 1.16 can fail at import time with CUDA error 100 when libcuda is not resolved
from /usr/lib/wsl/lib before other CUDA libraries.

Prints exactly one machine-readable line:
    PM_GPU_PROBE_JSON={...}
and exits 0 only when the training import chain, PyTorch CUDA:0 and Warp CUDA:0 all initialize.
The process inherits the environment the trainer/subprocess would see (LD_LIBRARY_PATH,
CUDA_VISIBLE_DEVICES, ...); it does not mutate the caller's environment.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import traceback
from pathlib import Path

MARKER = "PM_GPU_PROBE_JSON="
REPO = Path(__file__).resolve().parents[2]


def _error(e: BaseException) -> dict:
    return {"type": type(e).__name__, "message": str(e), "traceback_tail": traceback.format_exc(limit=6)}


def _is_wsl() -> bool:
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    try:
        return "microsoft" in Path("/proc/version").read_text(errors="ignore").lower()
    except OSError:
        return False


def _probe() -> dict:
    # Allow direct invocation as a file without requiring the caller to export PYTHONPATH.
    src = str(REPO / "src")
    if src not in sys.path:
        sys.path.insert(0, src)

    libdir = os.environ.get("PM_WSL_CUDA_LIB_DIR", "/usr/lib/wsl/lib")
    out = {
        "ok": False,
        "wsl": _is_wsl(),
        "wsl_cuda_lib_dir": libdir,
        "wsl_libcuda_present": (Path(libdir) / "libcuda.so.1").is_file(),
        "ld_library_path": os.environ.get("LD_LIBRARY_PATH", ""),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "python": sys.version.split()[0],
        "torch": {"ok": False},
        "warp": {"ok": False},
        "training_imports": {"ok": False},
    }

    # 1) torch import, then the same heavy chain training uses. Do not import warp/mjlab before this.
    torch_imported = False
    env_imported = False
    try:
        import torch  # noqa: F401
        import torch.nn  # noqa: F401
        torch_imported = True
    except Exception as e:
        out["torch"] = {"ok": False, **_error(e)}

    if torch_imported:
        import torch

        out["torch"].update(version=torch.__version__, cuda_version=torch.version.cuda)
        try:
            import partymimic.env  # noqa: F401  (mujoco_warp -> warp -> mjlab, exactly as training)
            env_imported = True
            out["training_imports"] = {"ok": True, "import": "torch -> partymimic.env (mujoco_warp -> warp -> mjlab)"}
        except Exception as e:
            out["training_imports"] = {"ok": False, **_error(e)}

        try:
            out["torch"].update(is_available=bool(torch.cuda.is_available()), device_count=int(torch.cuda.device_count()))
            if not torch.cuda.is_available():
                raise RuntimeError("torch.cuda.is_available() is False")
            if torch.cuda.device_count() < 1:
                raise RuntimeError("torch.cuda.device_count() == 0")
            torch.cuda.init()
            torch.cuda.set_device(0)
            x = torch.ones(1, dtype=torch.float32, device="cuda:0")
            x.add_(1.0)
            torch.cuda.synchronize(0)
            name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            out["torch"].update(ok=True, device="cuda:0", name=name, memory_gib=round(props.total_memory / 2**30, 1), allocated=True)
        except Exception as e:
            out["torch"].update(ok=False, **_error(e))

    # 2) Warp: import after torch/training chain and actually allocate/synchronize on cuda:0.
    try:
        import warp as wp

        out["warp"].update(version=getattr(wp, "__version__", "?"))
        try:
            wp.config.log_level = wp.LOG_WARNING
        except Exception:
            pass
        wp.init()
        devices = [str(d) for d in wp.get_devices()]
        out["warp"]["devices"] = devices
        if "cuda:0" not in devices:
            raise RuntimeError(f"Warp did not enumerate cuda:0 (devices={devices})")
        with wp.ScopedDevice("cuda:0"):
            x = wp.zeros(1, dtype=wp.float32, device="cuda:0")
            x.fill_(1.0)
            wp.synchronize()
        out["warp"].update(ok=True, device="cuda:0", allocated=True)
    except Exception as e:
        out["warp"].update(ok=False, **_error(e))

    out["ok"] = bool(torch_imported and env_imported and out["torch"].get("ok") and out["warp"].get("ok"))
    return out


def main() -> int:
    # Keep the Warp/mjlab import banner off the JSON channel.
    with contextlib.redirect_stdout(io.StringIO()):
        result = _probe()
    print(MARKER + json.dumps(result, ensure_ascii=False, separators=(",", ":"), default=str))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

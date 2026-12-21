"""Early checks for the downloaded G1 resources and the Torch/Warp GPU environment.

Resource checks are intentionally cheap (file presence, not a second SHA-256 pass): the downloader
verifies hashes. They exist so a missing warm-start checkpoint or G1 model is reported before a
training job is launched, with the exact one-line command that completes the default G1 set.
GPU checks run an isolated probe with the trainer's environment (including the WSL2 libcuda path)
and actually initialize PyTorch and Warp on cuda:0. Fatal preflight/training failures are recorded
in state/fatal_error.json so the parent pipeline can stop instead of launching/restarting blindly.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .core import PY, REPO, die, py_env, read_json

G1_CHECKPOINT = REPO / "checkpoints/g1_mlp.pt"
G1_MANIFEST = REPO / "tools/download_manifests/g1_description.sha256"
G1_MJCF = REPO / "data/g1_description/g1_29dof.xml"
G1_DOWNLOAD_CMD = "tools/download_data.sh"
GPU_PROBE = REPO / "pipeline/pmpipe/gpu_probe.py"
GPU_MARKER = "PM_GPU_PROBE_JSON="
DETERMINISTIC_FAILURE_RC = 11


def _manifest_paths(path: Path) -> list[Path]:
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return []
    out: list[Path] = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(maxsplit=1)
        if len(parts) == 2:
            out.append(REPO / parts[1])
    return out


def g1_missing(*, checkpoint: bool = True) -> list[str]:
    """Human-readable missing G1 resources (empty list = ready)."""
    missing: list[str] = []
    if checkpoint and not (G1_CHECKPOINT.is_file() and G1_CHECKPOINT.stat().st_size > 0):
        missing.append("checkpoints/g1_mlp.pt (pretrained G1 warm-start checkpoint)")

    expected = _manifest_paths(G1_MANIFEST)
    if not expected:
        missing.append(f"{G1_MANIFEST.relative_to(REPO)} (G1 description manifest)")
    else:
        absent = [p for p in expected if not (p.is_file() and p.stat().st_size > 0)]
        if absent:
            where = f" ({absent[0].relative_to(REPO)})" if len(absent) == 1 else ""
            missing.append(f"data/g1_description/ — {len(absent)} of {len(expected)} URDF/mesh files missing{where}")

    if not (G1_MJCF.is_file() and G1_MJCF.stat().st_size > 0):
        missing.append("data/g1_description/g1_29dof.xml (G1 MJCF built from the URDF)")
    return missing


def require_g1(*, checkpoint: bool = True, context: str = "training") -> None:
    """Fail before launch with the exact command that fills the default G1 resource set."""
    missing = g1_missing(checkpoint=checkpoint)
    if not missing:
        return
    print(f"\n[pm] {context} needs the default G1 pipeline resources; missing:", file=sys.stderr)
    for item in missing:
        print(f"  - {item}", file=sys.stderr)
    print(
        "Complete them with:\n"
        f"  {G1_DOWNLOAD_CMD}\n"
        "This downloads only the default G1 set (checkpoints/g1_mlp.pt first, then the G1 description/MJCF),\n"
        "verifies SHA-256, resumes partial files and skips files that are already complete.\n",
        file=sys.stderr,
    )
    die("required G1 resources are missing", 2)


def needs_g1_checkpoint(run, target: int | None = None) -> bool:
    """True when the resolved run still needs g1_mlp.pt to create its init checkpoint."""
    if run is None:
        return True
    init_pt = getattr(run, "init_pt", None)
    if init_pt is not None and init_pt.exists():
        return False
    if target is not None and getattr(run, "done", lambda _: False)("train_done") and getattr(run, "iteration", lambda: 0)() >= target:
        return False
    return True


# ----------------------------------------------------------------------------------------------------------------------------- GPU
GPU_FIX_ADVICE = (
    "Fix:\n"
    "  1. Run `./pm doctor`; it uses the same torch -> partymimic.env (mujoco_warp -> warp -> mjlab) import order as training.\n"
    "  2. WSL2: verify `/usr/lib/wsl/lib/libcuda.so.1` exists. Start through `./pm` or `./partymimic.sh`; new tmux\n"
    "     windows export `/usr/lib/wsl/lib` before Python starts. Re-create training windows/sessions created before\n"
    "     this fix (a long-lived tmux server keeps its old environment).\n"
    "  3. Native Linux: check the NVIDIA driver; in containers pass through the GPU and driver libraries.\n"
    "  4. Dependency errors: run `uv sync`; do not retry training until `./pm doctor` passes.\n"
    "  5. If PyTorch passes but Warp fails: inspect `.venv/bin/python pipeline/pmpipe/gpu_probe.py` (run via `./pm doctor`\n"
    "     so the WSL2 library path is active) and verify warp-lang 1.16.0 / torch 2.9.0+cu128."
)


def _run_gpu_probe_env(gpu: int | None, env_extra: dict | None) -> dict:
    extra = dict(env_extra or {})
    if gpu is not None:
        extra["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env = {**os.environ, **py_env(extra)}
    env["PYTHONPATH"] = f"{REPO / 'pipeline'}:{REPO / 'src'}"
    return env


def run_gpu_probe(*, gpu: int | None = None, env_extra: dict | None = None, timeout: float = 240) -> dict:
    """Run the isolated torch/Warp CUDA:0 probe with the environment the trainer will inherit."""
    env = _run_gpu_probe_env(gpu, env_extra)
    try:
        p = subprocess.run([PY, str(GPU_PROBE)], cwd=str(REPO), env=env, capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"ok": False, "probe_error": f"GPU probe timed out after {timeout:g}s", "timeout": True}
    except Exception as e:
        return {"ok": False, "probe_error": f"GPU probe could not start: {type(e).__name__}: {e}"}
    result = None
    for line in reversed(p.stdout.splitlines()):
        if line.startswith(GPU_MARKER):
            try:
                result = json.loads(line[len(GPU_MARKER):])
            except json.JSONDecodeError as e:
                result = {"ok": False, "probe_error": f"GPU probe JSON is invalid: {e}"}
            break
    if result is None:
        result = {"ok": False, "probe_error": f"GPU probe produced no JSON (rc={p.returncode})"}
    result["_returncode"] = p.returncode
    if p.stderr.strip():
        result["_stderr_tail"] = p.stderr[-3000:]
    if p.returncode != 0:
        result["ok"] = False
    return result


def gpu_section_error(section: dict) -> str:
    e = section.get("error")
    if isinstance(e, dict):
        return f"{e.get('type', 'Error')}: {e.get('message', '')}".strip()
    if e:
        return str(e)
    if section.get("message"):
        return f"{section.get('type', 'Error')}: {section.get('message')}"
    return ""


def gpu_probe_errors(result: dict) -> list[str]:
    """Original probe errors, one line per failed subsystem."""
    errs: list[str] = []
    if result.get("probe_error"):
        errs.append(str(result["probe_error"]))
        return errs
    imp = result.get("training_imports") or {}
    if not imp.get("ok"):
        errs.append("training imports (torch -> partymimic.env -> mujoco_warp -> warp -> mjlab): " + (gpu_section_error(imp) or "failed"))
    t = result.get("torch") or {}
    if not t.get("ok"):
        errs.append("PyTorch CUDA:0: " + (gpu_section_error(t) or "initialization failed"))
    w = result.get("warp") or {}
    if not w.get("ok"):
        errs.append("Warp CUDA:0: " + (gpu_section_error(w) or "initialization failed"))
    if not errs and not result.get("ok"):
        errs.append("GPU probe returned ok=false")
    return errs


def gpu_failure_text(result: dict, context: str = "training") -> str:
    env_bits = [
        f"wsl={result.get('wsl')}",
        f"LD_LIBRARY_PATH={result.get('ld_library_path', '') or '<unset>'}",
        f"CUDA_VISIBLE_DEVICES={result.get('cuda_visible_devices') if result.get('cuda_visible_devices') is not None else '<unset>'}",
    ]
    if result.get("wsl"):
        env_bits.append(f"wsl_libcuda_present={result.get('wsl_libcuda_present')}")
    lines = [f"{context} GPU preflight failed (PyTorch/Warp CUDA:0, actual initialization).",
             "Original error(s):"]
    lines += [f"  - {e}" for e in gpu_probe_errors(result)]
    lines += ["Environment: " + ", ".join(env_bits), GPU_FIX_ADVICE]
    if result.get("_stderr_tail"):
        lines += ["Probe stderr (tail):", str(result["_stderr_tail"]).rstrip()]
    return "\n".join(lines)


def require_gpu(*, gpu: int | None = None, context: str = "training", log=None, env_extra: dict | None = None) -> dict:
    result = run_gpu_probe(gpu=gpu, env_extra=env_extra)
    if result.get("ok"):
        return result
    msg = gpu_failure_text(result, context)
    if log is not None:
        log(msg)
    else:
        print("\n" + msg, file=sys.stderr)
    die("GPU preflight failed; training was not launched", DETERMINISTIC_FAILURE_RC)


# ----------------------------------------------------------------------------------------------------------------------------- fatal training records
FATAL_ERROR_FILE = "fatal_error.json"


def fatal_error_path(run) -> Path:
    return Path(run.state) / FATAL_ERROR_FILE


def read_fatal_error(run) -> dict | None:
    return read_json(fatal_error_path(run), None)


def clear_fatal_error(run) -> None:
    try:
        fatal_error_path(run).unlink()
    except FileNotFoundError:
        pass


def fatal_error_text(record: dict) -> str:
    kind = record.get("kind") or "deterministic"
    lines = [f"{record.get('title') or 'Training stopped on a deterministic error'} [{kind}]",
             "Original error:", str(record.get("error") or "").rstrip(), "",
             str(record.get("advice") or "").rstrip()]
    if record.get("log"):
        lines += ["", f"Full training log: {record['log']}"]
    return "\n".join(x for x in lines if x is not None).strip()

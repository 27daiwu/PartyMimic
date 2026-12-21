"""Training: command construction from the versioned YAML, init-checkpoint surgery, and the supervisor (auto-resume, anomaly rollback, backups).

Training supervisor: same recipe, same supervisor logic.
`python -m pmpipe.supervisor --dance D --run-id R --iterations N` is what runs inside tmux window `train`.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from .core import PY, REPO, Dance, Logger, Run, die, load_cfg, now, py_env, read_json, say, sh, write_json
from .preflight import (DETERMINISTIC_FAILURE_RC, GPU_FIX_ADVICE, clear_fatal_error, fatal_error_path, gpu_probe_errors,
                        run_gpu_probe)

# train.py arguments that identify the *recipe* (compared when adopting a run that was started before the pipeline existed)
NON_RECIPE = {"iterations", "resume", "init", "log_dir", "ckpt_every", "last_every", "num_envs", "motion_dir", "seed"}


def ensure_init(run: Run, tcfg: dict, log=print) -> Path:
    """init checkpoint = official pretrained g1_mlp.pt widened to the xi of the robot variant (tools/p4_ckpt_surgery.py)."""
    if run.init_pt.exists():
        return run.init_pt
    src = REPO / tcfg["init"]["checkpoint"]
    if not src.exists():
        die(f"pretrained checkpoint missing: {src}\nComplete it with: tools/download_data.sh (default G1 resources; this is its first stage)")
    run.init_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = run.init_pt.with_suffix(".tmp.pt")
    log(f"init surgery {src.name} -> {run.init_pt}  (robot {tcfg['robot']})")
    r = sh([PY, REPO / tcfg["init"]["surgery"], src, tmp, "--robot", tcfg["robot"]], env=py_env(), log=run.logs / "init_surgery.log")
    if r.returncode:
        die(f"init surgery failed (see {run.logs / 'init_surgery.log'})", 3)
    os.replace(tmp, run.init_pt)
    return run.init_pt


def train_argv(run: Run, tcfg: dict, iterations: int, num_envs: int, resume: bool, ckpt_every=None, last_every=None, extra=()) -> list[str]:
    """python -m partymimic.train argv. Resume from last.pt when present, otherwise start from the widened pretrained checkpoint."""
    dance = run.dance
    start = ["--resume", str(run.train / "last.pt")] if resume and (run.train / "last.pt").exists() else ["--init", str(run.init_pt)]
    a = [PY, "-B", "-u", "-m", "partymimic.train", "--robot", tcfg["robot"], "--motion_dir", str(run.meta.get("motion_dir") or dance.padded_dir), "--log_dir", str(run.train),
         "--seed", str(tcfg.get("seed", 0)), *start, "--iterations", str(iterations),
         "--ckpt_every", str(ckpt_every or tcfg["ckpt_every"]), "--last_every", str(last_every or tcfg["last_every"]), "--num_envs", str(num_envs)]
    a += list(tcfg["train_args"]) + list(extra)
    return a


def parse_argv_to_dict(args: list[str]) -> dict:
    """--k=v / --k v / --flag / --no-flag  ->  {k: value} (types guessed) for comparing a recipe with a run's args.json."""
    out, i = {}, 0

    def conv(v):
        for f in (int, float):
            try:
                return f(v)
            except ValueError:
                pass
        return v
    toks = []
    for t in args:
        if t.startswith("--") and "=" in t:
            k, v = t.split("=", 1)
            toks += [k, v]
        else:
            toks.append(t)
    while i < len(toks):
        t = toks[i]
        if t.startswith("--"):
            k = t[2:]
            if k.startswith("no-"):
                out[k[3:]] = False
            elif i + 1 < len(toks) and (not toks[i + 1].startswith("--") or _is_num(toks[i + 1])):
                out[k] = conv(toks[i + 1]); i += 1
            else:
                out[k] = True
        i += 1
    return out


def _is_num(s):
    try:
        float(s); return True
    except ValueError:
        return False


def recipe_diff(tcfg: dict, args_json: dict) -> list[str]:
    """Differences between the YAML recipe and a run's args.json (empty = same recipe). Only keys the YAML sets are compared."""
    want = parse_argv_to_dict(["--robot", tcfg["robot"]] + list(tcfg["train_args"]))
    diffs = []
    for k, v in want.items():
        if k in NON_RECIPE:
            continue
        have = args_json.get(k, "<absent>")
        if isinstance(v, (int, float)) and isinstance(have, (int, float)) and not isinstance(v, bool):
            same = math.isclose(float(v), float(have), rel_tol=1e-9, abs_tol=1e-12)
        else:
            same = (v == have) or (v == "" and have in ("", None))
        if not same:
            diffs.append(f"{k}: yaml={v!r} run={have!r}")
    return diffs


# ----------------------------------------------------------------------------------------------------------------------------- supervisor
def tail_rows(path, n):
    try:
        with open(path) as f:
            rows = list(csv.DictReader(f))
        return rows[-n:], (int(float(rows[-1]["iteration"])) if rows else 0)
    except Exception:
        return [], 0


def tail_text(path: Path, *, lines: int = 80, max_bytes: int = 262144) -> str:
    """Last `lines` of a possibly large stdout log, safe for undecodable bytes."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - max_bytes))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


_FATAL_PATTERNS = (
    (
        "cuda",
        "CUDA unavailable / CUDA initialization or runtime failure",
        re.compile(
            r"(?i)(?:Warp CUDA error|CUDA error(?:\s|:)|CUDA_ERROR_[A-Z0-9_]+|no CUDA-capable device|"
            r"no CUDA GPUs?(?: are)? available|Found no NVIDIA driver|NVIDIA driver[^\n]*not found|"
            r"Torch not compiled with CUDA|CUDA driver version[^\n]*insufficient|no kernel image is available|"
            r"unsupported PTX version|cudaGetDeviceCount)"
        ),
        GPU_FIX_ADVICE,
    ),
    (
        "dependency",
        "Python dependency or native library missing",
        re.compile(
            r"(?i)(?:ModuleNotFoundError:|ImportError:|No module named|cannot open shared object file|"
            r"undefined symbol:|libcuda\.so(?:\.[0-9]+)?|libcudart\.so(?:\.[0-9]+)?|"
            r"Failed to load[^\n]*(?:library|shared object))"
        ),
        "Fix:\n"
        "  1. Run `uv sync` in the repository, then `./pm doctor` with the same environment.\n"
        "  2. WSL2: start through `./pm` or `./partymimic.sh`; re-create training windows/sessions created before the\n"
        "     WSL2 CUDA fix (a long-lived tmux server keeps its old environment).\n"
        "  3. Do not retry the same training until the probe passes.",
    ),
    (
        "resource",
        "Training resource missing or unreadable",
        re.compile(
            r"(?i)(?:FileNotFoundError:|No such file or directory|No motions? (?:files? )?(?:in|found)|"
            r"checkpoint missing|pretrained checkpoint missing|No clips|motion directory[^\n]*(?:missing|not found))"
        ),
        "Fix:\n"
        "  1. Run `tools/download_data.sh` for the default G1 resources; verify `PM_DATASETS`, the motion directory,\n"
        "     and the checkpoint paths shown in the traceback.\n"
        "  2. If a run checkpoint is missing, restore/copy it or re-run the stage that creates it.\n"
        "  3. Do not retry the same path until the missing resource is restored.",
    ),
    (
        "memory",
        "Host or device memory exhausted",
        re.compile(r"(?i)(?:OutOfMemoryError|CUDA out of memory|Cannot allocate memory|MemoryError|out of memory)"),
        "Fix:\n"
        "  1. Free GPU/CPU memory, stop other jobs, or restart training with fewer environments (`--num-envs`).\n"
        "  2. Do not retry the same configuration unchanged.",
    ),
)


def classify_deterministic(text: str) -> dict | None:
    """Classify a failed trainer's tail. Only signatures that cannot be fixed by an automatic retry."""
    for kind, title, pattern, advice in _FATAL_PATTERNS:
        if pattern.search(text or ""):
            return dict(kind=kind, title=title, advice=advice)
    return None


def _fatal_record(kind: str, title: str, error: str, advice: str, log_path: Path, rc: int) -> dict:
    return dict(time=now(), kind=kind, title=title, error=error, advice=advice, returncode=int(rc), log=str(log_path))


def _record_fatal(run: Run, log, record: dict) -> int:
    write_json(fatal_error_path(run), record)
    log("ABORT: deterministic training failure", kind=record["kind"], title=record["title"], returncode=record["returncode"])
    log("Original error:\n" + str(record["error"]).rstrip())
    log(str(record["advice"]).rstrip())
    log("Full training log", path=record["log"])
    return DETERMINISTIC_FAILURE_RC


def term_baseline(hist, it, skip_last: int = 400):
    """The run's OWN typical termination rate: median term_frac over its history from it 250 up to `skip_last` iterations before `it` (None when there is no such history)."""
    xs = sorted(float(r["term_frac"]) for r in hist or [] if 250 <= float(r["iteration"]) <= it - skip_last)
    return xs[len(xs) // 2] if len(xs) >= 8 else None


def anomaly(rows, it, hist=None):
    """Reason string or None (NaN/inf, loss explosion, survival collapse).
    'survival collapse' is RELATIVE to the run's own history: a short / hard dance can legitimately train with term_frac 0.7+ from the first iterations and a stable ep_len;
    the old absolute rule (term_frac > 0.6 for 8 rows) killed it and the rollbacks could not help. A collapse is term_frac that is high AND well above the run's own
    earlier level (>= +0.15). Runs that are bad from the start are the job of the adaptive short-run gate, not of this watchdog."""
    if not rows:
        return None
    for r in rows[-4:]:
        for k in ("wm_loss", "pi_loss", "v_loss", "imag_rew", "sim_rew", "pi_gradnorm"):
            try:
                x = float(r[k])
            except Exception:
                return f"unparsable {k}"
            if not math.isfinite(x):
                return f"non-finite {k} at it {r['iteration']}"
        if float(r["wm_loss"]) > 1e3 or float(r["v_loss"]) > 1e4:
            return f"loss explosion at it {r['iteration']} wm {r['wm_loss']} v {r['v_loss']}"
    if it > 1500 and len(rows) >= 8 and all(float(r["term_frac"]) > 0.6 for r in rows[-8:]):
        base = term_baseline(hist if hist is not None else rows, it)
        recent = sum(float(r["term_frac"]) for r in rows[-8:]) / 8
        if base is None or recent >= base + 0.15:
            return f"survival collapse at it {it} (term_frac>0.6 for 8 rows, recent mean {recent:.2f} vs the run's own baseline {'n/a' if base is None else format(base, '.2f')})"
    return None


def trim_log_to_iteration(run: Run, it: int, log):
    lp = run.train / "train_log.csv"
    if not lp.exists():
        return
    rows = list(csv.reader(open(lp)))
    keep = [rows[0]] + [r for r in rows[1:] if int(float(r[0])) <= it]
    if len(keep) != len(rows):
        csv.writer(open(lp, "w")).writerows(keep)
        log("train_log trimmed", it=it, dropped=len(rows) - len(keep))


def last_pt_iteration(run: Run) -> int | None:
    lp = run.train / "last.pt"
    if not lp.exists():
        return None
    import torch
    return int(torch.load(lp, map_location="cpu", weights_only=False)["iteration"])


def kill_group(p):
    if p.poll() is not None:
        return
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except Exception:
        pass
    for _ in range(40):
        if p.poll() is not None:
            return
        time.sleep(0.5)
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        pass


def supervise(run: Run, tcfg: dict, iterations: int, num_envs: int, gpu: int | None, marker: str = "train_done",
              ckpt_every=None, last_every=None, stall_s=None) -> int:
    sv = tcfg.get("supervisor", {})
    max_restarts, stall_s = sv.get("max_restarts", 30), stall_s or sv.get("stall_s", 900)
    keep_bak, min_free = sv.get("keep_backups", 3), sv.get("min_free_disk_gib", 15)
    log = Logger(run.logs / "supervisor.log")
    run.mk()
    stdout = run.logs / "train_stdout.log"
    restarts = rollbacks = 0
    last_bak_mtime = 0.0
    env = py_env({"CUDA_VISIBLE_DEVICES": str(gpu)} if gpu is not None else {})
    for k in ("PM_HOOK", "PM_HOOK_AT", "PM_PROFILE"):
        os.environ.pop(k, None)
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    signal.signal(signal.SIGINT, lambda *_: stop.update(flag=True))
    clear_fatal_error(run)
    log("supervisor start", run=str(run.train), iterations=iterations, num_envs=num_envs, gpu=gpu, config=tcfg["name"])
    # Last line of defence: the parent may have a different env than this tmux window.
    probe = run_gpu_probe(gpu=gpu)
    if not probe.get("ok"):
        err = "\n".join(gpu_probe_errors(probe))
        if probe.get("_stderr_tail"):
            err += "\nProbe stderr:\n" + str(probe["_stderr_tail"]).rstrip()
        return _record_fatal(run, log, _fatal_record("cuda", "GPU preflight failed; training was not launched", err,
                                                     GPU_FIX_ADVICE, stdout, DETERMINISTIC_FAILURE_RC))
    log("GPU preflight ok", torch=(probe.get("torch") or {}).get("version"), warp=(probe.get("warp") or {}).get("version"),
        device=(probe.get("torch") or {}).get("name"), cuda_visible=probe.get("cuda_visible_devices"))
    while restarts <= max_restarts and not stop["flag"]:
        _, it0 = tail_rows(run.train / "train_log.csv", 1)
        if it0 >= iterations and run.ckpt(iterations).exists():
            log("target iterations reached", it=it0)
            break
        free = shutil.disk_usage(str(run.train)).free / 2**30
        if free < min_free:
            log("ABORT: free disk below limit", free_gib=free, min_gib=min_free)
            return 3
        li = last_pt_iteration(run)
        if li is not None:
            trim_log_to_iteration(run, li, log)
        argv = train_argv(run, tcfg, iterations, num_envs, resume=True, ckpt_every=ckpt_every, last_every=last_every)
        with open(stdout, "a") as so:
            so.write(f"\n===== {now()} supervisor launch #{restarts} (log it {it0}, {'RESUME' if li is not None else 'FRESH'}) =====\n")
            so.flush()
            p = subprocess.Popen(argv, cwd=str(REPO), stdout=so, stderr=subprocess.STDOUT, start_new_session=True, env=dict(os.environ, **env))
            log("training launched", pid=p.pid, restart=restarts, resume_it=it0, mode="RESUME" if li is not None else "FRESH")
            reason, t_last, last_it = None, time.time(), it0
            while p.poll() is None:
                for _ in range(20):
                    time.sleep(1)
                    if stop["flag"] or p.poll() is not None:
                        break
                if stop["flag"]:
                    reason = "stop requested"
                    break
                rows, it = tail_rows(run.train / "train_log.csv", 100000)
                hist, rows = rows, rows[-12:]
                if it > last_it:
                    last_it, t_last = it, time.time()
                lp = run.train / "last.pt"
                if lp.exists() and lp.stat().st_mtime > last_bak_mtime + 1 and time.time() - lp.stat().st_mtime > 5:
                    last_bak_mtime = lp.stat().st_mtime
                    bak = run.train / f"last_bak_{it:06d}.pt"
                    shutil.copy2(lp, str(bak) + ".tmp")
                    os.replace(str(bak) + ".tmp", bak)
                    for old in sorted(run.train.glob("last_bak_*.pt"))[:-keep_bak]:
                        old.unlink()
                    log("backup", file=bak.name)
                an = anomaly(rows, it, hist)
                if an:
                    reason = "anomaly: " + an
                    break
                if time.time() - t_last > stall_s:
                    reason = f"stall: no progress for {stall_s}s"
                    break
            if reason == "stop requested":
                log("stop requested: terminating training (resume later with `./pm resume`)")
                kill_group(p)
                return 130
            if reason:
                log("TERMINATING training", reason=reason)
                kill_group(p)
                if reason.startswith("anomaly"):
                    baks = sorted(run.train.glob("last_bak_*.pt"))
                    rollbacks += 1
                    if rollbacks > 3 or not baks:
                        log("ABORT: anomaly persists / no backup", rollbacks=rollbacks)
                        return 4
                    use = baks[-2] if len(baks) >= 2 else baks[-1]
                    shutil.copy2(use, str(run.train / "last.pt") + ".tmp")
                    os.replace(str(run.train / "last.pt") + ".tmp", run.train / "last.pt")
                    trim_log_to_iteration(run, int(use.stem.split("_")[-1]), log)
                    log("ROLLBACK", to=use.name, rollbacks=rollbacks)
                restarts += 1
                continue
            rc = p.returncode
            log("training process exited", rc=rc)
            _, it1 = tail_rows(run.train / "train_log.csv", 1)
            if rc == 0 and it1 >= iterations:
                log("training complete", it=it1)
                break
            if rc != 0:
                excerpt = tail_text(stdout, lines=100)
                fatal = classify_deterministic(excerpt)
                if fatal:
                    return _record_fatal(run, log, _fatal_record(fatal["kind"], fatal["title"], excerpt, fatal["advice"], stdout, rc))
            restarts += 1
            time.sleep(30)
    else:
        if stop["flag"]:
            return 130
        log("ABORT: max restarts exceeded")
        return 5
    _, itf = tail_rows(run.train / "train_log.csv", 1)
    if itf >= iterations:
        run.mark(marker, now() + f" it {itf}\n")
        log("train_done marker written")
        return 0
    return 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dance", required=True); ap.add_argument("--run-id", required=True); ap.add_argument("--iterations", type=int, required=True)
    ap.add_argument("--num-envs", type=int, default=None); ap.add_argument("--gpu", type=int, default=None); ap.add_argument("--marker", default="train_done")
    ap.add_argument("--ckpt-every", type=int, default=None); ap.add_argument("--last-every", type=int, default=None)
    a = ap.parse_args()
    run = Dance(a.dance).run(a.run_id)
    m = run.manifest()
    tcfg = load_cfg("train", m["train_cfg_frozen"] if "train_cfg_frozen" in m else m["train_cfg"])
    sys.exit(supervise(run, tcfg, a.iterations, a.num_envs or tcfg["num_envs"], a.gpu, a.marker, a.ckpt_every, a.last_every))


if __name__ == "__main__":
    main()

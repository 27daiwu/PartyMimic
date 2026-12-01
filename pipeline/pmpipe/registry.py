"""Dance LIBRARY (V2.6; the V2.3 "model registry"): admitted deployment models that a fixed C++ template package can load at runtime.

  <library>/<name>/{policy.onnx, policy_params.txt, motion.bin, meta.json}      library = $PM_LIBRARY (alias $PM_REGISTRY) or <repo>/library  (git-ignored, independent of results/)
Every entry is a self-contained copy (sha256 in meta.json): it stays valid when results/<dance>/ is deleted.

`register` copies the exported final model of an admitted run (read-only source) and records its provenance + grade. `bundle` (package.py) builds a (multi-)dance package from
registered names: adding a dance to a package = registering its model + naming it in the bundle, never recompiling the C++ template."""
from __future__ import annotations

import math
import os
import re
import shutil
from pathlib import Path

from .core import REPO, RESULTS, Run, die, now, read_json, say, sha256, write_json

FILES = ("policy.onnx", "policy_params.txt", "motion.bin")
NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-]{0,40}")


LIBRARY_ENV = ("PM_LIBRARY", "PM_REGISTRY")   # PM_REGISTRY: compatibility alias


def registry_root() -> Path:
    for k in LIBRARY_ENV:
        if os.environ.get(k):
            return Path(os.environ[k])
    return REPO / "library"


library_root = registry_root


def ceil1(x: float) -> float:
    return math.ceil(x * 10 - 1e-9) / 10


def check_name(name: str) -> str:
    if not NAME_RE.fullmatch(name):
        die(f"model name '{name}' must match [A-Za-z0-9][A-Za-z0-9_-]{{0,40}} (it becomes the dance name in config.yaml and the directory assets/<name>/)")
    return name


def model_dir(name: str) -> Path:
    return registry_root() / check_name(name)


def load(name: str) -> dict:
    d = model_dir(name)
    m = read_json(d / "meta.json")
    if not m or not all((d / f).is_file() for f in FILES):
        die(f"no model '{name}' in the library {registry_root()} (register an admitted run first: ./partymimic.sh register <dance>[/<run>])")
    for f, h in (("policy.onnx", "onnx_sha256"), ("policy_params.txt", "params_sha256"), ("motion.bin", "motion_sha256")):
        if sha256(d / f) != m[h]:
            die(f"registry model '{name}': {f} differs from its meta.json sha256 (edited after registration): re-register it", 6)
    m["dir"] = str(d)
    return m


def list_models() -> list[dict]:
    """Rows of the library (cheap: reads meta.json only)."""
    out = []
    root = registry_root()
    if root.is_dir():
        for d in sorted(p for p in root.iterdir() if p.is_dir() and (p / "meta.json").exists()):
            m = read_json(d / "meta.json") or {}
            s2s = ((m.get("admission") or {}).get("sim2sim")) or {}
            size = sum(f.stat().st_size for f in d.iterdir() if f.is_file())
            out.append(dict(name=d.name, dance=m.get("dance"), run=m.get("run"), iteration=m.get("iteration"), grade=m.get("grade"), admitted=m.get("admitted"), window_s=m.get("window_s"),
                            dance_s=m.get("dance_s"), registered=m.get("registered"), size_mb=size / 1e6, sim2sim=("PASS" if s2s.get("passed") else ("FAIL" if s2s else "-")),
                            sim2sim_mean=s2s.get("mean"), reasons=m.get("grade_reasons") or []))
    return out


def migrate(src: Path, dst: Path | None = None, rename: dict | None = None) -> list[str]:
    """One-time helper: copy every entry of an old registry directory into the library (the source is never deleted). rename = {old name: new name}."""
    import shutil
    dst = dst or registry_root()
    done = []
    for d in sorted(p for p in Path(src).iterdir() if p.is_dir() and (p / "meta.json").exists()):
        nm = (rename or {}).get(d.name, d.name)
        t = dst / nm
        if t.exists():
            continue
        shutil.copytree(d, t)
        m = read_json(t / "meta.json")
        m["name"] = nm
        m["migrated_from"] = str(d)
        write_json(t / "meta.json", m)
        done.append(nm)
    return done


def default_name(run: Run) -> str:
    """Formal default run -> the dance name; any other run -> <dance>_<run id> (an experiment never takes the dance's plain name)."""
    return run.dance.name if run.id == "robust_d_v1" and not run.meta.get("clip") and not run.meta.get("init_from") else f"{run.dance.name}_{run.id}"[:41]


def register(run: Run, name: str | None = None, grade: str | None = None, grade_reasons=(), allow_unadmitted: bool = False, force: bool = False, log=None) -> dict:
    """Copy run's exported final model into the registry. Refuses a run that is not admitted unless allow_unadmitted (then recorded admitted=false)."""
    import numpy as np
    adm = run.admission()
    ok = adm.get("real_robot_admission") == "PASS"
    if not ok and not allow_unadmitted:
        die(f"run {run.dance.name}/{run.id}: admission is '{adm.get('real_robot_admission', 'none')}': only an admitted model can be registered (see {run.reports / 'SELECTION_REPORT.md'}); --allow-unadmitted records it as NOT admitted", 5)
    fin = adm.get("final")
    if not fin:
        die(f"run {run.dance.name}/{run.id}: no exported final model (run `./pm sim2sim {run.dance.name}`)", 5)
    A = Path(fin["assets"])
    for f in FILES:
        if not (A / f).is_file():
            die(f"{A / f} missing (re-run `./pm export {run.dance.name}`)", 5)
    if grade is None:
        from .package import grade_package
        from .core import load_cfg
        grade, grade_reasons = grade_package(run, load_cfg("deploy", "cpp_g1_v4"))
    nm = check_name(name or default_name(run))
    z = np.load(run.motion_npz, allow_pickle=True)
    frames, fps = int(len(z["joint_pos"])), float(z["fps"][0])
    new_hashes = {h: sha256(A / f) for f, h in (("policy.onnx", "onnx_sha256"), ("policy_params.txt", "params_sha256"), ("motion.bin", "motion_sha256"))}
    d = model_dir(nm)
    old = read_json(d / "meta.json") if d.exists() else None
    if old and not force:
        if all(old.get(k) == v for k, v in new_hashes.items()) and old.get("grade") == grade and old.get("admitted") == ok:
            (log or say)(f"[registry] '{nm}' already registered with identical files: unchanged")
            return load(nm)
        die(f"registry already holds a different model named '{nm}' (run {old.get('run')} it{old.get('iteration')}, grade {old.get('grade')}); give --name or --force", 6)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for f in FILES:
        shutil.copy2(A / f, d / f)
    meta = dict(name=nm, dance=run.dance.name, run=run.id, iteration=fin["iteration"], checkpoint=fin.get("checkpoint"), grade=grade, grade_reasons=list(grade_reasons), admitted=ok,
                frames=frames, fps=fps, dance_s=frames / fps, window_s=ceil1(frames / fps), clip=run.meta.get("clip"), registered=now(), source_assets=str(A), **new_hashes,
                admission=dict(real_robot_admission=adm.get("real_robot_admission"), sim2sim=adm.get("sim2sim"), onnx_parity=adm.get("onnx_parity"), eval_gate=adm.get("eval_gate"),
                               provenance=adm.get("provenance"), selection=adm.get("selection")))
    write_json(d / "meta.json", meta)
    (log or say)(f"[registry] registered '{nm}' <- {run.dance.name}/{run.id} it{fin['iteration']} ({grade}, admitted={ok}) -> {d}")
    return load(nm)

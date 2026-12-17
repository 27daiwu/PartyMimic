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

from .core import REPO, RESULTS, Dance, Run, die, now, read_json, say, sha256, write_json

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


def admission_problems(run: Run) -> list[str]:
    """Why this run is NOT eligible for the library (empty = eligible). The admission record is the single source of truth, but its
    recorded sub-gates must agree with a PASS and the exported final assets must still exist (never register/pack an unverified model)."""
    adm = run.admission() or {}
    bad = []
    if adm.get("real_robot_admission") != "PASS":
        bad.append(f"offline admission is '{adm.get('real_robot_admission', 'none')}'")
    for key, field, label in (("sim2sim", "passed", "Sim2Sim"), ("onnx_parity", "pass", "ONNX parity"), ("eval_gate", "passed", "evaluation gate")):
        rec = adm.get(key)
        if rec and not rec.get(field):
            bad.append(f"{label} FAIL")
    fin = adm.get("final") or {}
    if not fin:
        bad.append("no exported final model")
    else:
        A = Path(fin.get("assets") or "")
        miss = [f for f in FILES if not (A / f).is_file()]
        if miss:
            bad.append(f"final assets missing: {', '.join(miss)} ({A})")
    return bad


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


def try_register(run: Run, name: str | None = None, experimental: bool = False, dcfg: dict | None = None, log=None) -> tuple[dict | None, str | None]:
    """Register an admitted run automatically (training/evaluation/export/sim2sim chain). Never fatal: returns (meta, None) on success or
    (None, reason) when the run is not eligible or registration fails - the caller reports a warning and the workflow continues."""
    from .package import grade_package
    from .core import load_cfg
    try:
        bad = admission_problems(run)
        if bad:
            return None, "; ".join(bad)
        grade, why = grade_package(run, dcfg or load_cfg("deploy", "cpp_g1_v4"), force_experimental=experimental)
        return register(run, name=name, grade=grade, grade_reasons=why, force=True, log=log), None
    except SystemExit as e:
        return None, f"registration refused (exit {e.code})"
    except Exception as e:   # registration is a convenience, never a reason to lose a finished training run
        return None, f"{type(e).__name__}: {e}"


def _run_rank(run: Run, adm: dict) -> tuple:
    """Best eligible run first: a run whose admission PASSed, fewer experimental deviations, formal before experimental, then the latest."""
    from .package import grade_package
    from .core import load_cfg
    try:
        grade, why = grade_package(run, load_cfg("deploy", "cpp_g1_v4"))
    except Exception:
        grade, why = "experimental", ["grade unavailable"]
    it = (adm.get("final") or {}).get("iteration") or run.iteration()
    return (0 if grade == "formal" else 1, len(why), -int(it or 0), 0 if run.id == "robust_d_v1" and not run.meta.get("clip") and not run.meta.get("init_from") else 1, run.id)


def find_admitted_run(dance_name: str) -> Run | None:
    """The best run of a dance that passes the offline admission check (admission_problems is empty). None when there is none."""
    try:
        d = Dance(dance_name)
    except SystemExit:
        return None
    if not d.dir.exists():
        return None
    idx = d.index()
    cands = []
    for rid in idx.get("runs", {}):
        try:
            run = d.run(rid)
            if not admission_problems(run):
                cands.append(run)
        except SystemExit:
            continue
    return min(cands, key=lambda r: _run_rank(r, r.admission())) if cands else None


def run_status_table(dance_name: str) -> list[str]:
    """One line per run of a dance: run id + admission state (for the error message when nothing can be packed)."""
    out = []
    try:
        d = Dance(dance_name)
    except SystemExit:
        return out
    if not d.dir.exists():
        return out
    for rid in d.index().get("runs", {}):
        try:
            run = d.run(rid)
            adm = run.admission() or {}
            bad = admission_problems(run)
            out.append(f"  {rid}: admission {adm.get('real_robot_admission', 'none')}" + ("" if not bad else " (" + "; ".join(bad) + ")"))
        except SystemExit:
            continue
    return out


def resolve_model(name: str, auto_register: bool = True, allow_unadmitted: bool = False, log=None) -> dict:
    """Library entry for `name`. When it is not registered yet, the best ADMITTED run of that dance is registered on the fly
    (auto_register); an existing but UNADMITTED entry is replaced by such a run when one exists. An admitted entry is used as it is
    (it is a verified, self-contained copy). Without an admitted run the pack is refused: a model that has not passed the offline
    admission gates is never packaged."""
    d = model_dir(name)
    if (d / "meta.json").exists():
        m = load(name)   # raises its own clear error when files are missing / edited after registration
        if m.get("admitted") or allow_unadmitted:
            return m
        run = find_admitted_run(name) if auto_register else None
        if run is not None:
            (log or say)(f"[registry] '{name}' is an UNADMITTED entry: replacing it with admitted run {run.dance.name}/{run.id}")
            m = _register_or_die(run, name=name, force=True, log=log)
            if m.get("admitted"):
                return m
        die(f"library model '{name}' is not admitted: refusing to package it "
            f"({'no admitted run exists' if auto_register else 'register an admitted run first'})", 5)
    run = find_admitted_run(name) if (auto_register and not allow_unadmitted) else None
    if run is None:
        rows = run_status_table(name)
        if not rows:   # no run at all: the historical "no model in the library" error
            return load(name)
        die(f"no model '{name}' in the library {registry_root()} and no admitted run of dance '{name}' in {RESULTS}:\n"
            + "\n".join(rows) + f"\nonly an offline-admitted run (evaluation + ONNX parity + Sim2Sim PASS) can be packed: run `./partymimic.sh run {name}` first", 5)
    (log or say)(f"[registry] '{name}' is not registered yet: registering admitted run {run.dance.name}/{run.id} (it{(run.admission().get('final') or {}).get('iteration')})")
    m = _register_or_die(run, name=name, log=log)
    if not m.get("admitted"):
        die(f"library model '{name}' is not admitted: refusing to package it", 5)
    return m


def _register_or_die(run: Run, name: str | None = None, force: bool = False, log=None) -> dict:
    """register() with a readable error instead of a traceback (the library copy is the package's only model source)."""
    try:
        return register(run, name=name, force=force, log=log)
    except SystemExit:
        raise
    except Exception as e:
        die(f"registration of {run.dance.name}/{run.id} failed ({type(e).__name__}: {e}); the run stays in results/ and can be registered again later", 6)


def register_dance_run(run: Run, name: str | None = None, grade: str | None = None, grade_reasons=(), allow_unadmitted: bool = False, force: bool = False, log=None) -> dict:
    """CLI / auto-registration entry: grade the run, then copy it into the library. A grade passed explicitly is used as is (FORCE
    experimental); otherwise the grade is derived from the run (same rule as `pm package`)."""
    if grade is None:
        from .package import grade_package
        from .core import load_cfg
        grade, grade_reasons = grade_package(run, load_cfg("deploy", "cpp_g1_v4"))
    return register(run, name=name, grade=grade, grade_reasons=grade_reasons, allow_unadmitted=allow_unadmitted, force=force, log=log)


def default_name(run: Run) -> str:
    """Formal default run -> the dance name; any other run -> <dance>_<run id> (an experiment never takes the dance's plain name)."""
    return run.dance.name if run.id == "robust_d_v1" and not run.meta.get("clip") and not run.meta.get("init_from") else f"{run.dance.name}_{run.id}"[:41]


def register(run: Run, name: str | None = None, grade: str | None = None, grade_reasons=(), allow_unadmitted: bool = False, force: bool = False, log=None) -> dict:
    """Copy run's exported final model into the registry. Refuses a run that is not admitted unless allow_unadmitted (then recorded admitted=false)."""
    import numpy as np
    adm = run.admission()
    bad = admission_problems(run)
    ok = not bad
    if not ok and not allow_unadmitted:
        die(f"run {run.dance.name}/{run.id}: {': '.join(bad)}: only an admitted model can be registered (see {run.reports / 'SELECTION_REPORT.md'}); --allow-unadmitted records it as NOT admitted", 5)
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
    if old:
        if all(old.get(k) == v for k, v in new_hashes.items()) and old.get("grade") == grade and old.get("admitted") == ok:
            (log or say)(f"[registry] '{nm}' already registered with identical files: unchanged")
            if not (model_dir(nm) / "music.pcm").is_file():   # V2.14: an entry registered before the audio chain existed gets its music filled in (no re-registration, no retraining)
                au = _copy_audio(run, model_dir(nm), old, log or say)
                if au:
                    old["audio"] = au; write_json(model_dir(nm) / "meta.json", old)
                    (log or say)(f"[registry] music '{nm}': {au['kind']} plan, {au['seconds']:.2f} s -> {model_dir(nm) / 'music.pcm'}")
            return load(nm)
        if not force:
            die(f"registry already holds a different model named '{nm}' (run {old.get('run')} it{old.get('iteration')}, grade {old.get('grade')}); give --name or --force", 6)
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for f in FILES:
        shutil.copy2(A / f, d / f)
    meta = dict(name=nm, dance=run.dance.name, run=run.id, iteration=fin["iteration"], checkpoint=fin.get("checkpoint"), grade=grade, grade_reasons=list(grade_reasons), admitted=ok,
                frames=frames, fps=fps, dance_s=frames / fps, window_s=ceil1(frames / fps), clip=run.meta.get("clip"), registered=now(), source_assets=str(A), **new_hashes,
                admission=dict(real_robot_admission=adm.get("real_robot_admission"), sim2sim=adm.get("sim2sim"), onnx_parity=adm.get("onnx_parity"), eval_gate=adm.get("eval_gate"),
                               provenance=adm.get("provenance"), selection=adm.get("selection")))
    meta["audio"] = _copy_audio(run, d, meta, log or say)   # V2.14: the model's music (clip-cropped / time-stretched if the motion was) travels with the entry
    write_json(d / "meta.json", meta)
    (log or say)(f"[registry] registered '{nm}' <- {run.dance.name}/{run.id} it{fin['iteration']} ({grade}, admitted={ok}) -> {d}")
    if meta["audio"]:
        (log or say)(f"[registry] music '{nm}': {meta['audio']['kind']} plan, {meta['audio']['seconds']:.2f} s -> {d / 'music.pcm'}")
    return load(nm)


def backfill_audio(name: str, log=None) -> dict | None:
    """V2.14: give a model registered BEFORE the audio chain existed its music (and every later re-pack its plan), without touching the model, the run or training.
    Uses the run's motion when `results/` still has it; a historical entry whose run was deleted gets the identity plan over `meta.json.frames` (a full-dance / refined model keeps its own
    timeline, so that is exact). A CLIP entry (meta.clip) needs its clip npz - without it the timeline is unknown, so nothing is invented and the entry stays music-less."""
    from . import audio as AU
    log = log or say
    d = model_dir(name)
    mp = d / "meta.json"
    m = read_json(mp)
    if not m:
        return None
    if (d / "music.pcm").is_file():
        return m.get("audio")
    npz = _run_motion_npz(m)
    if npz is not None:
        au = _copy_audio(_ProxyRun(npz, m.get("dance") or name), d, m, log)
    elif m.get("clip"):
        log(f"[registry] WARNING: '{name}' is a clip model and its clip npz is gone: no music is invented (re-run the clip build or pass --music)")
        return None
    else:
        au = _audio_from_frames(d, m, log)
    if au:
        m["audio"] = au
        write_json(mp, m)
    return au


class _ProxyRun:
    """Minimal `Run`-like view for `_copy_audio` (no results/ run needed)."""

    def __init__(self, npz, dance):
        self.motion_npz = Path(npz)
        self.dance = type("D", (), {"name": dance})()


def _run_motion_npz(m: dict) -> Path | None:
    """The motion npz of a historical entry: a clip records its npz path, a normal run lives at results/<dance>/motions/<dance>/<dance>.npz (and, for experiments, the run's own name)."""
    from .core import RESULTS
    from . import audio as AU
    clip = m.get("clip") or {}
    for c in [clip.get("clip_npz"), m.get("motion_npz")]:
        if c and Path(str(c)).is_file():
            return Path(str(c))
    dance, run = m.get("dance") or m.get("name"), m.get("run") or ""
    cands = [RESULTS / str(dance) / "motions" / str(dance) / f"{dance}.npz"]
    if run:
        cands.append(RESULTS / str(dance) / "motions" / f"{dance}_{run}" / f"{dance}_{run}.npz")
    for c in cands:
        if c.is_file():
            try:
                import numpy as np
                if int(len(np.load(c, allow_pickle=True)["joint_pos"])) == int(m.get("frames", -1)):
                    return c
            except Exception:
                pass
    return None


def _audio_from_frames(d: Path, m: dict, log) -> dict | None:
    """Identity timeline (a full-dance / refined model never changed the timeline): copy the dance's own track at the entry's frame count."""
    from . import audio as AU
    frames = int(m.get("frames") or 0)
    if frames < 1:
        return None
    try:
        found = AU.find_sources(m.get("dance") or m.get("name"))
        if not found:
            return None
        plan = AU.plan_identity(frames, float(m.get("fps") or 50.0))
        for c in found:
            try:
                x, si = AU.read_pcm(c["path"])
            except AU.AudioError:
                continue
            if not AU.peak_ok(x):
                continue
            secs = len(x) / AU.RATE
            rec = dict(kind="identity", file="music.pcm", seconds=secs, samples=int(len(x)),
                       plan=plan, plan_sha256=AU.plan_fingerprint(plan), plan_summary=AU.summarize(plan), source=dict({k: v for k, v in si.items() if k != "path"}, kind=c["kind"], path=c["path"]),
                       motion_seconds=frames / float(m.get("fps") or 50.0), timing=AU.audio_timing(secs, frames / float(m.get("fps") or 50.0), m.get("window_s"), 0.0),
                       check=AU.verify(x, plan, exact=False), generated=now())
            AU.write_pcm(d / "music.pcm", x)          # written only once the record is complete
            rec["sha256"] = sha256(d / "music.pcm")
            return rec
        return None
    except Exception as e:
        log(f"[registry] WARNING: no music for '{m.get('name')}' ({type(e).__name__}: {e})")
        return None


def _copy_audio(run: "Run", d: Path, meta: dict, log) -> dict | None:
    """V2.14: render / copy the motion's timeline-aware audio into the library entry as `music.pcm` (the name `package.music_source` already looks for).
    Never fatal: a dance without audio stays a dance without music, exactly as before. No retraining is involved - only the shipped music changes."""
    from . import audio as AU
    try:
        info = AU.ensure_for_npz(run.motion_npz, dance=run.dance.name)
        if not info:
            return None
        src = Path(info["output"]["path"])
        if not src.is_file():
            return None
        shutil.copy2(src, d / "music.pcm")
        plan = info["plan"]
        return dict(kind=plan["kind"], file="music.pcm", seconds=info["output"]["seconds"], samples=info["output"]["samples"], sha256=sha256(d / "music.pcm"),
                    plan=plan, plan_sha256=info["plan_sha256"], plan_summary=info["plan_summary"], source=info.get("source"), motion_seconds=info["motion"]["seconds"],
                    timing=AU.audio_timing(info["output"]["seconds"], meta["dance_s"], meta["window_s"], 0.0), check=info.get("check"), generated=now())
    except Exception as e:   # audio is a nice-to-have: never let it block a registration
        log(f"[registry] WARNING: no music for '{meta['name']}' ({type(e).__name__}: {e})")
        return None

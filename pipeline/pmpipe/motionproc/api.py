"""motionproc.api - ``process(npz, out_dir, steps=("phase", "diag"), cfg=None)`` and the step plug-in registry.

Step registry: ``STEPS = {name: fn}`` with ``fn(motion, phases, cfg, ctx) -> (motion, info)``
  motion  current ``io.Motion`` (never mutate it in place: return a new one, e.g. ``motion.replace(...)``; record what you did in ``motion.meta['steps']`` / ``meta['params']``)
  phases  result of ``phase.label_motion`` for the CURRENT motion: dict(R=raw detector result, labels=per-frame arrays, flights=per-flight table, meta=sidecar meta, params)
  cfg     the full config dict (``cfg[<step name>]`` = that step's options)
  ctx     dict(name, out_dir, source=dict(path, sha256), orig_motion, orig_phases, results (infos of the steps run so far), log (callable), figs_dir)
  info    JSON-serialisable dict (goes to report.json under ``steps.<name>``; may carry ``verdict``/``accepted``/``warnings``)
Built-in steps: ``phase`` (labels + sidecar) and ``diag`` (dynamics diagnostics).  ``refine`` (A2, ``motionproc.refine``) and ``recon`` (R, ``motionproc.recon``) register themselves
on import with ``@register_step("refine")``; requesting them while the module is missing raises a clear error.

Execution: the steps run in the order given.  ``phase`` / ``diag`` on the ORIGINAL motion are the "before" analysis (``out/analysis/``); when a modifying step (any step other than
phase / diag) changed the motion, the result is saved as ``<name>_mp.npz`` (+ padded) with a fresh sidecar and, when ``phase`` / ``diag`` were requested, they are re-run on it ("after").
The source NPZ is only read.
"""
from __future__ import annotations

import importlib
import json
import time
from pathlib import Path

import numpy as np

from . import phase as PH
from .io import Motion, git_head, sha256_file

STEPS: dict = {}
ANALYSIS_STEPS = ("phase", "diag")
LAZY_MODULES = {"refine": "pmpipe.motionproc.refine", "recon": "pmpipe.motionproc.recon"}
DEFAULT_CFG = dict(phase={}, diag={"mode": "sg9"}, figs=True, padded=True, write_npz=None, name=None)


class StepError(RuntimeError):
    pass


def register_step(name: str, fn=None):
    """``register_step("refine", fn)`` or ``@register_step("refine")``.  Re-registering a name replaces it (module reloads)."""
    def deco(f):
        STEPS[name] = f
        return f
    return deco(fn) if fn is not None else deco


def _ensure_step(name: str):
    if name in STEPS:
        return
    mod = LAZY_MODULES.get(name)
    if mod:
        try:
            importlib.import_module(mod)
        except ModuleNotFoundError as e:
            if e.name == mod:
                raise StepError(f"step '{name}' is not available: module {mod} does not exist yet (it is provided by "
                                f"{'A2 (refine/guards)' if name == 'refine' else 'R (recon)'}; registered steps: {sorted(STEPS)})") from e
            raise
    if name not in STEPS:
        raise StepError(f"unknown step '{name}' (registered: {sorted(STEPS)}); a step module must call motionproc.api.register_step('{name}')")


def _merge(base: dict, over: dict | None) -> dict:
    out = json.loads(json.dumps(base))
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _params(cfg) -> PH.Params:
    p = PH.Params()
    for k, v in (cfg.get("phase") or {}).items():
        if not hasattr(p, k):
            raise StepError(f"unknown phase parameter {k!r}")
        setattr(p, k, type(getattr(p, k))(v))
    return p


# ------------------------------------------------------------------------------------------------------------------------------ built-in steps
def step_phase(motion, phases, cfg, ctx):
    """Phase labels (support / take-off / flight / landing) -> sidecar.  Never changes the motion."""
    fl = phases["flights"]
    info = dict(label_version=PH.LABEL_VERSION, params_digest=phases["meta"]["params_digest"], n_flights=len(fl),
                flights=[dict(id=f["id"], start=f["start"], end=f["end"], takeoff_start=f["takeoff_start"], landing_end=f["landing_end"], duration_s=f["duration_s"], cls=f["cls"]) for f in fl],
                frac={PH.PHASE_NAMES[c]: float((phases["labels"]["phase"] == c).mean()) for c in range(4)})
    return motion, info


def step_diag(motion, phases, cfg, ctx):
    """Read-only dynamics diagnostics (``dyn.diagnose``).  Never changes the motion."""
    from . import dyn
    t0 = time.time()
    d = dyn.to_jsonable(dyn.diagnose(motion, phases["labels"], cfg.get("diag"), flights_table=phases["flights"], stash=ctx.setdefault("stash", {})))
    d["seconds"] = round(time.time() - t0, 1)
    return motion, d


register_step("phase", step_phase)
register_step("diag", step_diag)


# ------------------------------------------------------------------------------------------------------------------------------ process
def _name_of(path: Path) -> str:
    s = path.stem
    return s[:-7] if s.endswith("_padded") else s


def process(npz, out_dir, steps=("phase", "diag"), cfg: dict | None = None, log=print) -> dict:
    """Run ``steps`` on ``npz`` and write everything under ``out_dir`` (created).  Returns the report dict (also written as report.json / report.md).
    Layout: report.json, report.md, figs/, analysis/ (before-analysis sidecars when the motion was modified), and for a modified motion <name>_mp.npz, <name>_mp_padded.npz,
    <name>_mp_padded/<name>_mp_padded.npz (training motion_dir) and the sidecars <name>_mp.phase.npz, <name>_mp_padded.phase.npz (``phase.sidecar_path`` rule).
    For an analysis-only run the sidecars are written as <name>.phase.npz (+ <name>_padded.phase.npz) so they can be copied next to the original clip."""
    cfg = _merge(DEFAULT_CFG, cfg); steps = tuple(steps); src = Path(npz); out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    for s in steps:
        _ensure_step(s)
    name = cfg.get("name") or _name_of(src); t_all = time.time()
    orig = Motion.load(src); orig.meta["label_version"] = PH.LABEL_VERSION
    params = _params(cfg)
    results: dict = {}; timings: dict = {}; warnings: list = []
    figs_dir = out / "figs"
    ctx = dict(name=name, out_dir=out, figs_dir=figs_dir, source=dict(path=str(src.resolve()), sha256=orig.meta["source_sha256"]), orig_motion=orig, orig_phases=None, results=results, log=log)

    def labels_for(m):
        t0 = time.time(); ph = PH.label_motion(m, params, name=name); timings["label_" + str(len(timings))] = round(time.time() - t0, 2); return ph
    cur = orig; phases = None; modified = False; before = {}
    modifying = [s for s in steps if s not in ANALYSIS_STEPS]
    want_phase, want_diag = "phase" in steps, "diag" in steps
    for s in steps:
        t0 = time.time()
        if phases is None:
            phases = labels_for(cur)
            if ctx["orig_phases"] is None:
                ctx["orig_phases"] = phases
        log(f"[motionproc] step {s} ...")
        if s in ANALYSIS_STEPS and modified:
            continue  # re-run on the final motion below
        new, info = STEPS[s](cur, phases, cfg, ctx)
        info = info or {}
        results[s] = info
        warnings += [w if s == "diag" else f"[{s}] {w}" for w in (info.get("warnings") or [])]
        if s in ANALYSIS_STEPS:
            if new is not cur:
                raise StepError(f"step '{s}' must not change the motion")
        else:
            if new is not cur:
                modified = True
                new.meta.setdefault("steps", []); new.meta["label_version"] = PH.LABEL_VERSION
                if not new.meta["steps"] or not str(new.meta["steps"][-1]).startswith(s):
                    new.meta["steps"].append(s)
                new.meta.setdefault("params", {}).setdefault(s, cfg.get(s, {}))
                cur = new; phases = None
        timings[s] = round(time.time() - t0, 2)
    before = dict(results) if modified else {}
    if modified:  # "before" analysis is what the analysis steps produced on the original; "after" = the same steps on the final motion
        results["before"] = {k: v for k, v in results.items() if k in ANALYSIS_STEPS}
        phases = labels_for(cur)
        warnings = [("[原始动作] " + w) for w in warnings if not w.startswith("[phase]")] if "diag" in results["before"] else warnings
        for s in steps:
            if s in ANALYSIS_STEPS:
                _, results[s] = STEPS[s](cur, phases, cfg, ctx)
                warnings += [("[处理后] " + w) for w in (results[s].get("warnings") or [])]
    if phases is None:
        phases = labels_for(cur)
    outputs = {}
    # ---- files
    write_npz = cfg["write_npz"] if cfg.get("write_npz") is not None else modified
    stem = f"{name}_mp" if write_npz else name
    if write_npz:
        sv = cur.save(out / f"{stem}.npz", padded=bool(cfg["padded"]), padded_layout="dir")
        outputs["npz"] = str(sv["npz"]); outputs["padded_npz"] = str(sv["padded_npz"]) if sv["padded_npz"] else None
        if True:
            w = PH.write_sidecars(cur, phases, sv["npz"], sv["padded_npz"])
            outputs["sidecar"] = str(w["sidecar"]); outputs["sidecar_padded"] = str(w.get("sidecar_padded")) if "sidecar_padded" in w else None
        if modified:
            outputs["modified_provenance"] = cur.provenance()
    else:
        w = PH.write_sidecars(cur, phases, out / f"{stem}.npz", out / f"{stem}_padded.npz" if cfg["padded"] else None)
        outputs["sidecar"] = str(w["sidecar"]); outputs["sidecar_padded"] = str(w["sidecar_padded"]) if "sidecar_padded" in w else None
    if modified:
        ad = out / "analysis"; ad.mkdir(exist_ok=True)
        ctx_ph = ctx["orig_phases"]
        PH.write_sidecar(ad / f"{name}.phase.npz", ctx_ph["labels"], ctx_ph["meta"]); outputs["sidecar_before"] = str(ad / f"{name}.phase.npz")
    from . import report as RP
    rep = RP.build_report(name=name, src=src, orig=orig, final=cur, modified=modified, phases=phases, orig_phases=ctx["orig_phases"], steps=steps, cfg=cfg, results=results,
                          warnings=warnings, outputs=outputs, timings=timings, total_s=round(time.time() - t_all, 1))
    if cfg.get("figs", True):
        figs = RP.write_figs(out / "figs", name, cur, phases, results.get("diag"), params, stash=ctx.get("stash"))
        rep["figs"] = figs
    RP.write_report(out, rep)
    log(f"[motionproc] done -> {out / 'report.md'}")
    return rep

"""python -m pmpipe.motionproc run --npz X.npz --out DIR [--steps phase,diag,refine,recon] [--recon-target keep_duration|keep_rise|g1_feasible] [--name N] [--cfg JSON] [--set a.b=v ...]

Independent of the results/ directory layout.  ``./pm motionproc <dance>`` (pipeline/pmpipe/cli.py::cmd_motionproc) is a thin wrapper around ``run_cli``."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _coerce(v: str):
    try:
        return json.loads(v)
    except ValueError:
        return v


def parse_set(items) -> dict:
    cfg: dict = {}
    for kv in items or []:
        if "=" not in kv:
            raise SystemExit(f"--set expects a.b=value, got {kv!r}")
        k, v = kv.split("=", 1); d = cfg
        parts = k.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = _coerce(v)
    return cfg


def build_cfg(cfg_file=None, sets=None, recon_target=None, no_padded=False, no_figs=False, name=None, write_npz=None) -> dict:
    from .api import _merge
    cfg: dict = {}
    if cfg_file:
        cfg = json.loads(Path(cfg_file).read_text())
    cfg = _merge(cfg, parse_set(sets))
    if recon_target:
        cfg = _merge(cfg, {"recon": {"target": recon_target}})
    if no_padded:
        cfg["padded"] = False
    if no_figs:
        cfg["figs"] = False
    if name:
        cfg["name"] = name
    if write_npz is not None:
        cfg["write_npz"] = write_npz
    return cfg


def run_cli(npz, out, steps="phase,diag", cfg=None, log=print) -> dict:
    from .api import process, StepError
    st = tuple(s.strip() for s in steps.split(",") if s.strip()) if isinstance(steps, str) else tuple(steps)
    if not st:
        raise SystemExit("motionproc: --steps is empty")
    try:
        return process(npz, out, st, cfg, log=log)
    except StepError as e:
        raise SystemExit(f"motionproc: {e}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m pmpipe.motionproc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="process one NPZ (phase labels / diagnostics / refine / recon); the source NPZ is never modified")
    r.add_argument("--npz", required=True, help="native 50 Hz NPZ (a *_padded.npz is stripped to its core automatically)")
    r.add_argument("--out", required=True, help="output directory (created)")
    r.add_argument("--steps", default="phase,diag", help="comma list, run in order: phase,diag,refine,recon (refine / recon are separate registered steps)")
    r.add_argument("--recon-target", default=None, choices=["keep_duration", "keep_rise", "g1_feasible"])
    r.add_argument("--name", default=None, help="output name (default = NPZ stem without _padded)")
    r.add_argument("--cfg", default=None, help="JSON config file"); r.add_argument("--set", nargs="*", default=None, help="override cfg: a.b=value (JSON values), e.g. phase.c_h=0.04 diag.mode=fd")
    r.add_argument("--no-padded", action="store_true"); r.add_argument("--no-figs", action="store_true")
    r.add_argument("--write-npz", action="store_true", help="also write <name>_mp.npz (+padded) for an analysis-only run (default: only when the motion was modified)")
    a = ap.parse_args(argv)
    cfg = build_cfg(a.cfg, a.set, a.recon_target, a.no_padded, a.no_figs, a.name, True if a.write_npz else None)
    rep = run_cli(a.npz, a.out, a.steps, cfg)
    print(f"[motionproc] {rep['name']}: flights {[(f['window'][0], f['window'][1]) for f in rep['summary']['flights']]}, warnings {len(rep['warnings'])}; report {Path(a.out) / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""`python -m pmpipe.evalpa onnx ...`: phase-aware Sim2Sim (CPU MuJoCo, deployment control chain) of ONE exported policy against a padded reference + phase sidecar, no Run / results layout needed.
Reuses the unified-validation worker (pmpipe.unieval_worker) with the  `rel` job option; output = evalpa.json / evalpa.md (+ runs.json)."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run_onnx(a, out: Path):
    from . import unieval as U
    from .core import PY, load_cfg, py_env
    from .evalpa import find_sidecar, render_md
    cfg = load_cfg("eval", a.config)
    sc = Path(a.sidecar) if a.sidecar else find_sidecar(a.padded)
    if sc is None:
        sys.exit(f"no phase sidecar for {a.padded}: pass --sidecar")
    cs = U.expand_conditions(cfg, a.conds)
    jobs = U.make_jobs(cfg, cs, a.onnx, a.params, a.padded, a.n_ref, a.n_real, rel=dict(sidecar=str(sc)), policy=None if a.policy == "onnx" else a.policy)
    jf, rf = out / "jobs.json", out / "runs.json"
    jf.write_text(json.dumps(jobs, default=float))
    r = subprocess.run([PY, str(REPO / "pipeline/pmpipe/unieval_worker.py"), "--jobs", str(jf), "--out", str(rf), "--procs", str(a.procs)],
                       env={**__import__("os").environ, **py_env({"PYTHONPATH": f"{REPO / 'pipeline'}:{REPO / 'src'}"})}, capture_output=True, text=True)
    (out / "worker.log").write_text(r.stdout + r.stderr[-4000:])
    if r.returncode or not rf.exists():
        sys.exit(f"worker failed rc={r.returncode}, see {out / 'worker.log'}")
    runs = json.loads(rf.read_text()); jf.unlink(missing_ok=True)
    A = U.aggregate(runs, cs)
    pa = {c: x["phase_aware"] for c, x in A["by_condition"].items() if x.get("phase_aware")}
    res = dict(onnx=str(a.onnx), padded=str(a.padded), sidecar=str(sc), config=cfg["name"], phase_aware=dict(per_cond=pa), by_condition={c: {k: v for k, v in x.items() if k != "phase_aware"} for c, x in A["by_condition"].items()}, runs=runs)
    (out / "evalpa.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "evalpa.md").write_text(render_md(f"EVALPA Sim2Sim {Path(a.onnx).parent.name}", pa))
    print(render_md("EVALPA Sim2Sim", pa))

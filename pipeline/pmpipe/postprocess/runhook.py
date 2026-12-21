"""postprocess.runhook - bind a post-processed reference to a training run (the only coupling of the module with `pm run` / ./partymimic.sh).

`--postprocess` never reuses the formal run name: the run id defaults to `exp_pp<tag>` and the run carries meta `motion_dir` / `motion_npz` (the post-processed padded / unpadded clip) plus
meta `postprocess` (profile, steps, status, source / output sha256).  Everything downstream (supervisor `--motion_dir`, evaluator, Sim2Sim, package) already follows `Run.meta["motion_dir"]`;
`package.grade_package` grades such a run EXPERIMENTAL.  The source clip of the dance (`results/<d>/motions/<d>/<d>.npz`) is never touched.
"""
from __future__ import annotations

import json

from ..core import Dance, die, now
from . import api as PA, config as C


def run_id_for(plan: C.Plan, explicit: str | None = None) -> str:
    return explicit or f"exp_{C.run_suffix(plan)}"


def attach(d: Dance, rid: str, train_cfg: str, plan: C.Plan, log=print, force=False) -> dict:
    """create (or verify) run `rid` of dance `d` on the post-processed motion; idempotent."""
    if not d.npz.exists():
        die(f"{d.npz} missing: import / prepare the dance first")
    r = PA.run(d.npz, d.name, plan, force=force, log=log)
    P = r["paths"]; sha_out = json.loads(str(__import__("numpy").load(P["npz"], allow_pickle=True)["postprocess_info"]))
    meta_pp = dict(profile=plan.profile, tag=plan.tag, steps=list(plan.steps), status=plan.status, experimental_reasons=plan.experimental_reasons, source=str(d.npz), source_sha256=sha_out.get("source_sha256"),
                   motion_dir=str(P["padded_dir"]), motion_npz=str(P["npz"]), report_dir=str(P["report_dir"]), version=C.VERSION)
    idx = d.index(); dflt = idx.get("default_run")
    if rid in idx["runs"]:
        cur = idx["runs"][rid]
        if cur.get("motion_dir") != str(P["padded_dir"]):
            die(f"run '{rid}' of '{d.name}' already exists on another reference ({cur.get('motion_dir') or 'the original motion'}); choose a new --run-id")
        cur["postprocess"] = meta_pp
    else:
        idx["runs"][rid] = {"layout": "nested", "train_cfg": train_cfg, "created": now(), "motion_dir": str(P["padded_dir"]), "motion_npz": str(P["npz"]), "postprocess": meta_pp}
        idx["default_run"] = dflt if dflt else rid
    d.save_index(idx)
    log(f"[postprocess] run '{rid}' trains on the post-processed reference {P['padded_npz']}  (EXPERIMENTAL run: not a formal package)")
    return meta_pp

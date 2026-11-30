"""V1.9 B1 - launch independent 2000-iteration short runs for refprep ablations (same init / recipe / seed policy as V1.3 `abtrain`).

One run per variant under results/<dance>/runs/<run-id>/ (nested layout); run.meta.motion_dir points to the variant's padded directory (supervisor passes it to
`partymimic.train --motion_dir`).  The start checkpoint is the EXACT init.pt of the baseline run (sha256 verified).  The recipe is the baseline run's FROZEN train config
(`robust_d_v1`, unchanged; only `seed` may differ, it is a NON_RECIPE key).  GPU training is serialised with `flock /tmp/pm_gpu.lock` (GPU shared with another researcher).
Nothing is started at import; `launch()` creates the runs and a tmux window that trains them one after another.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import yaml

from ..core import PY, REPO, Dance, Run, load_cfg, now, sha256, snapshot_cfgs, tmux_window, write_json

GPU_LOCK = "/tmp/pm_gpu.lock"
BASE_RUN = "robust_d_v1"


def make_run(dance: Dance, rid: str, motion_dir: Path, seed: int = 0, base_run: str = BASE_RUN, note: str = "", iters: int = 2000) -> Run:
    base = dance.run(base_run)
    frozen = base.pm / "config_snapshot" / "train__robust_d_v1.yaml"
    import fcntl
    with open("/tmp/pm_index_shuo.lock", "w") as lk:  # index.json is shared with other researchers: re-read under a lock, change ONLY our run entry, force default_run back to the baseline
        fcntl.flock(lk, fcntl.LOCK_EX)
        idx = dance.index()
        idx["runs"].setdefault(rid, {"layout": "nested", "train_cfg": "robust_d_v1", "created": now(), "motion_dir": str(motion_dir), "experiment": "V1.9 B1 refprep ablation", "note": note})
        idx["default_run"] = base_run
        dance.save_index(idx)
    run = Run(dance, rid, idx["runs"][rid]); run.mk()
    ecfg = load_cfg("eval", "balance_first_v1"); dcfg = load_cfg("deploy", "cpp_g1_v1")
    tcfg = load_cfg("train", "robust_d_v1")
    snap = snapshot_cfgs(run, {"train": tcfg, "eval": ecfg, "deploy": dcfg})
    tfrozen = snap["train"]["frozen_copy"]
    if sha256(frozen) != sha256(tfrozen):
        raise RuntimeError(f"train config differs from the baseline run's frozen copy: {frozen} vs {tfrozen} (recipe must not change)")
    if seed != 0:  # only the seed differs: write a run-local copy
        y = yaml.safe_load(Path(tfrozen).read_text()); y["seed"] = seed
        p = run.pm / "config_snapshot" / f"train__robust_d_v1_seed{seed}.yaml"; p.write_text(yaml.safe_dump(y, sort_keys=False, allow_unicode=True)); tfrozen = str(p)
    write_json(run.pm / "manifest.json", dict(config_snapshot=snap, train_cfg=tcfg["name"], train_cfg_frozen=tfrozen, eval_cfg_frozen=snap["eval"]["frozen_copy"], deploy_cfg_frozen=snap["deploy"]["frozen_copy"],
                                               dance=dance.name, run=rid, iterations=iters, motion_dir=str(motion_dir), seed=seed, experiment="V1.9 B1 refprep short run", updated=now()))
    if not run.init_pt.exists() or sha256(run.init_pt) != sha256(base.init_pt):
        shutil.copy2(base.init_pt, run.init_pt)
    assert sha256(run.init_pt) == sha256(base.init_pt), "init checkpoint differs from the baseline's"
    return run


def launch(dance: Dance, specs: list[dict], iters: int = 2000, window: str = "train", session: str | None = None, log=print) -> dict:
    """specs: [{rid, motion_dir, seed, note}].  Runs them sequentially in one tmux window, each under the GPU flock."""
    runs = {s["rid"]: make_run(dance, s["rid"], Path(s["motion_dir"]), s.get("seed", 0), note=s.get("note", ""), iters=iters) for s in specs}
    sess = session or f"pm-{dance.name}-v19ref"; env = f"export PYTHONPATH={REPO / 'pipeline'}:{REPO / 'src'}"
    cmds = " ; ".join(f"flock {GPU_LOCK} {PY} -u -m pmpipe.supervisor --dance {dance.name} --run-id {rid} --iterations {iters} --ckpt-every 500 --last-every 500 2>&1 | tee -a {r.logs}/supervisor.stdout" for rid, r in runs.items())
    res = tmux_window(sess, window, f"{env}; {cmds}")
    return dict(session=sess, window=window, result=res, runs={k: str(v.train) for k, v in runs.items()})


def main():
    """python -m pmpipe.refprep.abrun --dance D --run-id R --motion-dir DIR [--seed 0] [--iters 2000] [--launch]
    creates the run (same init / frozen recipe as the baseline run, motion_dir = DIR) and, with --launch, trains it in tmux under the GPU flock (--window name)."""
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--dance", required=True); ap.add_argument("--run-id", required=True); ap.add_argument("--motion-dir", required=True)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--iters", type=int, default=2000); ap.add_argument("--launch", action="store_true"); ap.add_argument("--window", default="train")
    a = ap.parse_args(); d = Dance(a.dance)
    if a.launch:
        print(launch(d, [dict(rid=a.run_id, motion_dir=a.motion_dir, seed=a.seed)], iters=a.iters, window=a.window))
    else:
        r = make_run(d, a.run_id, Path(a.motion_dir), a.seed, iters=a.iters); print("created", r.root)


if __name__ == "__main__":
    main()

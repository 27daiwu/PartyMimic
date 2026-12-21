"""PartyMimic  one-click pipeline (`./partymimic.sh`): native Video2Robot NPZ -> C++ deployment package.

A thin orchestrator over the existing `./pm` commands (no new algorithm, no change of training recipe / control law / protections / remote-control operation):

  import   native NPZ detection (raw / crop / padded, no re-crop / resample / re-pad) + kinematic QA            (pmpipe.native, `pm prepare`)
  train    robust_d_v1: adaptive short-run gate (graded survival + error trend) -> full training -> periodic evaluation                      (`pm run --stop-after eval`)
  select   hard re-evaluation + balance-first checkpoint selection                                              (`pm eval --select`)
  export   ONNX + PyTorch parity + deploy assets                                                                  (`pm export`)
  sim2sim  deployment-chain Sim2Sim (15 conditions x 24 initial states) -> offline admission                      (`pm sim2sim`)
  package  C++ deployment zip; FORMAL only for the validated default recipe, otherwise EXPERIMENTAL              (`pm package`)
  report   training analysis + quality report                                                                     (`pm analyze`, `pm quality`)

Never connects to a robot. All products live in results/<name>/ (git-ignored).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .core import REPO, RESULTS, Dance, Logger, die, load_cfg, now, read_json, say, shell_quote, tmux_has, tmux_window, tmux_windows, write_json
from .package import FORMAL_DEPLOY_CFG, FORMAL_TRAIN_CFG
from .postprocess import config as PPC  # light module (no heavy imports)

STAGES = ["import", "train", "select", "export", "sim2sim", "package", "report"]
PM = str(REPO / "pm")
PM_ENV = f"export PYTHONPATH={REPO / 'pipeline'}:{REPO / 'src'}" + "".join(f" {k}={shell_quote(os.environ[k])}" for k in ("PM_RESULTS", "PM_DATASETS") if k in os.environ)


# ----------------------------------------------------------------------------------------------------------------------------- helpers
def stage_list(a) -> list[str]:
    if a.only:
        return [a.only]
    if a.stages:
        want = [s.strip() for s in a.stages.split(",") if s.strip()]
        bad = [s for s in want if s not in STAGES]
        if bad:
            die(f"unknown stage(s) {bad}; stages: {', '.join(STAGES)}")
        return [s for s in STAGES if s in want]
    i, j = STAGES.index(a.from_stage or STAGES[0]), STAGES.index(a.to_stage or STAGES[-1])
    if i > j:
        die(f"--from {a.from_stage} comes after --to {a.to_stage}")
    return STAGES[i:j + 1]


def resolve_run_id(a, tcfg: dict) -> tuple[str, bool]:
    """(run id, deviates). A run that deviates from the validated default recipe never takes the default run's name, so a formal run of the same dance is never polluted."""
    iters = a.iters or tcfg["iterations"]
    pp = PPC.plan_from_args(a)  # opt-in post-processed reference => EXPERIMENTAL run with its own name
    dev = bool(pp is not None or a.smoke or a.init_from or a.no_gate or getattr(a, "allow_qa_fail", False) or tcfg["name"] != FORMAL_TRAIN_CFG or iters != tcfg["iterations"] or a.num_envs and a.num_envs != tcfg["num_envs"])
    if a.run_id:
        return a.run_id, dev
    if a.smoke:
        return "smoke", True
    if not dev:
        return tcfg["name"], False
    if pp is not None and not (a.smoke or a.init_from or a.no_gate or tcfg["name"] != FORMAL_TRAIN_CFG or iters != tcfg["iterations"] or a.num_envs and a.num_envs != tcfg["num_envs"]):
        return f"exp_{PPC.run_suffix(pp)}", True
    parts = ["exp"] + ([PPC.run_suffix(pp)] if pp is not None else []) + ([] if tcfg["name"] == FORMAL_TRAIN_CFG else [tcfg["name"]]) + ([f"i{iters}"] if iters != tcfg["iterations"] else []) + (["init"] if a.init_from else []) + (["nogate"] if a.no_gate else []) + (["qa"] if getattr(a, "allow_qa_fail", False) else []) + ([f"e{a.num_envs}"] if a.num_envs and a.num_envs != tcfg["num_envs"] else [])
    return "_".join(parts), True


def resolve_init(spec: str) -> Path:
    """`--init-from`: a .pt file, or <dance>/<run>@<iteration> (weights checkpoint of an earlier run under results/)."""
    p = Path(spec).expanduser()
    if p.is_file():
        return p
    if "@" in spec and "/" in spec:
        head, it = spec.rsplit("@", 1)
        dance, run = head.split("/", 1)
        q = Dance(dance).run(run).ckpt(int(it))
        if q.exists():
            return q
    die(f"--init-from: '{spec}' is neither a checkpoint file nor <dance>/<run>@<iteration> of an existing run")


def seed_init(d: Dance, rid: str, tcfg: dict, init_from: str):
    """Create the run and pre-seed its init.pt with a reused model (train picks init.pt up as is; widened-xi checkpoints of robust_d_v1 runs are compatible)."""
    src = resolve_init(init_from)
    run = d.run(rid, train_cfg=tcfg["name"], create=True)
    run.mk()
    idx = d.index()
    idx["runs"][rid]["init_from"] = str(src)
    idx["runs"][rid]["init_from_sha256"] = __import__("hashlib").sha256(src.read_bytes()).hexdigest()
    d.save_index(idx)
    if run.init_pt.exists():
        say(f"[partymimic] run '{rid}' already has an init checkpoint: --init-from ignored (run continues)")
        return
    run.init_pt.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, run.init_pt)
    say(f"[partymimic] warm start: {src} -> {run.init_pt}  (run '{rid}' will be EXPERIMENTAL)")


def call_pm(log: Logger, *args) -> int:
    cmd = [PM, *map(str, args)]
    log("$ " + " ".join(cmd))
    return subprocess.call(cmd, cwd=str(REPO))


def need(log, rc: int, what: str, ok=(0,)):
    if rc not in ok:
        die(f"stage '{what}' failed (rc={rc}); fix and re-run the same command: finished stages are not repeated", rc or 1)


class State:
    """results/<name>/pm/oneclick.json: what each stage did last (status display only; every stage is idempotent by itself)."""

    def __init__(self, d: Dance, rid: str):
        self.p = d.pm / f"oneclick_{rid}.json"
        self.d = read_json(self.p, {}) or {}

    def set(self, stage: str, **kw):
        self.d[stage] = dict(kw, time=now())
        write_json(self.p, self.d)


# ----------------------------------------------------------------------------------------------------------------------------- stages
def preflight_resources(a, d: Dance, rid: str, tcfg: dict, stages: list[str]) -> None:
    """Fail fast when the default G1 resources are absent, before import/detach and before training."""
    if not any(s in stages for s in ("train", "select", "export", "sim2sim")):
        return
    from .preflight import needs_g1_checkpoint, require_g1
    existing = d.run(rid) if rid in d.index()["runs"] else None
    target = a.iters or (100 if a.smoke else tcfg["iterations"])
    need_ckpt = "train" in stages and not a.init_from and needs_g1_checkpoint(existing, target)
    require_g1(checkpoint=need_ckpt, context=f"pipeline {d.name}/{rid}")


def run_stages(a):
    d = Dance(a.name)
    tcfg = load_cfg("train", a.train_cfg)
    rid, dev = resolve_run_id(a, tcfg)
    stages = stage_list(a)
    preflight_resources(a, d, rid, tcfg, stages)
    log = Logger(d.dir / "logs" / "oneclick.log")
    st = State(d, rid)
    log(f"=== partymimic one-click: dance={d.name} run={rid} stages={','.join(stages)} deviates_from_default={dev} ===")
    common = ["--run-id", rid]
    if "import" in stages:
        from .native import import_native
        meta = import_native(d, a.input, use=a.use, force=a.force_import, allow_long=getattr(a, "allow_qa_fail", False))
        say(f"[partymimic] import: {meta['source']} ({meta.get('variant')}), QA {meta['qa_verdict']}; " + "; ".join(meta.get("steps") or []))
        st.set("import", variant=meta.get("variant"), qa=meta["qa_verdict"], steps=meta.get("steps"), npz_sha256=meta.get("npz_sha256"))
    elif not (d.npz.exists() and d.padded_npz.exists()):
        die(f"dance '{d.name}' has no imported motion files yet: run the 'import' stage first (input needed)")
    pp = PPC.plan_from_args(a)
    if pp is not None and "train" in stages:  # create the post-processed reference + bind the run to it (before the run exists; the original motion files are untouched)
        from .postprocess import runhook
        runhook.attach(d, rid, tcfg["name"], pp, log=lambda *x: say(*x))
    if a.init_from and ("train" in stages):
        seed_init(d, rid, tcfg, a.init_from)
    if a.resume and not (d.index()["runs"].get(rid)):
        die(f"--resume: run '{rid}' of '{d.name}' does not exist")
    tr = [*common, "--train-cfg", tcfg["name"], "--deploy-cfg", FORMAL_DEPLOY_CFG]
    if getattr(a, "eval_cfg", None):
        tr += ["--eval-cfg", a.eval_cfg]
    if "train" in stages:
        pre_run = d.run(rid) if rid in d.index().get("runs", {}) else None
        st.set("train", status="RUNNING", iterations=pre_run.iteration() if pre_run is not None else 0, gate="PENDING")
        args = ["run", d.name, *tr, "--foreground", "--stop-after", "eval", "--no-package"]
        if getattr(a, "allow_qa_fail", False):
            args.append("--allow-qa-fail")
        for flag, v in (("--iters", a.iters), ("--gpu", a.gpu if a.gpu != "auto" else None), ("--num-envs", a.num_envs)):
            if v is not None:
                args += [flag, v]
        args += (["--smoke"] if a.smoke else []) + (["--allow-concurrent"] if a.allow_concurrent else []) + (["--no-gate"] if a.no_gate else [])
        rc = call_pm(log, *args)
        run = d.run(rid)
        if rc == 9:
            st.set("train", status="STOPPED_GATE_FAIL", iterations=run.iteration(), gate="FAIL", gate_pass=False, train_done=run.done("train_done"), returncode=rc)
            die(f"the adaptive short-run gate FAILED (see {run.reports / 'SHORT_RUN_GATE.md'}): training was stopped on purpose. Hard / long motions may need more than 2000 iterations to survive the nominal case;"
                f" to train anyway re-run with --no-gate (the package is then EXPERIMENTAL: gate not passed)", 9)
        if rc:
            gate = "PASS" if run.done("gate_pass") else ("FAIL" if run.done("gate_fail") else "PENDING")
            st.set("train", status="FAILED", iterations=run.iteration(), gate=gate, gate_pass=run.done("gate_pass"), train_done=run.done("train_done"), returncode=rc)
        from .preflight import DETERMINISTIC_FAILURE_RC, fatal_error_text, read_fatal_error
        fatal = read_fatal_error(run)
        if fatal:
            log(fatal_error_text(fatal))
            die(fatal_error_text(fatal), DETERMINISTIC_FAILURE_RC)
        need(log, rc, "train")
        gate = "PASS" if run.done("gate_pass") else ("FAIL" if run.done("gate_fail") else "PENDING")
        st.set("train", status="COMPLETED", iterations=run.iteration(), gate=gate, gate_pass=run.done("gate_pass"), train_done=run.done("train_done"), returncode=0)
        from .core import tmux_kill_window
        for w in ("eval", "tensorboard", "monitor", "train", "pipeline"):  # training + periodic evaluation are finished: free the idle tmux windows
            if run.session and w in tmux_windows(run.session):
                tmux_kill_window(run.session, w)
    if "select" in stages:
        need(log, call_pm(log, "eval", d.name, *common, "--select"), "select")
        sel = read_json(d.run(rid).final / "final_selection.json", {})
        st.set("select", primary=sel.get("primary"), order=sel.get("order"))
    if "export" in stages:
        need(log, call_pm(log, "export", d.name, *common, "--deploy-cfg", FORMAL_DEPLOY_CFG), "export")
        st.set("export", ok=True)
    adm_ok = None
    if "sim2sim" in stages:
        rc = call_pm(log, "sim2sim", d.name, *common, "--deploy-cfg", FORMAL_DEPLOY_CFG, "--procs", a.procs)
        adm = d.run(rid).admission()
        adm_ok = adm.get("real_robot_admission") == "PASS"
        st.set("sim2sim", admission=adm.get("real_robot_admission"), final=(adm.get("final") or {}).get("iteration"))
        if rc not in (0, 1):
            die(f"stage 'sim2sim' failed (rc={rc})", rc)
        if adm_ok or a.allow_unadmitted:   # an admitted run is registered into the dance library right away (training and packaging are decoupled: `--to sim2sim` still leaves a library entry)
            if adm_ok:
                from . import registry as REG
                meta, why = REG.try_register(d.run(rid), experimental=a.experimental, log=log)
                if meta:
                    say(f"[partymimic] registered in the dance library as '{meta['name']}': ./partymimic.sh list   (pack: ./partymimic.sh pack " + d.name + ")")
                    st.set("register", ok=True, name=meta["name"])
                else:
                    say(f"[partymimic] WARNING: library registration failed ({why}); `./partymimic.sh register {d.name}` can be repeated")
            else:   # unadmitted: only the explicit --allow-unadmitted records it (as NOT admitted)
                rr = call_pm(log, "register", d.name, *common, *(["--experimental"] if a.experimental else []), "--allow-unadmitted", "--force")
                if rr == 0:
                    st.set("register", ok=True, admitted=False)
                else:
                    say("[partymimic] WARNING: library registration failed (see the log above)")
        if not adm_ok:
            say(f"[partymimic] offline admission is {adm.get('real_robot_admission')}: no formal or experimental package unless --allow-unadmitted (UNADMITTED, inspection only). See {d.run(rid).reports / 'SELECTION_REPORT.md'}")
            if not a.allow_unadmitted and "package" in stages:
                stages = [s for s in stages if s != "package"]
    if "package" in stages:
        args = ["package", d.name, *common, "--deploy-cfg", FORMAL_DEPLOY_CFG]
        args += (["--experimental"] if (a.experimental or a.allow_unadmitted) else []) + (["--allow-unadmitted"] if a.allow_unadmitted else [])
        need(log, call_pm(log, *args), "package")
        dep = read_json(d.run(rid).deploy / "latest.json", {})
        st.set("package", zip=dep.get("zip"), grade=(dep.get("info") or {}).get("package_grade"), sha256=dep.get("sha256"))
    if "report" in stages:
        need(log, call_pm(log, "analyze", d.name, *common), "report")
        if a.quality:   # the closed-loop quality report overlaps `validate` (same CPU rollouts, more files): opt-in
            rc = call_pm(log, "quality", d.name, *common, *(["--no-video"] if a.no_video else []))
            if rc:
                say("[partymimic] WARNING: quality report failed (admission / package are unaffected)")
        if not a.no_validate:   # report-only unified independent validation (CPU); a failure only warns, admission / package are unaffected
            rc = call_pm(log, "validate", d.name, *common, "--procs", a.procs)
            if rc:
                say("[partymimic] WARNING: unified validation failed (admission / package are unaffected)")
        st.set("report", ok=True)
    print(summary(d, rid))


def summary(d: Dance, rid: str) -> str:
    if rid not in d.index()["runs"]:
        m = read_json(d.metrics / "prepare.json", {})
        return f"==== partymimic: {d.name} ====\ninput     : {m.get('source')}  [{m.get('variant', m.get('origin', 'pkl'))}]  QA {m.get('qa_verdict')}\n            {'; '.join(m.get('steps') or [])}\nno run '{rid}' yet"
    run = d.run(rid)
    adm = run.admission()
    m = read_json(d.metrics / "prepare.json", {})
    dep = read_json(run.deploy / "latest.json", {})
    info = dep.get("info") or {}
    gate = "PASS" if run.done("gate_pass") else ("FAIL" if run.done("gate_fail") else ("PENDING" if run.manifest() else "-"))
    L = [f"==== partymimic: {d.name} / {rid} ====",
         f"input     : {m.get('source')}  [{m.get('variant', m.get('origin', 'pkl'))}{', cropped' if m.get('cropped') else ''}]  QA {m.get('qa_verdict')}",
         f"            {'; '.join(m.get('steps') or [])}",
         f"training  : it {run.iteration()}  gate {gate}  train_cfg {run.manifest().get('train_cfg')}"]
    if gate == "PENDING" and run.done("gate_stage_done"):
        L.append("pipeline  : gate verdict not recorded after the stage checkpoint (interrupted); re-run the SAME command to decide from existing checkpoints, without retraining them")
    elif gate == "FAIL":
        L.append(f"pipeline  : normal adaptive-gate elimination; select/export/Sim2Sim/package are intentionally skipped (see {run.reports / 'SHORT_RUN_GATE.md'})")
    if adm:
        L.append(f"selection : final it{(adm.get('final') or {}).get('iteration')}   admission(offline): {adm.get('real_robot_admission')}   Sim2Sim {'PASS' if (adm.get('sim2sim') or {}).get('passed') else 'FAIL/none'}")
    if run.meta.get("postprocess"):
        L.append(f"reference : POST-PROCESSED ({run.meta['postprocess'].get('profile')}: {'+'.join(run.meta['postprocess'].get('steps') or [])}; {str(run.meta['postprocess'].get('status')).upper()}) -> EXPERIMENTAL run; no training-benefit claim")
    if dep:
        g = (info.get("package_grade") or "?").upper()
        L.append(f"package   : [{g}] {dep.get('zip')}\n            sha256 {dep.get('sha256')}  selfcheck={dep.get('selfcheck')}" + (f"\n            experimental because: {'; '.join(info.get('grade_reasons') or [])}" if g == "EXPERIMENTAL" else ""))
    else:
        L.append("package   : -")
    L.append("note      : offline result only (Sim2Sim / selfcheck); no real-robot conclusion. The pipeline never connects to the robot.")
    return "\n".join(L)


# ----------------------------------------------------------------------------------------------------------------------------- commands
def cmd_run(a):
    from .native import discover
    sel = discover(a.input, a.name, a.use)
    a.name = sel["name"]
    d = Dance(a.name)  # validates the name
    tcfg = load_cfg("train", a.train_cfg)
    rid, dev = resolve_run_id(a, tcfg)
    stages = stage_list(a)
    preflight_resources(a, d, rid, tcfg, stages)
    if a.foreground or "train" not in stages and set(stages) <= {"import", "select", "export", "package", "report"}:
        return run_stages(a)
    # detach: the (cheap, fail-fast) import runs here, everything else in tmux session pm1c-<name>-<run>
    if "import" in stages:
        from .native import import_native
        meta = import_native(d, a.input, use=a.use, force=a.force_import, allow_long=getattr(a, "allow_qa_fail", False))
        say(f"[partymimic] import OK: {meta['source']}  ({meta.get('variant')}), QA {meta['qa_verdict']}")
        for s in meta.get("steps") or []:
            say("             -", s)
        State(d, rid).set("import", variant=meta.get("variant"), qa=meta["qa_verdict"], steps=meta.get("steps"), npz_sha256=meta.get("npz_sha256"))
        stages = [s for s in stages if s != "import"]
    argv = ["run", a.input, "--name", a.name, "--use", a.use, "--train-cfg", a.train_cfg, "--run-id", rid, "--stages", ",".join(stages), "--procs", str(a.procs), "--foreground"]
    for flag, v in (("--iters", a.iters), ("--gpu", a.gpu if a.gpu != "auto" else None), ("--num-envs", a.num_envs), ("--init-from", a.init_from)):
        if v is not None:
            argv += [flag, str(v)]
    if getattr(a, "eval_cfg", None):
        argv += ["--eval-cfg", a.eval_cfg]
    if a.postprocess is not None:
        argv += ["--postprocess", a.postprocess]
    if a.pp_steps:
        argv += ["--pp-steps", a.pp_steps]
    if (a.postprocess is not None or a.pp_steps) and a.pp_root_mode != "xyz":
        argv += ["--pp-root-mode", a.pp_root_mode]
    for flag, on in (("--no-gate", a.no_gate), ("--smoke", a.smoke), ("--resume", a.resume), ("--experimental", a.experimental), ("--allow-unadmitted", a.allow_unadmitted), ("--allow-concurrent", a.allow_concurrent), ("--allow-qa-fail", getattr(a, "allow_qa_fail", False)),
                     ("--quality", a.quality), ("--no-video", a.no_video), ("--no-validate", a.no_validate)):
        if on:
            argv.append(flag)
    sess = f"pm1c-{a.name}" + ("" if rid == tcfg["name"] else f"-{rid}")
    if "partymimic" in tmux_windows(sess):
        say(f"[partymimic] already running in tmux session {sess}: `tmux attach -t {sess}`")
        return
    (d.dir / "logs").mkdir(parents=True, exist_ok=True)
    res = tmux_window(sess, "partymimic", f"{PM_ENV}; {REPO / 'partymimic.sh'} {' '.join(shell_quote(x) for x in argv)} 2>&1 | tee -a {d.dir}/logs/oneclick.stdout")
    say(f"[partymimic] pipeline started in tmux session '{sess}' ({res}); run '{rid}'{' (EXPERIMENTAL: deviates from the validated default recipe)' if dev else ''}\n"
        f"             follow: tmux attach -t {sess}   |   ./partymimic.sh status {a.name} --run-id {rid}   |   log: {d.dir}/logs/oneclick.stdout")


def cmd_register(a):
    spec = a.spec
    dance, _, run = spec.partition("/")
    args = ["register", dance, *(["--run-id", run] if run else [])]
    if a.name:
        args += ["--name", a.name]
    for flag, on in (("--experimental", a.experimental), ("--allow-unadmitted", a.allow_unadmitted), ("--force", a.force)):
        if on:
            args.append(flag)
    sys.exit(call_pm(Logger(RESULTS / "_registry_oneclick.log"), *args))


def cmd_bundle(a):
    args = ["bundle", *a.names] + (["--out", a.out] if a.out else []) + (["--pkg-name", a.pkg_name] if a.pkg_name else []) + (["--experimental"] if a.experimental else []) + (["--allow-unadmitted"] if a.allow_unadmitted else [])
    sys.exit(call_pm(Logger(RESULTS / "_registry_oneclick.log"), *args))


def _resolve_rid(a) -> tuple[Dance, str]:
    d = Dance(a.name)
    if not d.dir.exists():
        die(f"no results for '{a.name}' ({d.dir})")
    rid = a.run_id or d.index().get("default_run")
    if not rid:
        die(f"dance '{a.name}' has no run yet")
    return d, rid


def _sessions(name: str, rid: str) -> list[str]:
    from .core import tmux
    out = tmux("list-sessions", "-F", "#S").stdout.split()
    tcfg = load_cfg("train", FORMAL_TRAIN_CFG)
    one = f"pm1c-{name}" + ("" if rid == tcfg["name"] else f"-{rid}")
    return [x for x in out if x in (one, f"pm-{name}" + ("" if rid == tcfg["name"] else f"-{rid}"))]


def cmd_stop(a):
    """Pause: stop the one-click session + trainer (last.pt is the resume point; re-run the same ./partymimic.sh command to resume)."""
    from .core import tmux
    d, rid = _resolve_rid(a)
    for x in _sessions(d.name, rid):
        if x.startswith("pm1c-"):
            tmux("kill-session", "-t", x)
    rc = call_pm(Logger(d.dir / "logs" / "oneclick.log"), "stop", d.name, "--run-id", rid)
    for x in _sessions(d.name, rid):
        tmux("kill-session", "-t", x)
    say(f"[partymimic] stopped {d.name}/{rid}. Resume: re-run the same command (e.g. ./partymimic.sh {d.name}); training continues from last.pt (saved every 1000 iterations).")
    sys.exit(rc)


def cmd_logs(a):
    d, rid = _resolve_rid(a)
    f = {"pipeline": d.dir / "logs" / "oneclick.stdout", "train": d.run(rid).logs / "supervisor.log", "train_csv": d.run(rid).train / "train_log.csv",
         "post": d.run(rid).logs / "post.log", "package": d.run(rid).logs / "package.log"}[a.which]
    if not f.exists():
        die(f"{f} does not exist yet")
    os.execvp("tail", ["tail", *(["-f"] if a.follow else []), "-n", str(a.lines), str(f)])


def cmd_validate(a):
    d, rid = _resolve_rid(a)
    args = ["validate", d.name, "--run-id", rid, "--procs", str(a.procs)] + (["--strict"] if a.strict else []) + (["--conds", a.conds] if a.conds else []) + (["--it", str(a.it)] if a.it else [])
    sys.exit(call_pm(Logger(d.dir / "logs" / "oneclick.log"), *args))


def cmd_postprocess(a):
    sys.exit(call_pm(Logger(RESULTS / "_registry_oneclick.log"), "postprocess", *a.rest))


def cmd_repack(a):
    """Re-package the final model of a run (no retraining / re-evaluation). Formal / experimental grade is re-derived from the run."""
    d, rid = _resolve_rid(a)
    args = ["package", d.name, "--run-id", rid, "--deploy-cfg", FORMAL_DEPLOY_CFG] + (["--experimental"] if a.experimental else [])
    sys.exit(call_pm(Logger(d.dir / "logs" / "oneclick.log"), *args))


def cmd_dance_entry(a):
    args = ["dance-entry", a.name] + (["--load", a.load] if a.load else []) + (["--config", a.config] if a.config else []) + (["--apply", a.apply] if a.apply else [])
    sys.exit(call_pm(Logger(RESULTS / "_registry_oneclick.log"), *args))


def cmd_pack_info(a):
    sys.exit(call_pm(Logger(RESULTS / "_registry_oneclick.log"), "pack-info", a.zip, *(["--json"] if a.json else [])))


def cmd_models(a):
    sys.exit(call_pm(Logger(RESULTS / "_registry_oneclick.log"), "models"))


def cmd_inspect(a):
    from .native import discover
    sel = discover(a.input, a.name, a.use)
    print(json.dumps(dict(name=sel["name"], selected=sel["variant"], npz=str(sel["npz"]), padded=str(sel["padded"]), found=sel["found"]), indent=1, ensure_ascii=False))


def cmd_status(a):
    d = Dance(a.name)
    if not d.dir.exists():
        die(f"no results for '{a.name}' ({d.dir})")
    idx = d.index()
    rid = a.run_id or idx.get("default_run")
    if not rid:
        print(f"{d.name}: imported={'yes' if d.npz.exists() else 'no'}; no run yet")
        return
    st = read_json(d.pm / f"oneclick_{rid}.json", {}) or {}
    print(summary(d, rid))
    parts = []
    for s in STAGES:
        v = st.get(s) or {}
        status = v.get("status")
        mark = "✗" if status in ("FAILED", "STOPPED_GATE_FAIL") else ("…" if status == "RUNNING" else ("✓" if s in st else "·"))
        parts.append(f"{s}{mark}")
    print("stages    : " + "  ".join(parts))
    from .cli import status_text
    print(status_text(d.run(rid)))
    if len(idx["runs"]) > 1:
        print("runs:", ", ".join(idx["runs"]))


def cmd_stages(a):
    print("\n".join(f"{i + 1}. {s}" for i, s in enumerate(STAGES)))


def build_parser():
    p = argparse.ArgumentParser(prog="partymimic.sh", formatter_class=argparse.RawDescriptionHelpFormatter,
                                description="PartyMimic 一键流水线：Video2Robot 原生 NPZ → QA → 训练 → 选模 → ONNX → Sim2Sim → C++ 部署包（全程离线，不连接真机）",
                                epilog="例:\n  ./partymimic.sh run kun                              # 正式配方 robust_d_v1 / 40000 轮，默认 tmux 后台\n"
                                       "  ./partymimic.sh run /path/to/project --iters 6000  # 偏离正式配方 → 实验 run/包\n"
                                       "  ./partymimic.sh run kun --eval-cfg staged_40k_v1   # 可选长程阶梯；随 run 冻结\n"
                                       "  ./partymimic.sh run kun --from sim2sim             # 从已有结果继续，不重训\n"
                                       "  ./partymimic.sh run /path/kun_v2_crop.npz --name kun_v2_crop --use crop  # 修正动作用独立名，严禁复用 raw 旧 run\n"
                                       "  ./partymimic.sh status kun                         # gate: PASS / FAIL / PENDING\n"
                                       "  ./partymimic.sh pack shuo_ai_ni                     # 自动查找已准入模型，未登记则先登记再打包\n"
                                       "  ./partymimic.sh pack --dances mydance,mydance2\n"
                                       "  ./partymimic.sh stop kun                           # 停训；重跑原命令幂等恢复\n"
                                       "说明: 动作精修与阶段感知评价默认关闭，仅在明确传参时启用；部署超时按动作时长写入，不改变按键 / 退出保护。\n"
                                       "阶段: " + " → ".join(STAGES))
    sub = p.add_subparsers(dest="cmd")

    def add_run_opts(s):
        s.add_argument("input", help="舞蹈名（数据集根目录下）| Video2Robot 项目目录 | partymimic/ 目录 | .npz 文件")
        s.add_argument("--name", default=None, help="舞蹈名（默认=项目目录名）")
        s.add_argument("--use", choices=["auto", "raw", "crop"], default="auto", help="有裁剪版时：auto=用裁剪版；raw=强制原始版")
        s.add_argument("--force-import", action="store_true", help="重新导入同一原生 NPZ；已有 run 时仍禁止换成不同动作源（修正动作请用新 --name）")
        s.add_argument("--train-cfg", default=FORMAL_TRAIN_CFG, help=f"训练配置（默认已验证的 {FORMAL_TRAIN_CFG}；其它 → 实验包）")
        s.add_argument("--eval-cfg", default=None, help="评价/阶梯闸门配置（默认 balance_first_v1；随 run 冻结）")
        s.add_argument("--iters", type=int, default=None, help="总训练轮数（默认取配置 40000；其它值 → 实验包）")
        s.add_argument("--run-id", default=None, help="run 名（默认：正式配方=robust_d_v1；偏离默认的自动命名 exp_*，不污染正式 run）")
        s.add_argument("--resume", action="store_true", help="必须续训已有 run（不加时，已有 run 也会自动从 last.pt 续训）")
        s.add_argument("--init-from", default=None, metavar="CKPT", help="模型复用（热启动）：.pt 文件或 <舞蹈>/<run>@<迭代>；→ 实验包")
        g = s.add_mutually_exclusive_group()
        g.add_argument("--stages", default=None, help="逗号分隔的阶段子集")
        g.add_argument("--only", choices=STAGES, default=None)
        s.add_argument("--from", dest="from_stage", choices=STAGES, default=None); s.add_argument("--to", dest="to_stage", choices=STAGES, default=None)
        s.add_argument("--experimental", action="store_true", help="强制标记为实验包")
        s.add_argument("--allow-unadmitted", action="store_true", help="准入未通过也出包（仅供离线检查，实验包 + UNADMITTED）")
        s.add_argument("--no-gate", action="store_true", help="跳过短程闸门，直接训练全程（→ 实验包：闸门未通过）")
        s.add_argument("--smoke", action="store_true", help="冒烟（100 轮，只验流程；实验包）")
        s.add_argument("--gpu", default="auto"); s.add_argument("--num-envs", type=int, default=None); s.add_argument("--procs", type=int, default=16)
        s.add_argument("--allow-concurrent", action="store_true"); s.add_argument("--foreground", action="store_true", help="前台运行（默认 tmux 后台）")
        s.add_argument("--allow-qa-fail", action="store_true", help="显式允许 QA FAIL 输入用于实验训练；记录 manifest，部署仍受独立准入约束")
        PPC.add_flags(s)  # --postprocess [PROFILE] / --pp-steps / --pp-root-mode (opt-in, default OFF; EXPERIMENTAL run)
        s.add_argument("--no-validate", action="store_true", help="report 阶段跳过统一独立验证（./pm validate，CPU，约数分钟）"); s.add_argument("--quality", action="store_true", help="report 阶段另外生成动作质量/四宫格回放报告（./pm quality；与 validate 的闭环有重叠，默认不做）"); s.add_argument("--no-quality", action="store_true", help=argparse.SUPPRESS); s.add_argument("--no-video", action="store_true", help="质量报告不渲染视频")
        s.set_defaults(fn=cmd_run)
    add_run_opts(sub.add_parser("run", help="运行流水线（默认子命令：./partymimic.sh <输入> 等价于 run <输入>）"))
    s = sub.add_parser("inspect", help="只识别输入（原始/裁剪/padded），不导入"); s.add_argument("input"); s.add_argument("--name", default=None); s.add_argument("--use", choices=["auto", "raw", "crop"], default="auto"); s.set_defaults(fn=cmd_inspect)
    s = sub.add_parser("status", help="状态与摘要"); s.add_argument("name"); s.add_argument("--run-id", default=None); s.set_defaults(fn=cmd_status)
    sub.add_parser("stages", help="列出阶段").set_defaults(fn=cmd_stages)
    s = sub.add_parser("register", help="登记已准入 run 的最终模型（library/<名>）：<舞蹈>[/<run>]"); s.add_argument("spec"); s.add_argument("--name", default=None); s.add_argument("--experimental", action="store_true")
    s.add_argument("--allow-unadmitted", action="store_true"); s.add_argument("--force", action="store_true"); s.set_defaults(fn=cmd_register)
    s = sub.add_parser("bundle", aliases=["pack"], help="已登记模型 -> 一个多舞蹈部署包（name 或 name:F1+X；第一个=默认 F1+F3）；加舞蹈无需重编译"); s.add_argument("names", nargs="+"); s.add_argument("--out", default=None); s.add_argument("--pkg-name", default=None)
    s.add_argument("--experimental", action="store_true"); s.add_argument("--allow-unadmitted", action="store_true"); s.set_defaults(fn=cmd_bundle)
    sub.add_parser("models", aliases=["list"], help="列出模型注册表").set_defaults(fn=cmd_models)
    s = sub.add_parser("dance-entry", help="已登记模型 -> 机载 config.yaml 的 YAML 块（含 sha256）+ 拷贝命令；--apply <解压的包目录> 直接改包目录，不重新编译"); s.add_argument("name"); s.add_argument("--load", default=None)
    s.add_argument("--config", default=None); s.add_argument("--apply", default=None); s.set_defaults(fn=cmd_dance_entry)
    s = sub.add_parser("pack-info", help="不解压查看部署包 zip：等级 / 舞蹈 / 按键 / sha256 校验 / 精确体积表"); s.add_argument("zip"); s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_pack_info)
    s = sub.add_parser("stop", help="暂停（停训并保留 last.pt；恢复 = 重新执行原命令）"); s.add_argument("name"); s.add_argument("--run-id", default=None); s.set_defaults(fn=cmd_stop)
    s = sub.add_parser("logs", help="查看日志（默认流水线日志；-f 跟随）"); s.add_argument("name"); s.add_argument("--run-id", default=None); s.add_argument("-f", "--follow", action="store_true")
    s.add_argument("--which", choices=["pipeline", "train", "train_csv", "post", "package"], default="pipeline"); s.add_argument("-n", "--lines", type=int, default=40); s.set_defaults(fn=cmd_logs)
    s = sub.add_parser("validate", help="独立详细评估（统一指标，独立工况，CPU；不影响准入）"); s.add_argument("name"); s.add_argument("--run-id", default=None); s.add_argument("--procs", type=int, default=16)
    s.add_argument("--strict", action="store_true"); s.add_argument("--conds", default=None); s.add_argument("--it", type=int, default=None); s.set_defaults(fn=cmd_validate)
    s = sub.add_parser("postprocess", help="独立动作后处理（可选，默认不影响训练；参数同 ./pm postprocess）", add_help=False); s.add_argument("rest", nargs=argparse.REMAINDER); s.set_defaults(fn=cmd_postprocess)
    s = sub.add_parser("repack", help="重新打包已有 run 的最终模型（不重训、不重评）"); s.add_argument("name"); s.add_argument("--run-id", default=None); s.add_argument("--experimental", action="store_true"); s.set_defaults(fn=cmd_repack)
    return p


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] not in ("run", "inspect", "status", "stages", "register", "bundle", "pack", "list", "models", "stop", "logs", "validate", "postprocess", "repack", "dance-entry", "pack-info", "-h", "--help"):
        argv = ["run", *argv]
    if argv and argv[0] in ("pack", "bundle", "list", "models", "register", "dance-entry", "pack-info"):   # library commands are implemented once, in ./pm
        sys.exit(call_pm(Logger(RESULTS / "_library_oneclick.log"), *(["library", *argv[1:]] if argv[0] == "list" else argv)))
    if argv and argv[0] == "postprocess":   # pass everything (incl. leading options) straight to `./pm postprocess`
        sys.exit(call_pm(Logger(RESULTS / "_registry_oneclick.log"), "postprocess", *argv[1:]))
    p = build_parser()
    a = p.parse_args(argv)
    if not getattr(a, "fn", None):
        p.print_help()
        return
    a.fn(a)


if __name__ == "__main__":
    main()

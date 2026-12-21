"""PartyMimic Pipeline  - command line (./pm).  See README.md ("Pipeline ")."""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from . import core
from .core import (CONFIGS, DATASETS, PY, REPO, RESULTS, Dance, Logger, Run, die, gpus, load_cfg, now, pick_gpu, py_env, read_csv, read_json, say, sh, sha256, shell_quote, snapshot_cfgs,
                   tmux, tmux_has, tmux_kill_window, tmux_window, tmux_windows, train_procs, write_json)

PM_ENV = f"export PYTHONPATH={REPO / 'pipeline'}:{REPO / 'src'}" + "".join(f" {k}={shell_quote(os.environ[k])}" for k in ("PM_RESULTS", "PM_DATASETS") if k in os.environ)


# ============================================================================================================================= helpers
def _dance(a) -> Dance:
    return Dance(a.dance)


def _eval_cfg(a, run: Run | None = None) -> dict:
    name = getattr(a, "eval_cfg", None)
    if name:
        return load_cfg("eval", name)
    m = run.manifest() if run else {}
    return load_cfg("eval", m.get("eval_cfg_frozen") or "balance_first_v1")


def _deploy_cfg(a, run: Run | None = None) -> dict:
    name = getattr(a, "deploy_cfg", None)
    if name:
        return load_cfg("deploy", name)
    m = run.manifest() if run else {}
    return load_cfg("deploy", m.get("deploy_cfg") or "cpp_g1_v4")


def smoke_eval_cfg(e: dict) -> dict:
    """--smoke: tiny budgets so the whole chain (not the quality) is exercised in minutes."""
    e = json.loads(json.dumps(e))
    e["periodic"].update(every=50, also=[], reps=2)
    e["hard"].update(reps=2, top_balance=1, top_fidelity=1, top_combined=1)
    e["sim2sim"].update(n=2, conds=["nominal", "delay10", "push_f"], max_candidates=1)
    e["sim2sim"]["gate"].update(core_conds=["delay10", "push_f"])
    return e


def get_run(a, create=False, train_cfg=None) -> Run:
    d = _dance(a)
    return d.run(getattr(a, "run_id", None), train_cfg=train_cfg, create=create)


def live_windows(run: Run) -> list[str]:
    return [w for s in run.session_names for w in tmux_windows(s)]


def live_session(run: Run) -> str | None:
    for s in run.session_names:
        if tmux_has(s):
            return s
    return None


def adopt_or_create(a, tcfg: dict) -> tuple[Run, bool]:
    """Resolve the run to use. A pre-pipeline run (flat layout, e.g. results/<dance>/training/run) with the same recipe is adopted in place, never migrated or restarted."""
    d = _dance(a)
    idx = d.index()
    rid = getattr(a, "run_id", None)
    if rid and rid in idx["runs"]:
        return d.run(rid), False
    legacy = idx["runs"].get("legacy")
    if legacy and not rid:
        from .supervisor import recipe_diff
        args = read_json(d.dir / "training/run/args.json", {})
        diff = recipe_diff(tcfg, args)
        if diff:
            die(f"a pre-pipeline run exists in {d.dir / 'training/run'} but its recipe differs from '{tcfg['name']}':\n  " + "\n  ".join(diff[:12]) +
                "\n  -> give a new --run-id to start a separate run, or choose the matching --train-cfg", 6)
        idx["runs"].pop("legacy")
        idx["runs"][tcfg["name"]] = dict(layout="flat", train_cfg=tcfg["name"], adopted=True, adopted_at=now(), note="pre-pipeline run adopted in place (same recipe verified against args.json)")
        idx["default_run"] = tcfg["name"]
        d.save_index(idx)
        return d.run(tcfg["name"]), True
    rid = rid or tcfg["name"]
    if rid not in idx["runs"]:
        return d.run(rid, train_cfg=tcfg["name"], create=True), False
    return d.run(rid), False


def eval_daemon_cmd(run: Run, ecfg_name: str, gpu) -> str:
    return f"{PM_ENV}; {'export CUDA_VISIBLE_DEVICES=' + str(gpu) + '; ' if gpu is not None else ''}{PY} -u -m pmpipe.evald --dance {run.dance.name} --run-id {run.id} 2>&1 | tee -a {run.logs}/evald.stdout"


def tb_port_free(p: int) -> bool:
    import socket
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", p)) != 0


# ============================================================================================================================= prepare / preview
def cmd_prepare(a):
    from .prepare import prepare
    d = _dance(a)
    m = prepare(d, a.source, a.trim, a.force, use=getattr(a, 'use', 'auto'), allow_long=getattr(a, "allow_qa_fail", False))
    print(f"[pm] prepare OK: {d.npz}  (QA {m.get('qa_verdict')})\n     padded training clip: {d.padded_npz}")


def cmd_preview(a):
    from .prepare import preview
    d = _dance(a)
    if not d.npz.exists():
        from .prepare import prepare
        prepare(d)
    out = preview(d, video=a.video)
    if out.get('video'):
        print('  preview video:', out['video'])


# ============================================================================================================================= train / status / resume / stop
def verify_run_motion_binding(run: Run, d: Dance, prepare_meta: dict):
    """Never reuse checkpoints/evals after the reference changed. New manifests store hashes; legacy runs use import-vs-manifest time as a conservative guard."""
    m = run.manifest()
    if not m or not run.ckpts():
        return
    for key, path in (("motion_npz_sha256", run.motion_npz), ("padded_npz_sha256", run.motion_padded_npz)):
        expected = m.get(key)
        if expected and Path(path).is_file() and sha256(Path(path)) != expected:
            die(f"run '{d.name}/{run.id}' is bound to a different reference motion ({key} mismatch). Refusing to reuse its checkpoints/evaluations; start the corrected motion under a NEW dance name.", 6)
    if not m.get("motion_npz_sha256") and prepare_meta.get("time") and (m.get("updated") or m.get("created")):
        from datetime import datetime
        imported = datetime.fromisoformat(str(prepare_meta["time"]))
        bound = datetime.fromisoformat(str(m.get("updated") or m.get("created")))
        if imported > bound:
            die(f"run '{d.name}/{run.id}' predates the current motion import ({prepare_meta['time']} > {m.get('updated') or m.get('created')}) and has no stored motion hash. "
                "Refusing to treat old checkpoints/evaluations as results of the new reference; use a NEW --name for the corrected crop.", 6)


def start_training(a, iters: int | None, resume: bool = False) -> Run:
    from .supervisor import ensure_init
    d = _dance(a)
    tname = getattr(a, "train_cfg", None) or "robust_d_v1"
    tcfg = load_cfg("train", tname)
    ecfg = _eval_cfg(a)
    dcfg = _deploy_cfg(a)
    smoke = getattr(a, "smoke", False)
    if smoke:
        ecfg = smoke_eval_cfg(ecfg)
        a.run_id = getattr(a, "run_id", None) or "smoke"
    run, adopted = adopt_or_create(a, tcfg) if not resume else (d.run(getattr(a, "run_id", None)), False)
    if not resume or not run.manifest():
        pass
    run.mk()
    _auto_snapshot(run)
    # ---- data
    from .prepare import long_training_override, prepare
    allow_qa = bool(getattr(a, "allow_qa_fail", False) or run.manifest().get("allow_qa_fail"))
    meta = prepare(d, allow_long=allow_qa)
    verify_run_motion_binding(run, d, meta)
    if meta.get("qa_verdict") == "FAIL":
        report = read_json(d.metrics / "qa_kinematic.json", {})
        if not long_training_override(report, allow_qa):
            die("dance data failed QA; --allow-qa-fail only permits an otherwise-valid >60 s reference for experimental training (all other QA failures remain fatal)")
    # ---- iterations
    m = run.manifest()
    target = iters or m.get("iterations") or tcfg["iterations"]
    if smoke:
        target = iters or 100
    # ---- finished?
    if run.done("train_done") and run.iteration() >= target:
        say(f"[pm] training of '{d.name}/{run.id}' already finished (it {run.iteration()} >= {target}); nothing to train")
        if not run.manifest().get("config_snapshot"):
            snap = snapshot_cfgs(run, {"train": tcfg, "eval": ecfg, "deploy": dcfg})
            run.update_manifest(config_snapshot=snap, train_cfg_frozen=snap["train"]["frozen_copy"], eval_cfg_frozen=snap["eval"]["frozen_copy"], adopted_finished=adopted)
        run.update_manifest(dance=d.name, run=run.id, train_cfg=tcfg["name"], eval_cfg=ecfg["name"], deploy_cfg=dcfg["name"], iterations=target, recipe_verified=True, repo_head=_git_head(),
                            source=str(d.source_dir), motion_npz=str(run.motion_npz), padded_npz=str(run.motion_padded_npz),
                            motion_npz_sha256=sha256(run.motion_npz), padded_npz_sha256=sha256(run.motion_padded_npz))
        return run
    procs = train_procs(run.train)
    sess = live_session(run)
    # ---- already running (adopt): do not start a second trainer on the same run directory
    # A `train` window is no evidence by itself: it outlives its trainer (the window's shell sleeps after the command ends)
    # and the session name is shared by every run whose run-id equals its train-cfg name (pm-<dance>), so the window of a
    # finished run made the next `pm run` attach to a trainer that does not exist and wait for it forever.
    if procs or _supervisor_alive(run, d):
        args_json = read_json(run.train / "args.json", {})
        running_target = int(args_json.get("iterations", target))
        say(f"[pm] training of '{d.name}/{run.id}' is ALREADY RUNNING (it {run.iteration()}/{running_target}; tmux session '{sess}'): attaching, not starting a second trainer")
        if iters and iters != running_target:
            die(f"requested --iters {iters} differs from the running target {running_target}. To change it: `./pm stop {d.name}` then `./pm resume {d.name} --iters {iters}`", 7)
        snap = snapshot_cfgs(run, {"train": tcfg, "eval": ecfg, "deploy": dcfg}) if not run.manifest().get("config_snapshot") else run.manifest()["config_snapshot"]
        run.update_manifest(dance=d.name, run=run.id, train_cfg=tcfg["name"], eval_cfg=ecfg["name"], deploy_cfg=dcfg["name"], iterations=running_target, config_snapshot=snap,
                            adopted_running=True, attached=now(), recipe_verified=True)
        ensure_support_windows(run, sess or run.session, None, a)
        return run
    # ---- fresh start / resume
    from .preflight import clear_fatal_error, require_g1, require_gpu
    clear_fatal_error(run)
    require_g1(checkpoint=not run.init_pt.exists(), context=f"training {d.name}/{run.id}")
    if run.done("train_done") and run.iteration() < target:  # extend a finished run
        for mk in ("train_done", "eval_done", "post_done"):
            if run.marker(mk).exists():
                run.marker(mk).unlink()
    g = pick_gpu(getattr(a, "gpu", "auto"), getattr(a, "num_envs", None) or (256 if smoke else tcfg["num_envs"]))
    if g["index"] is None:
        die("no CUDA GPU detected (nvidia-smi failed)")
    require_gpu(gpu=g["index"], context=f"training {d.name}/{run.id}")
    for w in g["warnings"]:
        say("[pm] WARNING:", w)
    others = [p for p in train_procs() if str(run.train) not in p]
    if others and g["util"] >= 60 and not getattr(a, "allow_concurrent", False):
        die("another training process is using this GPU:\n  " + "\n  ".join(x[:140] for x in others) + "\n  start anyway with --allow-concurrent (both will slow down)", 8)
    snap = snapshot_cfgs(run, {"train": tcfg, "eval": ecfg, "deploy": dcfg})
    frozen_train = snap["train"]["frozen_copy"]
    run.update_manifest(dance=d.name, run=run.id, train_cfg=tcfg["name"], train_cfg_frozen=frozen_train, eval_cfg=ecfg["name"], eval_cfg_frozen=snap["eval"]["frozen_copy"],
                        deploy_cfg=dcfg["name"], iterations=target, config_snapshot=snap, gpu=g, smoke=smoke, allow_qa_fail=bool(getattr(a, "allow_qa_fail", False) or m.get("allow_qa_fail")), created=m.get("created", now()), repo_head=_git_head(),
                        source=str(d.source_dir), motion_npz=str(run.motion_npz), padded_npz=str(run.motion_padded_npz))
    if smoke:  # smoke runs use their own (tiny) eval budget; write it as the run's eval config
        p = run.pm / "config_snapshot" / "eval__smoke.yaml"
        import yaml
        p.write_text(yaml.safe_dump({k: v for k, v in ecfg.items() if not k.startswith("_")}))
        run.update_manifest(eval_cfg_frozen=str(p))
    ensure_init(run, tcfg, log=say)
    num_envs = g["num_envs"]
    sess = run.session
    ce = 50 if smoke else None
    cmd = (f"{PM_ENV}; {PY} -u -m pmpipe.supervisor --dance {d.name} --run-id {run.id} --iterations {target} --num-envs {num_envs} --gpu {g['index']}"
           + (f" --ckpt-every {ce} --last-every {ce}" if ce else "") + (f" --marker {a.marker}" if getattr(a, "marker", None) else "") + f" 2>&1 | tee -a {run.logs}/supervisor.stdout")
    if getattr(a, "foreground", False):
        ensure_support_windows(run, sess, g["index"], a)
        return_code = subprocess.call(["bash", "-lc", cmd])
        if return_code:
            die(f"supervisor rc={return_code}", return_code)
        return run
    if "train" in tmux_windows(sess):
        # tmux_window() leaves an existing window alone, so the window of a finished or dead trainer would swallow the start.
        # It is removed only when nothing of this dance is training: another run's live trainer that shares the session name
        # (run-id == train-cfg name) is never touched.
        if train_procs(d.dir / "runs") or train_procs(d.dir / "training") or _supervisor_procs(d.name):
            die(f"the tmux session '{sess}' still runs the trainer of another run of '{d.name}'; stop it (`./pm stop {d.name} --run-id <id>`) or give this run its own session name", 8)
        tmux_kill_window(sess, "train")
    res = tmux_window(sess, "train", cmd)
    say(f"[pm] training started: dance={d.name} run={run.id} cfg={tcfg['name']} iters={target} GPU{g['index']} ({g['name']}, {g['free_gib']} GiB free) num_envs={num_envs} tmux={sess}:train ({res})")
    ensure_support_windows(run, sess, g["index"], a)
    return run


def ensure_support_windows(run: Run, sess: str, gpu, a):
    if getattr(a, "no_eval", False):
        return
    ws = tmux_windows(sess)
    if "eval" not in ws and not run.done("eval_done"):
        say("[pm] eval daemon:", tmux_window(sess, "eval", eval_daemon_cmd(run, "", gpu)))
    if not getattr(a, "no_tb", False) and "tensorboard" not in ws:
        from .tbwait import url_file, valid_training_data, write_url
        port = int(getattr(a, "tb_port", None) or 6006)
        while not tb_port_free(port) and port < 6100:
            port += 1
        try:
            url_file(run).unlink()
        except FileNotFoundError:
            pass
        tb = f"{REPO / '.venv/bin/tensorboard'} --logdir {run.tb} --port {port} --bind_all"
        if valid_training_data(run):
            url = write_url(run, port)
            say(f"[pm] tensorboard: {url}  ", tmux_window(sess, "tensorboard", f"{tb} 2>&1 | tee -a {run.logs}/tensorboard.log"))
        else:
            wait = f"{PM_ENV}; {PY} -m pmpipe.tbwait --dance {run.dance.name} --run-id {run.id} --port {port}"
            say("[pm] tensorboard: waiting for the first valid training row; the URL will appear in `./pm status` and the tensorboard window once ready",
                tmux_window(sess, "tensorboard", f"{wait} && {{ {tb} 2>&1 | tee -a {run.logs}/tensorboard.log; }}"))
    if "monitor" not in ws:
        tmux_window(sess, "monitor", f"{REPO / 'pm'} status {run.dance.name} --run-id {run.id} --watch")


def _git_head() -> str:
    r = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return r.stdout.strip()


def cmd_train(a):
    run = start_training(a, a.iters)
    say(f"[pm] next: ./pm status {a.dance}   |   tmux attach -t {run.session}   |   ./pm stop {a.dance}")


def cmd_resume(a):
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    m = run.manifest()
    if not m:
        die(f"run '{run.id}' has no pm manifest yet: use `./pm train {d.name}`")
    a.train_cfg = m.get("train_cfg")
    a.eval_cfg = a.deploy_cfg = None
    start_training(a, a.iters or m.get("iterations"), resume=True)


def cmd_stop(a):
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    sess = live_session(run)
    if not sess and not train_procs(run.train):
        say(f"[pm] nothing running for {d.name}/{run.id}")
        return
    # graceful: the supervisor traps SIGTERM, terminates trainer and exits; last.pt (every last_every iterations) is the resume point
    sup = subprocess.run(["pgrep", "-f", f"supervisor.*{run.train}|pmpipe.supervisor --dance {d.name} --run-id {run.id}|ythn_supervisor.py --run {run.train}"], capture_output=True, text=True).stdout.split()
    for pid in sup:
        os.kill(int(pid), signal.SIGTERM)
    time.sleep(3)
    for w in ("eval", "tensorboard", "monitor", "pipeline", "train"):
        if sess and w in tmux_windows(sess):
            tmux_kill_window(sess, w)
    time.sleep(2)
    left = train_procs(run.train)
    for l in left:
        os.kill(int(l.split()[0]), signal.SIGTERM)
    say(f"[pm] stopped {d.name}/{run.id} at it {run.iteration()} (resume with `./pm resume {d.name}`; last.pt is saved every 1000 iterations)")


def status_text(run: Run, tcfg_iters=None) -> str:
    L = [f"==== {run.dance.name} / {run.id}   {now()} ====", f"layout: {'legacy-flat (adopted)' if run.meta.get('layout') == 'flat' else 'nested'}   root: {run.root}"]
    sess = live_session(run)
    L.append(f"tmux: {sess + ' windows=' + ','.join(tmux_windows(sess)) if sess else '(no session)'}")
    m = run.manifest()
    args = read_json(run.train / "args.json", {})
    tgt = args.get("iterations") or m.get("iterations")
    rows = run.train_rows(1)
    procs = train_procs(run.train)
    if rows:
        r = rows[0]
        L.append(f"train: it {int(float(r['iteration']))}/{tgt}  {float(r['it_per_s']):.1f} it/s  term {float(r['term_frac']):.3f}  sim_rew {float(r['sim_rew']):.3f}  wall {float(r['wall_h']):.2f} h   process: {'RUNNING' if procs else 'not running'}")
        if procs and tgt:
            it = int(float(r["iteration"]))
            ips = float(r["it_per_s"]) or 1
            L.append(f"eta: ~{(int(tgt) - it) / ips / 60:.0f} min")
    else:
        L.append("train: no log yet")
    L.append(f"checkpoints: {len(run.ckpts())} (latest {run.ckpts()[-1] if run.ckpts() else '-'})   markers: {' '.join(sorted(p.name for p in run.state.glob('*') if p.suffix == '')) if run.state.exists() else '-'}")
    from .tbwait import url_file, valid_training_data
    tb_url = url_file(run)
    if sess and "tensorboard" in tmux_windows(sess) and valid_training_data(run) and tb_url.is_file():
        L.append("tensorboard: " + tb_url.read_text().strip())
    fatal = read_json(run.state / "fatal_error.json", {})
    if fatal:
        L.append(f"last failure: {fatal.get('title')} [{fatal.get('kind')}]  (see {run.logs / 'supervisor.log'})")
    ev = read_csv(run.eval / "summary.csv")
    if ev:
        L.append("eval (it balance fidelity combined surv full_mpjpe; failed clips also show alive MPJPE / reached fraction):")
        for r in ev[-5:]:
            it = int(r['iteration'])
            suffix = ""
            ej = read_json(run.eval / f"ckpt_{it:06d}.json", {})
            nom = (ej.get("conditions") or {}).get("nominal") or {}
            if nom and float(nom.get("survival", 0.0)) < 1.0:
                g = ((ej.get("graded") or {}).get("per_cond") or {}).get("nominal") or {}
                alive = g.get("mpjpe_alive_mm")
                suffix = f"  NO FULL SURVIVAL (200 mm is a sentinel)" + (f"; alive {alive:.1f} mm, reached {float(g.get('frac_mean', 0.0)):.3f}" if alive is not None else "")
            L.append(f"   {it:6d}  bal {float(r['balance']):5.1f}  fid {float(r['fidelity']):5.1f}  comb {float(r['combined']):5.1f}  surv {float(r['survival_robust']):.2f}  mpjpe {float(r['mpjpe_nominal_mm']):.1f}mm{suffix}")
    b = read_json(run.best / "best_index.json", {})
    if b:
        L.append("selected (balance-first rule): " + (f"it{b['selected']}" if "selected" in b else "-") + "   | raw maxima (diagnostic only): " + ", ".join(f"{k} it{v}" for k, v in b.items() if k != "selected"))
    adm = run.admission()
    if adm:
        L.append(f"admission: {adm.get('real_robot_admission')}  final it{adm.get('final', {}).get('iteration', '-')}  sim2sim {'PASS' if (adm.get('sim2sim') or {}).get('passed') else 'FAIL/none'}")
    dep = read_json(run.deploy / "latest.json")
    if dep:
        L.append(f"package: {dep['zip']}  admitted={dep['admitted']} selfcheck={dep['selfcheck']}")
    sup = (run.logs / "supervisor.log")
    if sup.exists():
        L.append("supervisor (last 3): " + " | ".join(l[11:120] for l in sup.read_text().splitlines()[-3:]))
    g = gpus()
    if g:
        L.append("GPU: " + "; ".join(f"{x['index']} {x['name']} {x['used_mib']}/{x['total_mib']} MiB util {x['util']}%" for x in g))
    return "\n".join(L)


def cmd_status(a):
    d = _dance(a)
    if not d.dir.exists():
        die(f"no results for '{a.dance}' ({d.dir})")
    idx = d.index()
    if not idx["runs"]:
        print(f"{d.name}: data prepared={'yes' if d.npz.exists() else 'no'}, no training run yet")
        return
    run = d.run(getattr(a, "run_id", None))
    if a.watch:
        while True:
            os.system("clear")
            print(status_text(run))
            time.sleep(30)
    print(status_text(run))
    if len(idx["runs"]) > 1:
        print("runs:", ", ".join(idx["runs"]))


# ============================================================================================================================= eval / export / sim2sim / package / analyze
def cmd_eval(a):
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    from .preflight import require_g1
    require_g1(checkpoint=False, context=f"evaluation {d.name}/{run.id}")
    ecfg = _eval_cfg(a, run)
    if a.ckpt:
        from . import evaluator as E
        out = run.eval / "manual"
        out.mkdir(parents=True, exist_ok=True)
        for c in a.ckpt:
            p = Path(c)
            if not p.exists():
                p = run.ckpt(int(c))
            r = E.evaluate(str(p), str(run.motion_padded_dir), a.reps or ecfg["periodic"]["reps"], a.seed or ecfg["periodic"]["seed"], hard=a.hard)
            write_json(out / f"{p.stem}{'_hard' if a.hard else ''}.json", r)
            s = r["scores"]
            print(f"{p.name}: balance {s['balance']:.1f} fidelity {s['fidelity']:.1f} combined {s['combined']:.1f} surv_robust {s['survival_robust']:.2f} mpjpe {s['mpjpe_nominal_mm']:.1f}mm")
        return
    if live_session(run) and "eval" in tmux_windows(live_session(run)):
        say("[pm] the eval daemon is running (tmux window 'eval'); showing its results. Use --select for the final balance-first selection.")
    else:
        sh([PY, "-m", "pmpipe.evald", "--dance", d.name, "--run-id", run.id, "--once"], env=py_env({"PYTHONPATH": f"{REPO / 'pipeline'}:{REPO / 'src'}"}), check=True)
    from .post import candidates, hard_reeval, select
    if a.select:
        log = Logger(run.logs / "post.log")
        cand = candidates(run, ecfg)
        R = hard_reeval(run, cand, ecfg, log)
        sel = select(run, R, ecfg, log)
        print(f"[pm] balance-first selection: primary it{sel['primary']}  order {sel['order']}  roles {sel['roles']}")
    print(status_text(run))


def _final_it(run: Run, a) -> int | None:
    return getattr(a, "it", None)


def cmd_export(a):
    from .post import candidates, export_model, hard_reeval, select
    from .preflight import require_g1
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    require_g1(checkpoint=False, context=f"export {d.name}/{run.id}")
    ecfg, dcfg = _eval_cfg(a, run), _deploy_cfg(a, run)
    log = Logger(run.logs / "post.log")
    it = a.it
    if it is None:
        sel = read_json(run.final / "final_selection.json")
        if not sel:
            cand = candidates(run, ecfg)
            sel = select(run, hard_reeval(run, cand, ecfg, log), ecfg, log)
        it = sel["primary"]
    art = export_model(run, it, ecfg, dcfg, log)
    print(json.dumps(art, indent=1))
    if not art["parity"]["pass"]:
        die("ONNX parity FAILED", 4)


def cmd_sim2sim(a):
    from .post import existing_sim2sim_artifact, export_model, select_and_validate, sim2sim, sim2sim_gate
    from .preflight import require_g1
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    ecfg, dcfg = _eval_cfg(a, run), _deploy_cfg(a, run)
    log = Logger(run.logs / "post.log")
    if a.it:  # one specific checkpoint, ad-hoc (does not change the admission record)
        art = existing_sim2sim_artifact(run, a.it)
        if art is None:
            require_g1(checkpoint=False, context=f"Sim2Sim {d.name}/{run.id}")
            art = export_model(run, a.it, ecfg, dcfg, log)
        else:
            log(f"sim2sim it{a.it}: reusing existing ONNX and deploy params (no training checkpoint or G1 download resources required)")
        res = sim2sim(run, art, ecfg, log, procs=a.procs, n=a.n)
        g = sim2sim_gate(res, ecfg)
        print(json.dumps(g, indent=1))
        sys.exit(0 if g["passed"] else 1)
    require_g1(checkpoint=False, context=f"Sim2Sim {d.name}/{run.id}")
    adm = select_and_validate(run, ecfg, dcfg, log, procs=a.procs)
    print(f"[pm] admission: {adm['real_robot_admission']}  final it{adm.get('final', {}).get('iteration')}  -> {run.reports / 'SELECTION_REPORT.md'}")
    sys.exit(0 if adm["real_robot_admission"] == "PASS" else 1)


def cmd_package(a):
    from .package import package
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    # packaging defaults to the  deploy config cpp_g1_v3_2 (no authorisation gate, READY without timeout, auto-IDLE) regardless of the config the run was TRAINED with (v1/v2 in older run manifests); --deploy-cfg overrides
    dcfg = load_cfg("deploy", a.deploy_cfg) if getattr(a, "deploy_cfg", None) else load_cfg("deploy", "cpp_g1_v4")
    from .package import grade_package
    grade, why = grade_package(run, dcfg, force_experimental=getattr(a, "experimental", False))
    out = package(run, dcfg, allow_unadmitted=a.allow_unadmitted, build_check=False if a.no_build_check else None, compare_to=getattr(a, "compare_to", None), grade=grade, grade_reasons=why)
    print(f"[pm] package grade: {grade.upper()}" + ("  (" + "; ".join(why) + ")" if why else ""))
    print(f"[pm] package: {out['zip']}\n     sha256 {out['sha256']}  {out['size'] / 1e6:.1f} MB  admitted={out['admitted']}  dev-selfcheck={out['selfcheck']}")


def cmd_audio(a):
    """inspect / rebuild the timeline-aware audio of a dance's motion. No training, no robot: the joint curves and the ONNX are untouched - only the music is rebuilt."""
    from . import audio as AU
    d = _dance(a)
    npz = Path(a.npz) if getattr(a, "npz", None) else (d.run(a.run_id).motion_npz if (getattr(a, "run_id", None) or d.index().get("default_run")) else d.npz)
    plan = AU.plan_from_npz(npz)
    s = AU.summarize(plan)
    print(f"[pm] audio timeline of {npz}: {s['kind']}  {s['frames']} frames / {s['seconds']:.2f} s  (lead silence {s['lead_silence_frames']:g} frames, tail {s['tail_silence_frames']:g}, {len(s['scaled_segments'])} time-scaled segment(s))")
    if a.json:
        print(json.dumps(dict(plan=plan, summary=s), indent=1))
    if a.build or not npz.with_suffix(".pcm").is_file():
        try:
            found = AU.find_source(d.name, a.src) or {}
            print(f"[pm] music source: {found.get('kind', '-')} {found.get('path', '-')}")
            info = AU.build_for_npz(npz, d.name, a.src, a.out)
        except AU.AudioError as e:
            die(f"no audio for {d.name}: {e}", 6)
        c = info["check"]
        print(f"[pm] wrote {info['output']['path']}  {c['seconds']:.2f} s  peak {c['peak_dbfs']} dBFS  lead silence {c['lead_silence_samples']} samples  check {'OK' if c['ok'] else 'FAIL'}")
        if not c["ok"]:
            sys.exit(3)
        return
    meta = npz.with_suffix(".audio.json")
    if meta.is_file():
        m = json.loads(meta.read_text())
        print(f"[pm] existing {m['output']['path']}  {m['output']['seconds']:.2f} s  sha256 {m['output']['sha256'][:12]}  source {m.get('source', {}).get('kind', '-')}  ({m.get('copy', '-')})")
        print(f"     plan {m['plan_sha256'][:12]}  check {'OK' if (m.get('check') or {}).get('ok') else 'FAIL'}   (rebuild: ./pm audio {d.name} --build)")


def cmd_register(a):
    """copy the admitted final model of a run into the dance library (library/<name>/) for template packages."""
    from . import registry as REG
    from .package import grade_package
    run = _dance(a).run(getattr(a, "run_id", None))
    dcfg = load_cfg("deploy", a.deploy_cfg) if getattr(a, "deploy_cfg", None) else load_cfg("deploy", "cpp_g1_v4")
    grade, why = grade_package(run, dcfg, force_experimental=a.experimental)
    m = REG.register_dance_run(run, name=a.name, grade=grade, grade_reasons=why, allow_unadmitted=a.allow_unadmitted, force=a.force)   # admission checked inside registry.register
    print(f"[pm] registered '{m['name']}' ({m['grade'].upper()}, admitted={m['admitted']}): {m['dir']}  window {m['window_s']:g} s" + ("  (" + "; ".join(m["grade_reasons"]) + ")" if m["grade_reasons"] else ""))


def cmd_bundle(a):
    """`pack` (and its alias `bundle`): ONE template package from library models. See package.bundle / package.pack_interactive."""
    from .package import bundle, size_md, pack_summary, pack_interactive
    dcfg = load_cfg("deploy", a.deploy_cfg) if getattr(a, "deploy_cfg", None) else load_cfg("deploy", "cpp_g1_v4")
    names = list(a.names or [])
    if getattr(a, "dances", None):
        names += [x.strip() for x in a.dances.split(",") if x.strip()]
    if not names:
        names = pack_interactive()
    chords = {}
    for kv in (getattr(a, "chords", None) or "").split(","):
        if kv.strip():
            n, _, c = kv.partition(":")
            if not c:
                die(f"--chords wants name:KEY+KEY[,name:KEY+KEY]: '{kv}'", 6)
            chords[n.strip()] = c.strip()
    off = [x.strip() for x in (getattr(a, "disable", None) or "").split(",") if x.strip()]
    music: dict = {}
    for opt, key, cast in (("music", "src", str), ("music_offset", "offset_s", float), ("music_volume", "volume", int)):
        for kv in (getattr(a, opt, None) or []):
            n, _, v = kv.partition("=")
            if not v:
                die(f"--{opt.replace('_', '-')} wants name=VALUE: '{kv}'", 6)
            try:
                music.setdefault(n.strip(), {})[key] = cast(v.strip())
            except ValueError:
                die(f"--{opt.replace('_', '-')} {kv}: not a valid number", 6)
    out = bundle(names, dcfg, out_dir=Path(a.out) if a.out else None, pname=a.pkg_name, chords=chords, experimental=a.experimental, allow_unadmitted=a.allow_unadmitted,
                 build_check=False if a.no_build_check else None, disable=off, music=music, root_name=getattr(a, "root_name", None) or "partymimic_cpp")
    print(pack_summary(out))
    print("[pm] package size (exact):\n" + size_md(out["size_table"]))


def cmd_library(a):
    from .package import list_library
    print(list_library(as_json=getattr(a, "json", False)))


def cmd_dance_entry(a):
    """YAML block (+ sha256) and copy commands to add a REGISTERED model to an installed package without recompiling; --apply edits an unzipped package directory on the PC."""
    from .package import dance_entry
    r = dance_entry(a.name, load=a.load, config=Path(a.config) if a.config else None, apply_dir=Path(a.apply) if a.apply else None)
    print(f"# dance '{r['name']}'  load chord {r['load']}  window {r['window_s']:g} s  grade {r['grade']}  admitted={r['admitted']}")
    for n in r["notes"]:
        print("# NOTE:", n)
    print("# ---- append to the `dances:` list of config.yaml (before `modes:`) ----\n" + r["block"] + "# ---- commands ----\n" + "\n".join(r["commands"]))
    if r.get("applied"):
        print(f"# APPLIED to {r['applied']} (assets/{r['name']}/ copied, YAML block appended): copy the package directory to the robot, then ./build/partymimic check && ./start.sh --restart")


def cmd_pack_info(a):
    from .package import pack_info, pack_info_text
    i = pack_info(Path(a.zip))
    print(json.dumps(i, indent=1, ensure_ascii=False) if a.json else pack_info_text(i))
    sys.exit(1 if i["problems"] else 0)


def cmd_models(a):
    from . import registry as REG
    ms = REG.list_models()
    print(f"library: {REG.registry_root()}")
    for m in ms:
        print(f"  {m['name']:<28} {m['grade'] or '?':<13} admitted={m['admitted']}  window {m['window_s']}s  <- {m['dance']}/{m['run']} it{m['iteration']}  {m['registered']}")
    if not ms:
        print("  (empty)")


def cmd_quality(a):
    from .report import run_quality
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    its = [int(x) for x in a.its] if a.its else None
    out = run_quality(run, its=its, n_perturb=a.n_perturb, procs=a.procs, video=not a.no_video, log=Logger(run.logs / "quality.log"))
    print(f"[pm] quality report: {out['report']}\n     quad replay video: {out['video']}\n     models: {out['models']}")


def cmd_validate(a):
    """unified independent validation of the final model (report only; never changes the admission): reports/UNIFIED_EVAL.md."""
    from . import unieval
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    if a.it and not (run.final / f"assets/it{a.it:06d}/policy.onnx").exists():
        from .post import export_model
        export_model(run, a.it, _eval_cfg(a, run), _deploy_cfg(a, run), Logger(run.logs / "post.log"))
    res = unieval.validate(run, cfg_name=a.cfg, it=a.it, conds=a.conds, n_ref=a.n_ref, n_real=a.n_real, procs=a.procs, traces=a.traces, phase_aware=getattr(a, "phase_aware", False))
    v = res.get("verdict") or {}
    print(f"[pm] unified validation: {run.reports / 'UNIFIED_EVAL.md'}\n     {res['by_group']['all']['n']} runs; existing survival gates (independent set): "
          f"{'PASS' if v.get('existing_gates_pass') else 'FAIL'}; 5 mm penetration guard: {'PASS' if v.get('penetration_guard_pass') else 'FAIL'}; (report only: admission unchanged)")
    sys.exit(1 if (getattr(a, "strict", False) and not v.get("existing_gates_pass")) else 0)


def cmd_replay(a):
    """quad-panel replay video only (rollouts are produced if missing)."""
    from .post import export_model
    from .report import default_models, make_rollouts
    from .replay import render_quad
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    ecfg, dcfg = _eval_cfg(a, run), _deploy_cfg(a, run)
    its = sorted([int(x) for x in a.its] if a.its else default_models(run, ecfg))
    qdir = run.reports / "quality"
    files = make_rollouts(run, its, qdir, 0, a.procs, ecfg, dcfg, Logger(run.logs / "quality.log"))
    out = render_quad(d, [(f"it{i}", files[i][0]) for i in its], qdir / f"{d.name}_quad_replay.mp4", qdir / f"{d.name}_quad_sheet.png")
    print(f"[pm] replay: {out['video']}  sheet: {out['sheet']}")


def _auto_snapshot(run: Run):
    """reproducibility snapshot at training start / resume: a failure only warns (never blocks training)."""
    try:
        from .repro import snapshot
        snapshot(run, log=Logger(run.logs / "repro.log", echo=False))
    except Exception as e:
        say(f"[pm] WARNING: repro snapshot failed (training continues): {e!r}")


def cmd_snapshot(a):
    from .repro import format_verify, snapshot, verify
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    if a.verify:
        res = verify(run, keep=a.keep)
        print(format_verify(res))
        sys.exit(0 if res["result"] == "PASS" else 1)
    man = snapshot(run, force=a.force)
    out = run.root / "repro"
    print(f"[pm] repro snapshot: {out}\n     HEAD {man['head'][:12]}  train.patch {man['patches']['train.patch']['sha256'][:12]} ({man['patches']['train.patch']['bytes']} B)  deploy.patch {man['patches']['deploy.patch']['sha256'][:12]}\n"
          f"     untracked files {man['untracked']['copied']} ({man['untracked']['bytes']} B), skipped {len(man['untracked']['skipped'])}; legacy src/tools diff sha12 {man['legacy_src_tools_diff_sha12']}\n"
          f"     rebuild instructions: {out / 'REPRODUCE.md'}   verify: ./pm snapshot {d.name} --verify")


def cmd_refprep(a):
    """dance-independent reference preprocessing (ankle-roll soft limit / root-foot consistency / ground calibration / joint-velocity limit); new files only, `prepare` unchanged."""
    from .refprep import api as RA
    d = _dance(a)
    if not (Path(a.src) if a.src else d.npz).exists():
        die(f"{a.src or d.npz} not found: run `./pm prepare {d.name}` first")
    opt = RA.Options(ankle_margin=a.ankle_margin, ankle_knee=a.ankle_knee, vel_limit=a.vel_limit, ground=a.ground, fix_root=a.fix_root, params=a.params)
    if not opt.active():
        die("refprep: nothing to do; give at least one of --ankle-margin / --vel-limit / --fix-root / --ground")
    r = RA.run(d, a.tag, opt, src=a.src, force=a.force)
    if r.get("reused"):
        print(f"[pm] refprep outputs exist (use --force): {r['paths']['padded_npz']}"); return
    print(f"[pm] refprep OK: {r['paths']['npz']}\n     padded training clip (use as run motion_dir): {r['paths']['padded_dir']}\n     report: {r['metrics'].get('report')}\n     metrics: {r['report_dir'] / 'metrics.json'}")


def cmd_postprocess(a):
    """opt-in reference post-processing (smooth / velocity / ankle / contact / slip / root / ground; named profiles) with a mandatory before/after report. New files only; OFF unless called."""
    from .postprocess import api as PA, config as PC
    t = a.target; p = Path(t)
    if t.endswith(".npz") or p.is_file():
        src = p.resolve(); name = a.name or src.stem
        if name.endswith("_padded"):
            die(f"{src.name} is a padded clip: give the unpadded native 50 Hz clip (the padded twin is written automatically)")
    else:
        d = _dance(argparse.Namespace(dance=t)); src = Path(a.src) if a.src else d.npz; name = d.name
    core.valid_dance(name)
    if not src.exists():
        die(f"{src} not found: run `./pm prepare {name}` first (or give an .npz path)")
    try:
        over = dict(root_mode=a.pp_root_mode, tag=a.tag or "", selfcol_clearance_mm=a.pp_selfcol_clearance, selfcol_adaptive=not a.pp_selfcol_fixed)
        for k, arg in (("dyn_mode", "pp_dyn_mode"), ("dyn_vz", "pp_dyn_vz"), ("dyn_tilt", "pp_dyn_tilt"), ("dyn_swing", "pp_dyn_swing"), ("dyn_yaw", "pp_dyn_yaw"), ("map_dir_cos", "pp_map_dir_cos")):
            if getattr(a, arg, None) is not None:
                over[k] = getattr(a, arg)
        if getattr(a, "pp_map_detect_only", False):
            over["map_repair"] = False
        plan = PC.resolve(a.profile, a.pp_steps, **over)
    except ValueError as e:
        die(str(e))
    r = PA.run(src, name, plan, force=a.force, video=a.video, allow_qa_fail=a.allow_qa_fail, labels=not a.no_labels, params=a.params)
    if r.get("reused"):
        print(f"[pm] postprocess outputs exist (use --force): {r['paths']['padded_npz']}"); return
    if r.get("analysis_only"):
        print(f"[pm] postprocess contact identification only (no motion written): {r['report_dir']}"); return
    m = r["metrics"]; bad = [i["name"] for i in m["invariants"] if not i["passed"]]
    print(f"[pm] postprocess {plan.status.upper()} OK ({plan.profile}: {'+'.join(plan.steps)}): invariants {sum(i['passed'] for i in m['invariants'])}/{len(m['invariants'])}{' FAILED ' + str(bad) if bad else ''}\n     motion: {r['paths']['npz']}\n"
          f"     padded training clip (use as run motion_dir): {r['paths']['padded_dir']}\n     report: {m.get('report')}\n     metrics: {r['report_dir'] / 'metrics.json'}")


def cmd_motionproc(a):
    """unified motion processing (phase labels / dynamics diagnostics / refine / recon); thin wrapper of pmpipe.motionproc.cli.run_cli. The source NPZ is only read; outputs go to a NEW directory."""
    from .motionproc import cli as MPC
    d = _dance(a); src = Path(a.src) if a.src else d.npz
    if not src.exists():
        die(f"{src} not found: run `./pm prepare {d.name}` first (or give --in NPZ)")
    out = Path(a.out) if a.out else d.motions / f"{d.name}_mp"
    cfg = MPC.build_cfg(a.cfg, a.set, a.recon_target, a.no_padded, a.no_figs, a.name or d.name, True if a.write_npz else None)
    rep = MPC.run_cli(src, out, a.steps, cfg)
    print(f"[pm] motionproc OK: flights {[tuple(f['window']) for f in rep['summary']['flights']]}, warnings {len(rep['warnings'])}\n     report: {out / 'report.md'}\n     outputs: {json.dumps({k: v for k, v in rep['outputs'].items() if isinstance(v, str)}, ensure_ascii=False)}")


def cmd_scan(a):
    """prepare + analyse every dance in the dataset root, rank difficulty, flag data defects, pick ONE low-difficulty dance for the default recipe."""
    from .scan import scan
    out = scan(a.dances or None, force=a.force)
    print(f"[pm] scan report: {out['report']}\n     difficulty order (easy -> hard): {' < '.join(out['order'])}\n     chosen: {out['selection']['chosen']} (runner-up {out['selection']['runner_up']}); start with `./pm run {out['selection']['chosen']} --iters 40000`")


def _cr_params(a):
    from .contact_refine.config import Params
    p = Params()
    for kv in (getattr(a, "set", None) or []):
        k, v = kv.split("=", 1); cur = getattr(p, k); setattr(p, k, (v in ("1", "true", "True")) if isinstance(cur, bool) else type(cur)(v))
    return p


def cmd_contact_refine(a):
    """dance-independent contact identification + ground calibration + planted-foot root/leg-IK refinement + pre-registered data QA gate (writes NEW files only)."""
    from .contact_refine import api, report as RPT
    d = _dance(a); p = _cr_params(a); src = a.src
    if not (Path(src) if src else d.npz).exists():
        die(f"{src or d.npz} not found: run `./pm prepare {d.name}` first")
    if a.analyze_only:
        r = api.analyze_cmd(d, p, src, focus=a.focus)
        s = r["summary"]; c = s["contacts"]
        print(f"[pm] contact-refine analyze-only: {r['outdir']}\n     ground curve {s['ground']['range_mm'][0]:.0f}..{s['ground']['range_mm'][1]:.0f} mm; stance L/R {c['stance_frac'][0]:.2f}/{c['stance_frac'][1]:.2f}; true flight frames {c['flight_true_frames']} "
              f"(naive both-feet-gt25mm flight {s['naive_both_feet_gt25mm_over_z0_frac']:.2f}); focus window {s['focus_window']}")
        return
    r = api.refine_dance(d, p, force=a.force, src=src)
    if r.get("reused"):
        print(f"[pm] contact-refine outputs exist (use --force): {r['paths']['padded_npz']}\n     verdict {r['verdict']['verdict']}"); return
    diag, fd = api.diagnose(d, r, a.focus)
    if a.video:
        api.make_videos(d, r["outdir"], r["M"], a.focus, full=not a.no_full_video)
    extra = json.loads((r["outdir"] / "report_extra.json").read_text()) if (r["outdir"] / "report_extra.json").exists() else {}
    rp = RPT.write_report(r["outdir"], d.name, a.focus, extra)
    v = r["verdict"]
    print(f"[pm] contact-refine {v['verdict']} ({v['n_pass']}/{v['n_gates']}; failed {v['failed']})\n     refined: {r['paths']['padded_npz']}\n     qa_verdict: {r['outdir'] / 'qa_verdict.json'}\n     report: {rp}")


def cmd_contact_qa(a):
    """re-judge an existing <dance>_contactfix.npz against the original with the frozen QA gate -> qa_verdict.json (exit code 0 = PASS, 1 = FAIL)."""
    from .contact_refine import api
    d = _dance(a); v, res = api.qa_existing(d, _cr_params(a), a.src, a.fixed)
    for g in v["gates"]:
        print(f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['id']}: {g['value']} {g['op']} {g['threshold']} {g['unit']}")
    print(f"[pm] contact-qa {v['verdict']} ({v['n_pass']}/{v['n_gates']}) -> {api.out_dir(d.name) / 'qa_verdict.json'}")
    sys.exit(0 if v["verdict"] == "PASS" else 1)


def cmd_ground_calibrate(a):
    """ item 1: automatic ground calibration of an EXISTING reference clip (root Z only, new derived files only) + pre-registered data QA gate."""
    from . import groundcal as GC
    p = _cr_params(a)
    res = GC.run(a.dance, clip=a.clip, tag=a.tag, force=a.force, mode=a.mode, p=p)
    for g in res["gates"]:
        print(f"  [{'PASS' if g['ok'] else 'FAIL'}] {g['name']}: {json.dumps(g['value'], ensure_ascii=False, default=str)}")
    m = res["metrics"]
    print(f"[pm] ground-calibrate {'PASS' if res['ok'] else 'FAIL'}: ground {m['ground_range_mm']} mm, dz {m['dz_mm']}, lift {m['max_lift_mm']} mm, "
          f"support hover {m['support_hover_before_mm'].get('p50')} -> {m['support_hover_after_mm'].get('p50')} mm")
    if res["ok"]:
        print(f"     {res['paths']['npz']}\n     {res['paths']['padded_npz']}\n     {Path(res['paths']['npz']).parent / 'GROUNDCAL.json'}")
    else:
        sys.exit(1)


def cmd_finetune(a):
    """fine-tune an existing run's full-state checkpoint on another reference-motion directory (tmux + supervisor + eval daemon). See finetune.py."""
    from . import finetune as FT
    d = _dance(a)
    if not a.run_id:
        die("--run-id is required (e.g. ft_orig)")
    out = FT.launch(d, a.from_ckpt, a.motion_dir or str(d.padded_dir), a.run_id, a.iters, seed=a.seed, lr=a.lr, mode=a.mode, base_run=a.base_run, num_envs=a.num_envs, gpu=a.gpu,
                    ckpt_every=a.ckpt_every, last_every=a.last_every, eval_every=a.eval_every, eval_also=a.eval_also, after=a.after, no_eval=a.no_eval, note=a.note or "")
    print(f"[pm] fine-tune started in tmux session {out['session']} (windows train/eval/monitor); target it{out['target']}; log {out['log']}\n     attach: tmux attach -t {out['session']}   status: ./pm ftstatus {a.dance} --run-id {a.run_id}")


def cmd_ftstatus(a):
    from . import finetune as FT
    d = _dance(a)
    print(FT.status(d.run(a.run_id)))


def cmd_analyze(a):
    from .analyze import analyze_logs, analyze_training
    d = _dance(a)
    run = d.run(getattr(a, "run_id", None))
    if a.logs:
        analyze_logs(run, a.logs, a.onnx, a.mode)
    p = analyze_training(run)
    print("[pm] training analysis:", p)


# ============================================================================================================================= run (one-click offline pipeline)
def cmd_run(a):
    d = _dance(a)
    from .postprocess import config as PPC
    pp = PPC.plan_from_args(a)  # None unless --postprocess / --pp-steps was given (post-processing is OFF by default)
    auto_rid = False
    if pp is not None:
        from .postprocess import runhook
        auto_rid = not a.run_id
        a.run_id = runhook.run_id_for(pp, a.run_id)  # never the formal run name
    tname = getattr(a, "train_cfg", None) or "robust_d_v1"
    target = getattr(a, "iters", None) or (100 if getattr(a, "smoke", False) else load_cfg("train", tname)["iterations"])
    from .preflight import needs_g1_checkpoint, require_g1
    require_g1(checkpoint=needs_g1_checkpoint(_find_run(a), target), context=f"pipeline {d.name}")
    if not a.foreground:
        # re-exec ourselves inside tmux window `pipeline` so it survives the terminal
        run_id = a.run_id or ("smoke" if a.smoke else None)
        args = " ".join(shell_quote(x) for x in sys.argv[2:]) + (f" --run-id {a.run_id}" if auto_rid else "") + " --foreground"
        tcfg = load_cfg("train", getattr(a, "train_cfg", None) or "robust_d_v1")
        rid = run_id or tcfg["name"]
        idx = d.index()
        run = d.run(rid) if rid in idx["runs"] else (d.run("legacy") if ("legacy" in idx["runs"] and not run_id) else None)
        sess = live_session(run) if run else None
        sess = sess or (f"pm-{d.name}" + ("" if rid == tcfg["name"] else f"-{rid}"))
        if "pm-pipeline" in tmux_windows(sess):
            say(f"[pm] pipeline window already running in tmux session {sess}: `tmux attach -t {sess}` (log: results/{d.name}/logs/pipeline.log)")
            return
        res = tmux_window(sess, "pm-pipeline", f"{PM_ENV}; {REPO / 'pm'} run {args} 2>&1 | tee -a {d.dir}/logs/pipeline.stdout")
        say(f"[pm] one-click pipeline started in tmux session '{sess}' window 'pm-pipeline' ({res}).  Follow: tmux attach -t {sess}   |   ./pm status {d.name}")
        (d.dir / "logs").mkdir(parents=True, exist_ok=True)
        return
    log = Logger(d.dir / "logs" / "pipeline.log")
    log(f"=== pm run {d.name} start  iters={a.iters} smoke={a.smoke} ===")
    from .prepare import prepare
    meta = prepare(d, a.source, allow_long=getattr(a, "allow_qa_fail", False))
    log("prepare done", qa=meta.get("qa_verdict"))
    pre = _find_run(a)
    if pp is None and pre is not None:
        verify_run_motion_binding(pre, d, meta)  # also guards the existing-checkpoint gate-recompute path (no start_training call)
    if pp is not None:  # opt-in post-processed reference -> run bound to the new motion dir (EXPERIMENTAL); the original motion files are untouched
        from .postprocess import runhook
        runhook.attach(d, a.run_id, getattr(a, "train_cfg", None) or "robust_d_v1", pp, log=log)
    # ---- STAGED training. The short-run gate used to run *while* the full 40000-iteration job was already training (race: a FAIL could arrive after
    # thousands of wasted iterations, and a late/missed check let training continue unchecked). Now stage 1 trains ONLY to the gate iteration and stops
    # (supervisor marker `gate_stage_done`); the gate is evaluated on that checkpoint; stage 2 (resume to the full target) is started ONLY on PASS.
    ecfg0 = _eval_cfg(a)
    gate_it = ecfg0.get("short_gate", {}).get("iters", 2000)
    tcfg0 = load_cfg("train", getattr(a, "train_cfg", None) or "robust_d_v1")
    target0 = a.iters or (100 if a.smoke else tcfg0["iterations"])
    a_train = argparse.Namespace(**{**vars(a), "foreground": False})
    pre = _find_run(a)  # existing run (if any) decides whether a gate is still pending
    gate_pending = not (a.no_gate or a.smoke or target0 <= gate_it or (pre is not None and pre.done("gate_pass")))
    if gate_pending:
        # ----  adaptive gate: observation points = the periodic-evaluation iterations (default 2000 grid, no eval-config change). A point that does not pass is NOT a fail by
        # itself: while the graded signals (survived fraction of the dance, tracking error on the alive frames) are improving the run is extended by one more `every` iterations,
        # up to a cap that grows with the dance length. Numeric / reward-hack failures, collapse, or no improving trend (patience) still stop the run. See gate_decide().
        every = int(ecfg0.get("periodic", {}).get("every", 2000))
        dance_s = _dance_seconds(d)
        pa_gate = bool((ecfg0.get("phase_aware") or {}).get("enabled"))   #  opt-in (eval config `phase_aware.enabled`); default off =  behaviour bit for bit
        dyn = False
        if pa_gate:
            from .evalpa import find_sidecar, load_side, is_dynamic
            from .core import REPO as _R  # noqa: F401
            sc = find_sidecar(d.padded_npz)
            if sc is not None:
                import numpy as _np
                with _np.load(d.padded_npz, allow_pickle=True) as z:
                    dyn = is_dynamic(load_side(sc, len(z["joint_pos"])), z["body_quat_w"][:, 0])["dynamic"]
            log(" phase-aware gate", sidecar=str(sc), dynamic_motion=dyn)
        points, cap_it, every = gate_observation_plan(ecfg0, dance_s, target0, dyn=dyn)
        log(" adaptive short-run gate", points=points, cap_it=cap_it, dance_s=round(dance_s, 1), full_target=target0,
            pass_only_at_end=bool((ecfg0.get("short_gate") or {}).get("pass_only_at_end")))
        a_train.marker = "gate_stage_done"
        run, prev, table, verdict = pre, [], [], "CONTINUE"
        for it in points:
            it_pre = run.iteration() if run is not None else 0
            if run is not None and it_pre >= it and (run.train / f"ckpt_{it:06d}.pt").exists():
                run.mk()  # this stage was already trained earlier (interrupted pipeline): only the decision is recomputed
            else:
                if run is not None and run.marker("gate_stage_done").exists():
                    run.marker("gate_stage_done").unlink()
                run = start_training(a_train, it, resume=it_pre > 0)
                run.mark("gate_stage_started")
                _wait_stage(run, d, "gate_stage_done", log)
            # the stage trainer is finished: free its tmux window (a lingering window would make the next stage think training is "already running")
            s1 = live_session(run)
            if s1 and "train" in tmux_windows(s1):
                tmux_kill_window(s1, "train")
            log(f"gate it{it}: deciding from checkpoint evaluation (existing files are reused; no training in this step)")
            verdict, why, m, ev = _gate_on_checkpoint(run, d, it, cap_it, prev, log, phase_aware=pa_gate)
            verdict, why = gate_ladder_verdict(verdict, why, it, points, ecfg0)
            table.append((it, verdict, why, m))
            (run.reports / "SHORT_RUN_GATE.md").write_text(format_gate_report(table, cap_it, dance_s))
            log(f"gate it{it}: {verdict}", reasons=why)
            if verdict != "CONTINUE":
                break
            prev.append((it, ev, bool((m.get("progress") or {}).get("ok"))))
        if verdict != "PASS":
            if verdict == "CONTINUE":  # the cap was reached without a decision (cannot happen with gate_decide's cap rule; kept as a safety net)
                verdict = "FAIL"
            run.mark("gate_fail"); log("short-run gate FAIL -> training NOT continued (stays at it%d). see reports/SHORT_RUN_GATE.md" % run.iteration())
            cmd_stop(argparse.Namespace(dance=a.dance, run_id=run.id))
            die(f"short-run gate failed at it{table[-1][0]}: no further iterations are spent before the cause is understood", 9)
        run.mark("gate_pass"); log("short-run gate PASS -> auto-continue to full target", gate_it=table[-1][0], target=target0)
        a_train.marker = None
        run = start_training(a_train, target0, resume=True)
    else:
        run = start_training(a_train, a.iters)
    ecfg = _eval_cfg(a, run)
    log("waiting for training", target=run.manifest().get("iterations"), it=run.iteration())
    from .preflight import DETERMINISTIC_FAILURE_RC, fatal_error_text, read_fatal_error
    while not run.done("train_done"):
        time.sleep(30)
        fatal = read_fatal_error(run)
        if fatal:
            die(fatal_error_text(fatal), DETERMINISTIC_FAILURE_RC)
        if run.done("gate_fail"):
            die("short-run gate failed earlier: refusing to continue training", 9)
        sess = live_session(run)
        if not train_procs(run.train) and not _supervisor_alive(run, d) and not (sess and "train" in tmux_windows(sess)) and not run.done("train_done"):
            die("training is neither running nor finished (supervisor window gone). Re-run `./pm resume` / `./pm run`", 10)
    log("training done", it=run.iteration())
    if getattr(a, "stop_after", None) == "train":
        return
    # legacy (pre-pipeline) orchestrator may still be running its own post chain on the same results: wait for it, never run two at once
    sess = live_session(run)
    if run.meta.get("layout") == "flat" and sess and "pipeline" in tmux_windows(sess) and not (os.environ.get("TMUX_PANE") and False):
        legacy = (run.dance.dir / "scripts/ythn_pipeline.py").exists()
        if legacy and not run.done("post_done"):
            log("legacy ythn_pipeline.py is still orchestrating: waiting for its post_done")
            while not run.done("post_done") and "pipeline" in tmux_windows(sess):
                time.sleep(30)
    while not run.done("eval_done"):
        time.sleep(20)
        if live_session(run) is None or "eval" not in tmux_windows(live_session(run)):
            sh([PY, "-m", "pmpipe.evald", "--dance", d.name, "--run-id", run.id, "--once"], env=py_env({"PYTHONPATH": f"{REPO / 'pipeline'}:{REPO / 'src'}"}))
            run.mark("eval_done")
    log("evaluation done")
    if getattr(a, "stop_after", None) == "eval":
        return
    from .post import select_and_validate
    dcfg = _deploy_cfg(a, run)
    adm = select_and_validate(run, ecfg, dcfg, Logger(run.logs / "post.log"), procs=a.procs)
    log("admission", status=adm["real_robot_admission"], final=adm.get("final", {}).get("iteration"))
    from .package import grade_package, package
    from .analyze import analyze_training
    pk = None
    grade, why = grade_package(run, dcfg, force_experimental=getattr(a, "experimental", False))
    log(f"package grade: {grade}", reasons=why)
    if getattr(a, "no_package", False):
        log("--no-package: packaging skipped on request (run `./pm package` separately once the deploy config is ready)", admission=adm["real_robot_admission"])
    elif adm["real_robot_admission"] == "PASS" or a.smoke:
        pk = package(run, dcfg, allow_unadmitted=a.smoke and adm["real_robot_admission"] != "PASS", grade=grade, grade_reasons=why)
    else:
        log("NOT packaging: admission not PASS (Sim2Sim/parity/eval). Inspect reports/SELECTION_REPORT.md")
    analyze_training(run)
    qual = None
    try:
        from .report import run_quality
        qual = run_quality(run, log=Logger(run.logs / "quality.log"), eval_cfg=ecfg, deploy_cfg=dcfg)
        log("quality report", report=qual["report"])
    except Exception as e:  # the quality report must never block admission / packaging
        log("WARNING: quality report failed (admission/package unaffected):", repr(e))
    summary = [f"== pm run {d.name} finished ==", f"admission : {adm['real_robot_admission']} (final it{adm.get('final', {}).get('iteration')})",
               f"report    : {run.reports / 'SELECTION_REPORT.md'}", f"analysis  : {run.analysis / 'TRAINING_ANALYSIS.md'}", f"quality   : {qual['report'] if qual else '-'}", f"package   : {pk['zip'] if pk else '-'}"]
    log("\n".join(summary))
    print("\n".join(summary))
    sys.exit(0 if (pk and adm["real_robot_admission"] == "PASS") or a.smoke or (getattr(a, "no_package", False) and adm["real_robot_admission"] == "PASS") else 5)



def _find_run(a) -> Run | None:
    """The run `pm run` would use, if it already exists (no creation)."""
    d = _dance(a)
    idx = d.index()
    tname = getattr(a, "train_cfg", None) or "robust_d_v1"
    rid = getattr(a, "run_id", None) or ("smoke" if getattr(a, "smoke", False) else None)
    if rid and rid in idx["runs"]:
        return d.run(rid)
    if not rid and (tname in idx["runs"] or "legacy" in idx["runs"]):
        return d.run(tname if tname in idx["runs"] else "legacy")
    return None


def _supervisor_lines(ps_out: str, dance: str, run_id: str | None = None) -> list[str]:
    """`ps -eo comm=,args=` lines of live pmpipe.supervisor processes of a dance (of one run, if given)."""
    out = []
    for line in ps_out.splitlines():
        comm, _, args = line.strip().partition(" ")
        toks = args.split()
        if not comm.startswith("python") or "-m" not in toks:
            continue
        i = toks.index("-m")
        if toks[i + 1: i + 2] != ["pmpipe.supervisor"] or dance not in toks or (run_id is not None and run_id not in toks):
            continue
        out.append(line)
    return out


def _supervisor_procs(dance: str, run_id: str | None = None) -> list[str]:
    """Live pmpipe.supervisor processes of a dance. `pgrep -f` alone is not enough: the tmux window's shell keeps the
    supervisor's command line in its own argv and sleeps after the supervisor exits, so a finished run's window would look
    alive forever (and a stale window made `pm run` attach to a trainer that does not exist)."""
    r = subprocess.run(["ps", "-ww", "-eo", "comm=,args="], capture_output=True, text=True)  # -ww: the full command line (--run-id) must not be cut
    return _supervisor_lines(r.stdout, dance, run_id)


def _supervisor_alive(run: Run, d: Dance) -> bool:
    return bool(_supervisor_procs(d.name, run.id))


def _wait_stage(run: Run, d: Dance, marker: str, log, poll: int = 20):
    """Block until the stage-1 supervisor wrote `marker`; abort if the supervisor/trainer vanished without it (never silently proceed)."""
    gone = 0
    while not run.done(marker):
        time.sleep(poll)
        alive = bool(train_procs(run.train)) or _supervisor_alive(run, d)
        gone = 0 if alive else gone + 1
        from .preflight import DETERMINISTIC_FAILURE_RC, fatal_error_text, read_fatal_error
        fatal = read_fatal_error(run)
        if fatal:
            die(fatal_error_text(fatal), DETERMINISTIC_FAILURE_RC)
        if gone >= 6:
            die(f"stage-1 training ended without marker '{marker}' (supervisor aborted?). See {run.logs / 'supervisor.log'}; fix and re-run `./pm run`", 10)
    log("stage 1 finished", it=run.iteration())


def _gate_on_checkpoint(run: Run, d: Dance, it: int, cap_it: int, prev: list, log, timeout_s: int = 3 * 3600, phase_aware: bool = False) -> tuple[str, list, dict, dict]:
    """Wait for the (daemon's) evaluation of ckpt_<it> + baseline, then apply gate_decide(). Missing evaluation => run it here; never default to PASS.
    Returns (verdict PASS|CONTINUE|FAIL, reasons, metrics, evaluation json)."""
    need = [run.eval / "ckpt_000000.json", run.eval / f"ckpt_{it:06d}.json"]
    t0 = time.time()
    while not all(p.exists() for p in need):
        sess = live_session(run)
        if time.time() - t0 > 600 and not (sess and "eval" in tmux_windows(sess)):
            log("eval daemon not running: evaluating the gate checkpoint here")
            sh([PY, "-m", "pmpipe.evald", "--dance", d.name, "--run-id", run.id, "--once"], env=py_env({"PYTHONPATH": f"{REPO / 'pipeline'}:{REPO / 'src'}"}))
            if not all(p.exists() for p in need):
                return "FAIL", ["evaluation result missing: treated as FAIL"], {}, {}
            break
        if time.time() - t0 > timeout_s:
            return "FAIL", [f"waiting for the evaluation timed out ({timeout_s}s): treated as FAIL"], {}, {}
        time.sleep(20)
    e0, e1 = read_json(run.eval / "ckpt_000000.json"), read_json(run.eval / f"ckpt_{it:06d}.json")
    rows = [r for r in run.train_rows() if int(float(r["iteration"])) <= it]
    verdict, why, m = gate_decide(it, e1, e0, prev, rows, cap_it, phase_aware=phase_aware)
    return verdict, why, m, e1


# -----------------------------------------------------------------------------------------------------------------------------  adaptive short-run gate (pure functions)
# Thresholds are dance-independent (fractions of the dance, relative errors); chosen on the 4 admitted dances' histories + negatives, see the  gate study.
GATE = dict(
    pass_combined_gain=5.0,   # legacy criteria (unchanged): combined >= baseline + 5, robust survival >= baseline - 0.02, balance >= baseline, nominal MPJPE <= baseline, ...
    pass_robust_slack=0.02,
    sim_rew_max=1.2,          # no-reward-hack check (unchanged)
    collapse_drop=0.25,       # immediate FAIL: nominal survived fraction > 0.25 below the pretrained baseline (divergence / wrong data)
    prog_frac=0.10,           # CONTINUE: >= 10 % of the headroom (1 - baseline survived fraction) closed vs the baseline ...
    prog_err=0.10,            # ... or the tracking error on the alive frames >= 10 % lower than the baseline's (survived fraction not lower)
    prog_step_frac=0.02,      # later points compare with the PREVIOUS point: +0.02 survived fraction ...
    prog_step_err=0.03,       # ... or 3 % lower error
    patience=2,               # consecutive observation points without progress => FAIL
    sec_per_cap_unit=20.0,    # cap = every * (1 + ceil(dance_seconds / 20)) iterations
    # ----  phase-aware gate (opt-in; none of these is used unless `phase_aware=True` / `dyn` is passed) ----
    dyn_cap_mult=2,           # cap of a motion with a high-dynamic window = dyn_cap_mult x the length-based cap ...
    dyn_cap_floor_it=8000,    # ... and never below this many iterations a 4.5 s dance: 4000 -> 8000; a 36.9 s dance: 6000 -> 12000). Evidence: the 4.5 s dance's 4000 it cost 0.18 h and the cap hit while "still
                              # improving"; the longer dance's term_frac only began to fall after it 3000 (0.45 -> 0.16 @3-4k -> 0.03 @6k). 8000 it ~ 0.4 h at the short-dance speed.
    pa_prog_frac=0.10,        # phase-aware progress vs the baseline: >= 10 % of the headroom of ANY of reach_frac / flight retention / CoM-rise retention / rotation retention closed ...
    pa_prog_step=0.03,        # ... vs the previous point: +0.03 absolute of any of them
    pa_pass_score_gain=5.0,   # PASS: phase_score >= baseline + 5 (replaces `combined >= baseline + 5`)
)
PA_KEYS = ("reach_frac", "flight_duration_retention", "com_rise_retention", "rot_retention_window")


def gate_cap_iterations(dance_s: float, every: int = 2000, p: dict = GATE, dyn: bool = False) -> int:
    """observation cap of the adaptive gate.  Default (dyn=False) is the  rule, unchanged.   opt-in `dyn=True` (the motion contains a flight / flip window, see
    evalpa.is_dynamic): max(dyn_cap_mult x the length-based cap, dyn_cap_floor_it) -- the shorter and more dynamic a motion is, the LESS budget the  rule gave it."""
    import math
    base = int(every * (1 + math.ceil(max(dance_s, 1.0) / p["sec_per_cap_unit"])))
    if not dyn:
        return base
    cap = max(int(p["dyn_cap_mult"] * base), int(p["dyn_cap_floor_it"]))
    return int(math.ceil(cap / every) * every)


def gate_observation_plan(ecfg: dict, dance_s: float, target: int, dyn: bool = False) -> tuple[list[int], int, int]:
    """Adaptive-gate observation points. Default is the frozen  length-based rule.

    An opt-in eval config may set short_gate.points to an exact ladder and require
    the same target as its last point. This changes only that run's frozen eval
    config, never the training recipe or the default gate.
    """
    every = int((ecfg.get("periodic") or {}).get("every", 2000))
    short = ecfg.get("short_gate") or {}
    first = int(short.get("iters", 2000))
    custom = short.get("points")
    if custom is None:
        cap = min(gate_cap_iterations(dance_s, every, dyn=dyn), max(target, 0))
        return (list(range(first, cap + 1, every)) or [first]), cap, every
    points = [int(x) for x in custom]
    if not points or points[0] != first or points != sorted(set(points)):
        die(f"short_gate.points must be strictly increasing and start at short_gate.iters={first}: {points}")
    if target != points[-1]:
        die(f"short_gate.points ladder ends at {points[-1]}, so --iters must be {points[-1]} (got {target})")
    return points, points[-1], every


def gate_ladder_verdict(verdict: str, why: list[str], it: int, points: list[int], ecfg: dict) -> tuple[str, list[str]]:
    """Optionally hold an intermediate PASS so the next planned stage is trained/evaluated."""
    short = ecfg.get("short_gate") or {}
    if verdict == "PASS" and short.get("pass_only_at_end") and it != points[-1]:
        nxt = points[points.index(it) + 1]
        return "CONTINUE", [f"stage criteria met at it{it}; planned ladder continues to it{nxt}"]
    return verdict, why


def _dance_seconds(d: Dance) -> float:
    import numpy as np
    with np.load(d.padded_npz, allow_pickle=True) as z:
        return max(len(z["joint_pos"]) - 100, 1) / 50.0


def _pa_cond(e: dict, c: str = "nominal"):
    return (((e.get("phase_aware") or {}).get("per_cond") or {}).get(c))


def _gate_nom(e: dict, pa: bool = False):
    if pa:   # reach_frac = share of the dance reached before the first RELATIVE failure (phase-aware), error = XY/yaw-anchored MPJPE over those frames
        g = _pa_cond(e)
        return (g["reach_frac"], g.get("mpjpe_alive_mm")) if g and g.get("reach_frac") is not None else (None, None)
    g = (e.get("graded") or {}).get("per_cond", {}).get("nominal")
    return (g["frac_mean"], g.get("mpjpe_alive_mm")) if g else (None, None)


def _gate_rob_frac(e: dict, pa: bool = False):
    if pa:
        pc = (e.get("phase_aware") or {}).get("per_cond") or {}
        v = [r["reach_frac"] for k, r in pc.items() if k != "nominal" and r.get("reach_frac") is not None]
        return sum(v) / len(v) if v else None
    pc = (e.get("graded") or {}).get("per_cond") or {}
    v = [r["frac_mean"] for k, r in pc.items() if k != "nominal"]
    return sum(v) / len(v) if v else None


def gate_progress(cur: dict, ref: dict, p: dict = GATE, vs_baseline: bool = True, pa: bool = False) -> tuple[bool, str, dict]:
    """Did `cur` improve on `ref` (the baseline, or the previous observation point)? Graded survival and the tracking error on the frames before the first termination.
    pa=True: the same rules on the phase-aware nominal block (reach_frac = farthest phase reached before the first relative failure) PLUS any of the flight-quality
    components (flight duration / CoM rise / rotation retention) improving -- progress that the survived fraction cannot show (a high-dynamic clip: the apex rose 0.84 -> 1.0 m at a fixed death frame)."""
    fc, ec = _gate_nom(cur, pa)
    fr, er = _gate_nom(ref, pa)
    if fc is None or fr is None:
        return False, "no graded signal", {}
    d, why, ok = dict(frac=fc, frac_ref=fr, err=ec, err_ref=er, rob_frac=_gate_rob_frac(cur, pa), rob_frac_ref=_gate_rob_frac(ref, pa)), [], False
    if pa:
        cc, rr = _pa_cond(cur), _pa_cond(ref)
        for k in PA_KEYS[1:]:
            a, b = cc.get(k), rr.get(k)
            if a is None or b is None:
                continue
            a, b = min(max(a, 0.0), 1.0), min(max(b, 0.0), 1.0)
            d[k], d[k + "_ref"] = a, b
            if (vs_baseline and 1.0 - b > 0.05 and (a - b) / (1.0 - b) >= p["pa_prog_frac"]) or (not vs_baseline and a - b >= p["pa_prog_step"]):
                ok = True; why.append(f"{k} {b:.2f}->{a:.2f}")
    if vs_baseline:
        if 1.0 - fr > 0.05:
            r = (fc - fr) / (1.0 - fr)
            d["frac_gain_of_headroom"] = r
            if r >= p["prog_frac"]:
                ok = True; why.append(f"survived fraction {fr:.2f}->{fc:.2f} (closed {r:.0%} of the headroom)")
        if er and ec is not None and fc >= fr - 0.02:
            d["err_gain"] = (er - ec) / er
            if d["err_gain"] >= p["prog_err"]:
                ok = True; why.append(f"tracking error on alive frames {er:.1f}->{ec:.1f} mm ({d['err_gain']:.0%} lower)")
    else:
        if fc - fr >= p["prog_step_frac"]:
            ok = True; why.append(f"survived fraction {fr:.2f}->{fc:.2f}")
        if er and ec is not None and fc >= fr - 0.02 and (er - ec) / er >= p["prog_step_err"]:
            ok = True; why.append(f"alive-frame error {er:.1f}->{ec:.1f} mm")
    return ok, "; ".join(why) or "no improvement", d


def gate_decide(it: int, cur: dict, base: dict, prev: list, log_rows: list, cap_it: int, p: dict = GATE, phase_aware: bool = False) -> tuple[str, list, dict]:
    """Decision at observation iteration `it`: PASS (training continues to the full target), CONTINUE (one more observation window) or FAIL.
    cur / base: evaluator JSONs of `it` and of the pretrained baseline; prev: [(it, eval json, progressed)] of the earlier points of this run; log_rows: train_log rows up to `it`."""
    s, b = cur["scores"], base["scores"]
    sane = all(all(v == v and abs(v) < 1e9 for v in (float(r[k]) for k in ("wm_loss", "pi_loss", "v_loss", "sim_rew"))) for r in log_rows) if log_rows else True
    hack = bool(log_rows) and float(log_rows[-1]["sim_rew"]) >= p["sim_rew_max"]
    fin_eval = all(v == v and abs(v) < 1e9 for v in s.values())
    nomf, _ = _gate_nom(cur, phase_aware)
    legacy = [("训练日志有限", sane), ("评估数值有限", fin_eval), ("nominal 存活 100%", cur["conditions"]["nominal"]["survival"] >= 1.0),
              ("鲁棒存活 >= 基线-0.02", s["survival_robust"] >= b["survival_robust"] - p["pass_robust_slack"]),
              ("综合分 >= 基线+5", s["combined"] >= b["combined"] + p["pass_combined_gain"]), ("平衡分 >= 基线", s["balance"] >= b["balance"]),
              ("nominal MPJPE <= 基线", s["mpjpe_nominal_mm"] <= b["mpjpe_nominal_mm"]), ("sim_rew < 1.2 (无奖励漏洞)", not hack)]
    if phase_aware:   # absolute-tilt / termination-based criteria replaced by their relative-to-reference, phase-aware counterparts (the legacy ones stay in the table for reference)
        cn, bn = _pa_cond(cur), _pa_cond(base)
        if cn is None or bn is None:
            return "FAIL", ["phase-aware gate requested but the evaluation JSON carries no `phase_aware` block (evaluate with the phase_aware_v1 eval config)"], dict(it=it, legacy=legacy, nominal_frac=None, cap_it=cap_it, combined=s["combined"], combined_base=b["combined"])
        rob = [v["success"] for k, v in cur["phase_aware"]["per_cond"].items() if k != "nominal"]; robb = [v["success"] for k, v in base["phase_aware"]["per_cond"].items() if k != "nominal"]
        sc, sb = cn.get("phase_score"), bn.get("phase_score")
        legacy = [("训练日志有限", sane), ("评估数值有限", fin_eval), ("nominal 相对参考成功 100%", cn["success"] >= 1.0),
                  ("鲁棒相对成功 >= 基线-0.02", (sum(rob) / len(rob) if rob else cn["success"]) >= (sum(robb) / len(robb) if robb else bn["success"]) - p["pass_robust_slack"]),
                  ("分相位分 >= 基线+5", sc is not None and (sb is None or sc >= sb + p["pa_pass_score_gain"])),
                  ("nominal 锚定 MPJPE(存活帧) <= 基线或基线无值", cn.get("mpjpe_alive_mm") is not None and (bn.get("mpjpe_alive_mm") is None or cn["mpjpe_alive_mm"] <= bn["mpjpe_alive_mm"])),
                  ("sim_rew < 1.2 (无奖励漏洞)", not hack)]
    m = dict(it=it, legacy=legacy, nominal_frac=nomf, cap_it=cap_it, combined=s["combined"], combined_base=b["combined"])
    if not (sane and fin_eval) or hack:
        return "FAIL", ["numerics / reward-hack sanity check failed (hard stop, no patience)"], m
    if all(c for _, c in legacy):
        return "PASS", ["all legacy criteria met"], m
    bf, _ = _gate_nom(base, phase_aware)
    if nomf is None or bf is None:
        return "FAIL", ["legacy criteria not met and the evaluation JSONs carry no graded survival signal (legacy evaluator): no extension possible"], m
    if nomf < bf - p["collapse_drop"]:
        return "FAIL", [f"collapse: nominal survived fraction {bf:.2f} -> {nomf:.2f} (more than {p['collapse_drop']} below the pretrained baseline)"], m
    ref, vsb = (prev[-1][1], False) if prev else (base, True)
    prog, why, dd = gate_progress(cur, ref, p, vs_baseline=vsb, pa=phase_aware)
    m["progress"] = dict(ok=prog, vs="baseline" if vsb else f"it{prev[-1][0]}", why=why, **dd)
    if it >= cap_it:
        return "FAIL", [f"not passed within the observation cap it{cap_it} ({'still improving' if prog else 'no improvement'})"], m
    n_bad = 0 if prog else 1
    for _, _, pr in reversed(prev):
        if pr:
            break
        n_bad += 1
    m["no_progress_points"] = n_bad
    if not prog and n_bad >= p["patience"]:
        return "FAIL", [f"no improving trend for {n_bad} consecutive observation points (patience {p['patience']})"], m
    return "CONTINUE", [("improving: " if prog else "no improvement yet (patience): ") + why], m


def format_gate_report(table: list, cap_it: int, dance_s: float) -> str:
    last = table[-1][1]
    L = [f"# 短程闸门（自适应）{now()}: **{last}**", "", f"舞蹈 {dance_s:.1f} s；观察点 = 周期评估迭代；观察上限 it{cap_it}（随舞蹈长度增长）。PASS=旧闸门全部判据通过；CONTINUE=未通过但分级存活/跟踪误差在改善，再观察一个窗口；FAIL=数值异常/奖励漏洞/崩溃/连续无改善/到上限仍未通过。", "",
         "| it | 结论 | 理由 | nominal 存活占比 | 综合分(基线) | 旧判据未过项 |", "|---|---|---|---|---|---|"]
    for it, v, why, m in table:
        nf = m.get("nominal_frac")
        L.append(f"| {it} | **{v}** | {'; '.join(why)} | {'-' if nf is None else f'{nf:.2f}'} | {m.get('combined', float('nan')):.1f} ({m.get('combined_base', float('nan')):.1f}) | {', '.join(n for n, ok in m.get('legacy', []) if not ok) or '-'} |")
    return "\n".join(L) + "\n"


def short_gate(run: Run, it: int) -> tuple[bool, str]:
    """Cheap early warning after `it` iterations (relative to the widened pretrained baseline, same grid): numerics sane, nominal survives, balance & fidelity improve."""
    e0, e1 = read_json(run.eval / "ckpt_000000.json"), read_json(run.eval / f"ckpt_{it:06d}.json")
    rows = run.train_rows()
    last = rows[-1] if rows else None
    b, s = e0["scores"], e1["scores"]
    fin = all(all(v == v and abs(v) < 1e9 for v in (float(r[k]) for k in ("wm_loss", "pi_loss", "v_loss", "sim_rew"))) for r in rows)
    checks = [("训练日志有限", fin), ("nominal 存活 100%", e1["conditions"]["nominal"]["survival"] >= 1.0),
              ("鲁棒存活 >= 基线-0.02", s["survival_robust"] >= b["survival_robust"] - 0.02), ("综合分 >= 基线+5", s["combined"] >= b["combined"] + 5),
              ("平衡分 >= 基线", s["balance"] >= b["balance"]), ("nominal MPJPE <= 基线", s["mpjpe_nominal_mm"] <= b["mpjpe_nominal_mm"]),
              ("sim_rew < 1.2 (无奖励漏洞)", last is None or float(last["sim_rew"]) < 1.2)]
    ok = all(c for _, c in checks)
    txt = [f"# 短程闸门 it{it}（{now()}）: **{'PASS' if ok else 'FAIL'}**", "", "| 判据 | 结果 |", "|---|---|"] + [f"| {n} | {'PASS' if c else '**FAIL**'} |" for n, c in checks]
    txt += ["", f"基线: balance {b['balance']:.1f} fidelity {b['fidelity']:.1f} combined {b['combined']:.1f}; it{it}: balance {s['balance']:.1f} fidelity {s['fidelity']:.1f} combined {s['combined']:.1f}"]
    return ok, "\n".join(txt) + "\n"


# ============================================================================================================================= doctor / list
def _sim2sim_ok() -> bool:
    try:
        import mujoco, onnxruntime  # noqa: F401
        sys.path.insert(0, str(REPO / "pipeline/sim2sim"))
        import g1_robot
        return g1_robot.load_sim_model().nu == 29
    except Exception:
        return False


def cmd_doctor(a):
    ok = True
    from .preflight import GPU_FIX_ADVICE, g1_missing, gpu_section_error, run_gpu_probe

    def chk(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'OK' if cond else 'FAIL'}] {name} {detail}")
    print("PartyMimic pipeline environment check")
    chk("main venv", Path(PY).exists(), PY)
    chk("Sim2Sim stack (mujoco + onnxruntime + repo G1 model)", _sim2sim_ok(), "")
    chk("C++ framework", (core.CPP / "CMakeLists.txt").exists(), str(core.CPP))
    ckpt_ok = (REPO / "checkpoints/g1_mlp.pt").is_file()
    g1_desc_missing = g1_missing(checkpoint=False)
    chk("pretrained checkpoint", ckpt_ok, "" if ckpt_ok else " -> run: tools/download_data.sh")
    chk("G1 description + MJCF", not g1_desc_missing,
        "" if not g1_desc_missing else "; ".join(g1_desc_missing) + " -> run: tools/download_data.sh")
    chk("dataset root", DATASETS.exists(), str(DATASETS))
    chk("tmux", Path(core.TMUX).exists(), core.TMUX)
    g = gpus()
    chk("GPU inventory (nvidia-smi)", bool(g), "; ".join(f"{x['index']}:{x['name']} free {x['free_mib']} MiB util {x['util']}%" for x in g))
    # Same selection as training, then the same isolated import/init probe the trainer uses.
    gp = pick_gpu("auto", 4096)
    probe = run_gpu_probe(gpu=gp["index"])
    t, w, imp = probe.get("torch") or {}, probe.get("warp") or {}, probe.get("training_imports") or {}
    perr = probe.get("probe_error")
    chk("training import chain (torch -> partymimic.env)", bool(imp.get("ok")),
        imp.get("import", "") if imp.get("ok") else (gpu_section_error(imp) or perr or "failed"))
    chk("PyTorch CUDA:0 initialization", bool(t.get("ok")),
        (f"torch {t.get('version')} / CUDA {t.get('cuda_version')}: {t.get('name')}" if t.get("ok") else (gpu_section_error(t) or perr or "initialization failed")))
    chk("Warp CUDA:0 initialization", bool(w.get("ok")),
        (f"warp {w.get('version')}, devices {w.get('devices')}" if w.get("ok") else (gpu_section_error(w) or perr or "initialization failed")))
    if not probe.get("ok"):
        print("  GPU fix:")
        for line in GPU_FIX_ADVICE.splitlines()[1:]:
            print("  " + line)
        if probe.get("_stderr_tail"):
            print("  probe stderr tail:\n" + str(probe["_stderr_tail"]).rstrip())
    from . import ortlib
    ort = ortlib.probe(sys.executable, ortlib.header_api_version(core.CPP))
    chk("pip onnxruntime lib (dev C++ selfcheck)", bool(ort.get("ok")),
        f"{ort.get('version')} C API {ort.get('api_required')} ok: {ort.get('library')}" if ort.get("ok") else str(ort.get("error") or ""))
    chk("g++/cmake", bool(subprocess.run("which g++ cmake", shell=True, capture_output=True).stdout))
    print("configs:", json.dumps(core.list_cfgs(), ensure_ascii=False))
    print("dances in dataset:", ", ".join(sorted(p.name for p in DATASETS.iterdir() if (p / 'robot_motion.pkl').exists())) if DATASETS.exists() else "-")
    sys.exit(0 if ok else 1)


def cmd_list(a):
    rs = sorted(p.name for p in RESULTS.iterdir() if (p / "pm").exists() or (p.name in core.LEGACY_FLAT_DANCES)) if RESULTS.exists() else []
    for n in rs:
        d = Dance(n)
        idx = d.index()
        print(f"{n}: runs={list(idx['runs'])} default={idx['default_run']}")


# ============================================================================================================================= parser
def build_parser():
    from .postprocess import config as PPC
    p = argparse.ArgumentParser(prog="pm", description="PartyMimic Pipeline  - video robot_motion.pkl -> trained policy -> ONNX -> Sim2Sim -> C++ Sim2Real package (offline; never connects to a robot)",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="常用: ./pm run <舞蹈> --iters 40000   (一键离线全流程)\n详见 README.md「Pipeline 」")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help, dance=True):
        s = sub.add_parser(name, help=help)
        if dance:
            s.add_argument("dance", help="舞蹈名 = $PM_DATASETS/<舞蹈名>/（默认 ~/motion_datasets/video/<舞蹈名>/）")
            s.add_argument("--run-id", default=None, help="run 名（默认=训练配置名；同一舞蹈可有多个 run）")
        s.set_defaults(fn=fn)
        return s
    s = add("prepare", cmd_prepare, "pkl -> 50Hz npz/csv + QA + padded 训练片段")
    s.add_argument("--source", default=None, help="换用其它源文件（默认 <舞蹈>/robot_motion.pkl）；也可给原生 .npz 或 Video2Robot 项目目录（不再重采样/裁剪/padding）"); s.add_argument("--use", choices=["auto", "raw", "crop"], default="auto", help="原生输入：auto=有裁剪版用裁剪版"); s.add_argument("--trim", default="auto", help="auto | 0 | N: 丢弃首部 N 帧(跟踪器初始化毛刺)"); s.add_argument("--force", action="store_true"); s.add_argument("--allow-qa-fail", action="store_true", help="仅允许其它硬 QA 全过、仅时长 >60 s 的实验训练输入；QA FAIL 与实验等级保留，部署由  时长配置和准入独立校验")
    s = add("preview", cmd_preview, "动作 QA 摘要 + 预览图（--video 额外渲染 mp4）"); s.add_argument("--video", action="store_true")

    def train_opts(s, train=True):
        s.add_argument("--iters", type=int, default=None, help="总训练轮次（默认取训练配置 iterations）")
        s.add_argument("--gpu", default="auto"); s.add_argument("--num-envs", type=int, default=None)
        s.add_argument("--foreground", action="store_true", help="前台运行(不用 tmux)"); s.add_argument("--no-eval", action="store_true"); s.add_argument("--no-tb", action="store_true"); s.add_argument("--tb-port", type=int, default=None)
        s.add_argument("--allow-concurrent", action="store_true", help="允许与已有训练共用同一块忙碌的 GPU")
        s.add_argument("--allow-qa-fail", action="store_true", help="显式允许 QA FAIL 的动作用于实验训练；记录 manifest，部署由  时长配置和独立准入校验")
    s = add("train", cmd_train, "启动训练（tmux + 监督器自动续训 + 评估守护 + TensorBoard）；已在跑的同配方任务会被接管而不是重复启动")
    train_opts(s); s.add_argument("--train-cfg", default="robust_d_v1"); s.add_argument("--eval-cfg", default=None); s.add_argument("--deploy-cfg", default=None); s.add_argument("--smoke", action="store_true")
    s = add("resume", cmd_resume, "断点续训 / 增加总轮次（--iters）"); train_opts(s)
    add("stop", cmd_stop, "停止训练（保留 last.pt，可 resume）")
    s = add("status", cmd_status, "训练/评估/准入/打包状态"); s.add_argument("--watch", action="store_true")
    s = add("eval", cmd_eval, "评估：补评未评估的 checkpoint；--select 做硬复评+平衡优先筛选；--ckpt 评估指定权重")
    s.add_argument("--select", action="store_true"); s.add_argument("--ckpt", nargs="*", default=None, help="路径或迭代数"); s.add_argument("--hard", action="store_true"); s.add_argument("--reps", type=int, default=None); s.add_argument("--seed", type=int, default=None); s.add_argument("--eval-cfg", default=None)
    s = add("export", cmd_export, "导出选定 checkpoint 的 ONNX + 一致性校验 + 部署资产"); s.add_argument("--it", type=int, default=None); s.add_argument("--eval-cfg", default=None); s.add_argument("--deploy-cfg", default=None)
    s = add("sim2sim", cmd_sim2sim, "筛选 + 导出 + Sim2Sim 部署链闭环 + 写准入记录（失败则不准入）"); s.add_argument("--it", type=int, default=None, help="只对该迭代做一次性 Sim2Sim(不改准入记录；已有导出 ONNX/资产时无需训练权重或 G1 资源)")
    s.add_argument("--procs", type=int, default=16); s.add_argument("--n", type=int, default=None, help="Sim2Sim 采样初态数（默认取评估配置 sim2sim.n=14）；每工况总初态 = n + 10 个真机站姿"); s.add_argument("--eval-cfg", default=None); s.add_argument("--deploy-cfg", default=None)
    s = sub.add_parser("dance-entry", help="登记模型 -> 机载 config.yaml 的 YAML 块（含 sha256）+ 拷贝命令；--apply <解压的包目录> 直接改包目录（不重新编译）"); s.add_argument("name")
    s.add_argument("--load", default=None, help="加载键，如 F3+X（默认取第一个不冲突的）"); s.add_argument("--config", default=None, help="现有 config.yaml（检查按键冲突 / max_run_s / 机器人级参数一致）"); s.add_argument("--apply", default=None); s.set_defaults(fn=cmd_dance_entry)
    s = sub.add_parser("pack-info", help="不解压查看部署包 zip（等级 / 舞蹈 / 按键 / sha256 校验 / 精确体积表）"); s.add_argument("zip"); s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_pack_info)
    s = add("package", cmd_package, "生成 C++ Sim2Real 部署包 zip（Sim2Sim 未通过则拒绝）"); s.add_argument("--deploy-cfg", default=None, help="默认 cpp_g1_v4（ 固定模板 + config.yaml）"); s.add_argument("--compare-to", default=None, help="与哪个旧包 zip 比较框架/模型差异（默认=deploy/latest.json 的 zip）"); s.add_argument("--allow-unadmitted", action="store_true", help="仅供离线检查：产出带 UNADMITTED 标记的包"); s.add_argument("--no-build-check", action="store_true"); s.add_argument("--experimental", action="store_true", help="强制标记为实验包（默认：满足正式包全部条件才是正式包，见 README）")
    s = add("audio", cmd_audio, "动作音频（裁剪/变速/精修后的时间轴）→ motions/<名>/<名>.pcm + <名>.audio.json；默认只查看，--build 重算；不需要重新训练")
    s.add_argument("--npz", default=None, help="指定动作 npz（默认用该舞蹈默认 run 的 motion_npz）"); s.add_argument("--src", default=None, help="音乐来源（pcm / wav / original.mp4）；默认 $PM_AUDIO_DIR -> library -> <数据集>/original.mp4")
    s.add_argument("--out", default=None, help="输出 pcm 路径（默认 <npz>.pcm）"); s.add_argument("--build", action="store_true", help="重新渲染（默认只在没有 pcm 时渲染）"); s.add_argument("--json", action="store_true", help="打印完整时间轴 plan")
    s = add("register", cmd_register, "把已准入 run 的最终模型登记进模型注册表（library/<名>/），供模板包 / bundle 使用"); s.add_argument("--name", default=None, help="登记名（默认：正式 run=舞蹈名，其它=<舞蹈>_<run>）")
    s.add_argument("--force", action="store_true"); s.add_argument("--experimental", action="store_true"); s.add_argument("--allow-unadmitted", action="store_true"); s.add_argument("--deploy-cfg", default=None)
    for nm in ("pack", "bundle"):
        s = sub.add_parser(nm, help="舞蹈库/已准入 run -> 一个多舞蹈模板包（name 或 --dances a,b,c；未登记自动查找已准入 run 并登记；自动分配舞蹈键；无参数 = 交互选择）"); s.set_defaults(fn=cmd_bundle)
        s.add_argument("names", nargs="*", help="舞蹈名/库名（未登记时自动查找该舞蹈已准入的 run 并登记，再打包）"); s.add_argument("--dances", default=None, help="逗号分隔的库名或舞蹈名（1..16 个；未登记自动登记）"); s.add_argument("--chords", default=None, help="name:KEY+KEY[,…] 覆盖自动分配的舞蹈键")
        s.add_argument("--disable", default=None, help="逗号分隔：打进包但 enabled: false 的舞蹈（也可事后改 config.yaml 一行）")
        s.add_argument("--music", action="append", default=None, metavar="NAME=FILE", help="该舞蹈的音乐（16 kHz 单声道 16-bit 的 .pcm / .wav）→ audio/<名>.pcm，config.yaml 写 music: true；也可把 music.pcm|wav 放进 library/<名>/ 自动带入")
        s.add_argument("--music-offset", action="append", default=None, metavar="NAME=SEC", help="音频同步偏移（秒，[-5,30]；>0 晚于舞蹈开始，<0 提前，提前量不得超过 runtime.lead_in_s）；之后可直接改 config.yaml")
        s.add_argument("--music-volume", action="append", default=None, metavar="NAME=0..100", help="音量（对 PCM 采样做软件增益，不改机器人系统音量）")
        s.add_argument("--out", default=None); s.add_argument("--pkg-name", default=None); s.add_argument("--root-name", default=None, help="zip 顶层目录名（默认 partymimic_cpp；示例包使用 partymimic_example）"); s.add_argument("--experimental", action="store_true"); s.add_argument("--allow-unadmitted", action="store_true")
        s.add_argument("--deploy-cfg", default=None); s.add_argument("--no-build-check", action="store_true"); s.add_argument("--no-validate", action="store_true", help=argparse.SUPPRESS)
    s = sub.add_parser("library", help="列出舞蹈库（来源 / 轮数 / 时长 / 等级 / 准入 / Sim2Sim / 默认舞蹈键）；./partymimic.sh list 即此命令"); s.add_argument("--json", action="store_true"); s.set_defaults(fn=cmd_library)
    sub.add_parser("models", help="列出模型注册表").set_defaults(fn=cmd_models)
    s = add("analyze", cmd_analyze, "训练评估分析；--logs 分析真机/Sim2Real 日志（目录或 export_logs 的 tar.gz）"); s.add_argument("--logs", default=None); s.add_argument("--onnx", default=None); s.add_argument("--mode", default="all")
    s = add("snapshot", cmd_snapshot, "保存复现训练所需的一切（git HEAD + 完整补丁 + 未跟踪文件 + 环境 + 输入哈希 + 时间线 + REPRODUCE.md）；--verify 在临时目录重建并校验")
    s.add_argument("--verify", action="store_true"); s.add_argument("--force", action="store_true"); s.add_argument("--keep", action="store_true", help="--verify: 保留临时重建目录")
    s = add("quality", cmd_quality, "动作质量分析 + 策略闭环回放(四宫格视频) + 模型对比 + 溯源 -> reports/quality/QUALITY_REPORT.md")
    s.add_argument("--its", nargs="*", default=None, help="要对比的迭代数（默认：筛选结果+平衡最高+综合最高，最多3个）"); s.add_argument("--n-perturb", type=int, default=8); s.add_argument("--procs", type=int, default=8); s.add_argument("--no-video", action="store_true")
    s = add("validate", cmd_validate, "统一独立验证（还原度/稳定性/穿透/滑移/根漂移/力矩饱和，独立工况集，CPU）→ reports/UNIFIED_EVAL.md；仅报告，不改准入")
    s.add_argument("--it", type=int, default=None, help="验证的迭代（默认=准入最终模型）"); s.add_argument("--cfg", default="unified_v1"); s.add_argument("--conds", default="all", help="all | envelope | stress | 逗号分隔")
    s.add_argument("--n-ref", type=int, default=None); s.add_argument("--n-real", type=int, default=None); s.add_argument("--procs", type=int, default=16); s.add_argument("--traces", action="store_true")
    s.add_argument("--phase-aware", action="store_true", help=" opt-in: relative-to-reference success + per-phase metrics (needs the padded clip's X.phase.npz); default off")
    s.add_argument("--strict", action="store_true", help="既有存活门槛（独立集）未过时返回码 1（默认总是 0）"); s.add_argument("--eval-cfg", default=None); s.add_argument("--deploy-cfg", default=None)
    s = add("finetune", cmd_finetune, "基于已训练 run 的完整状态(last.pt)在指定动作目录上微调（resume 式：保留优化器/EMA/迭代数；tmux+监督器+评估守护）")
    s.add_argument("--from-ckpt", default="40000", help="起点：迭代数 | ckpt_*.pt | last.pt 路径（自动解析到同迭代的完整状态文件）"); s.add_argument("--motion-dir", default=None, help="padded 动作目录（默认=原始 <舞蹈>_padded）")
    s.add_argument("--iters", type=int, required=True, help="追加迭代数（目标 = 起点迭代 + N）"); s.add_argument("--seed", type=int, default=0); s.add_argument("--lr", type=float, default=None, help="覆盖配方 --lr（默认不改）")
    s.add_argument("--mode", choices=["resume", "init"], default="resume"); s.add_argument("--base-run", default=None, help="起点所属 run（默认=default run）"); s.add_argument("--num-envs", type=int, default=None); s.add_argument("--gpu", default="auto")
    s.add_argument("--ckpt-every", type=int, default=500); s.add_argument("--last-every", type=int, default=500); s.add_argument("--eval-every", type=int, default=2000); s.add_argument("--eval-also", default="40500,41000")
    s.add_argument("--after", default=None, help="排队：等该 run 的 train_done 后再开始"); s.add_argument("--no-eval", action="store_true"); s.add_argument("--note", default=None)
    s = add("ftstatus", cmd_ftstatus, "微调 run 状态")
    s = sub.add_parser("scan", help="扫描数据集中全部舞蹈（prepare + 质量分析），难度排名/数据缺陷/训练推荐，并选出一支低难度舞蹈"); s.set_defaults(fn=cmd_scan)
    s.add_argument("dances", nargs="*", help="只扫描这些舞蹈（默认全部）"); s.add_argument("--force", action="store_true", help="重新转换")
    s = add("replay", cmd_replay, "只生成四宫格闭环回放视频（参考 + 最多3个模型）"); s.add_argument("--its", nargs="*", default=None); s.add_argument("--procs", type=int, default=8); s.add_argument("--eval-cfg", default=None); s.add_argument("--deploy-cfg", default=None)
    s = add("run", cmd_run, "一键离线全流程：prepare→train→eval→筛选→export→sim2sim→package→analyze")
    train_opts(s); s.add_argument("--train-cfg", default="robust_d_v1"); s.add_argument("--eval-cfg", default=None); s.add_argument("--deploy-cfg", default=None); s.add_argument("--source", default=None)
    s.add_argument("--smoke", action="store_true", help="冒烟模式：100 轮、极小评估预算，只验证流程"); s.add_argument("--no-gate", action="store_true"); s.add_argument("--procs", type=int, default=16)
    s.add_argument("--stop-after", choices=["train", "eval"], default=None, help="训练完成（含闸门）/ 周期评估完成后停止，不做筛选以后的步骤（./partymimic.sh 分阶段使用）")
    s.add_argument("--experimental", action="store_true", help="强制按实验包打包")
    s.add_argument("--no-package", action="store_true", help="跑完 选模/ONNX/Sim2Sim/准入/分析/质量报告 后不自动打包（之后手动 ./pm package；默认行为不变）")
    PPC.add_flags(s)  # --postprocess [PROFILE] / --pp-steps (opt-in, default OFF)
    s = add("contact-refine", cmd_contact_refine, "接触识别 + 地面标定 + 支撑脚钉住 + 根XYZ/腿IK 修正 + 预登记数据QA门（只写新文件 results/<舞蹈>/motions/<舞蹈>_contactfix{,_padded}/、results/<舞蹈>/contact_refine/）")
    s.add_argument("--analyze-only", action="store_true", help="只诊断原始数据，不修正"); s.add_argument("--force", action="store_true"); s.add_argument("--src", default=None, help="换用其它 50Hz npz（默认 results/<舞蹈>/motions/<舞蹈>/<舞蹈>.npz）")
    s.add_argument("--focus", type=int, default=320, help="重点窗口中心（舞蹈帧；真机/训练帧 = 舞蹈帧+50），默认 320 ≈ 真机 370"); s.add_argument("--video", action="store_true", help="渲染 原始 vs 修正 对照视频（全段 + 焦点慢放）"); s.add_argument("--no-full-video", action="store_true")
    s.add_argument("--set", nargs="*", default=None, help="覆盖算法参数 name=value（见 contact_refine/config.py::Params）")
    s = add("contact-qa", cmd_contact_qa, "对已有 <舞蹈>_contactfix.npz 独立重判数据QA门，输出 qa_verdict.json（PASS=0 / FAIL=1），训练闸门"); s.add_argument("--src", default=None); s.add_argument("--fixed", default=None); s.add_argument("--set", nargs="*", default=None)
    s = add("ground-calibrate", cmd_ground_calibrate, "自动地面标定（只平移根 Z；足底几何 + 支撑状态 + 足端速度；保留合法腾空/踮脚/旋转；只写新文件 motions/<片段>_<tag>{,_padded}/ 与 GROUNDCAL.json，过预登记 QA 门才落盘）")
    s.add_argument("--clip", default=None, help="源片段名（默认=舞蹈名；可用 --clip 指定具体片段）")
    s.add_argument("--tag", default="gcal", help="输出名后缀：motions/<片段>_<tag>/ 与 _padded/（默认 gcal）")
    s.add_argument("--mode", choices=["curve", "static"], default="curve", help="curve=ALS 下包络(静立锚定，预登记默认)；static=静立常数(已验证不可用)")
    s.add_argument("--force", action="store_true", help="覆盖已存在的同名派生文件（原始与其它派生片段永不覆盖）")
    s.add_argument("--set", nargs="*", default=None, help="覆盖算法参数 name=value（见 contact_refine/config.py::Params）")
    s = add("refprep", cmd_refprep, "参考预处理（踝roll软限位 / 根-足接触一致 / 地面标定 / 关节限速，各自可开关；只写新文件 motions/<舞蹈>_<tag>{,_padded}/ 与 results/<舞蹈>/refprep/<tag>/）")
    s.add_argument("--tag", required=True, help="输出名后缀：motions/<舞蹈>_<tag>/ 与 _padded/")
    s.add_argument("--ankle-margin", type=float, default=None, help="踝 roll 软限位余量 rad（候选 0.05/0.08/0.10）：平滑压缩到 ±(0.2618−margin)")
    s.add_argument("--ankle-knee", type=float, default=0.10, help="软饱和膝宽 rad（默认 0.10）")
    s.add_argument("--vel-limit", type=float, default=None, help="关节速度限幅比例（×部署 vel_lim，如 0.9）：局部平滑限速")
    s.add_argument("--ground", choices=["none", "curve", "static"], default="none", help="地面标定只平移根 Z：curve=ALS 下包络(静立锚定)；static=静立常数")
    s.add_argument("--fix-root", choices=["none", "xy", "xyz", "repair", "pin-ik"], default="none", help="根-落脚一致：xy/xyz=contact_refine 阶段1(只改根)；repair=；pin-ik=探索性(改腿关节、根锚定原位)")
    s.add_argument("--params", default=None, help="部署 policy_params.txt（读 vel_lim；默认内置表）"); s.add_argument("--src", default=None, help="源 50Hz npz（默认 prepare 产物）"); s.add_argument("--force", action="store_true")
    s = sub.add_parser("postprocess", help="//参考动作后处理（可选，默认不启用；步骤 smooth/mapcheck/velocity/ankle/selfcol/balance/dynfeas/contact/slip/root/ground，profile 见 README；只写新文件 motions/<舞蹈>_pp<tag>{,_padded}/ 与 postprocess/<tag>/，含前后对比报告）")
    s.set_defaults(fn=cmd_postprocess); s.add_argument("target", help="舞蹈名（读 results/<舞蹈>/motions/<舞蹈>/<舞蹈>.npz）或未 padding 的原生 50Hz .npz 路径"); s.add_argument("--name", default=None, help="npz 路径输入时的舞蹈名（默认=文件名）")
    s.add_argument("--profile", default=None, help=f"profile：{' | '.join(PPC.PROFILES)}（默认 conservative；只有 conservative 标记为已验证，其余 EXPERIMENTAL）"); s.add_argument("--pp-steps", default=None, help="显式步骤（覆盖 profile）：逗号分隔 smooth,velocity,ankle,selfcol,contact,slip,root,ground")
    s.add_argument("--pp-selfcol-clearance", type=float, default=None, metavar="MM", help=" selfcol 基础目标间距 mm（默认 30；profile feasible_safe 为 45）")
    s.add_argument("--pp-selfcol-fixed", action="store_true", help=" selfcol 固定目标间距（关闭按接近速度自适应上调，上限 45 mm）")
    s.add_argument("--pp-map-detect-only", action="store_true", help=" mapcheck：只检测 / 报告，不修复"); s.add_argument("--pp-map-dir-cos", type=float, default=None, metavar="COS", help=" mapcheck：手臂窗口阈值（与真人上臂/前臂方向一致性余弦，默认 0.6）")
    s.add_argument("--pp-dyn-mode", default=None, choices=["ground", "lowjump"], help=" dynfeas：ground（不腾空）| lowjump（弹道小跳 + 提前落地）"); s.add_argument("--pp-dyn-vz", type=float, default=None, metavar="M/S", help=" dynfeas lowjump：起跳 CoM 竖直速度上限（默认 1.3）")
    s.add_argument("--pp-dyn-tilt", type=float, default=None, metavar="DEG", help=" dynfeas：骨盆倾角上限（默认 30）"); s.add_argument("--pp-dyn-swing", type=float, default=None, metavar="A", help=" dynfeas ground：摆动腿向其支撑姿态收缩的比例（默认 0.5）")
    s.add_argument("--pp-dyn-yaw", type=float, default=None, metavar="RAD/S", help=" dynfeas：骨盆偏航角速度上限，0=关闭（默认 0）")
    s.add_argument("--pp-cr-mode", default=None, choices=["feet", "reference"], help=" contactret：feet = 骨盆跟随人脚（去掉 SMPL-X 世界根漂移，默认）| reference = 保留参考根路径")
    s.add_argument("--pp-smooth-waist", type=float, default=None, metavar="SIGMA", help="参考腰 yaw/roll/pitch + 肩 pitch 的高斯低通（帧；shuo_ai_ni_full 5 s 失稳；0=关闭）")
    s.add_argument("--pp-root-mode", default="xyz", choices=["xy", "xyz", "repair", "pin-ik"]); s.add_argument("--tag", default=None, help="输出名后缀（默认=profile 名或步骤列表）"); s.add_argument("--src", default=None); s.add_argument("--force", action="store_true")
    s.add_argument("--video", action="store_true", help="另渲染 原始 vs 后处理 并排对照 mp4（MuJoCo EGL，CPU）"); s.add_argument("--allow-qa-fail", action="store_true", help="slip 步骤的 contact_refine 冻结 QA 门未通过时仍落盘（EXPERIMENTAL）"); s.add_argument("--no-labels", action="store_true"); s.add_argument("--params", default=None)
    s = add("motionproc", cmd_motionproc, "统一动作处理（阶段标签 phase / 动力学诊断 diag / 精修 refine / 重构 recon；只读源 NPZ，写新目录 motions/<舞蹈>_mp/ 或 --out，含 report.md/json、*.phase.npz）")
    s.add_argument("--in", dest="src", default=None, help="源 50Hz NPZ（默认 results/<舞蹈>/motions/<舞蹈>/<舞蹈>.npz）"); s.add_argument("--out", default=None, help="输出目录（默认 results/<舞蹈>/motions/<舞蹈>_mp/）")
    s.add_argument("--steps", default="phase,diag", help="逗号分隔，按序执行：phase,diag,refine,recon（refine/recon 由 motionproc.refine/recon 注册）"); s.add_argument("--recon-target", default=None, choices=["keep_duration", "keep_rise", "g1_feasible"])
    s.add_argument("--name", default=None); s.add_argument("--cfg", default=None, help="JSON 配置文件"); s.add_argument("--set", nargs="*", default=None, help="覆盖配置 a.b=value（JSON 值），如 phase.c_h=0.04")
    s.add_argument("--no-padded", action="store_true"); s.add_argument("--no-figs", action="store_true"); s.add_argument("--write-npz", action="store_true", help="分析类步骤也写 <名>_mp.npz（默认仅动作被修改时写）")
    sub.add_parser("doctor", help="环境自检").set_defaults(fn=cmd_doctor)
    sub.add_parser("list", help="已有舞蹈/run").set_defaults(fn=cmd_list)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()

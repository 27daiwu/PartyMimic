"""V1.9 B2 - closed-loop (deployment control chain, MuJoCo, CPU) + evaluator-grid comparison of the training-side-constraint ablation (2000 it, shuo_ai_ni).

Pre-registered in results/shuo_ai_ni/v19/B_train/PREREG.md (sha256 in PREREG.sha256).  Not wired into cli.py (kept out of the shared CLI on purpose):
  PYTHONPATH=pipeline:src .venv/bin/python -m pmpipe.v19b2 roll   [--keys ...] [--procs 8]     # export + MuJoCo rollouts + metrics (CPU, no GPU lock needed)
  flock /tmp/pm_gpu.lock .venv/bin/python -m pmpipe.v19b2 grid   [--keys ...]                  # evaluator grid (GPU)
  PYTHONPATH=pipeline:src .venv/bin/python -m pmpipe.v19b2 report                              # decision + B2_RESULT.json / tables
Controls A / C0 / C1 reuse (read-only) the B1 rollouts of the identical protocol when they exist (results/shuo_ai_ni/v19/B_ref/cl/<key>/traj_own).
"""
from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import abtest as AB, quality as Q
from .core import REPO, S2R_PY, Dance, read_json, sh, write_json

PAD = 50
OUT = REPO / "results/shuo_ai_ni/v19/B_train"
B1CL = REPO / "results/shuo_ai_ni/v19/B_ref/cl"
STRESS = ["push_f", "push_l", "delay10", "kp0.85", "fric0.6", "noise"]
LIM_LO, LIM_HI = -0.2618, 0.2618
# hard position limits / velocity limits per joint name (policy_params of the deploy package)
HW = {"left_hip_pitch_joint": (-2.5307, 2.8798, 32), "left_hip_roll_joint": (-0.5236, 2.9671, 32), "left_hip_yaw_joint": (-2.7576, 2.7576, 32), "left_knee_joint": (-0.0873, 2.8798, 20),
      "left_ankle_pitch_joint": (-0.8727, 0.5236, 37), "left_ankle_roll_joint": (-0.2618, 0.2618, 37), "right_hip_pitch_joint": (-2.5307, 2.8798, 32), "right_hip_roll_joint": (-2.9671, 0.5236, 32),
      "right_hip_yaw_joint": (-2.7576, 2.7576, 32), "right_knee_joint": (-0.0873, 2.8798, 20), "right_ankle_pitch_joint": (-0.8727, 0.5236, 37), "right_ankle_roll_joint": (-0.2618, 0.2618, 37),
      "waist_yaw_joint": (-2.618, 2.618, 32), "waist_roll_joint": (-0.52, 0.52, 0), "waist_pitch_joint": (-0.52, 0.52, 0), "left_shoulder_pitch_joint": (-3.0892, 2.6704, 37),
      "left_shoulder_roll_joint": (-1.5882, 2.2515, 37), "left_shoulder_yaw_joint": (-2.618, 2.618, 37), "left_elbow_joint": (-1.0472, 2.0944, 37), "left_wrist_roll_joint": (-1.9722, 1.9722, 37),
      "left_wrist_pitch_joint": (-1.6144, 1.6144, 22), "left_wrist_yaw_joint": (-1.6144, 1.6144, 22), "right_shoulder_pitch_joint": (-3.0892, 2.6704, 37), "right_shoulder_roll_joint": (-2.2515, 1.5882, 37),
      "right_shoulder_yaw_joint": (-2.618, 2.618, 37), "right_elbow_joint": (-1.0472, 2.0944, 37), "right_wrist_roll_joint": (-1.9722, 1.9722, 37), "right_wrist_pitch_joint": (-1.6144, 1.6144, 22),
      "right_wrist_yaw_joint": (-1.6144, 1.6144, 22)}

VARIANTS = ["ankle", "slip", "pen", "vel", "all", "asv", "penonly", "swingonly"]  # the last three: post-hoc supplement (PREREG_SUPPLEMENT.md), exploratory
CONTROLS = {"A": ("robust_d_v1", "train/ckpt_002000.pt"), "C0": ("v19_ref_ctrl0", "train/ckpt_002000.pt"), "C1": ("v19_ref_ctrl1", "train/ckpt_002000.pt")}


def models(d: Dance) -> dict:
    R = d.dir / "runs"
    m = {k: R / rid / rel for k, (rid, rel) in CONTROLS.items()}
    for v in VARIANTS:
        m[f"B2_{v}"] = R / f"v19_tr_{v}/train/ckpt_002000.pt"
    return m


# ------------------------------------------------------------------------------------------------------------------------------------ rollouts
def _complete(dirp: Path) -> bool:
    return dirp.exists() and len(list(dirp.glob("nominal_perturb_*.npz"))) >= 8 and (dirp / "nominal_ref.npz").exists() and all(len(list(dirp.glob(f"{c}_perturb_*.npz"))) >= 4 for c in STRESS)


def _go(model, padded, out: Path, cond, n, init, tag, procs):
    base = [S2R_PY, REPO / "pipeline/pmpipe/rollout.py", "--onnx", model["onnx"], "--params", model["params"], "--padded-npz", padded, "--cond", cond]
    fs = sorted(out.glob(f"{tag}_*.npz")) if n > 1 else ([out / f"{tag}.npz"] if (out / f"{tag}.npz").exists() else [])
    if len(fs) < n:
        [p.unlink() for p in fs]
        sh(base + ["--out", out / f"{tag}.npz", "--init", init, "--n", n, "--procs", min(procs, n)], check=True, capture=True)
        fs = sorted(out.glob(f"{tag}_*.npz")) if n > 1 else [out / f"{tag}.npz"]
    return fs[:n]


def rollouts(model, padded, out: Path, procs):
    out.mkdir(parents=True, exist_ok=True)
    files = {"nominal": _go(model, padded, out, "nominal", 1, "ref", "nominal_ref", procs) + _go(model, padded, out, "nominal", 8, "perturb", "nominal_perturb", procs)}
    for c in STRESS:
        files[c] = _go(model, padded, out, c, 4, "perturb", f"{c}_perturb", procs)
    return files


def _files_from(dirp: Path):
    f = {"nominal": [dirp / "nominal_ref.npz"] + sorted(dirp.glob("nominal_perturb_*.npz"))[:8]}
    for c in STRESS:
        f[c] = sorted(dirp.glob(f"{c}_perturb_*.npz"))[:4]
    return f


# ------------------------------------------------------------------------------------------------------------------------------------ metrics
def _both(a):
    f, padded = a
    m = AB._metrics((f, padded))
    ro = Q.load_rollout(f); q, dq, qpre, root = ro["q"], ro["dq"], ro["qpre"], ro["root_p"]; T = len(ro["t"]); s = slice(PAD, T - PAD)
    names = ro["meta"]["joint_names"]
    lo = np.array([HW[n][0] for n in names]); hi = np.array([HW[n][1] for n in names]); vl = np.array([HW[n][2] for n in names], float)
    ia = [names.index("left_ankle_roll_joint"), names.index("right_ankle_roll_joint")]
    mar = np.minimum(q[s][:, ia] - LIM_LO, LIM_HI - q[s][:, ia])
    over_q = np.maximum(np.maximum(lo - q, q - hi), 0)
    over_pre = np.maximum(np.maximum(lo - qpre, qpre - hi), 0)
    sh_idx = [i for i, n in enumerate(names) if "shoulder" in n]
    lim = vl > 0
    ref = Q.load_ref(Path(padded))["q"][:T]
    m.update(ankle_margin_min=float(mar.min()), ankle_margin_min_L=float(mar[:, 0].min()), ankle_margin_min_R=float(mar[:, 1].min()), ankle_over_limit_q_max=float(over_q[:, ia].max()),
             any_over_limit_q_max=float(over_q.max()), pre_guard_over_frames=int((over_pre.max(1) > 1e-6).sum()), pre_guard_over_max=float(over_pre.max()),
             pre_guard_ankle_over_frames=int((over_pre[:, ia].max(1) > 1e-6).sum()),
             ankle_track_err_p95=float(np.percentile(np.abs(q[s][:, ia] - ref[s][:, ia]), 95)),
             root_drift_m=float(np.linalg.norm(root[T - PAD - 1, :2] - root[PAD, :2])), root_max_dist_m=float(np.linalg.norm(root[s, :2] - root[PAD, :2], axis=1).max()),
             shoulder_dq_ratio_max=float((np.abs(dq[s][:, sh_idx]) / vl[sh_idx]).max()), dq_ratio_max_all=float((np.abs(dq[s][:, lim]) / vl[lim]).max()),
             dq_over_90pct_frames=int(((np.abs(dq[s][:, lim]) / vl[lim]) > 0.9).any(1).sum()), tau_ratio_max=float(np.abs(ro["tau_ratio"][s]).max()))
    return m


def cmd_roll(a):
    d = Dance("shuo_ai_ni"); M = models(d); padded = d.padded_npz
    for k in (a.keys or list(M)):
        ck = M[k]; out = OUT / "cl" / k; mf = out / "metrics.json"
        if mf.exists():
            print(f"[cached] {k}"); continue
        if not ck.exists():
            print(f"[skip] {k}: {ck} missing", flush=True); continue
        b1 = B1CL / k / "traj_own"
        if k in CONTROLS and _complete(b1):
            files = _files_from(b1); src = f"B1 rollouts {b1}"; sha = None
        else:
            m = AB.export_eval_model(ck, out / "model", d.npz); files = rollouts(m, padded, out / "traj_own", a.procs); src = "own rollouts"; sha = dict(ckpt_sha12=m["ckpt_sha12"], onnx_sha12=m["onnx_sha12"], parity=m["parity"])
        res = dict(key=k, ckpt=str(ck), source=src, export=sha, own={})
        with Pool(a.procs) as pool:
            for c, fs in files.items():
                res["own"][c] = pool.map(_both, [(str(f), str(padded)) for f in fs])
        write_json(mf, res); print(f"[done] {k} ({src})", flush=True)


def cmd_grid(a):
    from . import evaluator as E
    d = Dance("shuo_ai_ni"); M = models(d); ecfg = __import__("pmpipe.core", fromlist=["load_cfg"]).load_cfg("eval", "balance_first_v1")
    (OUT / "grid").mkdir(exist_ok=True, parents=True)
    for k in (a.keys or list(M)):
        f = OUT / "grid" / f"{k}.json"
        if f.exists() or not M[k].exists():
            continue
        r = E.evaluate(str(M[k]), str(d.padded_dir), reps=ecfg["periodic"]["reps"], seed=1234, hard=False); write_json(f, r); print("[grid]", k, r["scores"], flush=True)


# ------------------------------------------------------------------------------------------------------------------------------------ report
DIR = {"T1_ankle_margin_min": +1, "T2_root_drift_mean": -1, "T3_pen_max_mm": -1, "T4_pre_guard_over_frames": -1, "G1_mpjpe_plain_mm": -1, "G4_sat_all": -1, "G4_peak_ratio_p95": -1, "G5_shoulder_dq_ratio_max": -1}
FLOOR = {"T1_ankle_margin_min": 0.020, "T2_root_drift_mean": 0.15, "T3_pen_max_mm": 1.0}
PASS_LINE = {"T1_ankle_margin_min": lambda x: x >= 0.080, "T2_root_drift_mean": lambda x: x <= 0.50, "T3_pen_max_mm": lambda x: x <= 5.0}
TARGET = {"B2_ankle": ["T1_ankle_margin_min"], "B2_slip": ["T2_root_drift_mean"], "B2_pen": ["T3_pen_max_mm"], "B2_vel": ["G5_shoulder_dq_ratio_max"], "B2_all": ["T1_ankle_margin_min", "T2_root_drift_mean", "T3_pen_max_mm"],
          "B2_asv": ["T1_ankle_margin_min", "T2_root_drift_mean"], "B2_penonly": ["T3_pen_max_mm"], "B2_swingonly": []}


def agg(rows, k, fn=np.mean):
    v = [r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
    return float(fn(v)) if v else float("nan")


def summarize(res):
    nom = res["own"]["nominal"]; allr = [r for c in res["own"] for r in res["own"][c]]
    return {"T1_ankle_margin_min": min(r["ankle_margin_min"] for r in nom), "T1b_ankle_margin_mean_of_min": agg(nom, "ankle_margin_min"), "T1c_ankle_over_limit_q_max": max(r["ankle_over_limit_q_max"] for r in nom),
            "T2_root_drift_mean": agg(nom, "root_drift_m"), "T2b_root_drift_max": agg(nom, "root_drift_m", np.max), "T3_pen_max_mm": max(r["pen_dance_max_mm"] for r in nom), "T3b_pen_mean_of_max_mm": agg(nom, "pen_dance_max_mm"),
            "T4_pre_guard_over_frames": agg(nom, "pre_guard_over_frames"), "T4b_pre_guard_over_max_rad": max(r["pre_guard_over_max"] for r in nom), "T4c_pre_guard_ankle_over_frames": agg(nom, "pre_guard_ankle_over_frames"),
            "T5_guard_rewrite": agg(nom, "guard_rewrite"), "T5_slip_mps": agg(nom, "foot_slip_mps"), "T5_pen_p95_mm": agg(nom, "pen_dance_p95_mm"), "T5_ankle_track_err_p95": agg(nom, "ankle_track_err_p95"),
            "G1_mpjpe_plain_mm": agg(nom, "mpjpe_plain_mm"), "G1b_mpjpe_zaligned_mm": agg(nom, "mpjpe_zaligned_mm"), "G3_survival_all": float(np.mean([r["survived"] for r in allr])),
            "G3_survival_nominal": float(np.mean([r["survived"] for r in nom])), "G3_n": len(allr), "G4_sat_all": agg(nom, "sat_all"), "G4_hr_sat": agg(nom, "hr_sat"), "G4_peak_ratio_p95": agg(nom, "peak_ratio_p95"),
            "G5_shoulder_dq_ratio_max": max(r["shoulder_dq_ratio_max"] for r in nom), "G5b_dq_ratio_max_all": max(r["dq_ratio_max_all"] for r in nom), "G5c_dq_over_90pct_frames": agg(nom, "dq_over_90pct_frames"),
            "root_xy_err_own_m": agg(nom, "root_xy_err_mean_m"), "jmae_rad": agg(nom, "jmae_rad"), "tilt_p95": agg(nom, "tilt_p95")}


def status(m, v, ctrl_vals):
    dr = DIR[m]; mean_c, rng = float(np.mean(ctrl_vals)), float(max(ctrl_vals) - min(ctrl_vals))
    better_all = all(v > c if dr > 0 else v < c for c in ctrl_vals); worse_all = all(v < c if dr > 0 else v > c for c in ctrl_vals)
    gain = (v - mean_c) * dr
    floor = FLOOR.get(m, 0.30 * abs(mean_c) if m == "T4_pre_guard_over_frames" else 0.0)
    need = max(rng, floor)
    return "improved" if (better_all and gain >= need) else "degraded" if (worse_all and -gain >= need) else "unchanged", gain, need, rng


def cmd_report(a):
    d = Dance("shuo_ai_ni"); M = models(d); S, GR = {}, {}
    for k in M:
        mf = OUT / "cl" / k / "metrics.json"
        if mf.exists():
            S[k] = summarize(read_json(mf))
        gf = OUT / "grid" / f"{k}.json"
        b1 = REPO / f"results/shuo_ai_ni/v19/B_ref/grid/{k}_original_ref.json"  # controls: B1's evaluator grid (same evaluate(ckpt, original padded, reps 8, seed 1234)), read-only
        if gf.exists():
            GR[k] = read_json(gf)
        elif k in CONTROLS and b1.exists():
            GR[k] = read_json(b1)
    if "A" not in GR:  # historical periodic evaluation of the same checkpoint / grid (reps 8, seed 1234)
        p = d.dir / "runs/robust_d_v1/eval/ckpt_002000.json"
        if p.exists():
            GR["A"] = read_json(p)
    ctrl = [k for k in CONTROLS if k in S]
    out = dict(controls=ctrl, summary=S, grid={k: v["scores"] for k, v in GR.items()}, rows={}, verdict={})
    for v in [k for k in S if k not in CONTROLS]:
        rows, deg_g = {}, []
        for m in DIR:
            st, gain, need, rng = status(m, S[v][m], [S[c][m] for c in ctrl]); rows[m] = dict(value=S[v][m], status=st, gain=gain, need=need, noise_range=rng, controls=[S[c][m] for c in ctrl], pass_line=(PASS_LINE[m](S[v][m]) if m in PASS_LINE else None))
        c = lambda m: [S[x][m] for x in ctrl]
        g = {"G1": S[v]["G1_mpjpe_plain_mm"] <= max(c("G1_mpjpe_plain_mm")) + 2.0,
             "G3": S[v]["G3_survival_nominal"] >= 1.0 and S[v]["G3_survival_all"] >= min(c("G3_survival_all")) - 1e-9,
             "G4": S[v]["G4_sat_all"] <= max(c("G4_sat_all")) + 0.002 and S[v]["G4_peak_ratio_p95"] <= max(c("G4_peak_ratio_p95")) + 0.05,
             "G5": S[v]["G5_shoulder_dq_ratio_max"] <= max(c("G5_shoulder_dq_ratio_max")) + 0.05}
        if v in GR and all(x in GR for x in ctrl):
            sc = lambda x, key: GR[x]["scores"][key]
            g["G2"] = bool(all(sc(v, k) >= min(sc(x, k) for x in ctrl) - 2.0 for k in ("balance", "fidelity")) and sc(v, "survival_robust") >= 0.90)
        else:
            g["G2"] = None
        regress = [m for m, r in rows.items() if r["status"] == "degraded" and m.startswith("T")]
        tgt_ok = all(rows[m]["status"] == "improved" for m in TARGET.get(v, []))
        valid = bool(tgt_ok and all(x is not False for x in g.values()) and not regress)
        out["verdict"][v] = dict(target=TARGET.get(v), target_improved=tgt_ok, gates=g, regress=regress, effective=valid, improved=[m for m, r in rows.items() if r["status"] == "improved"],
                                 pass_lines={m: rows[m]["pass_line"] for m in PASS_LINE})
        out["rows"][v] = rows
    st = {}
    for k in M:  # secondary ankle-roll stress (ankle_stress_b2.py): kp x0.4 on both ankle rolls (+ 0.4 m/s pushes); measured over-limit [rad] and margin
        f = OUT / "stress" / f"{k}.json"
        if f.exists():
            r = read_json(f); kp = [x for x in r if x["cond"].startswith("LRroll")]
            st[k] = dict(base_margin_min=min(x["margin_ankle_min"] for x in r if x["cond"] == "base"), kp04_over_max=max(x["over_ankle_max"] for x in kp), kp04_over_mean=float(np.mean([x["over_ankle_max"] for x in kp])),
                         kp04_margin_min=min(x["margin_ankle_min"] for x in kp), falls=int(sum(x["fell_t"] > 0 for x in r)), n=len(r))
    out["ankle_stress"] = st
    write_json(OUT / "B2_RESULT.json", out)
    print(json.dumps({v: dict(effective=r["effective"], improved=r["improved"], gates=r["gates"], regress=r["regress"]) for v, r in out["verdict"].items()}, indent=1, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["roll", "grid", "report"]); ap.add_argument("--keys", nargs="*"); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args(); {"roll": cmd_roll, "grid": cmd_grid, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()

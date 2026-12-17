"""V2.2 unified, independent closed-loop validation (`./pm validate <dance>`): fidelity / stability / foot penetration / foot slip / root drift / torque saturation / guard
share in ONE report, on a condition + start + seed set that differs from the admission Sim2Sim (configs/eval/unified_v1.yaml).

REPORT-ONLY by default: it never changes pm/admission.json and is not a packaging gate (see README "统一验证"). Rollouts run in the main .venv (CPU) through
`unieval_worker.py`; everything in THIS module is numpy-only (aggregation, pass/fail, report), so it is unit-testable without MuJoCo / data.

Metric definitions (also printed in the report):
  mpjpe_anchored_mm  XY/yaw-anchored 14-link MPJPE (evaluator definition; reference root height kept) - NOT a global error
  mpjpe_global_mm    global trajectory error: reference rigidly aligned (yaw+XY, once) to the run's start pose, no per-frame anchoring
  pen_clear_*        foot-capsule penetration at every 200 Hz substep of the dance span: max(0, floor - (lowest capsule end point - radius))
  slip50_* / slip200_*  contact-point speed (quality.contact_point_slip definition at 50 Hz / evaluator variant at 200 Hz)
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PAD = 50
TRACKED = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
           "left_shoulder_roll_link", "left_elbow_link", "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"]
KEYS = ["mpjpe_anchored_mm", "mpjpe_anchored_zfree_mm", "mpjpe_global_mm", "jmae_rad", "max_tilt_rad", "tilt_p95_rad", "pen_clear_max_mm", "pen_clear_p99_mm", "pen_contact_max_mm",
        "pen_gt5mm_frac", "pen_static_max_mm", "slip50_mean_mps", "slip50_p95_mps", "slip200_mean_mps", "drift_end_m", "drift_max_m", "drift_growth_mps", "root_z_err_mm",
        "sat_frac_mean", "sat_frac_ankle", "sat_frac_hip_roll", "tau_peak_ratio_max", "tau_peak_ratio_p99", "guard_rewrite_share", "guard_dev_max_rad",
        "mpjpe_residual_mm", "drift_cum_ms", "yaw_err_mean_deg", "yaw_err_p95_deg", "yaw_net_err_deg", "yaw_cum_err_deg", "rot_err_mean_deg", "rot_err_p95_deg"]
DEFS = {
    "mpjpe_anchored_mm": "XY/yaw-anchored 14-link MPJPE (evaluator definition: reference rotated about its root by the root-yaw difference, translated to the simulated root XY, reference root height kept), mean over the dance span",
    "mpjpe_global_mm": "global trajectory error: reference rigidly aligned (yaw+XY, one transform per run) to the start pose of the run, no per-frame anchoring; NOT comparable with the anchored number",
    "survived": "admission definition: no fall (tilt > 1.0 rad or pelvis z < 0.45 m) and max tilt < 0.6 rad over the run; completion = no fall until the last control tick",
    "pen_clear_*": "foot-capsule/floor penetration at every 200 Hz physics substep of the dance span, geometric: max(0, floor_z - (lowest end point z - radius)) over the 14 foot capsules (evaluator definition, CPU MuJoCo model); pen_contact_max_mm = deepest MuJoCo contact distance of the same capsules (cross-check)",
    "slip50_*": "quality.contact_point_slip: speed of the lowest end point of each foot capsule while its clearance < 5 mm on two consecutive 50 Hz samples (speed < 3 m/s)",
    "slip200_*": "evaluator variant of the same speed, every 5 ms physics substep",
    "drift_*": "XY offset between the simulated root and the start-aligned reference root: at the end of the dance / maximum / linear-fit slope (m/s)",
    "sat_frac_*": "evaluator definition: share of physics substeps with |torque| >= 0.98 x the (condition-scaled) effort limit, mean over joints (dance span)",
    "guard_rewrite_share": "share of dance ticks where the guard changed the policy target by > 1e-6 rad",
    "mpjpe_residual_mm": "V2.16: sqrt(max(mpjpe_anchored_mm^2 - root_z_err_mm^2, 0)); part of the anchored MPJPE that is not explained by the mean root-height error (both are dance-span means, so it is a quadrature decomposition, not a per-frame one)",
    "drift_cum_ms": "V2.16: sum over dance ticks of the start-aligned XY offset x 1/50 s (m*s); time integral of drift_*",
    "yaw_err_*_deg": "V2.16: |wrapped (sim root yaw - reference root yaw)| per tick; mean / p95 over the dance span. yaw_net_err_deg = the value at the last dance tick (absolute final error); yaw_cum_err_deg = |accumulated (unwrapped) net rotation error of the dance span| = |(yaw_sim(end)-yaw_sim(start)) - (yaw_ref(end)-yaw_ref(start))|, i.e. the start-to-end change of the yaw error, independent of the error already present at the first dance tick",
    "rot_err_*_deg": "V2.16: SO(3) geodesic angle between the simulated and the reference root rotation (acos((trace(Rs Rr^T)-1)/2)); mean / p95 over the dance span. Unlike tilt_p95_rad (absolute tilt of the simulated root) it measures the tracking error of the full root attitude",
}


# ----------------------------------------------------------------------------------------------------------------------------- geometry helpers (numpy only)
def quat_to_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def yaw_of_R(R):
    return math.atan2(R[1, 0], R[0, 0])


def rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def load_ref(padded_npz) -> dict:
    z = np.load(padded_npz, allow_pickle=True)
    names = [str(n) for n in z["body_names"]]
    bi = [names.index(b) for b in TRACKED]
    return dict(body_p=z["body_pos_w"][:, bi].astype(np.float64), root_p=z["body_pos_w"][:, 0].astype(np.float64), root_q=z["body_quat_w"][:, 0].astype(np.float64), q=z["joint_pos"].astype(np.float64))


def fidelity(sim_body, sim_root_p, sim_root_q, ref: dict, frames, start_pose) -> dict:
    """sim_* are the states at the END of the control ticks whose reference frame index is `frames`. start_pose = (p[3], quat wxyz) of the run before tick 0."""
    rb, rr = ref["body_p"][frames], ref["root_p"][frames]
    dyaw = np.array([yaw_of_R(quat_to_R(a) @ quat_to_R(ref["root_q"][f]).T) for a, f in zip(sim_root_q, frames)])
    anc = np.stack([np.array([sim_root_p[j, 0], sim_root_p[j, 1], rr[j, 2]]) + (rb[j] - rr[j]) @ rz(dyaw[j]).T for j in range(len(frames))])
    anc_z = np.stack([sim_root_p[j] + (rb[j] - rr[j]) @ rz(dyaw[j]).T for j in range(len(frames))])
    psi0 = yaw_of_R(quat_to_R(start_pose[3:7])) - yaw_of_R(quat_to_R(ref["root_q"][0]))
    al = lambda x: (x - ref["root_p"][0]) @ rz(psi0).T + np.array([start_pose[0], start_pose[1], ref["root_p"][0][2]])
    n = lambda a, b: np.linalg.norm(a - b, axis=-1).mean(-1)
    off = np.linalg.norm(sim_root_p[:, :2] - al(rr)[:, :2], axis=1)
    return dict(anch=n(sim_body, anc), anch_zfree=n(sim_body, anc_z), glob=n(sim_body, al(rb)), off=off)


def slip_speeds(clr, pxy, dt, thr=0.005, vmax=3.0):
    """lowest-end-point speeds while in contact on two consecutive samples. clr (N,14), pxy (N,14,2)."""
    con = clr < thr
    v = np.linalg.norm(pxy[1:] - pxy[:-1], axis=-1) / dt
    return v[con[1:] & con[:-1] & (v < vmax)]


def run_metrics(rec: dict, R: dict, meta: dict, ref: dict, rel: dict | None = None) -> dict:
    """metrics of ONE run from the raw per-tick arrays written by the worker. rec carries cond/kind/start/idx/seed.
    rel (V2.8, opt-in, default None -> byte-identical to before): dict(sidecar=..., criteria=...) -> `survived` becomes the phase-aware relative-to-reference success (pmpipe.evalpa),
    the legacy definition is kept as `survived_legacy`, and per-phase metrics are added under rec['phase']."""
    n, T, fell = meta["n"], meta["T"], meta["fell_t"]
    rec = dict(rec, fell_t=fell, steps=n, steps_total=meta["steps"], max_tilt_rad=float(R["tilt"][:n].max()))
    rec["survived"] = bool(fell is None and rec["max_tilt_rad"] < 0.6)
    if rel:
        rec["survived_legacy"] = bool(meta.get("legacy_fell_t") is None and rec["max_tilt_rad"] < 0.6)
        rec["survived"] = bool(meta["success_rel"]); rec["legacy_fell_t"] = meta.get("legacy_fell_t")
        rec["fail_tick_rel"] = meta.get("fail_tick_rel"); rec["fail_reason_rel"] = meta.get("fail_reason_rel")
        rec["phase"] = _phase_of_run(R, meta, rel, ref)
    rec["completed_playback"] = bool(fell is None and n == meta["steps"])
    F = np.arange(1, n + 1)
    idx = np.nonzero((F >= PAD) & (F <= T - PAD))[0]; f = F[idx]
    rec["valid_metrics"] = bool(fell is None and len(idx) > 2)
    if not rec["valid_metrics"]:
        rec["pen_clear_max_mm_before_fall"] = float(1000 * R["pen_b"][:n].max()); rec["attrib"] = meta.get("attrib"); return rec
    fi = fidelity(R["body"][idx], R["root_p"][idx], R["root_q"][idx], ref, f, meta["start_pose"])
    tt = (f - f[0]) / 50.0
    rec.update(mpjpe_anchored_mm=float(1000 * fi["anch"].mean()), mpjpe_anchored_p95_mm=float(1000 * np.percentile(fi["anch"], 95)), mpjpe_anchored_zfree_mm=float(1000 * fi["anch_zfree"].mean()),
               mpjpe_global_mm=float(1000 * fi["glob"].mean()), jmae_rad=float(np.abs(R["q"][idx] - ref["q"][f]).mean()), tilt_p95_rad=float(np.percentile(R["tilt"][idx], 95)),
               drift_end_m=float(fi["off"][-1]), drift_max_m=float(fi["off"].max()), drift_growth_mps=float(np.polyfit(tt, fi["off"], 1)[0]),
               root_z_err_mm=float(1000 * np.abs(R["root_p"][idx][:, 2] - ref["root_p"][f][:, 2]).mean()))
    pa, pb = R["pen_a"][idx].reshape(-1), R["pen_b"][idx].reshape(-1)
    # ---- V2.16 additive metrics (mirror the evaluator keys of the same name; no pre-existing key is touched) ----
    Rq_s = np.stack([quat_to_R(q) for q in R["root_q"][idx]]); Rq_r = np.stack([quat_to_R(q) for q in ref["root_q"][f]])
    ys = np.arctan2(Rq_s[:, 1, 0], Rq_s[:, 0, 0]); yr = np.arctan2(Rq_r[:, 1, 0], Rq_r[:, 0, 0])
    dyabs = np.abs(np.arctan2(np.sin(ys - yr), np.cos(ys - yr)))                   # wrapped |yaw error| per tick
    rot = np.arccos(np.clip(((Rq_s * Rq_r).sum((-1, -2)) - 1.0) / 2.0, -1.0, 1.0))  # SO(3) geodesic root error: trace(Rs Rr^T) = sum(Rs * Rr)
    ynet = (np.unwrap(ys)[-1] - np.unwrap(ys)[0]) - (np.unwrap(yr)[-1] - np.unwrap(yr)[0])   # accumulated (unwrapped) net rotation error
    _mp, _rz = rec["mpjpe_anchored_mm"], rec["root_z_err_mm"]
    rec.update(mpjpe_residual_mm=float(np.sqrt(max(_mp * _mp - _rz * _rz, 0.0))), drift_cum_ms=float(fi["off"].sum() / 50.0),
               yaw_err_mean_deg=float(np.degrees(dyabs.mean())), yaw_err_p95_deg=float(np.degrees(np.percentile(dyabs, 95))),
               yaw_net_err_deg=float(np.degrees(dyabs[-1])), yaw_cum_err_deg=float(np.degrees(abs(ynet))),
               rot_err_mean_deg=float(np.degrees(rot.mean())), rot_err_p95_deg=float(np.degrees(np.percentile(rot, 95))))

    rec.update(pen_contact_max_mm=float(1000 * pa.max()), pen_clear_max_mm=float(1000 * pb.max()), pen_clear_p99_mm=float(1000 * np.percentile(pb, 99)), pen_clear_p95_mm=float(1000 * np.percentile(pb, 95)),
               pen_gt5mm_frac=float((pb > 0.005).mean()), pen_static_max_mm=float(1000 * R["pen_b"][10:PAD - 5].max()), attrib=meta.get("attrib"))
    cl = R["clr"][idx].reshape(-1, 14); over = (-cl.min(1)) > 0.005; hist = np.zeros(14, int)
    for i in np.argmin(cl[over], axis=1): hist[i] += 1
    rec["pen_over5_by_capsule"] = {f"{'L' if i < 7 else 'R'}{i % 7 + 1}": int(h) for i, h in enumerate(hist) if h}
    lo_ = max(idx[0] - 1, 0)
    s50 = slip_speeds(R["clr50"][lo_: idx[-1] + 1], R["pxy50"][lo_: idx[-1] + 1], 0.02)
    s200 = slip_speeds(R["clr"][idx].reshape(-1, 14), R["pxy"][idx].reshape(-1, 14, 2), 0.005)
    rec.update(slip50_mean_mps=float(s50.mean()) if len(s50) else 0.0, slip50_p95_mps=float(np.percentile(s50, 95)) if len(s50) else 0.0,
               slip200_mean_mps=float(s200.mean()) if len(s200) else 0.0, slip200_p95_mps=float(np.percentile(s200, 95)) if len(s200) else 0.0)
    sat, tp, names = R["sat"][idx], R["tau_peak"][idx], meta["joint_names"]
    ank = [i for i, x in enumerate(names) if "ankle" in x]; hr = [i for i, x in enumerate(names) if "hip_roll" in x]
    rec.update(sat_frac_mean=float(sat.mean()), sat_frac_ankle=float(sat[:, ank].mean()), sat_frac_hip_roll=float(sat[:, hr].mean()), sat_top_joint=names[int(sat.mean(0).argmax())],
               sat_top_joint_frac=float(sat.mean(0).max()), tau_peak_ratio_max=float(tp.max()), tau_peak_ratio_p99=float(np.percentile(tp.max(1), 99)),
               guard_rewrite_share=float((R["guard_dev"][idx] > 1e-6).mean()), guard_dev_max_rad=float(R["guard_dev"][idx].max()))
    # V2.12 DIAGNOSTIC block (global root path / sole flatness / stance agreement / slip / command oscillation / target lead): report + model selection only, never a gate
    try:
        from . import metrics12 as M12
        rec["m12"] = M12.compute(R, ref, idx, f, meta=meta, names=meta.get("joint_names"))
    except Exception as e:  # must never break the run record (the admission gate reads scores / survival only)
        rec["m12"] = dict(missing=[f"m12: {e!r}"])
    return rec


# ----------------------------------------------------------------------------------------------------------------------------- aggregation / verdict / report
def _phase_of_run(R, meta, rel, ref):
    from . import evalpa as EPA
    sd = EPA.load_side(rel["sidecar"], meta["T"])
    n = meta["n"]
    clr = np.asarray(R["clr"][:n], float).min(1)                      # (n,14) min over the 4 substeps
    foot = np.stack([clr[:, :7].min(-1), clr[:, 7:].min(-1)], -1)
    tr = dict(yaw_off=meta.get("yaw_off", 0.0), root_p=R["root_p"][:n], root_q=R["root_q"][:n], body=R["body"][:n], q=R["q"][:n], com=R["com"][:n] if "com" in R else None, foot_clr=foot,
              pen=np.asarray(R["pen_b"][:n]).max(1), sat=R["sat"][:n], tau_peak=R["tau_peak"][:n])
    pm = EPA.phase_metrics(tr, ref, sd, EPA.RelCriteria(**(rel.get("criteria") or {})), limits=meta.get("limits"))
    return dict(summary=pm["summary"], fail_dance_frame=pm["fail_dance_frame"], fail_phase=pm["fail_phase"], events=pm["events"])


def agg(runs: list[dict]) -> dict:
    ok = [r for r in runs if "error" not in r]
    v = [r for r in ok if r.get("valid_metrics")]
    out = dict(n=len(ok), n_valid=len(v), errors=len(runs) - len(ok), survival=float(np.mean([r["survived"] for r in ok])) if ok else None,
               completion=float(np.mean([r["completed_playback"] for r in ok])) if ok else None)
    for k in KEYS:
        x = np.array([r[k] for r in v if r.get(k) is not None], float)
        out[k] = dict(mean=float(x.mean()), p95=float(np.percentile(x, 95)), worst=float(x.max())) if len(x) else None
    ph = [r["phase"]["summary"] for r in ok if r.get("phase")]
    if ph:
        from . import evalpa as EPA
        out["phase_aware"] = EPA.aggregate(ph)
    out["m12"] = agg_m12(v)
    return out


def agg_m12(valid_runs: list[dict]) -> dict | None:
    """V2.12 diagnostic block aggregated like KEYS (mean / p95 / worst over the VALID runs of the group); None when no run carries an m12 block."""
    from . import metrics12 as M12
    fl = [M12.flatten(r["m12"]) for r in valid_runs if isinstance(r.get("m12"), dict)]
    if not fl:
        return None
    return {k: (lambda x: dict(mean=float(x.mean()), p95=float(np.percentile(x, 95)), worst=float(x.max()), n=int(len(x))) if len(x) else None)(np.array([d[k] for d in fl if k in d], float)) for k in M12.KEYS}


def aggregate(runs: list[dict], conds: dict) -> dict:
    by_c = {c: agg([r for r in runs if r.get("cond") == c]) for c in conds}
    kind = lambda k: [r for r in runs if r.get("kind") == k]
    by_g = {"all": agg(runs), "envelope": agg(kind("env")), "stress": agg(kind("stress")), "start_ref": agg([r for r in runs if r.get("start") == "ref"]), "start_real": agg([r for r in runs if r.get("start") == "real"])}
    return dict(by_condition=by_c, by_group=by_g)


def verdict(by_c: dict, conds: dict, thr: dict) -> dict:
    T = {k: v["value"] for k, v in thr.items()}
    env = [c for c in by_c if conds[c]["kind"] == "env"]
    chk = []
    add = lambda name, ok, val, th, status: chk.append(dict(check=name, ok=bool(ok), value=val, threshold=th, status=status))
    sv = lambda c: by_c[c]["survival"] if by_c[c].get("survival") is not None else 0.0     # all runs of a condition failed to execute -> counted as not surviving
    nom = sv("nominal"); envs = {c: sv(c) for c in env}
    add("nominal survival", nom >= T["survival_nominal_min"], nom, f">= {T['survival_nominal_min']}", "existing")
    w = min(envs.items(), key=lambda kv: kv[1])
    add("each envelope condition survival", w[1] >= T["survival_each_env_min"], f"min {w[1]:.2f} ({w[0]})", f">= {T['survival_each_env_min']}", "existing")
    add("mean envelope survival", float(np.mean(list(envs.values()))) >= T["survival_mean_env_min"], round(float(np.mean(list(envs.values()))), 3), f">= {T['survival_mean_env_min']}", "existing")
    pw = max([by_c[c]["pen_clear_max_mm"]["worst"] for c in ["nominal"] + env if by_c[c].get("pen_clear_max_mm")] or [float("nan")])
    add("foot penetration max (worst run, nominal+envelope)", pw <= T["pen_max_mm"], round(pw, 2), f"<= {T['pen_max_mm']} mm", "existing-guard (not in admission)")
    mp = by_c["nominal"]["mpjpe_anchored_mm"]["mean"] if by_c["nominal"].get("mpjpe_anchored_mm") else float("nan")
    add("nominal anchored 14-link MPJPE mean", mp <= T["mpjpe_anchored_nominal_mm_max"], round(mp, 1), f"<= {T['mpjpe_anchored_nominal_mm_max']} mm", "proposed")
    sl = np.nanmean([by_c[c]["slip50_mean_mps"]["mean"] for c in ["nominal"] + env if by_c[c].get("slip50_mean_mps")])
    add("foot slip mean (nominal+envelope)", sl <= T["slip_mps_max"], round(float(sl), 3), f"<= {T['slip_mps_max']} m/s", "proposed")
    sa = np.nanmean([by_c[c]["sat_frac_mean"]["mean"] for c in ["nominal"] + env if by_c[c].get("sat_frac_mean")])
    add("torque saturation fraction mean (nominal+envelope)", sa <= T["torque_sat_frac_max"], round(float(sa), 4), f"<= {T['torque_sat_frac_max']}", "proposed")
    ex = [c for c in chk if c["status"] == "existing"]
    n_err = sum(a.get("errors", 0) for a in by_c.values())
    return dict(execution_errors=n_err, checks=chk, existing_gates_pass=all(c["ok"] for c in ex), penetration_guard_pass=chk[3]["ok"], proposed_pass=all(c["ok"] for c in chk if c["status"] == "proposed"),
                note="existing_gates_pass = admission-equivalent survival gates on the INDEPENDENT set; penetration_guard_pass = P2 5 mm capsule guard (existing, not in admission); proposed rows are NOT gates")


def render_md(res: dict) -> str:
    C, G, conds = res["by_condition"], res["by_group"], res["conditions"]
    f = lambda a, k, s="mean", d=1: "-" if not a.get(k) else f"{a[k][s]:.{d}f}"
    L = [f"# UNIFIED_EVAL: {res['dance']} / {res['run']} / it{res['iteration']}", "",
         f"独立验证（`./pm validate`，配置 `{res['config']}` sha256 `{res['config_sha256'][:12]}`）。**仅报告，不改变准入结论，不是打包闸门。** {G['all']['n']} 次闭环（CPU MuJoCo，部署链），错误 {G['all']['errors']}。",
         "与准入 Sim2Sim 的区别：全新初态（参考起点 + 新采样站姿，种子 4242/9100+）、不同取值/方向/时刻、准入没有的轴（质量、力矩上限、地面高度 ±3 mm、编码器/IMU 姿态噪声）；同一仿真器/同一控制链。", "",
         "| 条件 | 类 | 存活 | 完整播放 | MPJPE(锚定) mm | 全局 mm | 倾角最大 | 穿透最大 mm | 穿透 p99 | 滑移50 m/s | 末端漂移 m | 饱和 | 峰值力矩比 | 护栏改写 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, a in C.items():
        L.append(f"| {c} | {conds[c]['kind']} | {a['survival']:.2f} | {a['completion']:.2f} | {f(a, 'mpjpe_anchored_mm')} | {f(a, 'mpjpe_global_mm')} | {f(a, 'max_tilt_rad', 'worst', 2)} | {f(a, 'pen_clear_max_mm', 'worst')} | "
                 f"{f(a, 'pen_clear_p99_mm', 'worst')} | {f(a, 'slip50_mean_mps', 'mean', 3)} | {f(a, 'drift_end_m', 'mean', 2)} | {f(a, 'sat_frac_mean', 'mean', 4)} | {f(a, 'tau_peak_ratio_max', 'worst', 2)} | {f(a, 'guard_rewrite_share', 'mean', 3)} |")
    L += ["", "（存活/完整播放=全部运行；指标=有效运行均值，倾角/穿透/力矩=最差一次运行。锚定 MPJPE 与全局误差口径不同，不可互比。）", ""]
    v = res.get("verdict")
    if v:
        L += ["## 判定", "", "| 项 | 值 | 门槛 | 来源 | 结果 |", "|---|---|---|---|---|"] + [f"| {c['check']} | {c['value']} | {c['threshold']} | {c['status']} | {'PASS' if c['ok'] else 'FAIL'} |" for c in v["checks"]]
        L += ["", f"既有存活门槛（独立集）: **{'PASS' if v['existing_gates_pass'] else 'FAIL'}**；5 mm 穿透护栏: **{'PASS' if v['penetration_guard_pass'] else 'FAIL'}**；proposed 阈值: **{'PASS' if v['proposed_pass'] else 'FAIL'}**（proposed 不是门槛）", f"> {v['note']}"]
    pa = {c: a["phase_aware"] for c, a in C.items() if a.get("phase_aware")}
    if pa:
        from .evalpa import render_md as _rmd
        L += ["", _rmd(f"相对参考的分相位评价（V2.8，`存活`列已按相对参考判据；旧判据见 survived_legacy）", pa)]
    at = sorted([r["attrib"] for r in res["runs"] if r.get("attrib") and r["attrib"].get("in_dance")], key=lambda x: -x["pen_mm"])
    L += render_m12(C, G)
    if at:
        from collections import Counter
        L += ["", "## 穿透归因（每次运行最深一次；足 / 脚底胶囊 1..7）", "", f"最深: {at[0]}", "分布（前 30）: " + str(dict(Counter((x['foot'], x['capsule']) for x in at[:30])))]
    if res.get("gpu_crosscheck"):
        L += ["", "## 与 GPU 硬复评交叉核对", "", json.dumps(res["gpu_crosscheck"], ensure_ascii=False)]
    L += ["", "## 口径", ""] + [f"- `{k}`: {d}" for k, d in DEFS.items()]
    from .metrics12 import DEFS as DEFS12
    L += [f"- `{k}`: {d}" for k, d in DEFS12.items()]
    return "\n".join(L) + "\n"


M12_COLS = [("root_path_ratio", "路径比"), ("root_path_log_ratio", "ln路径比(|.|小=好)"), ("root_net_dir_cos", "净位移方向cos"), ("root_end_xy_err_m", "末端XY误差 m"), ("root_yaw_path_ratio", "偏航路径比"),
            ("contact_flat_frac", "足底平整率"), ("contact_floating_p50_mm", "抬浮 p50 mm"),
            ("stance_precision", "站立精确率"), ("stance_recall", "站立召回率"), ("swing_clear_p50_mm", "摆动离地 p50 mm"), ("swing_clear_p95_mm", "p95 mm"), ("slip_mean_mps", "滑移 m/s"),
            ("hf_cmd_d2_rms_mean", "HF d2rms 均"), ("hf_cmd_d2_rms_worst", "最差"), ("hf_cmd_frac_mean", ">5Hz 功率占比 均"), ("hf_cmd_frac_worst", "最差"), ("hf_tgt_d2_rms_mean", "qt d2rms"),
            ("lead_rms_rad", "lead RMS rad"), ("lead_max_rad", "max rad"), ("lead_gt1rad_frac", "lead>1rad 占比"), ("policy_ref_rms_rad", "策略-参考 RMS rad")]


def render_m12(by_c: dict, by_g: dict) -> list[str]:
    """'V2.12 诊断' section: one row per condition group (each condition + the by_group aggregates), m12 means over the valid runs (worst for the max-type columns)."""
    rows = [(c, a) for c, a in by_c.items()] + [(f"group:{g}", a) for g, a in by_g.items()]
    rows = [(c, a) for c, a in rows if a.get("m12")]
    if not rows:
        return ["", "## V2.12 诊断", "", "（无数据：运行记录不含 m12 块）"]
    g = lambda a, k, s="mean", d=3: "-" if not a["m12"].get(k) else f"{a['m12'][k][s]:.{d}f}"
    L = ["", "## V2.12 诊断（DIAGNOSTIC / 模型选择用，不进入任何闸门或退出规则）", "",
         "每行一个条件组，列 = 有效运行的均值（HF d2rms / >5Hz 占比 / lead max 为最差一次运行）。参考根轨迹与仿真根轨迹按起点刚体对齐；足底角在骨盆航向系；站立掩码 = 最低足底点 < 2 cm（机器人与参考同一 FK、同一阈值，参考地面 = 其自身最低点 5% 分位）。",
         "", "| 组 | n | " + " | ".join(h for _, h in M12_COLS) + " |", "|---|---|" + "---|" * len(M12_COLS)]
    worst_cols = {"hf_cmd_d2_rms_worst", "hf_cmd_frac_worst", "lead_max_rad", "slip_p95_mps"}
    for c, a in rows:
        L.append(f"| {c} | {a['n_valid']} | " + " | ".join(g(a, k, "worst" if k in worst_cols else "mean") for k, _ in M12_COLS) + " |")
    return L


def expand_conditions(cfg: dict, which: str = "all") -> dict:
    conds = cfg["conditions"]
    if which == "all":
        return dict(conds)
    if which in ("envelope", "stress"):
        return {c: v for c, v in conds.items() if v["kind"] == ("env" if which == "envelope" else "stress")}
    names = [x.strip() for x in which.split(",") if x.strip()]
    bad = [c for c in names if c not in conds]
    if bad:
        raise KeyError(f"unknown condition(s) {bad}; known: {', '.join(conds)}")
    return {c: conds[c] for c in names}


def make_jobs(cfg: dict, conds: dict, onnx, params, padded, n_ref=None, n_real=None, traces_dir=None, rel=None, policy=None) -> list[dict]:
    s = cfg["starts"]; nr = s["n_ref"] if n_ref is None else n_ref; nl = s["n_real"] if n_real is None else n_real
    jobs, n = [], 0
    for c, spec in conds.items():
        for st, cnt in (("ref", nr), ("real", nl)):
            for i in range(cnt):
                jobs.append(dict(onnx=str(onnx), params=str(params), padded=str(padded), cond=c, kind=spec["kind"], spec=spec, start=st, idx=i, seed=s["seed_base"] + n, init_seed=s["seed_base"] + 500 + i,
                                 n_real_pool=nl, init_pool_seed=s["init_pool_seed"], init_noise=s["init_noise"], traces_dir=traces_dir, **({"rel": rel} if rel else {}), **({"policy": policy} if policy else {}))); n += 1
    return jobs


# ----------------------------------------------------------------------------------------------------------------------------- orchestration (`./pm validate`)
def gpu_crosscheck(run, it: int, by_c: dict, env: list[str]) -> dict | None:
    """Compare the CPU penetration with the GPU hard re-evaluation of the same checkpoint (final/reeval/ckpt_<it>.json), when it exists."""
    p = Path(run.final) / f"reeval/ckpt_{it:06d}.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    cpu = lambda c: by_c[c]["pen_clear_max_mm"]["worst"] if by_c.get(c) and by_c[c].get("pen_clear_max_mm") else None
    out = dict(gpu_nominal_foot_pen_max_mm=(d.get("conditions", {}).get("nominal") or {}).get("foot_pen_max_mm"), gpu_hard_scores_pen_max_mm=(d.get("scores") or {}).get("pen_max_mm"),
               cpu_nominal_pen_max_mm=cpu("nominal"), cpu_envelope_pen_max_mm=max([x for x in (cpu(c) for c in env) if x is not None] or [None]) if env else None,
               note="GPU = mjlab-warp evaluator (geometric capsule clearance, soft contact of its own MJCF); CPU = the repo-owned G1 MJCF (assets/g1) in MuJoCo. Same definition, different contact model: expect a constant factor, not equality")
    if out["gpu_nominal_foot_pen_max_mm"] and out["cpu_nominal_pen_max_mm"]:
        out["gpu_over_cpu_nominal"] = round(out["gpu_nominal_foot_pen_max_mm"] / out["cpu_nominal_pen_max_mm"], 2)
    return out


def validate(run, cfg_name: str = "unified_v1", it: int | None = None, conds: str = "all", n_ref: int | None = None, n_real: int | None = None, procs: int = 16, traces: bool = False, log=None, phase_aware: bool = False) -> dict:
    """(V2.8 opt-in `phase_aware=True`: relative-to-reference success + per-phase metrics, needs the padded clip's phase sidecar; default off = unchanged.)
    Run the unified independent validation of the FINAL (or --it) model of `run` and write reports/UNIFIED_EVAL.md + reports/unified/{unified_eval.json,runs.csv}.
    Never touches pm/admission.json. Needs `./pm sim2sim` (or at least `./pm export`) to have produced final/assets/it<N>."""
    import subprocess
    import sys
    from .core import REPO, PY, Logger, die, load_cfg, now, sha256, write_json
    log = log or Logger(run.logs / "unified.log")
    cfg = load_cfg("eval", cfg_name)
    fin = run.admission().get("final") or {}
    it = int(it or fin.get("iteration") or 0)
    if not it:
        die(f"no final model for {run.dance.name}/{run.id}: run `./pm sim2sim` (or `./pm export --it N`) first", 5)
    A = Path(run.final) / f"assets/it{it:06d}"
    if not (A / "policy.onnx").exists():
        die(f"{A} missing: run `./pm export {run.dance.name} --run-id {run.id} --it {it}` first", 5)
    padded = run.motion_padded_npz
    rel = None
    if phase_aware:
        from .evalpa import find_sidecar
        sc = find_sidecar(padded)
        if sc is None:
            die(f"--phase-aware: no phase sidecar for {padded} (python -m pmpipe.evalpa convert-labels / motionproc phase)", 5)
        rel = dict(sidecar=str(sc))
    cs = expand_conditions(cfg, conds)
    jobs = make_jobs(cfg, cs, A / "policy.onnx", A / "policy_params.txt", padded, n_ref, n_real, traces_dir=str(run.reports / "unified/traces") if traces else None, rel=rel)
    out = run.reports / "unified"; out.mkdir(parents=True, exist_ok=True)
    if traces:
        (out / "traces").mkdir(exist_ok=True)
    jf, rf = out / "jobs.json", out / "runs.json"
    jf.write_text(json.dumps(jobs, default=float))
    log(f"unified validation: {len(jobs)} runs ({len(cs)} conditions), it{it}, procs {procs}")
    env = {**__import__("os").environ, "PYTHONPATH": f"{REPO / 'pipeline'}:{REPO / 'src'}"}
    r = subprocess.run([PY, str(REPO / "pipeline/pmpipe/unieval_worker.py"), "--jobs", str(jf), "--out", str(rf), "--procs", str(procs)], env=env, capture_output=True, text=True)
    (out / "worker.log").write_text(r.stdout + r.stderr[-4000:])
    if r.returncode or not rf.exists():
        die(f"unified validation worker failed (rc={r.returncode}); see {out / 'worker.log'}", 3)
    runs = json.loads(rf.read_text()); jf.unlink(missing_ok=True)
    runs.sort(key=lambda x: (list(cs).index(x["cond"]), x["start"], x["idx"]))
    A_ = aggregate(runs, cs)
    res = dict(dance=run.dance.name, run=run.id, iteration=it, time=now(), config=cfg["name"], config_sha256=cfg["_sha256"], padded=str(padded), onnx=str(A / "policy.onnx"), onnx_sha256=sha256(A / "policy.onnx"),
               conditions=cs, thresholds=cfg["thresholds"], runs=runs, errors=[x for x in runs if "error" in x], **A_)
    if "nominal" in cs and any(v["kind"] == "env" for v in cs.values()):
        res["verdict"] = verdict(A_["by_condition"], cs, cfg["thresholds"])
    res["gpu_crosscheck"] = gpu_crosscheck(run, it, A_["by_condition"], [c for c, v in cs.items() if v["kind"] == "env"])
    write_json(out / "unified_eval.json", res)
    import csv
    with open(out / "runs.csv", "w", newline="") as fh:
        keys = ["cond", "kind", "start", "idx", "seed", "survived", "completed_playback", "fell_t"] + KEYS
        w = csv.writer(fh); w.writerow(keys)
        for x in runs:
            w.writerow([x.get(k, "") for k in keys])
    (run.reports / "UNIFIED_EVAL.md").write_text(render_md(res))
    log("unified validation done", report=str(run.reports / "UNIFIED_EVAL.md"), existing_gates_pass=(res.get("verdict") or {}).get("existing_gates_pass"))
    return res

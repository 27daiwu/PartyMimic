"""motionproc.report - report.json / report.md (Chinese, conclusions first) and figures."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import phase as PH

SCHEMA = "motionproc_report/1"


def _f(x, nd=2, unit=""):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}{unit}"


def build_report(name, src, orig, final, modified, phases, orig_phases, steps, cfg, results, warnings, outputs, timings, total_s) -> dict:
    from .io import git_head
    g = git_head(); ph = phases["labels"]["phase"]; fl = phases["flights"]
    summ = dict(frames=final.num_frames, fps=final.fps, duration_s=final.duration, n_flights=len(fl), flights=[dict(id=f["id"], window=[f["start"], f["end"]], duration_s=f["duration_s"], cls=f["cls"]) for f in fl],
                frac={PH.PHASE_NAMES[c]: float((ph == c).mean()) for c in range(4)}, pad_stripped=int(orig.meta.get("pad_stripped", 0)))
    rep = dict(schema=SCHEMA, name=name, steps=list(steps), modified=bool(modified), summary=summ,
               provenance=dict(source_npz=str(Path(src).resolve()), source_npz_sha256=orig.meta["source_sha256"], label_version=PH.LABEL_VERSION, phase_params_digest=phases["meta"]["params_digest"],
                               phase_params=phases["meta"]["phase_params"], code_head=g["head"], code_dirty=g["dirty"], cfg=json.loads(json.dumps(cfg, default=str)),
                               final_pose_sha256=final.sha256(), original_pose_sha256=orig.sha256()),
               flights=fl, steps_results=json.loads(json.dumps(results, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x))),
               warnings=list(warnings), outputs=outputs, timings=timings, total_seconds=total_s)
    rep["warnings"] = list(dict.fromkeys(rep["warnings"]))
    rep["conclusion"] = conclusion(rep)
    return rep


def conclusion(rep) -> list:
    s = rep["summary"]; out = []
    if s["n_flights"] == 0:
        out.append("未检测到腾空相：整段为支撑/过渡，常规精修与评价口径适用。")
    else:
        for f in s["flights"]:
            out.append(f"腾空#{f['id']} 帧 [{f['window'][0]},{f['window'][1]})，{f['duration_s']:.2f} s，类别 {f['cls']}。")
    d = (rep["steps_results"] or {}).get("diag")
    if d and d.get("kin"):
        k = d["kin"]["sg9"]; kf = d["kin"]["fd"]
        out.append(f"关节限位越界 {k['limit_viol_frames_frac']*100:.1f}% 帧；超速 sg9 {k['vel_over_frames_frac']*100:.1f}% / np.gradient {kf['vel_over_frames_frac']*100:.1f}% 帧（峰值速度比 {k['vel_ratio_max']:.2f} / {kf['vel_ratio_max']:.2f}）。")
    if rep["modified"]:
        out.append("动作已被修改（见各步骤报告与 before/after 对照）；原始 NPZ 未改动。")
    if rep["warnings"]:
        out.append(f"告警 {len(rep['warnings'])} 条（见下）。")
    else:
        out.append("无告警。")
    return out


def _rot_row(label, r):
    if not r:
        return f"| {label} | — | — | — | — |"
    p = r["pelvis"]; t = r["torso"]
    return f"| {label} | {p['path_deg']:.0f} | {p['yaw_int_deg']:.0f} | {p['pitch_body_int_deg']:.0f} | {t['yaw_int_deg']:.0f} |"


def write_report(out_dir, rep: dict):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(rep, indent=1, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))
    (out / "report.md").write_text(render_md(rep))


def render_md(rep: dict) -> str:
    L = []; s = rep["summary"]; p = rep["provenance"]; d = (rep["steps_results"] or {}).get("diag")
    L.append(f"# 动作处理报告：{rep['name']}\n")
    L.append("## 结论\n")
    L += [f"- {c}" for c in rep["conclusion"]]
    L.append("")
    if rep["warnings"]:
        L.append("## 告警\n"); L += [f"- {w}" for w in rep["warnings"]]; L.append("")
    L.append("## 概览\n")
    L.append(f"| 帧数 | fps | 时长 | 腾空数 | 支撑 | 起跳 | 腾空 | 落地 |\n|---|---|---|---|---|---|---|---|\n| {s['frames']} | {s['fps']:.0f} | {s['duration_s']:.2f} s | {s['n_flights']} | "
             f"{s['frac']['support']*100:.0f}% | {s['frac']['takeoff']*100:.0f}% | {s['frac']['flight']*100:.0f}% | {s['frac']['landing']*100:.0f}% |\n")
    fl = rep["flights"]
    if fl:
        L.append("## 逐腾空段统计\n")
        L.append("起跳/落地窗为规则划定（按 CoM vz），无人工 GT；报告腾空指标须写明窗口（SUMMARY §1.2/§2.3）。\n")
        L.append("| # | 腾空窗 [s,e) | 时长 s | 类别 | CoM 升高 mm（顶点−两端均值） | 弹道所需时长 s | 自由拟合 a_z | a_z 范围 quad/fd/sg9 (C 窗) | 起跳 vz m/s | 起跳 \\|L\\| | 起跳足/落地足 |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for f in fl:
            az = f["az"]; azs = " / ".join(_f(az.get(k), 2) for k in ("quad", "fd", "sg9"))
            L.append(f"| {f['id']} | [{f['start']},{f['end']}) | {f['duration_s']:.2f} | {f['cls']} | {f['com_rise_mm']:.0f} | {f['ballistic_T_from_rise_s']:.2f} | {f['az_free_fit']:.2f} | {azs} | {f['takeoff_vz']:.2f} | {f['takeoff_L_norm']:.1f} | {f['takeoff_foot']}/{f['landing_foot']} |")
        L.append("\n### 各相累计旋转（度；骨盆 ∫ω 路径 / 竖直轴 ∫ωz / 体轴 pitch ∫；躯干竖直轴 ∫ωz）\n")
        for f in fl:
            L.append(f"**腾空#{f['id']}**（起跳窗 [{f['takeoff_start']},{f['start']}) · 腾空 [{f['start']},{f['end']}) · 落地窗 [{f['end']},{f['landing_end']})）\n")
            L.append("| 相 | 骨盆路径 | 骨盆 yaw | 骨盆 pitch(体轴) | 躯干 yaw |\n|---|---|---|---|---|")
            for nm, lab in (("takeoff", "起跳"), ("flight", "腾空"), ("landing", "落地"), ("whole", "起跳+腾空+落地")):
                L.append(_rot_row(lab, f["rotation"][nm]))
            L.append("")
    if d:
        k = d["kin"]
        L.append("## 运动学可行性（关节限位 / 速度 / 加速度 / jerk）\n")
        L.append("| 口径 | 限位越界帧占比 | 超速帧占比 | 峰值速度比 | p99 速度比 | 关节加速度 max / p99 (rad/s²) | jerk p99 (rad/s³) |\n|---|---|---|---|---|---|---|")
        for nm, lab in (("sg9", "sg9 (SG 窗9/3阶)"), ("fd", "np.gradient")):
            x = k[nm]; L.append(f"| {lab} | {x['limit_viol_frames_frac']*100:.1f}% | {x['vel_over_frames_frac']*100:.1f}% | {x['vel_ratio_max']:.2f}（{x['vel_ratio_worst'][0]}@{x['vel_ratio_worst'][1]}） | {x['vel_ratio_p99']:.2f} | {x['joint_acc_max']:.0f} / {x['joint_acc_p99']:.0f} | {x['joint_jerk_p99']:.0f} |")
        a = k.get("archived_npz_joint_vel")
        if a:
            L.append(f"| 存档 NPZ joint_vel | — | {a['vel_over_frames_frac']*100:.1f}% | {a['vel_ratio_max']:.2f} | {a['vel_ratio_p99']:.2f} | — | — |")
        L.append("\n峰值速度比 = max_j |dq_j|/速度限；两种导数口径对单帧尖峰差异可达 1.5×，超速统计两种都要看（SUMMARY §1.3）。\n")
        L.append("## 各相动力学汇总\n")
        L.append(f"力矩比 = 逆动力学关节力矩 / 峰值力矩；**噪声底 ≈ {d['noise_floor_torque_ratio']}×**，低于它的超限不作结论。腾空相为零外力解（可靠），支撑相依赖接触集（NNLS 摩擦锥 μ=0.6，参考支撑脚常悬停，仅作参考）。\n")
        L.append("| 相 | 帧数 | 速度比 max | 力矩比 max (p99) | 力矩比>1 占比 | >噪声底占比 | 最大力矩关节 | 根 wrench \\|F\\|/mg 均值/最大 | CoP 在多边形外>3cm | 摩擦 μ>0.6 | 力旋量不可行(μ0.6) |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for r in d["phase_table"]:
            if not r.get("frames"):
                L.append(f"| {r['name']} | 0 | | | | | | | | | |"); continue
            sp = r.get("support") or {}
            L.append(f"| {r['name']} | {r['frames']} | {r['vel_ratio_max']:.2f} | {r['torque_ratio_max']:.2f} ({_f(r['torque_ratio_p99'])}) | {r['torque_over1_frac']*100:.0f}% | {r['torque_over_noise_floor_frac']*100:.0f}% | {r['torque_worst_joint']} | "
                     f"{r['root_wrench_F_over_mg_mean']:.2f}/{r['root_wrench_F_over_mg_max']:.2f} | {_f(None if sp.get('cop_out_gt3cm_frac') is None else sp['cop_out_gt3cm_frac']*100,0,'%')} | {_f(None if sp.get('friction_gt06_frac') is None else sp['friction_gt06_frac']*100,0,'%')} | {_f(None if sp.get('wrench_infeasible_frac_mu06') is None else sp['wrench_infeasible_frac_mu06']*100,0,'%')} |")
        L.append("")
        for i, f in enumerate(d["flights_c"]):
            rc = f["reconcile"]; rq = f["requirement"]; w = f["root_wrench"] or {}; ev = f["events"] or {}; ld = f["landing"] or {}
            L.append(f"### 腾空#{i} 动力学自洽性（窗口 [{f['window'][0]},{f['window'][1]})）\n")
            L.append(f"- CoM a_z：三窗口×三估计器范围 **{rc['az_range'][0]:.1f} … {rc['az_range'][1]:.1f} m/s²**（自由落体 −9.81）；{'随窗口/估计器摆动 >5 m/s²，是否弹道未决' if rc['window_dependent'] else ('与自由落体一致' if rc['ballistic_consistent'] else '不是自由落体')}。")
            for nm, v in rc["az"].items():
                L.append(f"  - {nm} 帧 {v['frames']}：quad {v['quad']:.2f} / fd {v['fd']:.2f} / sg9 {v['sg9']:.2f}")
            L.append(f"- 升高：顶点−两端均值 {rc['rise_apex_minus_mean_ends_m']*1000:.0f} mm（顶点−首帧 {rc['rise_apex_minus_first_flight_frame_m']*1000:.0f}，顶点−±10 帧最低 {rc['rise_apex_minus_min_pm10_m']*1000:.0f}）；由升高反推弹道时长 {rc['ballistic_T_from_rise_s']:.2f} s，实际 {rc['dur_s']:.2f} s。")
            if w:
                L.append(f"- 腾空内（B 口径 {w['frames']}）根 wrench |F|/mg 均值 {w['F_over_mg_mean']:.2f}、最大 {w['F_over_mg_max']:.2f}；Fz/mg ∈ [{w['Fz_over_mg_min']:.2f}, {w['Fz_over_mg_max']:.2f}]；角动量变化最大 {w['L_drift_max']:.1f}（/|L| 均值 {w['L_drift_over_Lmean']:.2f}）；零外力关节力矩比最大 {w['zw_torque_ratio_max']:.2f}×（{w['zw_torque_worst'][0]}）。")
            L.append(f"- 起跳需求 vs G1 能力（上界模型，±30%，未经仿真）：按时长需 vz ≥ {rq['vz_ballistic_for_duration']:.2f} m/s，能力上界 {rq['cap_vz_upper_bound']:.2f}（η0.8: {rq['cap_vz_eta08_k2_1']:.2f}，η0.6 最小 {rq['cap_vz_eta06_min']:.2f}）→ 上界下最长腾空 {rq['max_duration_upper_bound_s']:.2f} s / 升高 {rq['max_rise_upper_bound_m']:.2f} m，判定 **{rq['verdict']}**。参考实际起跳 vz = {f['phase_stats']['takeoff_vz'] if f.get('phase_stats') else float('nan'):.2f} m/s。")
            if ev:
                L.append(f"- 起跳蹬伸（{ev['pushoff_frames']}）：冲量/质量 {ev['impulse_over_mass_ms']:.2f} m/s，Fz/mg 峰值 {ev['Fz_over_mg_peak']:.2f}，静态 Fcap/mg 最小 {_f(ev.get('Fcap_static_over_mg_min'))}；起跳角动量 |L| {ev['L_takeoff_norm']:.1f}，所需蹬地角冲量 {ev['dL_needed_norm']:.1f} N·m·s。")
            if ld and ld.get("landing_frame") is not None:
                L.append(f"- 落地：帧 {ld['landing_frame']}（{ld['landing_foot']} 足先着地），脚速 {ld['foot_speed']:.2f} m/s（竖直 {ld['foot_vz']:.2f}），CoM vz {ld['com_vz']:.2f} m/s，CoM 下沉 {ld['com_stroke_to_min_m']*1000:.0f} mm，平均减速力 ≈ {_f(ld.get('mean_force_for_stroke_over_mg'))} mg。")
            L.append("")
    steps_extra = {k: v for k, v in rep["steps_results"].items() if k not in ("phase", "diag", "before")}
    for k, v in steps_extra.items():
        L.append(f"## 步骤 {k}\n"); L.append("```json\n" + json.dumps(v, indent=1, ensure_ascii=False, default=str)[:6000] + "\n```\n")
    L.append("## 溯源\n")
    L.append(f"- 源 NPZ：`{p['source_npz']}`\n- 源 sha256：`{p['source_npz_sha256']}`\n- 阶段标签版本：`{p['label_version']}`（参数摘要 `{p['phase_params_digest']}`）\n- 代码 git HEAD：`{p['code_head']}`{'（有未提交改动）' if p['code_dirty'] else ''}\n"
             f"- 步骤：{', '.join(rep['steps'])}；动作是否被修改：{'是' if rep['modified'] else '否'}\n- 耗时 {rep['total_seconds']} s\n")
    if rep["outputs"]:
        L.append("## 产物\n"); L += [f"- {k}: `{v}`" for k, v in rep["outputs"].items() if isinstance(v, str)]
        L.append("")
    if rep.get("figs"):
        L.append("## 图\n"); L += [f"![{Path(x).name}]({x})" for x in rep["figs"]]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------------------------------------------------------------------------ figures
def write_figs(figs_dir, name, motion, phases, diag, params, stash=None) -> list:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs_dir = Path(figs_dir); figs_dir.mkdir(parents=True, exist_ok=True); out = []
    R = phases["R"]; F = R["F"]; fps = R["fps"]; n = R["n"]; t = np.arange(n) / fps; ph = R["phase"]
    cols = {1: "#ffe08a", 2: "#f4a6a6", 3: "#9ec9ff"}
    fig, ax = plt.subplots(5, 1, figsize=(14, 10), sharex=True, gridspec_kw=dict(height_ratios=[2, 2, 1.3, 1.3, 0.5]))
    for a_ in ax[:4]:
        for k, c in cols.items():
            for (a, b) in PH.runs(ph == k):
                a_.axvspan(a / fps, b / fps, color=c, alpha=0.5, lw=0)
    hh = F["hl"] - R["g"][:, None]
    ax[0].semilogy(t, np.maximum(hh[:, 0], 1e-4) * 1000, label="L foot"); ax[0].semilogy(t, np.maximum(hh[:, 1], 1e-4) * 1000, label="R foot"); ax[0].axhline(params.c_h * 1000, color="k", ls=":", lw=0.8)
    ax[0].set_ylim(1, 2000); ax[0].set_ylabel("sole height above g(t) [mm]"); ax[0].legend(loc="upper right", ncol=2)
    ax[1].plot(t, F["com"][:, 2], label="CoM z"); ax[1].plot(t, R["g"], "g--", lw=0.8, label="ground g(t)"); ax[1].set_ylabel("m"); ax[1].legend(loc="upper right", ncol=2)
    ax[2].plot(t, F["acom"][:, 2], lw=0.9, label="CoM a_z"); ax[2].plot(t, R["ballistic"]["a"][:, 2], lw=0.9, label="sliding-fit a_z"); ax[2].axhline(-9.81, color="r", ls="--", lw=0.8); ax[2].set_ylim(-40, 40); ax[2].set_ylabel("m/s²"); ax[2].legend(loc="upper right", ncol=2)
    ax[3].plot(t, np.linalg.norm(F["kin"]["L"], axis=1)); ax[3].set_ylabel("|L| about CoM [kg m²/s]")
    sub_cols = {0: "#2ca02c", 1: "#98df8a", 2: "#17becf", 3: "#8c564b", 4: "#bbbbbb", 5: "#d62728"}
    for k, c in sub_cols.items():
        for (a, b) in PH.runs(R["sub"] == k):
            ax[4].axvspan(a / fps, b / fps, color=c, lw=0)
    ax[4].set_yticks([]); ax[4].set_xlabel("time [s]")
    ax[0].set_title(f"{name}: yellow take-off, red flight, blue landing (sub-state ribbon: green DS, lime SS-L, cyan SS-R, brown hand, grey none, red airborne)")
    plt.tight_layout(); p1 = figs_dir / f"{name}_phases.png"; plt.savefig(p1, dpi=80); plt.close(fig); out.append(str(p1))
    if stash and "series" in stash:
        from . import dyn
        q = write_diag_fig(figs_dir, name, stash["series"], phases["labels"]["phase"], fps, dyn.hw())
        if q:
            out.append(q)
    return out


def write_diag_fig(figs_dir, name, series, phase, fps, hwd) -> str | None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figs_dir = Path(figs_dir); figs_dir.mkdir(parents=True, exist_ok=True); n = len(phase); t = np.arange(n) / fps
    fig, ax = plt.subplots(3, 1, figsize=(14, 7.5), sharex=True)
    cols = {1: "#ffe08a", 2: "#f4a6a6", 3: "#9ec9ff"}
    for a_ in ax:
        for k, c in cols.items():
            for (a, b) in PH.runs(phase == k):
                a_.axvspan(a / fps, b / fps, color=c, alpha=0.5, lw=0)
    ax[0].plot(t, series["vr"].max(1)); ax[0].axhline(1, color="r", ls="--", lw=0.8); ax[0].set_ylabel("max_j |dq|/limit (sg9)")
    tr = np.abs(series["tau_all"]) / hwd.TAU_MAX
    ax[1].plot(t, tr.max(1)); ax[1].axhline(1, color="r", ls="--", lw=0.8); ax[1].axhline(1.2, color="orange", ls=":", lw=0.8); ax[1].set_ylabel("max_j |tau|/tau_max (noise floor 1.2)")
    ax[2].plot(t, np.linalg.norm(series["F"], axis=1)); ax[2].set_ylabel("|root wrench force| [N] (flight: should be ~0)"); ax[2].set_xlabel("time [s]")
    plt.tight_layout(); p = figs_dir / f"{name}_diag.png"; plt.savefig(p, dpi=80); plt.close(fig)
    return str(p)

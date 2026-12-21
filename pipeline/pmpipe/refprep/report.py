"""refprep.report - markdown + figure for one refprep result."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import velocity as VE
from .common import load_vel_lim


def _f(x, n=3):
    return "-" if x is None else f"{x:.{n}f}"


def figure(src, out_npz, path: Path, vlim):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .. import quality as Q
    a, b = np.load(src, allow_pickle=True), np.load(out_npz, allow_pickle=True); names = [str(n) for n in a["joint_names"]]; idx = {n: i for i, n in enumerate(names)}
    t = np.arange(len(a["joint_pos"])) / 50.0; fig, ax = plt.subplots(2, 3, figsize=(17, 8))
    for n, c in (("left_ankle_roll_joint", "C0"), ("right_ankle_roll_joint", "C3")):
        ax[0, 0].plot(t, a["joint_pos"][:, idx[n]], c + "-", lw=0.8, alpha=0.5, label=n.split("_")[0] + " before"); ax[0, 0].plot(t, b["joint_pos"][:, idx[n]], c + "-", lw=1.4, label=n.split("_")[0] + " after")
    for v in (0.2618, -0.2618):
        ax[0, 0].axhline(v, color="k", ls="--", lw=0.8)
    ax[0, 0].set_title("ankle roll (dashed = hardware limit)"); ax[0, 0].legend(fontsize=6)
    sa, sb = VE.speed(a["joint_pos"].astype(float), 0.02), VE.speed(b["joint_pos"].astype(float), 0.02)
    for n in ("left_shoulder_roll_joint", "left_shoulder_yaw_joint"):
        ax[0, 1].plot(t, sa[:, idx[n]], lw=0.8, alpha=0.5, label=n[:-6] + " before"); ax[0, 1].plot(t, sb[:, idx[n]], lw=1.3, label=n[:-6] + " after")
    ax[0, 1].axhline(37, color="k", ls="--", lw=0.8); ax[0, 1].axhline(33.3, color="gray", ls=":", lw=0.8); ax[0, 1].set_title("shoulder speed rad/s (37 limit, 33.3 = 0.9x)"); ax[0, 1].legend(fontsize=6)
    ra = Q.fk_series(a["body_pos_w"][:, 0], a["body_quat_w"][:, 0], a["joint_pos"], want_pts=True); rb = Q.fk_series(b["body_pos_w"][:, 0], b["body_quat_w"][:, 0], b["joint_pos"], want_pts=True)
    ax[0, 2].plot(t, ra["clr"].min(1) * 1000, lw=0.9, alpha=0.6, label="lowest foot before"); ax[0, 2].plot(t, rb["clr"].min(1) * 1000, lw=1.2, label="lowest foot after"); ax[0, 2].axhline(0, color="k", lw=0.6)
    ax[0, 2].set_ylim(-10, 80); ax[0, 2].set_title("lowest sole point over z=0 (mm)"); ax[0, 2].legend(fontsize=6)
    ax[1, 0].plot(a["body_pos_w"][:, 0, 0], a["body_pos_w"][:, 0, 1], label="root before"); ax[1, 0].plot(b["body_pos_w"][:, 0, 0], b["body_pos_w"][:, 0, 1], label="root after"); ax[1, 0].axis("equal"); ax[1, 0].legend(fontsize=6); ax[1, 0].set_title("root XY (m)")
    ax[1, 1].plot(t, a["body_pos_w"][:, 0, 2], alpha=0.6, label="before"); ax[1, 1].plot(t, b["body_pos_w"][:, 0, 2], label="after"); ax[1, 1].set_title("root Z (m)"); ax[1, 1].legend(fontsize=6)
    d = (b["joint_pos"] - a["joint_pos"]) * 180 / np.pi
    ax[1, 2].plot(t, np.abs(d).max(1)); ax[1, 2].set_title("max |joint change| (deg)")
    for x in ax.flat:
        x.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=100); plt.close(fig)


def write_report(od: Path, doc: dict, src: Path, out_npz: Path) -> Path:
    b, a, o = doc["before"], doc["after"], doc["options"]; s = doc["steps"]; L = [f"# refprep `{doc['tag']}`（{doc['version']}）", "",
        f"选项：`{o}`；源 `{doc['source']}`（sha256 {doc['source_sha256'][:12]}）→ `{doc['output']}`（{doc['output_sha256'][:12]}），padded `{doc['padded']}`。帧数/fps/根朝向不变（已断言）。", "",
        "## 前后对比", "", "| 指标 | 前 | 后 |", "|---|---|---|"]
    for j in ("left_ankle_roll_joint", "right_ankle_roll_joint"):
        L.append(f"| {j.split('_')[0]} 踝 roll 最小余量 rad / <0.05 帧 / 贴限位帧 | {_f(b['ankle'][j]['min_margin'])} / {b['ankle'][j]['frames_lt_0p05']} / {b['ankle'][j]['frames_at_limit']} | {_f(a['ankle'][j]['min_margin'])} / {a['ankle'][j]['frames_lt_0p05']} / {a['ankle'][j]['frames_at_limit']} |")
    L.append(f"| 关节速度/限速 最大（保守口径）/ >0.9 帧 / >1.0 帧 | {_f(b['velocity']['max_ratio_conservative'], 2)} / {b['velocity']['frames_over_0p9']} / {b['velocity']['frames_over_hw']} | {_f(a['velocity']['max_ratio_conservative'], 2)} / {a['velocity']['frames_over_0p9']} / {a['velocity']['frames_over_hw']} |")
    L.append(f"| 上肢速度 p95 / 均值 rad/s | {_f(b['velocity']['upper_body_speed_p95_rad_s'], 2)} / {_f(b['velocity']['upper_body_speed_mean_rad_s'], 2)} | {_f(a['velocity']['upper_body_speed_p95_rad_s'], 2)} / {_f(a['velocity']['upper_body_speed_mean_rad_s'], 2)} |")
    gb, ga = b["ground_contact"], a["ground_contact"]
    for k, t, n in (("static_stance_clearance_mm", "静立足底悬浮 mm", 1), ("min_clearance_mm", "最低足底点 mm（对 z=0）", 1), ("contact_point_slip_mean_mps", "接触点足滑均值 m/s", 3), ("contact_point_slip_p95_mps", "接触点足滑 p95 m/s", 3),
                    ("root_vs_feet_mismatch_mean_m", "根-落脚不一致 均值 m", 3), ("root_vs_feet_mismatch_max_m", "根-落脚不一致 最大 m", 3), ("root_net_travel_m", "根净位移 m", 3)):
        L.append(f"| {t} | {_f(gb[k], n)} | {_f(ga[k], n)} |")
    L.append(f"| 根 Z 范围 m | {_f(gb['root_z_range_m'][0], 4)}–{_f(gb['root_z_range_m'][1], 4)} | {_f(ga['root_z_range_m'][0], 4)}–{_f(ga['root_z_range_m'][1], 4)} |")
    d = a["deviation_vs_source"]
    L += ["", "## 相对源的改动", "", f"- 关节改动：{d['joint_changed_frames']} 帧有改动；全关节 RMS {_f(d['joint_rms_deg_all'], 3)}°；各关节最大改动（°）：" + (", ".join(f"{k.replace('_joint', '')} {v:.2f}" for k, v in d["joint_max_deg"].items()) or "无"),
          f"- 末端（相对骨盆）位置改动 mm（最大/均值）：" + ", ".join(f"{k.replace('_link', '')} {v['max']:.1f}/{v['mean']:.1f}" for k, v in d["end_effector_pelvis_rel_dev_mm"].items()),
          f"- 根平移改动：XYZ 最大 {d['root_delta_max_m'][0]:.3f}/{d['root_delta_max_m'][1]:.3f}/{d['root_delta_max_m'][2]:.3f} m；Z 均值 {d['root_delta_z_mm']['mean']:.1f} mm（{d['root_delta_z_mm']['min']:.1f}…{d['root_delta_z_mm']['max']:.1f}）"]
    if s.get("effects_on_feet"):
        e = s["effects_on_feet"]
        L += [f"- 足底朝向/高度副作用（根不动时）：足底转角 最大 {e['sole_rotation_deg']['max']:.2f}° / p95 {e['sole_rotation_deg']['p95']:.2f}°；最低点高度变化 {e['lowest_point_change_mm']['min']:.1f}…{e['lowest_point_change_mm']['max']:.1f} mm（支撑帧最大 {e['stance_lowest_point_change_mm']['max_abs']:.1f} mm）；"
              f"最终无穿透抬升最大 {s.get('final_lift', {}).get('max_lift_mm', 0):.2f} mm"]
    if "velocity" in s:
        v = s["velocity"]
        L += ["", f"## 限速（{v['ratio']}×限速）", f"- 超限帧 {v['frames_over_before']} → {v['frames_over_after']}，新增超限帧 {v['new_exceed_frames']}，最大改动 {v['max_change_rad']:.3f} rad；" + "；".join(f"{k.replace('_joint', '')}: 峰值 {j['max_speed_before']:.1f}→{j['max_speed_after']:.1f} rad/s（σ={max([x['sigma_frames'] for x in j['segments']] or [0]):.1f} 帧，未解决 {j['unresolved']}）" for k, j in v["joints"].items())]
    if "ankle" in s:
        L += ["", "## 踝 roll 软限位", "- 软饱和（C1，斜率≤1，不增加速度；不对踝 pitch/髋做联动补偿，原因与副作用实测见上）：" + "；".join(f"{k.split('_')[0]} 范围→[{v['new_range'][0]:.3f}, {v['new_range'][1]:.3f}]，最大改动 {v['max_abs_change_rad']:.3f} rad，{v['changed_frames']} 帧" for k, v in s["ankle"].items())]
    if "root_fix" in s:
        L += ["", f"## 根/接触修正 `{s['root_fix']['mode']}`", "- 复用 contact_refine/repair（见 rootfix.py 文首的局限说明：只改根平移不能阻止策略复现关节动作隐含的落脚滑移）。" + (" **EXPLORATORY：改了腿关节。**" if s["root_fix"].get("EXPLORATORY") else "")]
    if "ground" in s:
        L += ["", f"## 地面标定 `{s['ground']['mode']}`", f"- 地面曲线范围 {s['ground']['ground_range_mm'][0]:.1f}…{s['ground']['ground_range_mm'][1]:.1f} mm（{s['ground']['method']}）；只平移根 Z。"]
    png = od / f"refprep_{doc['tag']}.png"
    try:
        figure(src, out_npz, png, load_vel_lim(o.get("params"))); L += ["", f"![refprep](refprep_{doc['tag']}.png)"]
    except Exception as ex:  # figure is best-effort
        L += ["", f"(figure skipped: {type(ex).__name__}: {ex})"]
    p = od / f"REFPREP_{doc['tag']}.md"; p.write_text("\n".join(L) + "\n"); return p

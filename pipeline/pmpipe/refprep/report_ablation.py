"""V1.9 B1 - markdown tables of the ablation (from decide.judge) for B1_REPORT.md."""
from __future__ import annotations

from ..core import Dance, write_json
from .decide import NOISE, T, VARIANTS, judge

NAMES = {"A": "A 基线 it2000(原始参考)", "C0": "C0 重复 seed0", "C1": "C1 seed1", "A40": "(参考)基线 it40000", "V1": "V1 ank08", "V2": "V2 ground", "V3": "V3 vel90", "V4": "V4 rootxyz", "V5": "V5 combo", "V6": "V6 pinik*", "V7": "V7 combo+pinik*", "V8": "V8 ank10†", "V9": "V9 combo10†"}
RUN = {"V1": "v19_ref_ank08", "V2": "v19_ref_ground", "V3": "v19_ref_vel90", "V4": "v19_ref_rootxyz", "V5": "v19_ref_combo", "V6": "v19_ref_pinik", "V7": "v19_ref_combo_pinik", "V8": "v19_ref_ank10", "V9": "v19_ref_combo10"}
FLAGS = {"V1": "--ankle-margin 0.08", "V2": "--ground curve", "V3": "--vel-limit 0.9", "V4": "--fix-root xyz", "V5": "--ankle-margin 0.08 --vel-limit 0.9 --ground curve", "V6": "--fix-root pin-ik", "V7": "--ankle-margin 0.08 --vel-limit 0.9 --fix-root pin-ik", "V8": "--ankle-margin 0.10", "V9": "--ankle-margin 0.10 --vel-limit 0.9 --ground curve"}
TAG = {"V1": "ank08", "V2": "grnd", "V3": "vel90", "V4": "rootxyz", "V5": "combo", "V6": "pinik", "V7": "combo_pinik", "V8": "ank010", "V9": "combo10"}


def tables(dance: Dance) -> tuple[str, dict]:
    r = judge(dance); S, G = r["summaries"], r["grid"]; L = []
    f = lambda k, key, n=3: f"{S[k][key]:.{n}f}" if k in S else "-"
    g = lambda k, rn, sc, n=1: f"{G[k][rn][sc]:.{n}f}" if k in G and rn in G[k] else "-"
    L += ["| 模型 | T1 踝roll最小余量 rad (线≥0.080) | T2 根净漂移 m (线≤0.50) | T3 穿透最大 mm (线≤5.0) | G1 对原始参考 MPJPE(高度对齐) mm | 对自身参考 MPJPE mm | 存活(33次) | 饱和占比 | 力矩峰值比p95 | 闭环肩速比 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ["A", "C0", "C1", "A40"] + list(VARIANTS):
        if k in S:
            L.append(f"| {NAMES[k]} | {f(k, 'T1_ankle_margin_min')} | {f(k, 'T2_root_drift_mean', 2)} | {f(k, 'T3_pen_max_mm', 2)} | {f(k, 'G1_mpjpe_orig_zaligned_mm', 2)} | {f(k, 'mpjpe_own_zaligned_mm', 2)} | {f(k, 'G3_survival_all', 2)} | {f(k, 'G4_sat_all', 4)} | {f(k, 'G4_peak_ratio_p95', 2)} | {f(k, 'G5_shoulder_dq_ratio_max', 2)} |")
    L += ["", "评估器网格（14 工况×8，seed 1234；balance / fidelity；原始参考｜自身参考）与其它：", "", "| 模型 | balance 原始参考 | fidelity 原始参考 | balance 自身参考 | fidelity 自身参考 | 鲁棒存活(自身) | 踝roll跟踪误差p95 rad | 根XY误差(对自身参考) m | 护栏改写占比 | 足滑 m/s |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ["A", "C0", "C1"] + list(VARIANTS):
        if k in S or k in G:
            L.append(f"| {NAMES[k]} | {g(k, 'original_ref', 'balance')} | {g(k, 'original_ref', 'fidelity')} | {g(k, 'own_ref', 'balance')} | {g(k, 'own_ref', 'fidelity')} | {g(k, 'own_ref', 'survival_robust', 2)} | {f(k, 'ankle_track_err_p95')} | {f(k, 'root_xy_err_own_m')} | {f(k, 'guard_rewrite')} | {f(k, 'slip_mps')} |")
    n = r["noise"]
    L += ["", "噪声幅度（A,C0,C1 的 max−min）：" + "；".join(f"{T[t]['name']} {n[t]['range']:.3f}" for t in n) + "。", "", "| 变体 | 靶向指标 | 靶向显著改善 | 达通过线 | 守卫 G1–G5 | 判定（预登记） | 事后：去掉闭环肩速守卫 | run-id | 命令 |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in r["variants"].items():
        bad = [x for x, y in v["guards"].items() if not y["ok"]]
        L.append(f"| {NAMES[k]} | {'+'.join(v['targets'])} | {','.join(v['targets_improved']) or '-'} | {','.join(v['targets_line_met']) or '-'} | {'全部满足' if not bad else '违反: ' + ','.join(bad)} | **{v['verdict']}** | {v['verdict_excl_cl_shoulder_guard_posthoc']} | `{RUN[k]}` | `./pm refprep shuo_ai_ni --tag {TAG[k]} {FLAGS[k]}` |")
    L += ["", "T 指标逐项（值｜相对噪声的判定｜相对最优噪声样本的增益/需要）：", "", "| 变体 | T1 | T2 | T3 |", "|---|---|---|---|"]
    for k, v in r["variants"].items():
        L.append(f"| {NAMES[k]} | " + " | ".join(f"{v['T'][t]['value']:.3f}｜{v['T'][t]['status']}｜{v['T'][t]['gain_vs_best_noise']:+.3f}/{v['T'][t]['need']:.3f}" for t in ("T1", "T2", "T3")) + " |")
    L += ["", "长程判据（V5/V7）：" + "；".join(f"{k}: 守卫{'OK' if v['guards_ok'] else '违反'}，显著且达线 {v['significant_and_line_met'] or '无'} → {'GO' if v['go'] else 'NO-GO'}（事后去掉闭环肩速守卫: {'GO' if v['go_posthoc_excl_cl_shoulder_guard'] else 'NO-GO'}）" for k, v in r["longrun"].items())]
    return "\n".join(L), r


if __name__ == "__main__":
    t, r = tables(Dance("shuo_ai_ni")); write_json(Dance("shuo_ai_ni").dir / "v19/B_ref/ABLATION_RESULTS.json", r); print(t)

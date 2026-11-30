"""V1.9 B1 - apply the PRE-REGISTERED decision rule (PREREG.md §3-§4) to the closed-loop summaries (clcompare) + evaluator grids (evalgrid) + reference-level metrics.  No threshold here is tuned."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..core import Dance, read_json, write_json

NOISE = ["A", "C0", "C1"]
VARIANTS = {"V1": ("ank08", ["T1"]), "V2": ("grnd", ["T3"]), "V3": ("vel90", ["G5ref"]), "V4": ("rootxyz", ["T2"]), "V5": ("combo", ["T1", "T3"]), "V6": ("pinik", ["T2"]), "V7": ("combo_pinik", ["T1", "T2", "T3"]), "V8": ("ank010", ["T1"]), "V9": ("combo10", ["T1", "T3"])}
T = {"T1": dict(key="T1_ankle_margin_min", better=+1, line=0.080, min_gain=0.020, name="闭环踝roll最小余量 rad"), "T2": dict(key="T2_root_drift_mean", better=-1, line=0.50, min_gain=0.15, name="闭环根净漂移均值 m"),
     "T3": dict(key="T3_pen_max_mm", better=-1, line=5.0, min_gain=1.0, name="闭环穿透最大 mm")}


def significance(v, noise, better, min_gain):
    rng = max(noise) - min(noise); need = max(rng, min_gain)
    if better > 0:
        gain = v - max(noise); loss = min(noise) - v
    else:
        gain = min(noise) - v; loss = v - max(noise)
    return ("improved" if gain >= need else "degraded" if loss >= need else "no_sig_diff"), dict(gain_vs_best_noise=float(gain), need=float(need), noise_range=float(rng))


def load_all(dance: Dance):
    root = dance.dir / "v19/B_ref"; S, G = {}, {}
    for k in ["A", "C0", "C1", "A40"] + list(VARIANTS):
        f = root / "cl" / k / "summary.json"
        if f.exists():
            S[k] = read_json(f)
        for rn in ("original_ref", "own_ref"):
            g = root / "grid" / f"{k}_{rn}.json"
            if g.exists():
                G.setdefault(k, {})[rn] = read_json(g)["scores"]
    return S, G, root


def judge(dance: Dance) -> dict:
    S, G, root = load_all(dance); out = dict(variants={}, noise={}, summaries=S, grid=G)
    if not all(k in S for k in NOISE):
        out["error"] = "noise set incomplete"; return out
    nz = lambda key: [S[k][key] for k in NOISE]
    for tk, t in T.items():
        out["noise"][tk] = dict(values={k: S[k][t["key"]] for k in NOISE}, range=float(max(nz(t["key"])) - min(nz(t["key"]))))
    for vk, (tag, targets) in VARIANTS.items():
        if vk not in S:
            continue
        s = S[vk]; r = dict(tag=tag, targets=targets, T={}, guards={}, notes=[])
        for tk, t in T.items():
            st, d = significance(s[t["key"]], nz(t["key"]), t["better"], t["min_gain"])
            r["T"][tk] = dict(value=s[t["key"]], status=st, line_met=bool(s[t["key"]] >= t["line"] if t["better"] > 0 else s[t["key"]] <= t["line"]), **d)
        g = r["guards"]
        g["G1_mpjpe_orig_zaligned"] = dict(value=s["G1_mpjpe_orig_zaligned_mm"], limit=max(nz("G1_mpjpe_orig_zaligned_mm")) + 2.0, ok=bool(s["G1_mpjpe_orig_zaligned_mm"] <= max(nz("G1_mpjpe_orig_zaligned_mm")) + 2.0))
        for rn in ("original_ref", "own_ref"):
            for sc in ("balance", "fidelity"):
                if vk in G and rn in G[vk] and all(k in G and rn in G[k] for k in NOISE):
                    lim = min(G[k][rn][sc] for k in NOISE) - 2.0; g[f"G2_{sc}_{rn}"] = dict(value=G[vk][rn][sc], limit=lim, ok=bool(G[vk][rn][sc] >= lim))
        g["G3_survival"] = dict(value=[s["G3_survival_nominal"], s["G3_survival_all"]], limit=[1.0, min(nz("G3_survival_all"))], ok=bool(s["G3_survival_nominal"] >= 1.0 and s["G3_survival_all"] >= min(nz("G3_survival_all")) - 1e-9))
        for k, tol in (("G4_sat_all", 0.002), ("G4_hr_sat", 0.002), ("G4_peak_ratio_p95", 0.05)):
            g[k] = dict(value=s[k], limit=max(nz(k)) + tol, ok=bool(s[k] <= max(nz(k)) + tol))
        g["G5_cl_shoulder_dq_ratio"] = dict(value=s["G5_shoulder_dq_ratio_max"], limit=max(nz("G5_shoulder_dq_ratio_max")) + 0.05, ok=bool(s["G5_shoulder_dq_ratio_max"] <= max(nz("G5_shoulder_dq_ratio_max")) + 0.05))
        mf = root / "refprep" / tag / "metrics.json"
        if mf.exists():
            ref = read_json(mf)["after"]["velocity"]; sh = max(ref["shoulder_max_ratio"].values())
            r["ref_level"] = dict(shoulder_max_ratio=sh, max_ratio_conservative=ref["max_ratio_conservative"]); g["G5_ref_shoulder_le_0p9_if_vel_variant"] = dict(value=sh, limit=0.9 if vk in ("V3", "V5", "V7", "V9") else None, ok=bool(sh <= 0.9 + 1e-6) if vk in ("V3", "V5", "V7", "V9") else True)
        guards_ok = all(x["ok"] for x in g.values()); r["guards_ok"] = guards_ok
        if vk == "V3":
            tgt_ok = g["G5_ref_shoulder_le_0p9_if_vel_variant"]["ok"]
        else:
            tgt_ok = all(r["T"][tk]["status"] == "improved" for tk in targets)
        degraded = [tk for tk in T if r["T"][tk]["status"] == "degraded"]
        r["verdict"] = "回退" if (not guards_ok or degraded) else ("有效" if tgt_ok else ("部分有效" if any(r["T"][tk]["status"] == "improved" for tk in targets) else "无显著差异"))
        # POST-HOC (not pre-registered, reported next to the pre-registered verdict): same rule without the closed-loop shoulder-peak guard, whose noise band (n=3) proved too narrow for a single-frame extreme-value statistic
        ok2 = all(y["ok"] for x, y in g.items() if x != "G5_cl_shoulder_dq_ratio")
        r["verdict_excl_cl_shoulder_guard_posthoc"] = "回退" if (not ok2 or degraded) else ("有效" if tgt_ok else ("部分有效" if any(r["T"][tk]["status"] == "improved" for tk in targets) else "无显著差异"))
        r["targets_improved"] = [tk for tk in targets if tk in r["T"] and r["T"][tk]["status"] == "improved"]; r["targets_line_met"] = [tk for tk in targets if tk in r["T"] and r["T"][tk]["line_met"]]
        out["variants"][vk] = r
    longrun = {}
    for vk in ("V5", "V7", "V9"):
        if vk in out["variants"]:
            r = out["variants"][vk]; both = [tk for tk in T if r["T"][tk]["status"] == "improved" and r["T"][tk]["line_met"]]
            ok2 = all(y["ok"] for x, y in r["guards"].items() if x != "G5_cl_shoulder_dq_ratio")
            longrun[vk] = dict(guards_ok=r["guards_ok"], significant_and_line_met=both, go=bool(r["guards_ok"] and len(both) >= 2), go_posthoc_excl_cl_shoulder_guard=bool(ok2 and len(both) >= 2))
    out["longrun"] = longrun; out["longrun_go"] = any(v["go"] for v in longrun.values()) if longrun else None
    return out


def main():
    d = Dance("shuo_ai_ni"); r = judge(d); write_json(d.dir / "v19/B_ref/ABLATION_RESULTS.json", r)
    print(json.dumps({k: {x: v[x] for x in ("verdict", "targets_improved", "targets_line_met", "guards_ok")} for k, v in r["variants"].items()}, ensure_ascii=False, indent=1)); print(r.get("longrun"))


if __name__ == "__main__":
    main()

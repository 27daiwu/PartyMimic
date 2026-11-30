"""V1.9 B1 - closed-loop (deployment control chain, MuJoCo, CPU) evaluation of the 2000-iteration refprep ablation models + the pre-registered decision.

Protocol (results/shuo_ai_ni/v19/B_ref/PREREG.md, sha256 in PREREG.sha256):
  * every model is driven by ITS OWN reference (the deployed form): nominal (reference start + 8 seeded perturbed starts) + 6 stress conditions x 4 perturbed starts (33 rollouts);
  * cross-check on the COMMON (original) reference: nominal reference start + 4 perturbed starts (5 rollouts);
  * perturbed starts are seeded identically for every model; <= 8 processes.
Metrics: abtest._metrics (MPJPE own / original reference, z-aligned + plain, penetration, torque, guard, slip ...) + T1 ankle-roll min margin, T2 root net drift, shoulder |dq|/vel_lim.
GPU part (evaluator grid) is in evalgrid.py and always runs under `flock /tmp/pm_gpu.lock`.
"""
from __future__ import annotations

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .. import abtest as AB, quality as Q
from ..core import REPO, S2R_PY, Dance, read_json, sh, write_json

PAD = 50
LIM = 0.2618
STRESS = ["push_f", "push_l", "delay10", "kp0.85", "fric0.6", "noise"]
SHOULDER_IDX = [15, 16, 17, 22, 23, 24]
VLIM = np.array([32, 32, 32, 20, 37, 37, 32, 32, 32, 20, 37, 37, 32, 0, 0, 37, 37, 37, 37, 37, 22, 22, 37, 37, 37, 37, 37, 22, 22], float)


def models(dance: Dance) -> dict:
    """key -> (checkpoint, own padded npz).  A = baseline it2000 (read only)."""
    orig = dance.padded_npz; R = dance.dir / "runs"; d = {"A": (R / "robust_d_v1/train/ckpt_002000.pt", orig), "C0": (R / "v19_ref_ctrl0/train/ckpt_002000.pt", orig), "C1": (R / "v19_ref_ctrl1/train/ckpt_002000.pt", orig),
         "A40": (R / "robust_d_v1/train/ckpt_040000.pt", orig),
         "A4k": (R / "robust_d_v1/train/ckpt_004000.pt", orig), "A6k": (R / "robust_d_v1/train/ckpt_006000.pt", orig),  # exploratory trend references (PREREG_ADDENDUM 2)
         "V1_6k": (R / "v19_ref_ank08/train/ckpt_006000.pt", dance.run("v19_ref_ank08").motion_padded_npz), "V7_6k": (R / "v19_ref_combo_pinik/train/ckpt_006000.pt", dance.run("v19_ref_combo_pinik").motion_padded_npz)}  # A40 = V1.8 final model, scale anchor only (not part of the noise set)
    for k, r in (("V1", "ank08"), ("V2", "ground"), ("V3", "vel90"), ("V4", "rootxyz"), ("V5", "combo"), ("V6", "pinik"), ("V7", "combo_pinik"), ("V8", "ank10"), ("V9", "combo10")):
        rid = f"v19_ref_{r}"; run = dance.run(rid); d[k] = (R / rid / "train/ckpt_002000.pt", run.motion_padded_npz)
    return d


def _rollouts(model: dict, padded: Path, out: Path, procs: int, nominal=True, cross=False):
    out.mkdir(parents=True, exist_ok=True); files = {}
    def go(cond, n, init, tag):
        base = [S2R_PY, REPO / "pipeline/pmpipe/rollout.py", "--onnx", model["onnx"], "--params", model["params"], "--padded-npz", padded, "--cond", cond]
        fs = sorted(out.glob(f"{tag}_*.npz")) if n > 1 else ([out / f"{tag}.npz"] if (out / f"{tag}.npz").exists() else [])
        if len(fs) < n:
            [p.unlink() for p in fs]
            sh(base + ["--out", out / (f"{tag}.npz"), "--init", init, "--n", n, "--procs", min(procs, n)], check=True, capture=True)
            fs = sorted(out.glob(f"{tag}_*.npz")) if n > 1 else [out / f"{tag}.npz"]
        return fs[:n]
    files["nominal"] = go("nominal", 1, "ref", "nominal_ref") + go("nominal", 8 if not cross else 4, "perturb", "nominal_perturb")
    if not cross:
        for c in STRESS:
            files[c] = go(c, 4, "perturb", f"{c}_perturb")
    return files


def _extra(a):
    f, padded = a; ro = Q.load_rollout(f); q, dq, root = ro["q"], ro["dq"], ro["root_p"]; T = len(ro["t"]); s = slice(PAD, T - PAD)
    m = np.minimum(q[s][:, [5, 11]] + LIM, LIM - q[s][:, [5, 11]])
    return dict(ankle_margin_min=float(m.min()), ankle_margin_min_L=float(m[:, 0].min()), ankle_margin_min_R=float(m[:, 1].min()), ankle_over_limit_frames=int((m < 0).any(1).sum()),
                ankle_roll_track_err_p95=float(np.percentile(np.abs(q[s][:, [5, 11]] - Q.load_ref(Path(padded))["q"][:T][s][:, [5, 11]]), 95)),
                root_drift_m=float(np.linalg.norm(root[T - PAD - 1, :2] - root[PAD, :2])), root_max_dist_m=float(np.linalg.norm(root[s, :2] - root[PAD, :2], axis=1).max()),
                shoulder_dq_ratio_max=float((np.abs(dq[s][:, SHOULDER_IDX]) / VLIM[SHOULDER_IDX]).max()), dq_ratio_max_all=float((np.abs(dq[s][:, VLIM > 0]) / VLIM[VLIM > 0]).max()),
                tau_ratio_max=float(np.abs(ro["tau_ratio"][s]).max()))


def _both(a):
    f, padded = a; m = AB._metrics((f, padded)); m.update(_extra(a)); return m


def evaluate(key: str, ckpt: Path, own: Path, orig: Path, out: Path, procs=8, dance: Dance | None = None) -> dict:
    """returns {'own': {cond: [rows]}, 'common': {...}} and caches to out/metrics.json"""
    res_f = out / "metrics.json"
    if res_f.exists():
        return read_json(res_f)
    d = dance or Dance("shuo_ai_ni"); motion_npz = d.npz if Path(own) == Path(d.padded_npz) else Path(str(own).replace("_padded", "")).parent.parent / Path(own).parent.name.replace("_padded", "") / (Path(own).stem.replace("_padded", "") + ".npz")
    m = AB.export_eval_model(Path(ckpt), out / "model", Path(motion_npz) if Path(motion_npz).exists() else d.npz)
    own_files = _rollouts(m, own, out / "traj_own", procs); cross = _rollouts(m, orig, out / "traj_common", procs, cross=True)
    res = dict(key=key, ckpt=str(ckpt), ckpt_sha12=m["ckpt_sha12"], onnx_sha12=m["onnx_sha12"], parity=m["parity"], own={}, common={})
    with Pool(procs) as pool:
        for tag, files, padded in (("own", own_files, own), ("common", cross, orig)):
            for c, fs in files.items():
                res[tag][c] = pool.map(_both, [(str(f), str(padded)) for f in fs])
        # MPJPE of the OWN rollouts against the ORIGINAL reference (common-reference tracking error)
        res["own_vs_original_ref"] = {c: pool.map(_both, [(str(f), str(orig)) for f in fs]) for c, fs in own_files.items() if c == "nominal"}
    write_json(res_f, res); return res


def agg(rows, key, fn=np.mean):
    v = [r[key] for r in rows if r.get(key) is not None and np.isfinite(r[key])]; return float(fn(v)) if v else float("nan")


def summarize(res: dict) -> dict:
    nom = res["own"]["nominal"]; allr = [r for c in res["own"] for r in res["own"][c]]; ov = res["own_vs_original_ref"]["nominal"]; cm = res["common"]["nominal"]
    return dict(
        T1_ankle_margin_min=min(r["ankle_margin_min"] for r in nom), T1_ankle_margin_mean_of_min=agg(nom, "ankle_margin_min"),
        T2_root_drift_mean=agg(nom, "root_drift_m"), T2_root_drift_max=agg(nom, "root_drift_m", np.max),
        T3_pen_max_mm=max(r["pen_dance_max_mm"] for r in nom), T3_pen_mean_mm=agg(nom, "pen_dance_max_mm"),
        G1_mpjpe_orig_zaligned_mm=agg(ov, "mpjpe_zaligned_mm"), G1_mpjpe_orig_plain_mm=agg(ov, "mpjpe_plain_mm"), mpjpe_own_zaligned_mm=agg(nom, "mpjpe_zaligned_mm"), mpjpe_own_plain_mm=agg(nom, "mpjpe_plain_mm"),
        G3_survival_all=float(np.mean([r["survived"] for r in allr])), G3_survival_nominal=float(np.mean([r["survived"] for r in nom])), G3_n=len(allr),
        G4_sat_all=agg(nom, "sat_all"), G4_hr_sat=agg(nom, "hr_sat"), G4_peak_ratio_p95=agg(nom, "peak_ratio_p95"), G4_hr_peak_nm=agg(nom, "hr_peak_nm"),
        G5_shoulder_dq_ratio_max=max(r["shoulder_dq_ratio_max"] for r in nom), dq_ratio_max_all=max(r["dq_ratio_max_all"] for r in nom),
        jmae_own=agg(nom, "jmae_rad"), tilt_p95=agg(nom, "tilt_p95"), root_xy_err_own_m=agg(nom, "root_xy_err_mean_m"), root_xy_err_end_own_m=agg(nom, "root_xy_err_end_m"), slip_mps=agg(nom, "foot_slip_mps"), guard_rewrite=agg(nom, "guard_rewrite"),
        ankle_track_err_p95=agg(nom, "ankle_roll_track_err_p95"), ankle_over_limit_frames_max=max(r["ankle_over_limit_frames"] for r in nom),
        common_ref_cross=dict(T1=min(r["ankle_margin_min"] for r in cm), T2=agg(cm, "root_drift_m"), T3=max(r["pen_dance_max_mm"] for r in cm), mpjpe_z=agg(cm, "mpjpe_zaligned_mm"), survival=float(np.mean([r["survived"] for r in cm]))),
    )


def main():
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("--keys", nargs="*", default=None); ap.add_argument("--procs", type=int, default=8); ap.add_argument("--dance", default="shuo_ai_ni"); ap.add_argument("--out", default=None)
    a = ap.parse_args(); d = Dance(a.dance); M = models(d); root = Path(a.out) if a.out else d.dir / "v19/B_ref/cl"
    for k in (a.keys or list(M)):
        ck, own = M[k]
        if not Path(ck).exists():
            print(f"[skip] {k}: {ck} missing", flush=True); continue
        r = evaluate(k, ck, own, d.padded_npz, root / k, a.procs, d); s = summarize(r); write_json(root / k / "summary.json", s)
        print(k, json.dumps({x: (round(v, 4) if isinstance(v, float) else v) for x, v in s.items() if x != "common_ref_cross"}), flush=True)


if __name__ == "__main__":
    main()

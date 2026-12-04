#!/usr/bin/env python3
"""Rewrite the robot-limit lines (vel_lim / vel_known / effort_lim) of deployed policy_params.txt files from the repo-owned G1 tables
(pipeline/sim2sim/g1_robot.py == Unitree URDF Rev 1.0) and refresh the library meta.json params_sha256.  Everything else in the file is untouched
(joint order, default pose, action scale, kp/kd, pos limits): the ONNX and motion.bin of a model never change.

Why: the inherited sim2real table had hip roll at 88 N.m / 32 rad/s and no velocity entry for waist roll / pitch; the URDF (and the training
constants) say hip roll 139 N.m / 20 rad/s and waist roll / pitch 37 rad/s.  On the 2026-12-04 real-robot runs the C++ clipped the hip-roll torque
36 % below the hardware (hip-roll torque ratio 0.88-1.01 in every fault) while allowing 60 % more hip-roll speed than rated.

usage: PYTHONPATH=pipeline:src .venv/bin/python tools/patch_params_limits.py [--dry] [--backup DIR] library/<name> [...]
       (no paths = every library/<name>/policy_params.txt)
"""
import argparse, hashlib, json, shutil, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "pipeline/sim2sim"))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def patch(path: Path, dry=False, backup=None):
    import g1_robot as R
    sys.path.insert(0, str(REPO / "pipeline"))
    from pmpipe.deploy_assets import fmt   # the exact number formatting of the exporter, so patched files are textually identical to freshly exported ones
    lines = path.read_text().splitlines(); out = []; names = None; changed = []
    for ln in lines:
        k, *v = ln.split()
        if k == "joint_names":
            names = v[1:]
        if k == "vel_lim" and names:
            new = "vel_lim 29 " + fmt([R.VEL_LIMIT[n] for n in names]); changed.append((ln, new)); ln = new
        elif k == "vel_known" and names:
            new = "vel_known 29 " + " ".join("1" for n in names); changed.append((ln, new)); ln = new
        elif k == "effort_lim" and names:
            new = "effort_lim 29 " + fmt([R.EFFORT_LIMIT[n] for n in names]); changed.append((ln, new)); ln = new
        out.append(ln)
    assert names and len(names) == 29, path
    before = sha(path)
    if dry:
        return dict(path=str(path), changed=[c[0][:60] for c in changed if c[0] != c[1]], before=before, after=None)
    if backup:
        Path(backup).mkdir(parents=True, exist_ok=True); shutil.copy2(path, Path(backup) / f"{path.parent.name}_policy_params.txt")
    path.write_text("\n".join(out) + "\n")
    after = sha(path)
    meta = path.parent / "meta.json"
    if meta.exists():
        m = json.loads(meta.read_text()); old = m.get("params_sha256"); m["params_sha256"] = after
        m.setdefault("notes", []).append(f"{__import__('time').strftime('%F %T')} policy_params.txt limit lines rewritten from the URDF tables (tools/patch_params_limits.py): hip roll 139 N.m / 20 rad/s, waist roll/pitch vel 37 rad/s; onnx/motion unchanged; previous params sha256 {old}")
        meta.write_text(json.dumps(m, indent=1, ensure_ascii=False))
    return dict(path=str(path), changed=[c[0][:60] for c in changed if c[0] != c[1]], before=before, after=after)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("paths", nargs="*"); ap.add_argument("--dry", action="store_true"); ap.add_argument("--backup", default=None); a = ap.parse_args()
    paths = [Path(p) for p in a.paths] or sorted((REPO / "library").glob("*/policy_params.txt"))
    for p in paths:
        r = patch(p, a.dry, a.backup); print(("DRY " if a.dry else "") + f"{p.parent.name:36s} changed lines {len(r['changed'])}  sha {r['before'][:12]} -> {str(r['after'])[:12]}")

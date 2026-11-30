"""refprep.api - `./pm refprep <dance> --tag T [--ankle-margin X] [--vel-limit R] [--fix-root MODE] [--ground MODE]`.

Order (each step independently switchable; with every switch off nothing is written):
  1 velocity limit (joints only)  ->  2 ankle-roll soft limit (joints only)  ->  3 root-fix (xy | xyz | repair | pin-ik; pin-ik also edits legs; ankle limit re-enforced after it)
  ->  4 ground calibration (root Z; skipped when the root-fix already set Z: xyz | repair | pin-ik)  ->  5 final no-penetration lift (whenever 2/3/4 ran)
All body states / velocities are then recomputed with the converter used by `prepare`; frame count, fps, root orientation are unchanged (asserted).
Outputs (new files only; the source clip is never modified):
  results/<d>/motions/<d>_<tag>/<d>_<tag>.npz   +  results/<d>/motions/<d>_<tag>_padded/<d>_<tag>_padded.npz   (usable as a run's motion_dir)
  results/<d>/v19/B_ref/refprep/<tag>/{metrics.json, REFPREP_<tag>.md, refprep_<tag>.png}
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import ankle as AN, ground as GR, rootfix as RF, velocity as VE
from .common import VERSION, PAD, joint_limits, load, load_vel_lim, paths, report_dir, with_joints, write_motion
from .metrics import ref_metrics


@dataclass
class Options:
    ankle_margin: float | None = None   # rad; None = off
    ankle_knee: float = 0.10
    vel_limit: float | None = None      # ratio of hardware vel_lim (e.g. 0.9); None = off
    ground: str = "none"                # none | curve | static
    fix_root: str = "none"              # none | xy | xyz | repair | pin-ik
    params: str | None = None           # deployment policy_params.txt for vel_lim (default: built-in table)

    def active(self) -> bool:
        return self.ankle_margin is not None or self.vel_limit is not None or self.ground != "none" or self.fix_root != "none"


def process(src: Path, opt: Options, log=print) -> dict:
    """pure data path: returns dict(root_p, q, steps=info per step).  Does not write anything."""
    M0 = load(src); names = M0["joint_names"]; lo, hi = joint_limits(); vlim = load_vel_lim(opt.params); fps = M0["fps"]
    M = dict(M0); steps = {}; touched_feet = False
    if opt.vel_limit is not None:
        q, info = VE.limit(M["q"], fps, vlim, opt.vel_limit, names)
        M = with_joints(M, q=q); steps["velocity"] = info; log(f"[refprep] velocity: frames over {opt.vel_limit}x limit {info['frames_over_before']} -> {info['frames_over_after']} (new {info['new_exceed_frames']}), max change {info['max_change_rad']:.3f} rad")
    if opt.ankle_margin is not None:
        q, info = AN.compress(M["q"], names, lo, hi, opt.ankle_margin, opt.ankle_knee)
        M = with_joints(M, q=q); steps["ankle"] = info; touched_feet = True
        log("[refprep] ankle roll soft limit: " + "; ".join(f"{k.split('_')[0]} margin {v['min_margin_before']:.3f}->{v['min_margin_after']:.3f}" for k, v in info.items()))
    root = M["root_p"]
    if opt.fix_root != "none":
        root, q, info = RF.fix(M, opt.fix_root, log=lambda *a: None)
        M = with_joints(M, q=q, root_p=root); steps["root_fix"] = info; touched_feet = True
        if opt.fix_root == "pin-ik" and opt.ankle_margin is not None:  # IK may move the ankle roll back towards the limit: re-enforce (identity where already inside)
            q2, info2 = AN.compress(M["q"], names, lo, hi, opt.ankle_margin, opt.ankle_knee); M = with_joints(M, q=q2); steps["ankle_reenforce_after_ik"] = info2
        log(f"[refprep] root-fix {opt.fix_root}: net travel {np.linalg.norm(root[-1, :2] - root[0, :2]):.2f} m")
    if opt.ground != "none" and opt.fix_root in ("none", "xy"):
        root, info = GR.apply(M, opt.ground); M = with_joints(M, root_p=root); steps["ground"] = info; touched_feet = True
        log(f"[refprep] ground {opt.ground}: dz {info['ground_range_mm']} mm")
    if touched_feet:
        root, mx = GR.lift(M["root_p"], M["root_q"], M["q"], fps); M = with_joints(M, root_p=root); steps["final_lift"] = dict(max_lift_mm=mx)
    steps["effects_on_feet"] = AN.foot_effects(M0, M) if touched_feet else None
    return dict(root_p=M["root_p"], q=M["q"], steps=steps, M0=M0)


def run(dance, tag: str, opt: Options, src: Path | None = None, force=False, results_root: Path | None = None, report=True, log=print) -> dict:
    from ..core import sha256
    from ..prepare import make_padded
    if not opt.active():
        raise SystemExit("refprep: nothing to do (give at least one of --ankle-margin / --vel-limit / --fix-root / --ground)")
    src = Path(src) if src else dance.npz
    P = paths(dance, tag)
    if results_root is not None:
        rr = Path(results_root) / dance.name / "motions"; n = P["name"]
        P = dict(name=n, npz=rr / n / f"{n}.npz", padded_dir=rr / f"{n}_padded", padded_npz=rr / f"{n}_padded" / f"{n}_padded.npz")
    od = report_dir(dance, tag, results_root)
    if P["npz"].exists() and P["padded_npz"].exists() and not force:
        log(f"[refprep] {P['npz']} exists (use --force to redo)")
        return dict(reused=True, paths=P, report_dir=od)
    t0 = time.time(); R = process(src, opt, log=log)
    info = dict(options=asdict(opt), tag=tag, time=time.strftime("%F %T"), steps=R["steps"])
    out = write_motion(src, P["npz"], R["root_p"], R["q"], info)
    z0 = np.load(src, allow_pickle=True)
    for k in ("fps", "joint_names", "body_names"):
        assert np.array_equal(out[k], z0[k]), k
    assert out["joint_pos"].shape == z0["joint_pos"].shape
    bi = [str(n) for n in z0["body_names"]].index("pelvis"); assert np.abs(out["body_quat_w"][:, bi].astype(float) - z0["body_quat_w"][:, bi]).max() < 1e-5, "root orientation changed"
    P["padded_dir"].mkdir(parents=True, exist_ok=True)
    if P["padded_npz"].exists():
        P["padded_npz"].unlink()
    make_padded(str(P["npz"]), str(P["padded_npz"]))
    vlim = load_vel_lim(opt.params)
    mb, ma = ref_metrics(src, vlim), ref_metrics(P["npz"], vlim, src=src)
    od.mkdir(parents=True, exist_ok=True)
    doc = dict(version=VERSION, tag=tag, options=asdict(opt), source=str(src), source_sha256=sha256(src), output=str(P["npz"]), output_sha256=sha256(P["npz"]), padded=str(P["padded_npz"]), padded_sha256=sha256(P["padded_npz"]),
               steps=R["steps"], before=mb, after=ma, seconds=time.time() - t0)
    (od / "metrics.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str))
    if report:
        from .report import write_report
        doc["report"] = str(write_report(od, doc, src, P["npz"]))
    log(f"[refprep] done in {time.time() - t0:.1f}s -> {P['padded_npz']}")
    return dict(reused=False, paths=P, report_dir=od, metrics=doc)

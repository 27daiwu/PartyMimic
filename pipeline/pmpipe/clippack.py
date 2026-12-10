#!/usr/bin/env python3
"""V1.9 A line: ONE command from a frozen, admitted model + a dance reference to a deployable CLIP package.

  python -m pmpipe.clippack --dance shuo_ai_ni --parent robust_d_v1 --tag m55 --start 5.5 --end 9.5 [--blend-in S] [--blend-out S] [--ankle-margin 0.08] [--vel-frac 0.8]

 1. builds the clip (pmpipe.clip: contiguous dance frames + min-jerk blend from / back to the dance's first frame, optional ankle-roll soft limit / velocity limit) -> results/<dance>/motions/<dance>_clip_<tag>{,_padded}/
    + the CLIP'S OWN AUDIO (V2.14: the dance's track cropped to the same time span, blend frames silent) -> <dance>_clip_<tag>/<name>.pcm
 2. creates a PSEUDO run `v19_clip_<tag>` (NOT registered in pm/index.json: the default run of the dance is untouched) that points at the clip as its motion and re-uses the parent's model byte for byte
 3. regenerates the deploy assets from (parent ONNX + parent yaml + clip) and checks policy.onnx / policy_params.txt are identical to the parent's (only motion.bin differs)
 4. runs the pipeline's own Sim2Sim (15 conditions x 24 initial states, same gate as every dance) on the clip -> pm/admission.json (hard re-evaluation / ONNX parity are INHERITED from the parent: same checkpoint, same ONNX hash)
 5. `./pm package`'s packager (cpp_g1_v4) -> zip (admission must be PASS)
Nothing connects to a robot. The parent run, the dance's own motion files and every DIY product are only read.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from . import clip as CL
from . import package as PK
from . import post
from .core import REPO, Dance, Logger, Run, die, load_cfg, now, read_json, sha256, sh, write_json


def build(dance: Dance, tag: str, start: float, end: float, blend_in, blend_out, ankle_margin, vel_frac, soft_joints=None, soft_margin=None,
          audio_src=None, no_audio: bool = False):
    M = CL.load_motion(dance.npz)
    bi = blend_in if blend_in is not None else (0.0 if start <= 0 else None)
    sj = CL.auto_joints(M, soft_margin or ankle_margin or 0.08, True, start, end) if soft_joints == 'auto' else ([CL.JOINTS.index(n) for n in soft_joints.split(',')] if soft_joints else None)
    clip, info = CL.build_clip(M, start, end, bi, blend_out, 0, ankle_margin, vel_frac, sj, soft_margin)
    name = f"{dance.name}_clip_{tag}"
    npz = CL.write_npz(clip, dance.motions / name / f"{name}.npz")
    pad = dance.motions / f"{name}_padded" / f"{name}_padded.npz"
    shp = CL.make_padded(npz, pad)
    info.update(soft_limit_joints_list=list((info.get('soft_limit_joints') or {}).keys()), source_frames=int(len(M['jp'])), full_dance=bool(info['start_frame'] == 0 and info['end_frame'] == len(M['jp'])), npz=str(npz), padded=str(pad), padded_frames=int(shp[0]), created=now(), source_npz_sha256=sha256(dance.npz), tool="pmpipe.clip")
    write_json(dance.motions / name / f"{name}.clip.json", info)
    # V2.14: the clip's own audio (the dance track cropped to [start, end), blend frames silent) next to the npz; the packager then ships it as audio/<name>.pcm
    au = CL.build_audio(npz, dance.name, audio_src, not no_audio)
    info["audio"] = None if not au else dict(path=au["output"]["path"], seconds=au["output"]["seconds"], kind=au["plan"]["kind"], plan_sha256=au["plan_sha256"],
                                             source=au["source"]["kind"], check=au["check"], copy=au["copy"])
    if au:
        write_json(dance.motions / name / f"{name}.clip.json", info)
    return npz, pad, info


def clip_run(dance: Dance, parent_id: str, tag: str, label: str, npz: Path, pad: Path, info: dict, risk_note: str | None = None) -> tuple[Run, Run]:
    idx = dance.index()
    if parent_id not in idx["runs"]:
        die(f"parent run '{parent_id}' not found")
    parent = Run(dance, parent_id, idx["runs"][parent_id])
    padm = parent.admission()
    if padm.get("real_robot_admission") != "PASS":
        die(f"parent run admission is {padm.get('real_robot_admission')}: a clip package needs an admitted parent model", 5)
    meta = dict(layout="nested", train_cfg=parent.meta.get("train_cfg"), created=now(), motion_dir=str(pad.parent), motion_npz=str(npz), parent=parent_id,
                clip=dict(label=label, tag=tag, risk_note=risk_note, full_dance=info.get('full_dance', False), vel_limit_changes=info.get('vel_limit'), parent_run=parent_id, parent_iteration=padm["final"]["iteration"], start_s=info["start_s"], end_s=info["end_s"], total_s=info["total_s"],
                          blend_in_frames=info["blend_in_frames"], blend_out_frames=info["blend_out_frames"], ankle_soft_limit_margin=(info.get("ankle_soft_limit") or {}).get("margin_rad"), vel_limit_frac=info.get("vel_limit_frac"),
                          peak_vel_ratio=info["peak_vel_ratio"], ankle_roll_min_margin_ref=info["ankle_roll_min_margin"], clip_npz=str(npz), clip_info=str(npz.with_suffix(".clip.json"))))
    run = Run(dance, f"v19_clip_{tag}", meta)
    run.mk()
    write_json(run.pm / "clip_meta.json", meta)
    return run, parent


def assets_and_admission(run: Run, parent: Run, ecfg: dict, dcfg: dict, procs: int, log) -> dict:
    padm = parent.admission(); fin = padm["final"]; it = fin["iteration"]
    onnx, yml = Path(fin["onnx"]), Path(fin["yaml"])
    a = run.final / f"assets/it{it:06d}"
    r = sh([post.DEPLOY_ASSETS, "--onnx", onnx, "--yaml", yml, "--motion", run.motion_npz, "--out", a, "--provenance", f"clip {run.id} of {parent.id} it{it}; onnx {sha256(onnx)[:12]}  clip {run.motion_npz.name}"], capture=True)
    if r.returncode:
        die("deploy asset generation failed:\n" + r.stdout[-1500:] + r.stderr[-1500:], 3)
    same = {n: sha256(a / n) == sha256(Path(fin["assets"]) / n) for n in ("policy.onnx", "policy_params.txt", "fk_chain.txt")}
    differ = sha256(a / "motion.bin") != sha256(Path(fin["assets"]) / "motion.bin")
    log("assets", identical_to_parent=same, motion_bin_differs=differ)
    if not all(same.values()) or not differ:
        die(f"asset check failed: {same}, motion.bin differs from parent: {differ}", 3)
    art = dict(iteration=it, checkpoint=fin["checkpoint"], onnx=str(onnx), yaml=str(yml), assets=str(a), parity=padm["onnx_parity"])
    res = post.sim2sim(run, art, ecfg, log, procs=procs)
    gate = post.sim2sim_gate(res, ecfg)
    log(f"sim2sim gate: {'PASS' if gate['passed'] else 'FAIL'}", mean=round(gate["mean"], 3), worst=gate["worst"])
    adm = dict(dance=run.dance.name, run=run.id, selection=dict(primary=it, order=[it], any_eligible=True, inherited_from=parent.id),
               eval_gate=dict(passed=bool(padm["eval_gate"]["passed"]), scores=padm["eval_gate"]["scores"], inherited_from=f"{parent.id} it{it} (same checkpoint and ONNX hash; the clip changes only the reference)"),
               sim2sim=gate, onnx_parity=padm["onnx_parity"], provenance=padm.get("provenance"), candidates_tried=[dict(iteration=it, parity=padm["onnx_parity"], sim2sim=gate)],
               final=dict(iteration=it, **{k: art[k] for k in ("checkpoint", "onnx", "yaml", "assets")}), clip=run.meta["clip"],
               note="PASS = offline gates only (Sim2Sim of THIS clip + inherited eval/parity of the parent model); NOT a real-robot result", updated=now())
    adm["real_robot_admission"] = "PASS" if (gate["passed"] and padm["onnx_parity"]["pass"] and adm["eval_gate"]["passed"]) else "FAILED"
    run.save_admission(adm)
    return adm


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dance", required=True); ap.add_argument("--parent", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--label", default=None)
    ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--end", type=float, required=True)
    ap.add_argument("--blend-in", type=float, default=None); ap.add_argument("--blend-out", type=float, default=None)
    ap.add_argument("--ankle-margin", type=float, default=None); ap.add_argument("--vel-frac", type=float, default=None); ap.add_argument("--soft-joints", default=None); ap.add_argument("--soft-margin", type=float, default=None)
    ap.add_argument("--procs", type=int, default=16); ap.add_argument("--no-package", action="store_true"); ap.add_argument("--deploy-cfg", default="cpp_g1_v4"); ap.add_argument("--eval-cfg", default="balance_first_v1")
    ap.add_argument("--audio-src", default=None, help="V2.14: explicit music source (pcm / wav / original.mp4) for the clip; default $PM_AUDIO_DIR -> library -> <dataset>/original.mp4")
    ap.add_argument("--no-audio", action="store_true", help="V2.14: do not render the clip's audio")
    ap.add_argument("--risk-note", default=None, help="text of the last line of QUICKSTART.md (offline caveats)")
    ap.add_argument("--compare-to", default=None, help="previous package zip for the framework-diff section")
    a = ap.parse_args()
    dance = Dance(a.dance)
    label = a.label or f"{a.dance} 片段 {a.start:g}–{a.end:g} s"
    npz, pad, info = build(dance, a.tag, a.start, a.end, a.blend_in, a.blend_out, a.ankle_margin, a.vel_frac, a.soft_joints, a.soft_margin, a.audio_src, a.no_audio)
    run, parent = clip_run(dance, a.parent, a.tag, label, npz, pad, info, a.risk_note)
    log = Logger(run.logs / "clippack.log")
    ecfg, dcfg = load_cfg("eval", a.eval_cfg), load_cfg("deploy", a.deploy_cfg)
    adm = assets_and_admission(run, parent, ecfg, dcfg, a.procs, log)
    print(json.dumps(dict(admission=adm["real_robot_admission"], sim2sim_mean=adm["sim2sim"]["mean"], worst=adm["sim2sim"]["worst"], run=str(run.root)), ensure_ascii=False))
    if a.no_package or adm["real_robot_admission"] != "PASS":
        return
    out = PK.package(run, dcfg, log=log, compare_to=a.compare_to)
    print(json.dumps({k: out[k] for k in ("zip", "sha256", "package_id", "selfcheck")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

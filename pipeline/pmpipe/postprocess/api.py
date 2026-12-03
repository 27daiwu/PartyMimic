"""postprocess.api - write the post-processed motion (new files only), the mandatory before/after report, and the CLI glue.

Outputs (all NEW files; the source npz is never opened for writing and its sha256 is verified before / after):
  results/<d>/motions/<d>_pp<tag>/<d>_pp<tag>.npz  +  results/<d>/motions/<d>_pp<tag>_padded/<d>_pp<tag>_padded.npz      (native Video2Robot NPZ keys + `postprocess_info`; usable as a run's motion_dir)
  results/<d>/postprocess/<tag>/{metrics.json, POSTPROCESS_<tag>.md, postprocess_<tag>.png, [labels/<..>_contact.npz], [<d>_pp<tag>_compare.mp4]}
Candidate files are written under the report directory first and moved into motions/ only after every hard invariant (and, for `slip`, the frozen contact_refine QA gate unless --allow-qa-fail) passed.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from ..core import RESULTS, die, sha256
from . import compare as CMP, config as C, steps as ST


def out_names(name: str, plan: C.Plan, results_root: Path | None = None) -> dict:
    root = Path(results_root or RESULTS) / name; n = f"{name}_{C.run_suffix(plan)}"
    return dict(name=n, npz=root / "motions" / n / f"{n}.npz", padded_dir=root / "motions" / f"{n}_padded", padded_npz=root / "motions" / f"{n}_padded" / f"{n}_padded.npz", report_dir=root / "postprocess" / plan.tag)


def write_motion(src: Path, dst: Path, root_p, q, info: dict, root_q=None) -> dict:
    """native npz layout: all source keys (same dtype / shape), states recomputed by the converter code from (root_p, root orientation, q), + postprocess_info.
    root_q None = the SOURCE root orientation (every step before V2.11 keeps it bit-identical); V2.11 dynfeas passes a new orientation."""
    from ..contact_refine import export
    z = dict(np.load(src, allow_pickle=True)); names = [str(n) for n in z["body_names"]]; r = names.index("pelvis")
    root_q = z["body_quat_w"][:, r].astype(float) if root_q is None else np.asarray(root_q, float); fps = float(np.ravel(z["fps"])[0])
    st = export.recompute_states(np.asarray(root_p, float), root_q, np.asarray(q, float), fps)
    st["body_quat_w"] = export.sign_align(st["body_quat_w"], z["body_quat_w"]).astype(np.float32)
    out = dict(z); out.update(st)
    for k in z:
        if k in st:
            assert out[k].shape == z[k].shape and out[k].dtype == z[k].dtype, k
    out["postprocess_info"] = np.array(json.dumps(info, default=str))
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True); np.savez(dst, **out)
    return out


def run(src, name: str, plan: C.Plan, results_root: Path | None = None, force=False, video=False, allow_qa_fail=False, labels=True, params=None, log=print) -> dict:
    """pure-API entry (no argparse).  Raises SystemExit(3) when the QA gate of `slip` fails (report written, motion NOT installed) and AssertionError when a hard invariant fails."""
    from ..contact_refine import geometry as Gm
    from ..prepare import make_padded
    src = Path(src).resolve(); P = out_names(name, plan, results_root); od = P["report_dir"]
    if not src.exists():
        die(f"{src} not found")
    for p in (P["npz"], P["padded_npz"]):
        if p.resolve() == src:
            die(f"refusing to write onto the source file {src}")
    log(C.banner(plan))
    for n in plan.notes:
        log("[postprocess] note:", n)
    sha0 = sha256(src)
    if P["npz"].exists() and P["padded_npz"].exists() and not force:
        info = json.loads(str(np.load(P["npz"], allow_pickle=True)["postprocess_info"])) if "postprocess_info" in np.load(P["npz"], allow_pickle=True).files else {}
        if info.get("source_sha256") == sha0 and info.get("plan", {}).get("steps") == list(plan.steps):
            log(f"[postprocess] {P['npz']} exists for this source and plan (use --force to redo)")
            return dict(reused=True, paths=P, report_dir=od, plan=plan, info=info)
        die(f"{P['npz']} exists but belongs to another source / plan: choose another --tag or use --force (the source is never touched, only this tag's files are replaced)")
    t0 = time.time(); od.mkdir(parents=True, exist_ok=True)
    src_orig, rootdyn = src, None
    if "rootdyn" in plan.steps:
        # V2.10: root-level repair (glitch / teleport interpolation, lead / tail tracking-failure crop) -> an intermediate repaired source; every later step and
        # invariant is relative to it (frame count may differ from the ORIGINAL only by the reported crop)
        from . import rootdyn as RD
        Mr = Gm.load_motion(src); RR = RD.repair(Mr["root_p"], Mr["root_q"], Mr["q"], Mr["fps"], log=log)
        rootdyn = dict(RR["info"], crop=RR["crop"], original_source=str(src_orig), original_frames=int(len(Mr["q"])))
        if RR["info"]["actions"]:
            src = Path(RD.write_repaired(src_orig, od / "_rootdyn" / f"{name}_rootdyn.npz", RR)).resolve()
            rootdyn["repaired_source"] = str(src); rootdyn["repaired_sha256"] = sha256(src)
            log(f"[postprocess] rootdyn: {len(RR['info']['actions'])} repair(s); later steps use {src}")
        else:
            log("[postprocess] rootdyn: no root-level defect found")
    M0 = Gm.load_motion(src)
    if set(plan.steps) <= {"contact"}:
        return analysis_only(src, name, plan, M0, od, sha0, labels, log)
    R = ST.process(M0, plan, params=params, log=log, src_path=str(src))
    if rootdyn is not None:
        R["steps"] = dict(rootdyn=rootdyn, **R["steps"])
    info = dict(version=C.VERSION, time=time.strftime("%F %T"), plan=plan.as_dict(), experimental=plan.status != "validated", source=str(src_orig), source_sha256=sha0, steps=R["steps"],
                effective_source=str(src),
                note="reference post-processed by PartyMimic V2.4 `postprocess`; no claim that it improves training")
    cand = od / "_candidate" / P["npz"].name; cand_p = od / "_candidate" / P["padded_npz"].name; cand.parent.mkdir(parents=True, exist_ok=True)
    write_motion(src, cand, R["root_p"], R["q"], info, root_q=R.get("root_q"))
    if cand_p.exists():
        cand_p.unlink()
    make_padded(str(cand), str(cand_p))
    sha_eff = sha256(src)
    doc_cmp = CMP.build(src, cand, cand_p, R, plan, sha_eff, sha256(src), params=params, log=log)
    doc_cmp["invariants"].insert(0, dict(name="original_source_not_modified", passed=bool(sha256(src_orig) == sha0), hard=True, detail=f"{src_orig} sha256 {sha0[:12]} unchanged"))
    arr = doc_cmp.pop("_arrays")
    bad = [i for i in doc_cmp["invariants"] if not i["passed"] and i.get("hard", True)]; qa = doc_cmp["qa_gate"]   # informational rows (hard=False, V2.11) never block
    doc = dict(version=C.VERSION, dance=name, tag=plan.tag, plan=plan.as_dict(), status=plan.status, source=str(src_orig), effective_source=str(src), source_sha256=sha0, output=str(P["npz"]), padded=str(P["padded_npz"]),
               output_sha256=sha256(cand), steps=R["steps"], seconds=time.time() - t0, **{k: v for k, v in doc_cmp.items() if k not in ("steps",)})
    gate_block = bool(qa and qa["verdict"] != "PASS" and not allow_qa_fail)
    doc["installed"] = not bad and not gate_block
    # ---- reports first (also written for a rejected candidate: that IS the evidence)
    png = od / f"postprocess_{plan.tag}.png"
    try:
        from .figure import figure
        figure(f"{name}: {plan.profile} [{plan.status.upper()}] steps={'+'.join(plan.steps)}", arr, doc_cmp, png, params)
        doc["figure"] = str(png)
    except Exception as ex:  # figure is best-effort
        log(f"[postprocess] figure skipped: {type(ex).__name__}: {ex}")
    (od / "metrics.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str))
    md = write_markdown(od, doc, png if png.exists() and doc.get("figure") else None); doc["report"] = str(md)
    if bad:
        raise AssertionError("post-processing invariants FAILED (candidate NOT installed, evidence in " + str(od) + "): " + "; ".join(f"{b['name']} ({b['detail']})" for b in bad))
    if gate_block:
        log(f"[postprocess] contact_refine QA gate {qa['verdict']} ({qa['n_pass']}/{qa['n_gates']}; failed {qa['failed']}): motion NOT installed (report: {md}); use --allow-qa-fail to install it anyway (EXPERIMENTAL)")
        raise SystemExit(3)
    # ---- install (move candidates -> final names; never replaces the source)
    P["padded_dir"].mkdir(parents=True, exist_ok=True); P["npz"].parent.mkdir(parents=True, exist_ok=True)
    for a, b in ((cand, P["npz"]), (cand_p, P["padded_npz"])):
        if b.exists():
            b.unlink()
        shutil.move(str(a), str(b))
    shutil.rmtree(od / "_candidate", ignore_errors=True)
    doc["output_sha256"] = sha256(P["npz"]); doc["padded_sha256"] = sha256(P["padded_npz"])
    if labels and "contact" in plan.steps:
        try:
            from . import contact as CT
            lab = CT.sidecar(P["padded_npz"], P["npz"], "refined" if any(s in plan.steps for s in ("ground", "slip")) or (("root" in plan.steps) and plan.root_mode != "xy") else "original", od / "labels")
            doc["contact_labels"] = str(lab)
        except Exception as ex:
            log(f"[postprocess] contact label sidecar skipped: {type(ex).__name__}: {ex}")
    if video:
        try:
            from . import video as V
            doc["video"] = str(V.render(arr, od / f"{P['name']}_compare.mp4", wins=doc["windows_before"], log=log))
        except Exception as ex:
            log(f"[postprocess] video skipped: {type(ex).__name__}: {ex}")
    (od / "metrics.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str))
    log(f"[postprocess] done in {time.time() - t0:.1f}s -> {P['padded_npz']}  (report {md})")
    return dict(reused=False, paths=P, report_dir=od, plan=plan, metrics=doc)


def analysis_only(src, name, plan, M0, od, sha0, labels, log) -> dict:
    """`--pp-steps contact` alone: contact identification + label sidecar of the SOURCE clip; nothing is moved and no motion file is written."""
    from ..contact_refine.config import Params
    from ..prepare import make_padded
    from . import contact as CT
    p = Params(); A0 = CT.analyze(M0, p); wins = CT.windows(A0, p); doc = dict(version=C.VERSION, dance=name, tag=plan.tag, plan=plan.as_dict(), status=plan.status, source=str(src), source_sha256=sha0, installed=False,
                                                                           analysis_only=True, contact_summary=CT.summary(A0, wins, M0["fps"]), windows_before=wins)
    if labels:
        try:
            tmp = od / "_src_padded" / f"{name}_padded.npz"; tmp.parent.mkdir(parents=True, exist_ok=True); make_padded(str(src), str(tmp))
            doc["contact_labels"] = str(CT.sidecar(tmp, src, "original", od / "labels")); shutil.rmtree(tmp.parent, ignore_errors=True)
        except Exception as ex:
            log(f"[postprocess] label sidecar skipped: {type(ex).__name__}: {ex}")
    (od / "metrics.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str))
    s = doc["contact_summary"]
    (od / f"POSTPROCESS_{plan.tag}.md").write_text(f"# postprocess `{plan.tag}` — {name} (contact identification only, nothing moved)\n\n- support L/R {s['support_frac']}, swing {s['swing_frac']}, flight frames {s['flight_frames']}, windows {wins}\n- labels: {doc.get('contact_labels')}\n")
    log(f"[postprocess] contact identification only: no motion written; analysis in {od}")
    return dict(reused=False, analysis_only=True, paths=out_names(name, plan), report_dir=od, plan=plan, metrics=doc)


def write_markdown(od: Path, doc: dict, png: Path | None) -> Path:
    plan = doc["plan"]; L = [f"# postprocess `{doc['tag']}` — {doc['dance']}（{doc['version']}）", ""]
    L.append(f"**状态：{'已验证（仅参考数据层面）' if plan['status'] == 'validated' else '⚠ EXPERIMENTAL（含未验证步骤）'}** — profile `{plan['profile']}`，步骤 `{'+'.join(plan['steps'])}`。"
             + (" 原因：" + "；".join(plan["experimental_reasons"]) if plan["experimental_reasons"] else ""))
    L += ["", "> 这是**可选工具**，默认关闭。**不声称**后处理能提升训练；用后处理动作训练的 run 一律按 EXPERIMENTAL 分级。闭环/训练收益未经验证。", "",
          f"源 `{doc['source']}`（sha256 `{doc['source_sha256'][:12]}`，**未被改动**）→ `{doc['output']}`（`{str(doc['output_sha256'])[:12]}`），padded `{doc['padded']}`。50 Hz、帧数、根朝向、接触时序见下方不变量表。", ""]
    if doc["qa_gate"]:
        q = doc["qa_gate"]; L += [f"## contact_refine 冻结 QA 门（`slip` 步骤，对该舞蹈的原版 contact_refine 判决）：**{q['verdict']}**（{q['n_pass']}/{q['n_gates']}）", "未通过：" + (", ".join(q["failed"]) or "无") + f"；实际组合输出按同一门判：{q.get('combined_output_verdict')}（未过 {q.get('combined_output_failed')}，仅供参考：速度/踝步骤改上肢必然触发 upper_body_delta）", ""]
    L += ["## 不变量（硬断言）", "", "| 检查 | 结果 | 细节 |", "|---|---|---|"] + [f"| {i['name']} | {'PASS' if i['passed'] else '**FAIL**'} | {i['detail']} |" for i in doc["invariants"]]
    L += ["", "## 前后对比（量化）", "", CMP.markdown_table(doc["rows"]), ""]
    if doc.get("defects"):
        L += ["## 综合复检（V2.11：每类缺陷 前 → 后）", "", "| 缺陷 | 处理前 | 处理后 | 对应步骤 |", "|---|---|---|---|"] + [f"| {r['defect']} | {r['before']} | {r['after']} | {r['step']} |" for r in doc["defects"]["rows"]] + [""]
    cs = doc["contact_summary"]
    L += ["## 接触相位（原始 → 处理后，各自用自己的地面标定识别）", "",
          f"- 支撑占比 L/R：{cs['before']['support_frac'][0]:.2f}/{cs['before']['support_frac'][1]:.2f} → {cs['after']['support_frac'][0]:.2f}/{cs['after']['support_frac'][1]:.2f}；摆动占比 {cs['before']['swing_frac'][0]:.2f}/{cs['before']['swing_frac'][1]:.2f} → {cs['after']['swing_frac'][0]:.2f}/{cs['after']['swing_frac'][1]:.2f}；"
          f"无支撑 {cs['before']['no_support']:.3f} → {cs['after']['no_support']:.3f}；FLIGHT（弹道验证）帧 {cs['before']['flight_frames']} → {cs['after']['flight_frames']}；假腾空候选 {cs['before']['false_flight_candidates']}",
          "- 受保护的腾空窗口（FLIGHT=弹道验证通过；airborne=类弹道但拟合残差未过 12 mm，**不标 FLIGHT 但任何步骤不得改形**）：" + ("；".join(f"{w['start']}–{w['end']} {w['kind']}（apex {w['apex_rise_mm']:.0f} mm, az {w['fit_az']:.1f}, rms {w['fit_rms_mm']:.1f} mm）" for w in doc["windows_before"]) or "无"), ""]
    for k, v in doc["steps"].items():
        if k == "velocity":
            L.append(f"- velocity：超限帧 {v['frames_over_before']} → {v['frames_over_after']}，新增超限 {v['new_exceed_frames']}，最大改动 {v['max_change_rad']:.3f} rad")
        elif k == "smooth":
            L.append(f"- smooth：{v['joints_touched']} 个关节有尖峰，最大改动 {v['max_change_rad']:.3f} rad（阈值 max({v['k']}·MAD, {v['floor_rad']} rad)）")
        elif k == "final_lift":
            L.append(f"- 末道无穿透抬升最大 {v['max_lift_mm']:.2f} mm")
        elif k == "ground":
            L.append(f"- ground：地面曲线 {v['ground_range_mm'][0]:.1f}…{v['ground_range_mm'][1]:.1f} mm（只平移根 Z；受保护窗口内为刚性线性位移）")
        elif k == "balance":
            L.append(f"- balance：ZMP 出支撑多边形 >5 cm 的支撑帧 {v['zmp_before']['frac_out_5cm'] * 100:.1f} → {v['zmp_after']['frac_out_5cm'] * 100:.1f} %，p95 {v['zmp_before']['p95_cm']:.1f} → {v['zmp_after']['p95_cm']:.1f} cm，根水平平移 ≤ {v['root_shift_max_mm']:.0f} mm（cart-table 模型，忽略角动量）")
        elif k == "rootdyn":
            L.append(f"- rootdyn：{len(v['actions'])} 处修复 " + "；".join(f"{x['action']} {x.get('frames', x.get('keep'))}" for x in v["actions"][:12]) + (f"；**裁剪** 保留原始帧 {v['crop']}（原 {v['original_frames']} 帧）" if v.get("crop") else "；帧数不变"))
        elif k == "mapcheck":
            fl = v.get("flags", {}); m_ = v.get("metrics", {}); rp_ = v.get("repair", {})
            L.append(f"- mapcheck：标志 {', '.join(k2 for k2, on in fl.items() if on is True) or '无'}；肘反折 {m_.get('elbow_backfold_frames', 0)} 帧、贴限位 {m_.get('joint_at_limit_frames', 0)} 帧 {m_.get('joints_near_limit', [])}、单帧跳变 {m_.get('temporal_jump_frames', 0)} 帧"
                     + (f"；SMPL-X 源一致：时间偏移 {m_.get('time_offset_s', 0):+.2f} s（相关 {m_.get('offset_corr', 0):.2f}），上臂/前臂方向不一致 {m_.get('upper_arm_mismatch_frames', 0)}/{m_.get('forearm_mismatch_frames', 0)} 帧，手位超距 {m_.get('reach_excess_frames', 0)} 帧，手腕 RMS {m_.get('wrist_rms_m', 0) * 1000:.0f} mm，肢体方向平均一致性 {np.mean(list(m_.get('direction_agreement', {0: 0}).values())) if m_.get('direction_agreement') else 0:.2f}" if m_.get("source_available") else "；无 SMPL-X 源（仅模型内检查）")
                     + (f"；修复：{len(rp_.get('windows', []))} 个手臂 IK 窗口，反折压缩 {rp_.get('backfold', {}).get('changed_frames', 0)} 帧，改动 {rp_.get('changed_frames', 0)} 帧" if rp_ else "；未修复（只检测）"))
        elif k.startswith("selfcol"):
            L.append(f"- {k}：{v['n_windows']} 个窗口，最小间距 {v['before']['min_dist_mm']:.1f} → {v['after']['min_dist_mm']:.1f} mm，自碰撞帧 {v['before']['collision_frac'] * 100:.2f} → {v['after']['collision_frac'] * 100:.2f} %，"
                     f"最大关节改动 {np.degrees(v['max_change_rad']):.1f}°，改动帧 {v['changed_frames']}，腿部{'有' if v['legs_changed'] else '未'}改动（根轨迹不变）")
    if png:
        L += ["", f"![before/after]({png.name})"]
    L += ["", "## 局限", "- 只做参考数据层的几何/运动学对比；没有用后处理动作训练过。", "- 接触识别是启发式（见 contact_refine 报告），kun 的跳跃因拟合残差>12 mm 被严格验证器拒为非 FLIGHT，这里只做“保护”而非放宽验证。",
          "- 对比表的“前后”用同一套估计器各自标定地面，接触时序检查是对估计器一致性的检验，不是真实接触力的真值。"]
    p = od / f"POSTPROCESS_{doc['tag']}.md"; p.write_text("\n".join(L) + "\n"); return p

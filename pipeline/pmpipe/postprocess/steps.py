"""postprocess.steps - the pure data path (no file I/O): original motion + Plan -> new root translation / joint angles.

Order (fixed; each step is switchable):  smooth -> velocity -> ankle   (joint-only, local)
                                         -> slip | root              (contact-based: contact_refine stage 1+2 | refprep.rootfix; ankle / velocity re-enforced after a leg-changing fix)
                                         -> ground                   (root Z; skipped when slip / root already set Z, like refprep)
                                         -> final no-penetration lift (whenever feet were touched)
Everything is reused from refprep / contact_refine; the only new numerical code is `smooth`.  Root ORIENTATION is never an input of any step (kept bit-identical by the writer).
Protected airborne windows (contact.windows) are never reshaped: corrections that the contact-based steps / ground add inside them are replaced by a rigid, linearly interpolated shift.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter, uniform_filter1d, maximum_filter1d

from . import selfcol as SC
from ..contact_refine import pipeline as PL
from ..contact_refine.config import Params
from ..refprep import ankle as AN, ground as GR, rootfix as RF, velocity as VE
from ..refprep.common import joint_limits, load_vel_lim, with_joints
from . import contact as CT
from .config import Plan

UPPER = np.arange(12, 29)  # waist, arms, wrists (the 12 leg joints carry the contacts and are never smoothed)


# ----------------------------------------------------------------------------------------------------------------------------- smooth (new in V2.4)
def smooth_spikes(q, fps, plan: Plan, joints=UPPER):
    """Local de-spiking: a frame is a spike if |q - median5(q)| > max(k * 1.4826 * MAD, floor).  Spike frames (+-1) are blended fully towards the Gaussian-smoothed copy, with a short Hann-like
    taper (+-2 frames) back to the untouched signal.  Everything outside the taper is bit-identical; the filters are symmetric so nothing is delayed (rhythm unchanged)."""
    q = np.asarray(q, float); out = q.copy(); info = dict(sigma=plan.smooth_sigma, k=plan.smooth_k, floor_rad=plan.smooth_floor_rad, joints={})
    for j in joints:
        x = q[:, j]; r = x - median_filter(x, size=5, mode="nearest"); s = 1.4826 * np.median(np.abs(r - np.median(r)))
        thr = max(plan.smooth_k * s, plan.smooth_floor_rad); bad = np.abs(r) > thr
        if not bad.any():
            continue
        core = maximum_filter1d(bad.astype(float), size=3); w = np.maximum(uniform_filter1d(core, size=5), core)
        xs = gaussian_filter1d(x, plan.smooth_sigma, mode="nearest"); out[:, j] = x + w * (xs - x)
        info["joints"][int(j)] = dict(spike_frames=[int(i) for i in np.where(bad)[0]], threshold_rad=float(thr), max_change_rad=float(np.abs(out[:, j] - x).max()), changed_frames=int((out[:, j] != x).sum()))
    info["max_change_rad"] = float(np.abs(out - q).max()); info["joints_touched"] = len(info["joints"])
    return out, info


# ----------------------------------------------------------------------------------------------------------------------------- protected windows
def rigid_in_windows(delta, wins, pad=3):
    """delta (T,k): inside every protected window (+-pad frames) replace the correction by the linear interpolation between its boundary values (a rigid, shape-preserving shift)."""
    d = np.array(delta, float, copy=True); T = len(d)
    for w in wins:
        a, b = max(w["start"] - pad, 0), min(w["end"] + pad, T - 1)
        if b - a < 2:
            continue
        u = ((np.arange(a, b + 1) - a) / (b - a))[:, None]; d[a:b + 1] = d[a] * (1 - u) + d[b] * u
    return d


# ----------------------------------------------------------------------------------------------------------------------------- selfcol (new in V2.10)
def selfcol_params(plan: Plan):
    from .feasible import FeasParams
    p = FeasParams()
    if plan.selfcol_clearance_mm is not None:
        p.clearance = {k: plan.selfcol_clearance_mm / 1000.0 for k in p.clearance}
    p.adaptive = bool(plan.selfcol_adaptive)
    return p


def run_selfcol(M: dict, A0: dict, fps: float, log=print, params=None):
    """self-collision reconstruction (postprocess.feasible) on the current joints; planted feet = the ORIGINAL stance mask.  Returns (M', info)."""
    from . import feasible as FE, selfcol as SC
    R = FE.reconstruct(M["root_p"], M["root_q"], M["q"], fps, stance=A0["ident"]["stance"], p=params, log=log)
    s0 = SC.analyze(None, None, None, fps, D=R["D0"])["summary"]; s1 = SC.analyze(None, None, None, fps, D=R["D1"])["summary"]
    dq = R["q"] - M["q"]
    info = dict(R["info"], before=s0, after=s1, max_change_rad=float(np.abs(dq).max()), changed_frames=int((np.abs(dq) > 1e-9).any(1).sum()),
                legs_changed=bool(np.abs(dq[:, :12]).max() > 1e-6))
    v = info["verification"]
    log(f"[postprocess] selfcol: {info['n_windows']} windows, min clearance {s0['min_dist_mm']:.1f} -> {s1['min_dist_mm']:.1f} mm, collision frames {s0['collision_frac'] * 100:.1f} -> {s1['collision_frac'] * 100:.1f} %, "
        f"target met on {v['frames_target_met_frac'] * 100:.2f} % of frames (tol {v['tol_mm']} mm; relaxed {v['relaxed_frames']}, worst shortfall {v['worst_shortfall_mm']:.2f} mm, floor {v['floor_mm']:.0f} mm violations {v['floor_violations']}), "
        f"max change {np.degrees(info['max_change_rad']):.1f} deg ({info['seconds']} s)")
    return with_joints(M, q=R["q"]), info


# ----------------------------------------------------------------------------------------------------------------------------- pipeline
def process(M0: dict, plan: Plan, params: str | None = None, log=print, src_path=None) -> dict:
    """M0: refprep.common.load / contact_refine.geometry.load_motion result.  Returns dict(root_p, q, steps=info, A0, wins0)."""
    names = M0["joint_names"]; lo, hi = joint_limits(); vlim = load_vel_lim(params); fps = M0["fps"]; S = set(plan.steps); info = {}; M0 = dict(M0, path=src_path or M0.get("path"))
    p = Params(); A0 = CT.analyze(M0, p); wins0 = CT.windows(A0, p)
    info["contact"] = CT.summary(A0, wins0, fps) if "contact" in S else dict(note="identification still runs internally to protect airborne windows", windows=wins0)
    if wins0:
        log("[postprocess] protected airborne windows: " + ", ".join(f"{w['start']}-{w['end']} ({w['kind']}, apex {w['apex_rise_mm']:.0f} mm)" for w in wins0))
    M = dict(M0); touched = False
    # ---- joint-only, local
    if "smooth" in S:
        q, i = smooth_spikes(M["q"], fps, plan); M = with_joints(M, q=q); info["smooth"] = i
        log(f"[postprocess] smooth: {i['joints_touched']} joints with spikes, max change {i['max_change_rad']:.3f} rad")
    if "mapcheck" in S:
        from . import mapcheck as MC
        mp = MC.MapParams(repair=plan.map_repair, dir_cos_min=plan.map_dir_cos)
        det = MC.detect(M, M0.get("path"), mp, log=log)
        info["mapcheck"] = {k: v for k, v in det.items() if not k.startswith("_") and k != "masks"}
        if plan.map_repair and (det["flags"].get("elbow_backfold") or det["windows"]):
            Rm = MC.repair(M, det, mp, log=log); M = with_joints(M, q=Rm["q"]); info["mapcheck"]["repair"] = Rm["info"]; touched = touched or True
            log(f"[postprocess] mapcheck: repaired {len(Rm['info']['windows'])} arm window(s), backfold frames {Rm['info']['backfold'].get('changed_frames', 0)}, changed frames {Rm['info']['changed_frames']}")
        else:
            log("[postprocess] mapcheck: nothing to repair" if plan.map_repair else "[postprocess] mapcheck: detection only")
    if plan.smooth_waist_sigma > 0 and "velocity" in S:
        from scipy.ndimage import gaussian_filter1d
        sel = [i for i, n in enumerate(names) if n in ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint", "right_shoulder_pitch_joint")]
        qb = M["q"].copy(); qs = qb.copy(); qs[:, sel] = gaussian_filter1d(qb[:, sel], plan.smooth_waist_sigma, axis=0, mode="nearest")
        wr = [names.index("waist_roll_joint")]
        info["smooth_waist"] = dict(sigma=plan.smooth_waist_sigma, rms_change_rad=float(np.sqrt(((qs - qb) ** 2).mean())), waist_roll_rate_max_before=float(np.abs(np.diff(qb[:, wr], axis=0)).max() * fps), waist_roll_rate_max_after=float(np.abs(np.diff(qs[:, wr], axis=0)).max() * fps))
        M = with_joints(M, q=qs); touched = True
        log(f"[postprocess] smooth-waist (sigma {plan.smooth_waist_sigma:g}): waist roll rate max {info['smooth_waist']['waist_roll_rate_max_before']:.1f} -> {info['smooth_waist']['waist_roll_rate_max_after']:.1f} rad/s, RMS change {info['smooth_waist']['rms_change_rad']:.3f} rad")
    if "velocity" in S:
        q, i = VE.limit(M["q"], fps, vlim, plan.vel_ratio, names); M = with_joints(M, q=q); info["velocity"] = i
        log(f"[postprocess] velocity: frames over {plan.vel_ratio}x limit {i['frames_over_before']} -> {i['frames_over_after']} (new {i['new_exceed_frames']}), max change {i['max_change_rad']:.3f} rad")
    if "ankle" in S:
        q, i = AN.compress(M["q"], names, lo, hi, plan.ankle_margin, plan.ankle_knee); M = with_joints(M, q=q); info["ankle"] = i; touched = True
        log("[postprocess] ankle roll soft limit: " + "; ".join(f"{k.split('_')[0]} margin {v['min_margin_before']:.3f}->{v['min_margin_after']:.3f}" for k, v in i.items()))
    if "selfcol" in S:
        M, info["selfcol"] = run_selfcol(M, A0, fps, log, params=selfcol_params(plan)); touched = touched or info["selfcol"]["legs_changed"]
    if "balance" in S:
        from . import feasible as FE
        fl = np.zeros(len(M["q"]), bool)
        for w in wins0:
            fl[w["start"]:w["end"]] = True
        pb = selfcol_params(plan); pb.balance = True
        B = FE.balance_reconstruct(M["root_p"], M["root_q"], M["q"], fps, A0["g"], A0["ident"]["stance"], fl, p=pb, log=log)
        M = with_joints(M, q=B["q"], root_p=B["root_p"]); info["balance"] = B["info"]; touched = True
        log(f"[postprocess] balance: ZMP outside support >5 cm {B['info']['zmp_before']['frac_out_5cm'] * 100:.1f} -> {B['info']['zmp_after']['frac_out_5cm'] * 100:.1f} % of support frames, "
            f"p95 {B['info']['zmp_before']['p95_cm']:.1f} -> {B['info']['zmp_after']['p95_cm']:.1f} cm, root shift <= {B['info']['root_shift_max_mm']:.0f} mm")
    if "dynfeas" in S:
        from . import dynfeas as DF
        col_C = None
        if "selfcol" in S:
            from . import feasible as FE
            P0, R0 = SC.fk_bodies(M["root_p"], M["root_q"], M["q"]); D0 = SC.pair_distances(P0, R0, SC.tables()); col_C = FE.target_matrix(D0, FE.FeasParams(), fps)
        dp = DF.DynParams(mode=plan.dyn_mode, vz_cap=plan.dyn_vz, tilt_cap_deg=plan.dyn_tilt, swing_scale=plan.dyn_swing, yaw_rate_cap=plan.dyn_yaw)
        Dr = DF.reconstruct(M, dp, col_C=col_C, log=log)
        M = with_joints(M, q=Dr["q"], root_p=Dr["root_p"], root_q=Dr["root_q"]); info["dynfeas"] = Dr["info"]; touched = True
        log(f"[postprocess] dynfeas ({plan.dyn_mode}): {len(Dr['info']['per_window'])} window(s), tilt max {Dr['info']['tilt_max_deg'][0]:.1f} -> {Dr['info']['tilt_max_deg'][1]:.1f} deg, root orientation change <= {Dr['info']['root_orientation_change_deg']:.1f} deg, changed frames {Dr['info']['changed_frames']}")
    # ---- contact-based
    z_set = False; leg_changed = False
    if "slip" in S or "root" in S:
        root_b, q_b = M["root_p"].copy(), M["q"].copy()
        if "slip" in S:
            pr = Params(); R = PL.refine(M, pr, log=lambda *a: None); root1, q1 = R["root_p"], R["q"]; z_set = True; leg_changed = True
            info["slip"] = dict(params=pr.as_dict(), seconds=R["seconds"], ground_range_mm=R["A0"]["ground"]["info"]["range_mm"], gn=R["s2"]["info"][-1] if R["s2"]["info"] else None)
        else:
            root1, q1, i = RF.fix(M, plan.root_mode, log=lambda *a: None); info["root"] = i; z_set = plan.root_mode in ("xyz", "repair", "pin-ik"); leg_changed = plan.root_mode == "pin-ik"
        if wins0:
            root1 = root_b + rigid_in_windows(root1 - root_b, wins0); q1 = q_b + rigid_in_windows(q1 - q_b, wins0)
        M = with_joints(M, q=q1, root_p=root1); touched = True
        if leg_changed and "ankle" in S:
            q, i = AN.compress(M["q"], names, lo, hi, plan.ankle_margin, plan.ankle_knee); M = with_joints(M, q=q); info["ankle_reenforce_after_ik"] = i
        if leg_changed and "velocity" in S:
            q, i = VE.limit(M["q"], fps, vlim, plan.vel_ratio, names); M = with_joints(M, q=q); info["velocity_reenforce_after_ik"] = i
        if leg_changed and "selfcol" in S:
            M, info["selfcol_reenforce_after_ik"] = run_selfcol(M, A0, fps, log, params=selfcol_params(plan))
        log(f"[postprocess] {'slip (contact_refine)' if 'slip' in S else 'root-fix ' + plan.root_mode}: root net travel {np.linalg.norm(M['root_p'][-1, :2] - M['root_p'][0, :2]):.2f} m, max |dq| {np.degrees(np.abs(M['q'] - M0['q']).max()):.2f} deg")
    if "contactret" in S:
        leg_changed = True
        from . import contactret as CR
        col_C = None
        if "selfcol" in S:
            from . import feasible as FE
            P0, R0 = SC.fk_bodies(M["root_p"], M["root_q"], M["q"]); D0 = SC.pair_distances(P0, R0, SC.tables()); col_C = FE.target_matrix(D0, FE.FeasParams(), fps)
        cp = CR.CParams(root_mode=plan.cr_mode, reach_m=plan.cr_reach); Rr = CR.reconstruct(M, src_path, cp, col_C=col_C, log=log)
        M = with_joints(M, q=Rr["q"], root_p=Rr["root_p"], root_q=Rr["root_q"]); info["contactret"] = Rr["info"]; touched = True; z_set = True; leg_changed = True
        log(f"[postprocess] contactret ({plan.cr_mode}): slip {Rr['info']['slip_mean_mps'][0]:.2f} -> {Rr['info']['slip_mean_mps'][1]:.2f} m/s, flat {Rr['info']['flat_frac'][0] * 100:.0f} -> {Rr['info']['flat_frac'][1] * 100:.0f} %, root path {Rr['info']['root_path_m'][0]:.2f} -> {Rr['info']['root_path_m'][1]:.2f} m, max |dq| {Rr['info']['max_dq_deg']:.1f} deg")
        if "ankle" in S:
            q, i = AN.compress(M["q"], names, lo, hi, plan.ankle_margin, plan.ankle_knee); M = with_joints(M, q=q); info["ankle_reenforce_after_contactret"] = i
        if "velocity" in S:
            q, i = VE.limit(M["q"], fps, vlim, plan.vel_ratio, names); M = with_joints(M, q=q); info["velocity_reenforce_after_contactret"] = i
        if "selfcol" in S:
            M, info["selfcol_reenforce_after_contactret"] = run_selfcol(M, A0, fps, log, params=selfcol_params(plan))
    if "ground" in S and not z_set:
        dz, i = GR.calibrate(M, plan.ground_mode); root_b = M["root_p"].copy(); root = root_b.copy(); root[:, 2] += rigid_in_windows(dz[:, None], wins0)[:, 0]
        M = with_joints(M, root_p=root); info["ground"] = i; touched = True
        log(f"[postprocess] ground {plan.ground_mode}: dz {i['ground_range_mm']} mm")
    if touched:
        root, mx = GR.lift(M["root_p"], M["root_q"], M["q"], fps); M = with_joints(M, root_p=root); info["final_lift"] = dict(max_lift_mm=mx)
        info["effects_on_feet"] = AN.foot_effects(M0, M)
    return dict(root_p=M["root_p"], q=M["q"], steps=info, A0=A0, wins0=wins0, params=p, root_q=M.get("root_q"))

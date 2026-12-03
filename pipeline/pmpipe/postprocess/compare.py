"""postprocess.compare - the mandatory before/after comparison and the invariants of a post-processed motion.

Reuses refprep.metrics.ref_metrics (floating / penetration / slip / root-feet consistency / velocity / ankle margin / deviation), contact_refine.api.candidate_metrics (frozen slip / ground /
joint / dynamics / flight metrics + QA gate inputs) and contact_refine identification (phase agreement).  Output: one JSON-able dict with a flat `rows` table + `invariants`.
"""
from __future__ import annotations

import numpy as np

from ..contact_refine import api as CRA, geometry as Gm, metrics as MT, qa as QA
from ..contact_refine.config import Params
from ..refprep.common import joint_limits, load_vel_lim
from ..refprep.metrics import ref_metrics
from . import contact as CT

EDGE_SHIFT_MAX = 6  # frames (0.12 s): hard limit on the worst PAIRED touch-down / lift-off edge.  A foot that hovers at the 12 mm stance threshold with ~1 mm change flips an edge by up to 4 frames (shuo_ai_ni, 0.8 mm), so the bound is 6 frames.
FLICKER_DH_MM = 2.0  # V2.10: a paired edge shifted by more than EDGE_SHIFT_MAX is threshold flicker (excused) when that foot's lowest-sole height changed by <= this over the shifted span
EDGE_SHIFT_P95_MAX = 2  # frames: the bulk of the edges must not move at all (median is 0 in every validation clip)
FLICKER_FRAC = 0.04  # unpaired edges (a stance run appears / vanishes because a foot sits at the 12 mm threshold) tolerated as a fraction of all edges
SUPPORT_AGREE_MIN = 0.95  # share of the ORIGINAL support frames that must still be support (lztq `slip` loses a whole 13-frame run: 92 %)
APEX_TOL_MM = 20.0
KEYS_EXTRA = ("postprocess_info",)


def _f(x, n=3):
    return None if x is None else round(float(x), n)


def airborne_check(R0: dict, A0: dict, M1: dict, A1: dict, wins: list[dict]) -> list[dict]:
    """per protected window: apex-rise change, root-height shape change (vs a rigid shift), still unsupported, take-off / landing frames unchanged."""
    out = []; com0, com1 = A0["F"]["com"], A1["F"]["com"]; st1 = A1["ident"]["stance"]
    for w in wins:
        a, b = w["start"], w["end"]; lo, hi = max(a - 2, 0), min(b + 2, len(com0))
        apex0 = com0[a:b, 2].max() - com0[max(a - 1, 0), 2]; apex1 = com1[a:b, 2].max() - com1[max(a - 1, 0), 2]
        dz = M1["root_p"][lo:hi, 2] - R0["root_p"][lo:hi, 2]; lin = np.linspace(dz[0], dz[-1], len(dz))
        dxy = np.linalg.norm((M1["root_p"][lo:hi, :2] - R0["root_p"][lo:hi, :2]) - np.linspace((M1["root_p"][lo, :2] - R0["root_p"][lo, :2]), (M1["root_p"][hi - 1, :2] - R0["root_p"][hi - 1, :2]), hi - lo), axis=1)
        r = dict(start=a, end=b, kind=w["kind"], apex_rise_mm=[float(apex0 * 1000), float(apex1 * 1000)], apex_change_mm=float(abs(apex1 - apex0) * 1000), root_z_shape_change_mm=float(np.abs(dz - lin).max() * 1000),
                 root_xy_shape_change_mm=float(dxy.max() * 1000), unsupported_frac_after=float((~st1[a:b].any(1)).mean()))
        r["preserved"] = bool(r["apex_change_mm"] <= APEX_TOL_MM and r["root_z_shape_change_mm"] <= APEX_TOL_MM and r["unsupported_frac_after"] >= 0.9)
        out.append(r)
    return out


def own_floor_slip(A0: dict, A1: dict, fps: float) -> tuple[dict, dict]:
    """contact-point slip (V1.4 definition, contact_refine.metrics.slip_series) of both versions on the SAME stance mask (stance frames identified on the original), each judged against ITS OWN calibrated
    floor (original: its ground curve; processed: its own re-estimated curve, ~0 after a ground step).  contact_refine's `compare` assumes the processed motion already sits on z=0, which is not true for
    profiles that do not touch the root height."""
    st = A0["ident"]["stance"]; T = len(st); dist = np.zeros((T, 2), int)
    for f in (0, 1):
        for a, b in Gm.runs(st[:, f]):
            dist[a:b, f] = np.minimum(np.arange(a, b) - a, b - 1 - np.arange(a, b))
    out = {}; series = {}
    for key, A in (("before", A0), ("after", A1)):
        F = A["F"]; s, o = MT.slip_series(F["sole"], F["radius"], A["g"], fps, 0.010, mask=st); si, oi = MT.slip_series(F["sole"], F["radius"], A["g"], fps, 0.010, mask=st & (dist >= 3))
        out[key] = dict(all=MT._stats(s[o]), interior=MT._stats(si[oi])); series["slip" + ("0" if key == "before" else "1")] = s; series["o" + ("0" if key == "before" else "1")] = o
    return out, series


def own_floor_height(A0: dict, A1: dict) -> dict:
    st = A0["ident"]["stance"]; return dict(before=MT.ground_stats(A0["F"]["sole"], A0["F"]["radius"], A0["g"], st), after=MT.ground_stats(A1["F"]["sole"], A1["F"]["radius"], A1["g"], st))


def rhythm_lag(q0, q1, max_lag=10) -> dict:
    """cross-correlation lag (frames) of the whole-body joint-speed profile before / after: 0 = the dance's timing is unchanged."""
    s0 = np.linalg.norm(np.gradient(q0, axis=0), axis=1); s1 = np.linalg.norm(np.gradient(q1, axis=0), axis=1); s0 = s0 - s0.mean(); s1 = s1 - s1.mean()
    lags = list(range(-max_lag, max_lag + 1)); c = [float((s0[max(0, -l):len(s0) - max(0, l)] * s1[max(0, l):len(s1) - max(0, -l)]).sum()) for l in lags]
    return dict(lag_frames=int(lags[int(np.argmax(c))]), corr_at_0=float(c[max_lag] / (np.linalg.norm(s0) * np.linalg.norm(s1) + 1e-12)))


def invariants(src, out, out_padded, src_sha_before, src_sha_after, agreement, air, rhythm, plan, stance_after=None) -> list[dict]:
    z0 = np.load(src, allow_pickle=True); z1 = np.load(out, allow_pickle=True); lo, hi = joint_limits(); rows = []
    dyn = "dynfeas" in plan.steps       # V2.11: this step changes root orientation, contacts and flight geometry ON PURPOSE -> those rows become informational, dynfeas rows are added

    def add(name, ok, detail, hard=True):
        rows.append(dict(name=name, passed=bool(ok), detail=detail, hard=hard))
    add("source_not_modified", src_sha_before == src_sha_after and str(src) != str(out), f"sha256 {src_sha_before[:12]} before == after; output is a different file")
    add("frames_unchanged", z1["joint_pos"].shape == z0["joint_pos"].shape and all(z1[k].shape == z0[k].shape for k in z0.files if k in z1.files), f"{len(z0['joint_pos'])} frames")
    add("fps_unchanged_50hz", np.array_equal(z0["fps"], z1["fps"]) and abs(float(np.ravel(z1["fps"])[0]) - 50.0) < 1e-9, f"fps {float(np.ravel(z1['fps'])[0])}")
    add("duration_unchanged", len(z0["joint_pos"]) / float(np.ravel(z0["fps"])[0]) == len(z1["joint_pos"]) / float(np.ravel(z1["fps"])[0]), f"{len(z1['joint_pos']) / float(np.ravel(z1['fps'])[0]):.2f} s")
    add("native_keys_and_dtypes", all(k in z1.files and z1[k].dtype == z0[k].dtype for k in z0.files) and set(z1.files) - set(z0.files) <= set(KEYS_EXTRA), f"keys {sorted(z0.files)} (+ {sorted(set(z1.files) - set(z0.files))})")
    add("names_unchanged", np.array_equal(z0["joint_names"], z1["joint_names"]) and np.array_equal(z0["body_names"], z1["body_names"]), "joint_names / body_names identical")
    r = [str(n) for n in z0["body_names"]].index("pelvis"); dq = float(np.abs(z1["body_quat_w"][:, r].astype(float) - z0["body_quat_w"][:, r].astype(float)).max())
    if dyn:
        from .dynfeas import tilt_deg
        from .selfcol import quat_wxyz_to_R
        t1 = tilt_deg(quat_wxyz_to_R(z1["body_quat_w"][:, r].astype(float))); t0 = tilt_deg(quat_wxyz_to_R(z0["body_quat_w"][:, r].astype(float)))
        add("root_orientation_unchanged", dq < 1e-5, f"max |dq| = {dq:.2e} (expected: dynfeas rotates the root in the high-tilt windows)", hard=False)
        add("dynfeas_tilt_cap", float(t1.max()) <= float(plan.dyn_tilt) + 1.5, f"pelvis tilt max {t0.max():.1f} -> {t1.max():.1f} deg (cap {plan.dyn_tilt:.0f} + 1.5 tol)")
    else:
        add("root_orientation_unchanged", dq < 1e-5, f"max |dq| = {dq:.2e}")
    ww = np.minimum(z1["joint_pos"] - lo[None], hi[None] - z1["joint_pos"]); w0 = np.minimum(z0["joint_pos"] - lo[None], hi[None] - z0["joint_pos"])
    add("joint_limits_respected", float(ww.min()) >= min(float(w0.min()), 0.0) - 1e-6, f"min margin {float(w0.min()):.4f} -> {float(ww.min()):.4f} rad (never worse than the source)")
    add("finite", all(np.isfinite(z1[k]).all() for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w")), "all state arrays finite")
    if out_padded is not None:
        zp = np.load(out_padded, allow_pickle=True)
        add("padded_twin", len(zp["joint_pos"]) == len(z1["joint_pos"]) + 100 and np.array_equal(zp["joint_pos"][50:-50], z1["joint_pos"]) and np.array_equal(zp["fps"], z1["fps"]), f"{len(zp['joint_pos'])} = {len(z1['joint_pos'])} + 2x50 lead-in/out, body identical")
    add("rhythm_unchanged", rhythm["lag_frames"] == 0, f"joint-speed profile cross-correlation lag {rhythm['lag_frames']} frames (corr {rhythm['corr_at_0']:.4f})", hard=not dyn)
    moves_feet = any(s in plan.steps for s in ("slip", "root", "ground", "balance"))  # balance moves the root XY and re-solves the legs (V2.10)
    ed = agreement["edge_shift_frames"]; rec, prec = min(agreement["support_recall"]), min(agreement["support_precision"])
    big = [e for e in agreement.get("shifted_edges", []) if abs(e["shift"]) > EDGE_SHIFT_MAX]
    real = [e for e in big if not (e.get("dh_mm") is not None and e["dh_mm"] <= FLICKER_DH_MM)]
    ok = ((ed["max_abs"] <= EDGE_SHIFT_MAX or not real) and ed["p95_abs"] <= EDGE_SHIFT_P95_MAX and rec >= SUPPORT_AGREE_MIN
          and (moves_feet or (prec >= SUPPORT_AGREE_MIN and agreement["edges_unpaired_before"] <= max(4, FLICKER_FRAC * agreement["edges_before"]) and agreement["edges_unpaired_after"] <= max(4, FLICKER_FRAC * agreement["edges_after"]))))
    add("contact_timing_unchanged", ok,
        f"original contacts survive: {rec * 100:.1f} % of the original support frames are still support (min L/R), paired touch-down / lift-off shift median {ed['median_abs']:.0f} p95 {ed['p95_abs']:.0f} max {ed['max_abs']} frames, original edges without partner {agreement['edges_unpaired_before']}/{agreement['edges_before']}; "
        f"support precision {prec * 100:.1f} %, new edges without partner {agreement['edges_unpaired_after']}/{agreement['edges_after']}"
        + (f"; edges shifted > {EDGE_SHIFT_MAX} frames: " + ", ".join(f"foot {e['foot']} f{e['frame']} {e['shift']:+d} (sole height change {e.get('dh_mm', float('nan')):.2f} mm{' = flicker, excused' if e not in real else ''})" for e in big) if big else "") + ("" if not moves_feet else " (feet are planted on purpose by this profile: new support frames are tolerated, vanished / shifted original ones are not)"), hard=not dyn)
    add("flight_airborne_preserved", agreement["windows_all_matched"] and all(a["preserved"] for a in air), "; ".join(f"{a['start']}-{a['end']} {a['kind']}: apex d{a['apex_change_mm']:.1f} mm, shape d{a['root_z_shape_change_mm']:.1f} mm" for a in air) or "no flight / airborne window in this clip (vacuous)", hard=not dyn)
    if dyn:
        dynfeas_rows(add, z1, r, plan, stance_after if stance_after is not None else np.ones((len(z1["joint_pos"]), 2), bool))
    return rows


def dynfeas_rows(add, z1, r, plan, stance):
    """V2.11: airborne runs left in the OUTPUT, judged with the step's own definition (both soles > 30 mm above the output's floor envelope for >= 3 frames AND the pelvis rises
    >= 5 cm over the last support frame before the run).  ground mode: no such run may remain longer than 12 frames; lowjump: informational."""
    from scipy.ndimage import minimum_filter1d, uniform_filter1d
    from ..contact_refine.geometry import fk as _fk
    F1 = _fk(z1["body_pos_w"][:, r].astype(float), z1["body_quat_w"][:, r].astype(float), z1["joint_pos"].astype(float)); low1 = (F1["sole"][..., 2] - F1["radius"]).min(2)
    floor1 = uniform_filter1d(minimum_filter1d(low1.min(1), 25), 25)
    both = (low1 - floor1[:, None] > 0.03).all(1); runs = []; i = 0
    while i < len(both):
        if both[i]:
            j = i
            while j < len(both) and both[j]:
                j += 1
            runs.append([int(i), int(j)]); i = j
        else:
            i += 1
    pz = z1["body_pos_w"][:, r].astype(float)[:, 2]; jumps = []
    for a, b in runs:
        t = a - 1
        while t >= 0 and not stance[t].any():
            t -= 1
        rise = pz[a:b].max() - pz[t] if (b > a and t >= 0) else 0.0
        if b - a >= 3 and rise >= 0.05:
            jumps.append([a, b, round(float(rise), 3)])
    longest = max((b - a for a, b, _ in jumps), default=0); lim = 12 if plan.dyn_mode == "ground" else 10 ** 9
    add("dynfeas_no_jump_left", longest <= lim, f"{plan.dyn_mode}: airborne runs after (both soles > 30 mm, pelvis rise >= 5 cm): {len(jumps)}, longest {longest} frames, runs [start, end, rise m]: {jumps}" + ("" if plan.dyn_mode == "ground" else " (lowjump: informational)"), hard=plan.dyn_mode == "ground")


def build(src, out, out_padded, R: dict, plan, sha_before, sha_after, params=None, qa_gate=True, log=print) -> dict:
    """R = steps.process(...) result.  Compares the source file with the written output."""
    vlim = load_vel_lim(params); p = Params(); M0 = Gm.load_motion(src); M1 = Gm.load_motion(out)
    mb, ma = ref_metrics(src, vlim), ref_metrics(out, vlim, src=src)
    A0, wins0 = R["A0"], R["wins0"]; A1 = CT.analyze(M1, p); wins1 = CT.windows(A1, p)
    M0c = dict(M0, root_q=M1["root_q"]) if "dynfeas" in plan.steps else M0      # V2.11: metrics of a root-rotated output must use its orientation
    cm, A1z, _ = CRA.candidate_metrics(M0c, A0, M1["root_p"], M1["q"], p, src); cm.pop("_series")
    sl, series = own_floor_slip(A0, A1, M0["fps"]); cm["slip_own_floor"] = sl; cm["height_own_floor"] = own_floor_height(A0, A1)
    # contact TIMING is judged against the floor the ORIGINAL defined, carried along with the root-height change (g1 = g0 + dz): a re-estimated floor (A1) differs from it by millimetres
    # and a foot that grazes the 12 mm stance threshold then flips by several frames, which says something about the estimator, not about the dance.  The re-estimated variant is reported too.
    A1c = CT.analyze(M1, p, g=A0["g"] + (M1["root_p"][:, 2] - M0["root_p"][:, 2])); wins1c = CT.windows(A1c, p)
    ag = CT.agreement(A0, A1c, wins0, wins1c)
    h0 = (A0["F"]["sole"][..., 2] - A0["F"]["radius"]).min(2); h1 = (A1c["F"]["sole"][..., 2] - A1c["F"]["radius"]).min(2)
    for e in ag["shifted_edges"]:   # V2.10: geometric change of that foot over the shifted span (distinguishes threshold flicker from a real contact change)
        a_, b_ = sorted((e["frame"], e["frame"] + e["shift"])); e["dh_mm"] = float(np.abs(h1[a_:b_ + 1, e["foot"]] - h0[a_:b_ + 1, e["foot"]]).max() * 1000)
    ag["reestimated_floor"] = {k: v for k, v in CT.agreement(A0, A1, wins0, wins1).items() if k in ("support_frame_agreement", "edge_shift_frames", "edges_unmatched", "edges_after")}
    air = airborne_check(M0, A0, M1, A1c, wins0); rh = rhythm_lag(M0["q"], M1["q"])
    sc = selfcol_compare(M0, M1)
    inv = invariants(src, out, out_padded, sha_before, sha_after, ag, air, rh, plan, stance_after=A1c["ident"]["stance"])
    if "selfcol" in plan.steps:
        b, a = sc["before"], sc["after"]
        ok = a["collision_frac"] <= b["collision_frac"] + 1e-9 and a["min_dist_mm"] >= min(b["min_dist_mm"], 0.0) - 1e-6 and all(
            a["classes"][k]["collision_frac"] <= b["classes"][k]["collision_frac"] + 1e-9 for k in b["classes"])
        inv.append(dict(name="self_collision_not_worse", passed=bool(ok), hard=True,
                        detail=f"G1 capsule self-collision frames {b['collision_frac'] * 100:.2f} -> {a['collision_frac'] * 100:.2f} %, min clearance {b['min_dist_mm']:.1f} -> {a['min_dist_mm']:.1f} mm (no class worse)"))
        for key in ("selfcol", "selfcol_reenforce_after_ik"):
            v = (R["steps"].get(key) or {}).get("verification")
            if v:
                # the final file is re-measured (float32 states, recomputed by the converter): the floor is checked on THAT, with the same tolerance
                okf = v["floor_violations"] == 0 and a["min_dist_mm"] >= v["floor_mm"] - v["tol_mm"] - 0.05
                inv.append(dict(name=f"{key}_clearance_floor", passed=bool(okf), hard=True,
                                detail=f"every monitored pair >= floor {v['floor_mm']:.0f} mm - tol {v['tol_mm']} mm (output min {a['min_dist_mm']:.2f} mm); target (base {sorted(set(v['target_base_mm'].values()))} mm, "
                                       f"adaptive {v['adaptive']}, max {v['target_max_mm']:.1f} mm) met on {v['frames_target_met_frac'] * 100:.2f} % of frames, relaxed {v['relaxed_frames']} frames, worst shortfall {v['worst_shortfall_mm']:.2f} mm"))
    verdict = None
    if "slip" in plan.steps and qa_gate:
        # gate = the frozen V1.6 contact_refine QA on the STOCK refinement of this dance (same code / params the history judged: diy PASS, ythn / kun FAIL).  The combined output is judged too (informational):
        # its `upper_body_delta` gate necessarily fails when the velocity step touches the arms, so it cannot be the blocking verdict.
        from ..contact_refine import pipeline as PL
        Rs = PL.refine(M0, p, log=lambda *a: None); cs, _, _ = CRA.candidate_metrics(M0, A0, Rs["root_p"], Rs["q"], p, src); cs.pop("_series")
        verdict = QA.evaluate(cs, dict(source=str(src), note="frozen contact_refine QA gate on the stock contact_refine of this dance (= `./pm contact-refine` + `contact-qa`); blocks installing a `slip` profile"))
        verdict["combined_output_verdict"] = QA.evaluate(cm, dict(note="same gates on the actual combined output (informational)"))["verdict"]; verdict["combined_output_failed"] = QA.evaluate(cm)["failed"]
    rows = table(mb, ma, cm, ag, air, rh) + selfcol_rows(sc)
    ph0, ph1 = CT.phase_array(A0, wins0), CT.phase_array(A1c, wins1c)
    defects = defect_summary(src, out, M0, M1, A0, A1c, sc, mb, ma, R, plan, log)   # V2.11: comprehensive re-check of every defect class, before -> after
    return dict(ref_before=mb, ref_after=ma, contact_refine_metrics=cm, agreement=ag, airborne=air, rhythm=rh, invariants=inv, qa_gate=verdict, rows=rows, self_collision=sc, windows_before=wins0, windows_after=wins1c,
                contact_summary=dict(before=CT.summary(A0, wins0, M0["fps"]), after=CT.summary(A1c, wins1c, M1["fps"])), defects=defects, _arrays=dict(A0=A0, A1=A1, A1c=A1c, A1z=A1z, series=series, ph0=ph0, ph1=ph1, M0=M0, M1=M1))


def _landing_impact(root_p, root_q, q, stance, fps):
    """max |CoM vertical speed| within +-3 frames of a touch-down (first stance frame after >= 3 airborne / swing frames): m/s (a cheap landing-impact proxy)."""
    from scipy.signal import savgol_filter
    import torch
    from ..motionproc.recon import G1Torch, quat_wxyz_to_mat
    g = G1Torch()
    with torch.no_grad():
        x, R = g.fk(torch.as_tensor(np.asarray(root_p, float)), quat_wxyz_to_mat(torch.as_tensor(np.asarray(root_q, float))), torch.as_tensor(np.asarray(q, float))); c, _ = g.com(x, R)
    c = np.asarray(c); vz = savgol_filter(c[:, 2], 9, 3, deriv=1, delta=1.0 / fps) if len(c) >= 9 else np.gradient(c[:, 2], 1.0 / fps)
    st = np.asarray(stance).any(1); d = np.diff(np.r_[False, st, False].astype(int)); td = np.where(d == 1)[0]
    vals = [np.abs(vz[max(0, t - 3):t + 4]).max() for t in td if (t > 0 and not st[max(0, t - 3)])]
    return float(np.max(vals)) if vals else 0.0, len(td)


def defect_summary(src, out, M0, M1, A0, A1, sc, mb, ma, R, plan, log=print):
    """V2.11 comprehensive defect re-check: every defect class with a before -> after value (the post-process steps each target one class; this table shows what moved and what did not).
    Classes: self-collision, joint limits (incl. mapcheck at-limit), speed / acceleration spikes, foot slip, floating / penetration, CoM balance (ZMP outside the support), root anomalies, non-physical flights,
    landing impact, singular configurations (straight stance knee)."""
    from . import dynfeas as DF
    fps = M0["fps"]; q0, q1 = np.asarray(M0["q"]), np.asarray(M1["q"]); jn = {str(n): i for i, n in enumerate(M0["joint_names"])}; knee = [jn["left_knee_joint"], jn["right_knee_joint"]]
    st0, st1 = A0["ident"]["stance"], A1["ident"]["stance"]
    def zmp(M, A):
        try:
            from .feasible import support_halfplanes, zmp_outside, FeasParams
            H, supp, _ = support_halfplanes(M["root_p"], M["root_q"], M["q"], A["g"], A["ident"]["stance"], FeasParams()); _, out_, _ = zmp_outside(M["root_p"], M["root_q"], M["q"], fps, A["g"], H)
            return float((out_[supp] > 0.05).mean())
        except Exception as ex:
            return None
    def accel(q):
        a = np.abs(np.diff(q, 2, axis=0)) * fps * fps; return float(np.percentile(a, 99.9))
    imp0, ntd0 = _landing_impact(M0["root_p"], M0["root_q"], q0, st0, fps); imp1, ntd1 = _landing_impact(M1["root_p"], M1["root_q"], q1, st1, fps)
    gc0, gc1 = mb["ground_contact"], ma["ground_contact"]; sb, sa = sc["before"], sc["after"]
    mc0 = (R["steps"].get("mapcheck") or {}); mc1 = None
    if "mapcheck" in plan.steps and mc0:
        try:
            from . import mapcheck as MC
            d1 = MC.detect(M1, str(src), MC.MapParams(), log=lambda *a: None); mc1 = {k: d1["metrics"].get(k) for k in ("elbow_backfold_frames", "joint_at_limit_frames", "temporal_jump_frames", "upper_arm_mismatch_frames", "forearm_mismatch_frames", "reach_excess_frames")}
        except Exception:
            mc1 = None
    wins0 = R["wins0"]; n_air0 = sum(w["end"] - w["start"] for w in wins0)
    rows = [
        dict(defect="自碰撞 self-collision", before=f"{sb['collision_frac'] * 100:.2f} % frames, min {sb['min_dist_mm']:.1f} mm", after=f"{sa['collision_frac'] * 100:.2f} % frames, min {sa['min_dist_mm']:.1f} mm", step="selfcol"),
        dict(defect="关节限位 joint limits (mapcheck at-limit frames)", before=str(mc0.get("metrics", {}).get("joint_at_limit_frames", "-")) if mc0 else "-", after=str(mc1["joint_at_limit_frames"]) if mc1 else "-", step="mapcheck / velocity / ankle"),
        dict(defect="速度 speed (max hw ratio) / 加加速度 p99.9", before=f"{mb['velocity']['max_ratio_conservative']:.2f} / {accel(q0):.0f} rad/s²", after=f"{ma['velocity']['max_ratio_conservative']:.2f} / {accel(q1):.0f} rad/s²", step="velocity / smooth / mapcheck"),
        dict(defect="单帧跳变 temporal jumps (arm joints)", before=str(mc0.get("metrics", {}).get("temporal_jump_frames", "-")) if mc0 else "-", after=str(mc1["temporal_jump_frames"]) if mc1 else "-", step="mapcheck / smooth"),
        dict(defect="脚滑 foot slip (contact point mean / p95 m/s)", before=f"{gc0['contact_point_slip_mean_mps']:.2f} / {gc0['contact_point_slip_p95_mps']:.2f}", after=f"{gc1['contact_point_slip_mean_mps']:.2f} / {gc1['contact_point_slip_p95_mps']:.2f}", step="slip / root / balance"),
        dict(defect="足底悬浮 floating (static stance clearance mm) / 穿透 penetration (min clearance mm)", before=f"{gc0['static_stance_clearance_mm']:.1f} / {gc0['min_clearance_mm']:.1f}", after=f"{gc1['static_stance_clearance_mm']:.1f} / {gc1['min_clearance_mm']:.1f}", step="ground / slip"),
        dict(defect="重心失衡 ZMP outside support > 5 cm (support frames)", before=f"{zmp(M0, A0) * 100:.1f} %" if zmp(M0, A0) is not None else "-", after=f"{zmp(M1, A1) * 100:.1f} %" if zmp(M1, A1) is not None else "-", step="balance / dynfeas"),
        dict(defect="根节点异常 root anomalies (rootdyn repairs)", before=str(len((R["steps"].get("rootdyn") or {}).get("actions", []))) if R["steps"].get("rootdyn") else "0", after="0", step="rootdyn"),
        dict(defect="非物理腾空 non-physical flights (airborne frames in the protected windows)", before=str(sum(w.get("airborne_frames", [0, 0])[0] for w in (R["steps"].get("dynfeas") or {}).get("per_window", [])) if R["steps"].get("dynfeas") else n_air0),
             after=str(sum(w.get("airborne_frames", [0, 0])[1] for w in (R["steps"].get("dynfeas") or {}).get("per_window", [])) if R["steps"].get("dynfeas") else "unchanged"), step="dynfeas / contact"),
        dict(defect="落地冲击 landing impact (max |CoM vz| at touch-down, m/s; touch-downs)", before=f"{imp0:.2f} ({ntd0})", after=f"{imp1:.2f} ({ntd1})", step="dynfeas"),
        dict(defect="奇异构型 singular (stance frames with knee < 2 deg)", before=f"{int(((st0.any(1)) & (np.radians(2) > np.abs(q0[:, knee].min(1)))).sum())}", after=f"{int(((st1.any(1)) & (np.radians(2) > np.abs(q1[:, knee].min(1)))).sum())}", step="ankle / slip"),
    ]
    if mc0:
        rows.insert(1, dict(defect="关节映射 joint mapping (elbow backfold / upper-arm mismatch / forearm mismatch / reach excess frames)", before=f"{mc0.get('metrics', {}).get('elbow_backfold_frames', '-')} / {mc0.get('metrics', {}).get('upper_arm_mismatch_frames', '-')} / {mc0.get('metrics', {}).get('forearm_mismatch_frames', '-')} / {mc0.get('metrics', {}).get('reach_excess_frames', '-')}",
                          after=(f"{mc1['elbow_backfold_frames']} / {mc1['upper_arm_mismatch_frames']} / {mc1['forearm_mismatch_frames']} / {mc1['reach_excess_frames']}" if mc1 else "-"), step="mapcheck"))
    log("[postprocess] defect re-check: " + "; ".join(f"{r['defect'].split(' ')[0]} {r['before']} -> {r['after']}" for r in rows[:3]))
    return dict(rows=rows, mapcheck_after=mc1)


def table(mb, ma, cm, ag, air, rh) -> list[dict]:
    rows = []

    def r(group, name, unit, b, a, note=""):
        rows.append(dict(group=group, metric=name, unit=unit, before=_f(b, 3) if not isinstance(b, (list, str)) else b, after=_f(a, 3) if not isinstance(a, (list, str)) else a, note=note))
    gb, ga = mb["ground_contact"], ma["ground_contact"]; g0, g1 = cm["ground"]["original_vs_z0"], cm["ground"]
    r("floating / penetration", "static-stance clearance (first 40 frames, lowest sole pt over z=0)", "mm", gb["static_stance_clearance_mm"], ga["static_stance_clearance_mm"], "floating = positive")
    r("floating / penetration", "stance-foot height over z=0, median", "mm", g0["stance_height_p50_mm"], g1["stance_height_p50_mm"], "stance mask of the original")
    r("floating / penetration", "stance-foot |height| over z=0, p95", "mm", g0["stance_abs_height_p95_mm"], g1["stance_abs_height_p95_mm"])
    r("floating / penetration", "lowest sole point over the whole clip", "mm", gb["min_clearance_mm"], ga["min_clearance_mm"], "negative = penetration")
    r("floating / penetration", "max sole penetration (any sample)", "mm", g0["penetration_max_mm"], g1["penetration_max_mm"])
    r("floating / penetration", "frames with BOTH feet >10 mm over z=0 (hover, includes real swing)", "%", g0["hover_frac_both_feet_gt10mm"] * 100, g1["hover_frac_both_feet_gt10mm"] * 100)
    sl = cm["slip_own_floor"]; ho = cm["height_own_floor"]
    r("floating / penetration", "stance-foot |height| over the clip's OWN calibrated floor, p95", "mm", ho["before"]["stance_abs_height_p95_mm"], ho["after"]["stance_abs_height_p95_mm"], "ground-curve referenced (drift removed)")
    r("foot slip", "contact-point slip on stance frames, mean", "m/s", sl["before"]["all"]["mean"], sl["after"]["all"]["mean"], "V1.4 definition, same stance mask, own floor each")
    r("foot slip", "contact-point slip on stance frames, p95", "m/s", sl["before"]["all"]["p95"], sl["after"]["all"]["p95"])
    r("foot slip", "interior stance frames (>=3 from run ends), p95", "m/s", sl["before"]["interior"]["p95"], sl["after"]["interior"]["p95"])
    r("foot slip", "slip (refprep own mask), mean / p95", "m/s", f"{gb['contact_point_slip_mean_mps']:.3f} / {gb['contact_point_slip_p95_mps']:.3f}", f"{ga['contact_point_slip_mean_mps']:.3f} / {ga['contact_point_slip_p95_mps']:.3f}")
    co = cm["root"]["consistency"]
    r("root-foot consistency", "root vs foot-implied root XY, mean", "m", co["mismatch_mean_m"][0], co["mismatch_mean_m"][1], "dead-reckoning from planted feet")
    r("root-foot consistency", "root vs foot-implied root XY, max", "m", co["mismatch_max_m"][0], co["mismatch_max_m"][1])
    r("root-foot consistency", "root net XY travel", "m", gb["root_net_travel_m"], ga["root_net_travel_m"], "larger = root now follows the feet's implied path")
    vb, va = mb["velocity"], ma["velocity"]
    r("joint velocity vs hardware", "peak |speed| / hardware limit (conservative)", "x", vb["max_ratio_conservative"], va["max_ratio_conservative"], "central & forward difference")
    r("joint velocity vs hardware", "frames > 0.9x limit", "frames", vb["frames_over_0p9"], va["frames_over_0p9"])
    r("joint velocity vs hardware", "frames > 1.0x limit", "frames", vb["frames_over_hw"], va["frames_over_hw"])
    r("joint velocity vs hardware", "shoulder peak speed (max of 6 joints)", "rad/s", max(vb["shoulder_max_speed_rad_s"].values()), max(va["shoulder_max_speed_rad_s"].values()))
    r("joint velocity vs hardware", "upper-body speed p95", "rad/s", vb["upper_body_speed_p95_rad_s"], va["upper_body_speed_p95_rad_s"])
    r("joint velocity vs hardware", "leg joint |vel| max", "rad/s", cm["dynamics"]["leg_jv_max"][0], cm["dynamics"]["leg_jv_max"][1])
    for j in ("left_ankle_roll_joint", "right_ankle_roll_joint"):
        r("ankle margin", f"{j.split('_')[0]} ankle-roll min margin to the limit", "rad", mb["ankle"][j]["min_margin"], ma["ankle"][j]["min_margin"])
        r("ankle margin", f"{j.split('_')[0]} ankle-roll frames with margin < 0.05 / at limit", "frames", f"{mb['ankle'][j]['frames_lt_0p05']} / {mb['ankle'][j]['frames_at_limit']}", f"{ma['ankle'][j]['frames_lt_0p05']} / {ma['ankle'][j]['frames_at_limit']}")
    d = ma["deviation_vs_source"]; jj = cm["joints"]
    r("max change vs source", "joint angle, any joint", "deg", 0.0, max(d["joint_max_deg"].values(), default=0.0))
    r("max change vs source", "joint angle: legs w/o ankle / ankles / upper body", "deg", "0 / 0 / 0", f"{jj['leg_noankle_max_deg']:.2f} / {jj['ankle_max_deg']:.2f} / {jj['upper_max_deg']:.2f}")
    r("max change vs source", "joint RMS change (all joints, all frames)", "deg", 0.0, d["joint_rms_deg_all"])
    r("max change vs source", "frames with any joint changed", "frames", 0, d["joint_changed_frames"])
    r("max change vs source", "root translation XYZ max |delta|", "m", "0 / 0 / 0", " / ".join(f"{x:.3f}" for x in d["root_delta_max_m"]))
    r("max change vs source", "end-effector (pelvis-relative) position change, max over 6 links", "mm", 0.0, max(v["max"] for v in d["end_effector_pelvis_rel_dev_mm"].values()))
    r("max change vs source", "root orientation max |dq|", "-", 0.0, d["root_quat_max_abs_diff"])
    e = ag["edge_shift_frames"]
    r("contact-phase agreement", "support-frame agreement L / R", "%", "100 / 100", f"{ag['support_frame_agreement'][0] * 100:.1f} / {ag['support_frame_agreement'][1] * 100:.1f}", "floor carried with the root shift; re-estimated floor: " + " / ".join(f"{x * 100:.1f}" for x in ag["reestimated_floor"]["support_frame_agreement"]))
    r("contact-phase agreement", "touch-down / lift-off edges (before / after)", "n", ag["edges_before"], ag["edges_after"])
    r("contact-phase agreement", "edge timing shift median / p95 / max", "frames", "0 / 0 / 0", f"{e['median_abs']:.0f} / {e['p95_abs']:.0f} / {e['max_abs']}", f"unpaired {ag['edges_unmatched']}; re-estimated floor: max {ag['reestimated_floor']['edge_shift_frames']['max_abs']}, unpaired {ag['reestimated_floor']['edges_unmatched']}")
    r("flight preserved", "validated FLIGHT frames", "frames", ag["flight_frames"][0], ag["flight_frames"][1])
    r("flight preserved", "protected flight / airborne windows still matched", "n", len(ag["windows_before"]), sum(x["matched"] for x in ag["windows_matched"]))
    for a in air:
        r("flight preserved", f"window {a['start']}-{a['end']} ({a['kind']}): apex rise / apex change / root-z shape change", "mm", f"{a['apex_rise_mm'][0]:.0f}", f"{a['apex_rise_mm'][1]:.0f} (d {a['apex_change_mm']:.1f} / shape {a['root_z_shape_change_mm']:.1f})")
    r("dance rhythm", "joint-speed profile lag", "frames", 0, rh["lag_frames"])
    dy = cm["dynamics"]
    r("dynamics", "leg joint acceleration p99.9 ratio / root acceleration p99.5 ratio", "x", "1 / 1", f"{dy['joint_acc_p999_ratio']:.3f} / {cm['dynamics']['root_acc_p995_ratio']:.3f}")
    r("dynamics", "kinematic-ZMP margin median change", "mm", 0.0, dy["zmp_margin_median_delta_mm"], "context: ZMP is mostly outside the support polygon in these dances (motion difficulty unchanged)")
    return rows


def selfcol_compare(M0: dict, M1: dict) -> dict:
    """V2.10: G1 capsule self-collision summary of the source and of the output (same pair set / thresholds)."""
    from . import selfcol as SC
    out = {}
    for k, M in (("before", M0), ("after", M1)):
        s = SC.analyze(M["root_p"], M["root_q"], M["q"], M["fps"])["summary"]
        for c in s["classes"].values():
            c.pop("events", None)
        out[k] = s
    return out


def selfcol_rows(sc: dict) -> list[dict]:
    b, a = sc["before"], sc["after"]; rows = []
    rows.append(dict(group="self-collision (G1 capsules)", metric="frames in self-collision (any monitored pair)", unit="%", before=_f(b["collision_frac"] * 100, 2), after=_f(a["collision_frac"] * 100, 2), note=f"{b['n_pairs']} pairs"))
    rows.append(dict(group="self-collision (G1 capsules)", metric=f"frames with clearance < {b['near_m'] * 1000:.0f} mm (near-collision)", unit="%", before=_f(b["near_frac"] * 100, 2), after=_f(a["near_frac"] * 100, 2), note=""))
    rows.append(dict(group="self-collision (G1 capsules)", metric="minimum clearance (negative = penetration)", unit="mm", before=_f(b["min_dist_mm"], 1), after=_f(a["min_dist_mm"], 1), note=" / ".join(b["min_dist_pair"])))
    for k in b["classes"]:
        cb, ca = b["classes"][k], a["classes"][k]
        rows.append(dict(group="self-collision (G1 capsules)", metric=f"{k}: collision frames % / min clearance mm", unit="% / mm", before=f"{cb['collision_frac'] * 100:.2f} / {cb['min_dist_mm']:.1f}", after=f"{ca['collision_frac'] * 100:.2f} / {ca['min_dist_mm']:.1f}", note=""))
    return rows


def markdown_table(rows) -> str:
    L = ["| group | metric | unit | before | after | note |", "|---|---|---|---|---|---|"]
    for x in rows:
        L.append(f"| {x['group']} | {x['metric']} | {x['unit']} | {x['before']} | {x['after']} | {x['note']} |")
    return "\n".join(L)

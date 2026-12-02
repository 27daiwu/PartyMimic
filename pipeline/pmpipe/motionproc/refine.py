"""motionproc.refine - phase-aware, invariant-guarded kinematic refinement (V2.8 A2).  Algorithms = V2.7 stream D prototype (``research/v27/D_refine/refine_proto.py``), re-organised
as a registered step ``refine`` with ``fn(motion, phases, cfg, ctx) -> (motion, info)``.

Sub-operations (each can be switched on / off; default = D's recommendation ``vel`` (outside the protected windows) + ``floor``; ``slip`` / ``ballistic`` default OFF):
  vel        joint speed limit (``refprep.velocity.limit``: local Gaussian blend, 0.9 x hardware limit), applied ONLY where the protection mask ``forbid_smoothing`` is False
             (take-off / flight / landing windows +- 3 frames keep the original joints; Hann cross-fade outside).  No time re-parameterisation (D 5.3: slowing down lengthens flights).
  floor      per-SUPPORT-segment root-z lowering (contact / penetration / float correction): d(t) = smoothed lower envelope of the all-collision-geom clearance inside each support run
             (>= 0, <= 60 mm, lowers the lowest point to +1 mm; a final point-wise clip never creates penetration and lifts frames that are below the floor).  Across a take-off / flight /
             landing gap d is HELD at the take-off-side value (rigid shift: ballistic shape untouched) and ramps linearly INSIDE THE LANDING SUPPORT RUN to the next segment's value
             (added vertical speed <= 0.05 m/s) - never inside the flight window.  This is the "ground drift" correction in segments with the local ground of the phase sidecar.
  slip       per support contact run: pull the planted foot patch back to its run mean (root-xy translation, <= 60 mm, sigma 4 frames).  OFF by default (V1.9: no closed-loop gain).
  ballistic  high-frequency (> ~4 Hz) CoM residual removed inside major flights with a ballistic enough fit (RMS <= 25 mm); skipped otherwise.  OFF by default (changes take-off speed).
  landing    not an operation: landing impulse is an invariant (vz, peak CoM az, leg joint speeds) that nothing may smooth.
Root ORIENTATION is never an input of any sub-operation (bit-identical) -> accumulated rotation (720 deg, flips) cannot change.

Every sub-operation is evaluated by the invariant guard (``guards.py``, spec ``"refine"``) on the CUMULATIVE result against the source; a violating sub-operation is rolled back and the
reasons are recorded; if the final result fails (e.g. penetration) the whole step falls back to the unchanged source.
"""
from __future__ import annotations

import copy
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d, uniform_filter1d

from . import guards as GD

STEP_NAME = "refine"
OP_ORDER = ("vel", "floor", "slip", "ballistic")

DEFAULT_CFG = dict(
    ops=("vel", "floor"),          # enabled sub-operations, applied in OP_ORDER order; D 5/8.3: slip + ballistic default OFF
    guard=True,                    # evaluate the invariant guard and roll back violating sub-operations
    spec="refine",                 # guard spec name
    ground_source="envelope",      # 'envelope' (D: lower envelope of the all-geom clearance in each support run) | 'sidecar' (g(t) of the phase sidecar, conservative) | 'min' (min of both)
    params=dict(
        floor_margin_m=0.001, floor_cap_m=0.060, floor_win_frames=51, floor_smooth_frames=25, min_support_frames=8,
        slip_cap_m=0.06, slip_sigma=4.0, min_contact_run=6,
        ballistic_rms_gate_mm=25.0, ballistic_hf_sigma=4.0, ballistic_cap_m=0.015, ballistic_taper=8, landing_ramp_frames=10, hold_frames=10, ramp_vmax_mps=0.05, major_rise_m=0.10,
        vel_ratio=0.9, sidecar_ground_tol_m=0.0),
)


def merge_cfg(cfg=None) -> dict:
    """defaults <- cfg.  Accepts ``ops`` (list or 'vel,floor'), per-op booleans (``vel=True`` ...), ``params`` overrides and top-level param names."""
    out = copy.deepcopy(DEFAULT_CFG); out["ops"] = list(out["ops"]); cfg = dict(cfg or {})
    if "ops" in cfg:
        o = cfg.pop("ops"); out["ops"] = [s for s in o.split(",") if s] if isinstance(o, str) else list(o)
    for k in OP_ORDER:
        if k in cfg:
            v = bool(cfg.pop(k))
            if v and k not in out["ops"]:
                out["ops"].append(k)
            if not v and k in out["ops"]:
                out["ops"].remove(k)
    p = cfg.pop("params", {}) or {}
    for k in list(cfg):
        if k in out["params"]:
            p[k] = cfg.pop(k)
    out["params"].update(p); out.update(cfg)
    out["ops"] = [k for k in OP_ORDER if k in out["ops"]] + [k for k in out["ops"] if k not in OP_ORDER]   # file:... test hooks keep their position at the end
    return out


# ============================================================================================================================== sub-operations
def ramp_fill(vals, valid_runs, T):
    """vals: list of arrays per run; frames outside runs get a LINEAR ramp between neighbouring runs (hold at the ends)."""
    out = np.zeros((T,) + vals[0].shape[1:]); idx = []
    for (a, b), v in zip(valid_runs, vals):
        out[a:b] = v; idx.append((a, b))
    for k in range(len(idx) - 1):
        e, s = idx[k][1] - 1, idx[k + 1][0]
        if s > e + 1:
            u = (np.arange(e + 1, s) - e) / (s - e); u = u.reshape((-1,) + (1,) * (out.ndim - 1)); out[e + 1:s] = out[e] * (1 - u) + out[s] * u
    out[:idx[0][0]] = out[idx[0][0]]; out[idx[-1][1]:] = out[idx[-1][1] - 1]
    return out


def op_floor(rp, q, rq, fps, S, K, P):
    """per-support-phase root-z lowering (see module docstring).  S = state dict(phase, contact, flights, ground, masks)."""
    T = len(q); gmin = K["gclr"].min(1); phase = S["phase"]; flights = S["flights"]
    runs = GD.runs(phase == 0, P["min_support_frames"])
    if not runs:
        return rp, dict(note="no support run")
    d = np.zeros(T); info = []; ramp = P["landing_ramp_frames"]; runval = []
    gsrc = S.get("ground_source", "envelope"); gside = S.get("ground")
    for a, b in runs:
        seg = gmin[a:b]; w = min(P["floor_win_frames"], max(3, b - a)); e = minimum_filter1d(seg, w, mode="nearest")
        e = uniform_filter1d(e, min(P["floor_smooth_frames"], max(1, b - a)), mode="nearest")
        if gsrc in ("sidecar", "min") and gside is not None:
            gs = uniform_filter1d(np.asarray(gside[a:b], float), min(P["floor_smooth_frames"], max(1, b - a)), mode="nearest") + P["sidecar_ground_tol_m"]
            e = np.minimum(e, gs) if gsrc == "min" else gs
        v = np.clip(e - P["floor_margin_m"], 0.0, P["floor_cap_m"]); d[a:b] = v; runval.append(v)
        info.append(dict(run=[int(a), int(b)], d_mm_min_max=[float(v.min() * 1000), float(v.max() * 1000)], float_min_mm=float(seg.min() * 1000),
                         sidecar_ground_mm_median=float(np.median(gside[a:b]) * 1000) if gside is not None else None))
    N = P["hold_frames"]

    def gap_end(k):   # flight end inside the gap after run k
        e, s_ = runs[k][1], runs[k + 1][0]
        return max([f["end"] for f in flights if e - 1 <= f["start"] <= s_] + [e])
    for k, (a, b) in enumerate(runs):   # next to a gap the foot is lifting / landing: its clearance is not floor evidence -> hold the value N frames inside the run, and never lower
        v = runval[k]                    # than the clearance the REST of the body has inside the adjacent take-off / flight (no new penetration there)
        if k < len(runs) - 1 and len(v) > N:
            cap = float(gmin[b - N:gap_end(k) + 1].min()) - P["floor_margin_m"]; v[-N:] = min(v[-N - 1], max(cap, 0.0))
        if k > 0 and len(v) > N:
            cap = float(gmin[gap_end(k - 1) - 1:a + N].min()) - P["floor_margin_m"]; v[:N] = min(v[N], max(cap, 0.0))
        d[a:b] = v
    d[:runs[0][0]] = runval[0][0]; d[runs[-1][1]:] = runval[-1][-1]
    for k in range(len(runs) - 1):
        e, s_ = runs[k][1], runs[k + 1][0]            # gap = [e, s_)
        if s_ <= e:
            continue
        dprev, dnext = runval[k][-1], runval[k + 1][0]
        fl_end = max([f["end"] for f in flights if e - 1 <= f["start"] <= s_] + [e])   # flight end inside the gap
        d[e:fl_end] = dprev                                   # rigid shift through take-off + flight
        nxt = runs[k + 1][1] - fl_end                         # the ramp may use the whole landing support run
        rl = int(min(max(ramp, np.ceil(abs(dnext - dprev) / P["ramp_vmax_mps"] * fps)), max(nxt, 1)))   # added velocity <= ramp_vmax
        idx = np.arange(fl_end, min(fl_end + rl, T)); u = (idx - fl_end + 1) / (rl + 1)
        tgt = np.interp(idx, np.arange(s_, runs[k + 1][1]), runval[k + 1])
        d[idx] = (1 - u) * dprev + u * tgt
    d = np.minimum(d, gmin - P["floor_margin_m"])   # point-wise hard no-penetration clip (may RAISE a frame that is below the floor)
    out = rp.copy(); out[:, 2] -= d
    return out, dict(runs=info, d_range_mm=[float(d.min() * 1000), float(d.max() * 1000)], ground_source=gsrc)


def op_slip(rp, q, rq, fps, S, K, P):
    T = len(q); C = S["contact"] & (S["phase"][:, None] == 0)
    pat = [GD.patch_xy(K, 0), GD.patch_xy(K, 1)]; num = np.zeros((T, 2)); den = np.zeros(T)
    for f in (0, 1):
        for a, b in GD.runs(C[:, f], P["min_contact_run"]):
            c = pat[f][a:b].mean(0); num[a:b] += c - pat[f][a:b]; den[a:b] += 1.0
    valid = den > 0; delta = np.zeros((T, 2)); delta[valid] = num[valid] / den[valid, None]
    runs = GD.runs(valid, 1)
    if not runs:
        return rp, dict(note="no contact run")
    vals = [delta[a:b] for a, b in runs]; d = ramp_fill(vals, runs, T); d = gaussian_filter1d(d, P["slip_sigma"], axis=0, mode="nearest")
    nrm = np.linalg.norm(d, axis=1); sc = np.minimum(1.0, P["slip_cap_m"] / np.maximum(nrm, 1e-9)); d = d * sc[:, None]
    out = rp.copy(); out[:, :2] += d
    return out, dict(max_delta_mm=float(np.linalg.norm(d, axis=1).max() * 1000), capped_frames=int((sc < 1).sum()))


def op_ballistic(rp, q, rq, fps, S, K, P):
    out = rp.copy(); info = []
    for f in S["flights"]:
        a, b = max(f["start"] - 2, 0), min(f["end"] + 3, len(K["com"]))
        if f["rise_m"] < P["major_rise_m"] or b - a < 12:
            continue
        t = np.arange(a, b) / fps; z = K["com"][a:b, 2]; A = np.stack([np.ones_like(t), t - t[0], (t - t[0]) ** 2], 1)
        c, *_ = np.linalg.lstsq(A, z, rcond=None); r = z - A @ c; rms = float(np.sqrt((r ** 2).mean()) * 1000)
        if rms > P["ballistic_rms_gate_mm"]:
            info.append(dict(flight=[f["start"], f["end"]], applied=False, fit_rms_mm=rms, az=float(2 * c[2]), reason="not ballistic enough (fit RMS > gate): needs re-estimation, not smoothing"))
            continue
        tp = np.ones(b - a); n = P["ballistic_taper"]; ww = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n); tp[:n] = ww; tp[-n:] = ww[::-1]
        corr = np.zeros((b - a, 3))
        hf = r - gaussian_filter1d(r, P["ballistic_hf_sigma"], mode="nearest"); corr[:, 2] = -np.clip(hf, -P["ballistic_cap_m"], P["ballistic_cap_m"]) * tp
        for ax in (0, 1):
            xc = K["com"][a:b, ax]; p1 = np.polyfit(t - t[0], xc, 1); hx = xc - np.polyval(p1, t - t[0]); hx = hx - gaussian_filter1d(hx, P["ballistic_hf_sigma"], mode="nearest")
            corr[:, ax] = -np.clip(hx, -P["ballistic_cap_m"], P["ballistic_cap_m"]) * tp
        out[a:b] += corr
        info.append(dict(flight=[f["start"], f["end"]], applied=True, fit_rms_mm=rms, az=float(2 * c[2]), max_corr_mm=float(np.abs(corr).max() * 1000)))
    return out, dict(flights=info)


def op_vel(rp, q, rq, fps, S, K, P):
    from ..refprep import velocity as VE
    qn, info = VE.limit(q, fps, GD.HW_VEL, P["vel_ratio"], None)
    prot = maximum_filter1d(S["masks"]["forbid_smoothing"][:, 0].astype(float), 5)   # protected frames keep the ORIGINAL joints; Hann cross-fade outside
    w = 1 - np.maximum(prot, uniform_filter1d(prot, 9))
    out = q + w[:, None] * (qn - q)
    return out, dict(frames_over_before=info["frames_over_before"], frames_over_after_unprotected=info["frames_over_after"], max_change_rad=float(np.abs(out - q).max()), protected_frames=int((prot > 0).sum()))


def _op_file(path):
    """test hook (negative controls): an EXTERNAL candidate ``npz(root_p, q)`` goes through the same guard."""
    def f(rp, q, rq, fps, S, K, P):
        z = np.load(path); return (z["root_p"], z["q"]), dict(external=str(path))
    return f


OPS = dict(vel=op_vel, floor=op_floor, slip=op_slip, ballistic=op_ballistic)


# ============================================================================================================================== phase bookkeeping
def phase_drift(ph0: dict, ph1: dict) -> dict:
    """Compare two phase label sets (before / after refinement): flight windows, take-off / landing boundaries and per-frame phase disagreement."""
    f0 = GD.flights_from_phases(ph0); f1 = GD.flights_from_phases(ph1)
    d = dict(n_flights=[len(f0), len(f1)], frames_phase_differ=int((np.asarray(ph0["phase"]) != np.asarray(ph1["phase"])).sum()), frames=int(len(ph0["phase"])), flights=[])
    for a, b in zip(f0, f1):
        d["flights"].append(dict(before=[a["to"], a["start"], a["end"], a["ld"]], after=[b["to"], b["start"], b["end"], b["ld"]], delta_frames=[b[k] - a[k] for k in ("to", "start", "end", "ld")]))
    d["max_boundary_shift_frames"] = int(max([abs(x) for f in d["flights"] for x in f["delta_frames"]] + [0]))
    d["flight_count_changed"] = len(f0) != len(f1)
    d["contact_frames_differ"] = int((np.asarray(ph0["contact"]) != np.asarray(ph1["contact"])).sum()) if "contact" in ph0 and "contact" in ph1 else None
    return d


def _motion_state(m):
    return dict(root_pos=m.root_pos.copy(), root_quat=m.root_quat_wxyz.copy(), q=m.joint_pos.copy())


# ============================================================================================================================== the step
def refine(motion, phases, cfg=None, ctx=None):
    """Registered step ``refine``.  motion: ``io.Motion``; phases: phase sidecar (dict / NpzFile / path); cfg: see ``DEFAULT_CFG`` / ``merge_cfg``; ctx: optional dict
    (``log`` callable, ``redetect(motion) -> phase dict`` to measure boundary drift).  Returns (Motion, info); the input motion is never modified."""
    t0 = time.time(); ctx = ctx or {}; log = ctx.get("log") or (lambda *_: None)
    C = merge_cfg(cfg); P = C["params"]
    ph = GD.as_phase_dict(phases); phase = np.asarray(ph["phase"]).astype(int); T = motion.num_frames
    if len(phase) != T:
        raise ValueError(f"phase sidecar has {len(phase)} frames, motion {T}")
    fps = motion.fps; contact = np.asarray(ph["contact"]).astype(bool)
    flights = GD.flights_from_phases(ph, major_rise_m=P["major_rise_m"]); masks = GD.derive_masks(ph)
    S = dict(phase=phase, contact=contact, flights=flights, masks=masks, ground=np.asarray(ph["ground"], float) if "ground" in ph else None, ground_source=C["ground_source"])
    src = _motion_state(motion); rq = src["root_quat"]
    guard = GD.Guard(GD.guard_spec(C["spec"]), dict(src, fps=fps), flights, contact=contact, phase=phase, masks=masks) if C["guard"] else None
    if guard is not None:
        m0, K0 = guard.m0, guard.K0
    else:
        m0, K0 = GD.measure(src["root_pos"], rq, src["q"], fps, flights, contact, phase)
    cur = dict(src); K = K0; bal = np.zeros_like(src["root_pos"]); applied, reverted, details = [], [], {}
    for name in C["ops"]:
        fn = OPS.get(name) or (_op_file(name[5:]) if name.startswith("file:") else None)
        if fn is None:
            raise KeyError(f"unknown refine sub-operation {name!r}")
        r = fn(cur["root_pos"], cur["q"], rq, fps, S, K, P)
        if name == "vel":
            q_n, d = r; rp_n = cur["root_pos"]
        elif name.startswith("file:"):
            (rp_n, q_n), d = r
        else:
            rp_n, d = r; q_n = cur["q"]
        if np.allclose(rp_n, cur["root_pos"]) and np.allclose(q_n, cur["q"]):
            details[name] = dict(info=d, effect="no-op"); log(f"[refine] {name}: no-op"); continue
        cand = dict(root_pos=rp_n, root_quat=rq, q=q_n); bal_n = bal + (rp_n - cur["root_pos"]) if name == "ballistic" else bal
        if guard is None:
            applied.append(name); cur, bal = cand, bal_n; details[name] = dict(info=d, guard="off"); K = GD.kinematics(cur["root_pos"], rq, cur["q"], fps); continue
        new, rep = guard.try_step(name, cur, cand, rp_nobal=rp_n - bal_n)
        details[name] = dict(info=d, guard_fail=[g for g in rep["checks"] if not g["passed"]])
        if rep["accepted"]:
            cur, bal = cand, bal_n; applied.append(name); K = GD.kinematics(cur["root_pos"], rq, cur["q"], fps); log(f"[refine] {name}: accepted")
        else:
            reverted.append(dict(op=name, reasons=rep["reasons"])); log(f"[refine] {name}: REVERTED ({'; '.join(g['name'] for g in rep['checks'] if not g['passed'])})")
    final = None
    if guard is not None and applied:
        final = guard.check(cur, rp_nobal=cur["root_pos"] - bal)
        if not final["passed"]:   # e.g. penetration left by a joint op: fall back to the SOURCE and say why
            reverted.append(dict(op="ALL(final guard)", reasons=final["reasons"])); log(f"[refine] FINAL GUARD FAILED -> source kept: {final['reasons']}")
            applied = []; cur = dict(src)
    elif guard is not None:
        final = guard.check(cur)
    status = "REFINED" if applied else ("UNCHANGED(no-op)" if not reverted else "REJECTED_ALL_OPS(source unchanged)")
    m1 = guard.measure(cur)[0] if guard is not None and applied else (final["metrics"] if final else m0)
    out = motion
    if applied:
        out = motion.replace(joint_pos=cur["q"], root_pos=cur["root_pos"])
        out.meta["steps"] = list(motion.meta.get("steps", [])) + [STEP_NAME]
        prm = dict(motion.meta.get("params", {})); prm[STEP_NAME] = dict(ops_applied=list(applied), ops_requested=list(C["ops"]), ground_source=C["ground_source"], params=P, spec=C["spec"], guard=C["guard"])
        out.meta["params"] = prm
    info = dict(step=STEP_NAME, status=status, ops_requested=list(C["ops"]), ops_applied=list(applied), ops_reverted=reverted, op_details=details, before=m0, after=m1,
                guard=(final["checks"] if final else None), guard_all_pass=(final["passed"] if final else None), guard_spec=(guard.spec.to_dict() if guard else None),
                flights=flights, protect_masks=dict(edit_level_counts={int(k): int((masks["edit_level"] == k).sum()) for k in (0, 1, 2)},
                                                    forbid_smoothing_frames=int(masks["forbid_smoothing"][:, 0].sum())),
                root_dz_mm=[float((cur["root_pos"][:, 2] - src["root_pos"][:, 2]).min() * 1000), float((cur["root_pos"][:, 2] - src["root_pos"][:, 2]).max() * 1000)],
                root_dxy_mm_max=float(np.linalg.norm(cur["root_pos"][:, :2] - src["root_pos"][:, :2], axis=1).max() * 1000), joint_dev_deg_max=float(np.degrees(np.abs(cur["q"] - src["q"]).max())),
                config={k: C[k] for k in ("ops", "guard", "spec", "ground_source")}, params=P, seconds=time.time() - t0)
    if applied and ctx.get("redetect") is not None:
        try:
            ph1 = ctx["redetect"](out); info["phase_drift"] = phase_drift(ph, GD.as_phase_dict(ph1))
        except Exception as e:  # noqa: BLE001
            info["phase_drift"] = dict(error=repr(e))
    return out, info


def _jsonable(o):
    import json
    return json.loads(json.dumps(o, default=lambda x: x.tolist() if hasattr(x, "tolist") else str(x)))


def step_refine(motion, phases, cfg, ctx):
    """Registry entry (``api.STEPS['refine']``): ``fn(motion, phases, cfg, ctx) -> (motion, info)``.  ``phases`` = ``phase.label_motion`` result (uses ``phases['labels']``), the step options are
    ``cfg['refine']`` (``ops``, ``guard``, ``ground_source``, ``params`` ...; see ``DEFAULT_CFG``).  The phase of the refined motion is re-detected for the boundary-drift report."""
    from . import phase as PH
    sub = dict((cfg or {}).get("refine") or {}); ctx = dict(ctx or {})
    lab = phases["labels"] if isinstance(phases, dict) and "labels" in phases else phases
    ctx.setdefault("redetect", lambda m: PH.label_motion(m)["labels"])
    out, info = refine(motion, lab, sub, ctx)
    info = _jsonable(info)
    info["accepted"] = bool(info["ops_applied"]); info["verdict"] = "REFINED" if info["ops_applied"] else info["status"]
    w = []
    for r in info["ops_reverted"]:
        w.append(f"sub-operation {r['op']} rolled back by the invariant guard: " + "; ".join(x.split(':')[0] for x in r["reasons"]))
    d = info.get("phase_drift") or {}
    if d.get("max_boundary_shift_frames", 0) > 2 or d.get("flight_count_changed"):
        w.append(f"phase boundaries drifted after refinement: max {d.get('max_boundary_shift_frames')} frames, flight count changed: {d.get('flight_count_changed')}")
    info["warnings"] = w
    b, a = info["before"], info["after"]
    summ = dict(verdict=info["verdict"], ops_applied=info["ops_applied"], ops_reverted=[(r["op"], [x.split(":")[0] for x in r["reasons"]]) for r in info["ops_reverted"]],
                guard_all_pass=info["guard_all_pass"], n_guard_checks=len(info["guard"] or []), n_guard_failed=sum(not g["passed"] for g in (info["guard"] or [])),
                support_float_mm=[[round(x, 1) for x in b.get("support_float_mm", [])], [round(x, 1) for x in a.get("support_float_mm", [])]],
                max_joint_vel=[round(b["max_joint_vel"], 2), round(a["max_joint_vel"], 2)], penetration_mm=[round(b["penetration_all_geoms_mm"], 2), round(a["penetration_all_geoms_mm"], 2)],
                max_foot_slip_mps=[round(b["max_foot_slip_mps"], 3), round(a["max_foot_slip_mps"], 3)],
                flights=[dict(window=[f0["start"], f0["end"]], air_frames=[f0["airborne_frames"], f1["airborne_frames"]], com_rise_m=[round(f0["com_rise_m"], 3), round(f1["com_rise_m"], 3)],
                              takeoff_vz=[round(f0["takeoff_vcom"][2], 3), round(f1["takeoff_vcom"][2], 3)]) for f0, f1 in zip(b["flights"], a["flights"])],
                phase_drift_max_frames=(info.get("phase_drift") or {}).get("max_boundary_shift_frames"), root_dz_mm=info["root_dz_mm"], root_dxy_mm_max=info["root_dxy_mm_max"])
    info = dict(summary=summ, **info)       # compact summary FIRST (report.md prints the first 6000 chars of the step info)
    return out, info


from .api import register_step  # noqa: E402  (registers on import; api never imports this module at import time)

register_step(STEP_NAME, step_refine)

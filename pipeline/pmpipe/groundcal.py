"""groundcal - automatic ground calibration of an EXISTING reference clip (V2.16 item 1).

The estimator is the one already implemented and pre-registered in `refprep.ground` / `contact_refine`
(ALS lower envelope of the lowest sole point, static-stance anchoring, zero weight in validated flights,
curvature + drift-rate limits, hard no-penetration lift).  This module wires it into an automatic,
derived-only flow with a QA gate:

    input   results/<dance>/motions/<clip>/<clip>.npz            (unpadded production clip, NEVER written)
    output  results/<dance>/motions/<clip>_<tag>/<clip>_<tag>.npz
            results/<dance>/motions/<clip>_<tag>_padded/<clip>_<tag>_padded.npz   (prepare.make_padded convention)
            results/<dance>/motions/<clip>_<tag>/GROUNDCAL.json                   (QA verdict + metrics)

ROOT Z ONLY.  Joints, root quaternion and root XY stay bit-identical to the source, so rotations, tiptoe and
flight poses are preserved exactly; the only change is that support frames no longer hover above the floor.
The QA gates are pre-registered (research/v216/PLAN.md section 3.2); a failing hard gate means no padded
training clip is produced and the command exits non-zero.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .core import RESULTS, sha256
from .refprep import ground as GR

VERSION = "groundcal v1.1"
GATES_VERSION = "groundcal-qa v1.1 (2026-12-17; G4 split into G4a/G4b after probe 6, before any KUN/DIY clip was produced)"

G1_TOL_M = 0.0005            # the lift tolerance of refprep.ground.lift
G2_P50_M, G2_P95_M = 0.002, 0.015
G3_MAX_STANCE_CHANGE = 0.02
G4_VZ_MPS = 0.20             # rate limit of the ground curve AND of the total applied correction
G4A_AZ_MPS2 = 5.0            # ground curve alone (rate-limited by construction; measured <= 1.50 m/s2)
G4B_AZ_MPS2 = 10.0           # total correction incl. the frozen no-penetration lift (measured <= 7.01 m/s2, 1 frame > 5)
G4B_FRAC_ABOVE_5 = 0.001     # share of frames whose total second difference exceeds 5 m/s2 (measured <= 1/7762)
G7_CONF = 0.9
TOL_INV = 1e-6              # float32 rounding of the recomputed states (joints must be bit-identical)


def _hmin(F):
    """lowest sole sample of each frame (T,)."""
    return (F["sole"][..., 2] - F["radius"]).min((1, 2))


def _support_hover(F, stance):
    """per frame: lowest sole sample of the stance feet (NaN when the frame has no stance foot)."""
    h = (F["sole"][..., 2] - F["radius"]).min(-1)  # (T,2)
    out = np.full(len(h), np.nan)
    for t in np.where(stance.any(1))[0]:
        out[t] = h[t, stance[t]].min()
    return out


def _pct(x, qs=(0, 5, 50, 95, 99, 100)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    return {f"p{q}": round(float(np.percentile(x, q)) * 1000, 3) for q in qs}


def _gate(name, ok, value, limit):
    return dict(name=name, ok=bool(ok), value=value, limit=limit)


def _write_shifted(src: Path, dst: Path, applied: np.ndarray, fps: float, info: dict) -> None:
    """Copy `src` to `dst` shifting every body by the vertical correction `applied` (T,) and nothing else.

    The calibration is a rigid vertical translation of the whole body, so the derived clip is fully determined by
    `body_pos_w[..., 2] += dz` and `body_lin_vel_w[..., 2] += d dz/dt` (central differences, as `pm prepare` does).
    Joints, quaternions, angular velocities and every other field stay bit-identical; the states are NOT recomputed
    (the source's own body states are kept, whatever convention produced them - `MotionLib` reads only the pelvis
    pose and `joint_pos` and derives the rest by FK).
    """
    d = dict(np.load(src, allow_pickle=True))
    bp, bv = d["body_pos_w"].astype(np.float64), d["body_lin_vel_w"].astype(np.float64)
    bp[..., 2] += applied[:, None]
    bv[..., 2] += np.gradient(applied, 1.0 / fps)[:, None]
    d["body_pos_w"] = bp.astype(d["body_pos_w"].dtype)
    d["body_lin_vel_w"] = bv.astype(d["body_lin_vel_w"].dtype)
    d["groundcal_info"] = np.array(json.dumps(info, default=str))
    np.savez(dst, **d)


def calibrate(src: Path, dst: Path, dst_padded: Path | None = None, p=None, mode: str = "curve", log=print) -> dict:
    """Calibrate one unpadded clip.  `dst` / `dst_padded` are written only if every hard gate passes."""
    from .contact_refine import geometry as Gm, pipeline as PL
    from .contact_refine.config import Params
    from .postprocess import contact as CT
    from .postprocess.steps import rigid_in_windows
    from .prepare import PAD, make_padded

    src, dst = Path(src), Path(dst)
    p = p or Params()
    src_sha_before = sha256(src)
    t0 = time.time()
    M = Gm.load_motion(src)
    fps, T = float(M["fps"]), len(M["q"])
    F0 = Gm.fk(M["root_p"], M["root_q"], M["q"])
    A0 = PL.analyze_arrays(M["root_p"], M["root_q"], M["q"], M["jv"], fps, p, log=lambda *a: None)
    wins = CT.windows(A0)
    st0, fl0, g = A0["ident"]["stance"], A0["ident"]["flight"], A0["g"]
    gi = A0["ground"]["info"]

    dz, _info = GR.calibrate(M, mode, p)
    dzr = rigid_in_windows(dz[:, None], wins)[:, 0]
    root1 = M["root_p"].copy()
    root1[:, 2] += dzr
    root2, max_lift = GR.lift(root1, M["root_q"], M["q"], fps, p)
    applied = root2[:, 2] - M["root_p"][:, 2]

    F1 = Gm.fk(root2, M["root_q"], M["q"])
    A1 = PL.analyze_arrays(root2, M["root_q"], M["q"], M["jv"], fps, p, g=np.zeros(T), log=lambda *a: None)
    st1, fl1 = A1["ident"]["stance"], A1["ident"]["flight"]

    hover0, hover1 = _hmin(F0), _hmin(F1)
    sup0, sup1 = _support_hover(F0, st0), _support_hover(F1, st1)
    vz, az = np.diff(applied) * fps, np.diff(applied, 2) * fps * fps
    vz_c, az_c = np.diff(dzr) * fps, np.diff(dzr, 2) * fps * fps
    n_az5 = int((np.abs(az) > 5.0).sum())
    n_st0, n_st1 = int(st0.any(1).sum()), int(st1.any(1).sum())
    n_fl0, n_fl1 = int(fl0["mask"].sum()), int(fl1["mask"].sum())
    conf_mean = float(np.mean(A0["ground"]["conf"]))

    gates = [
        _gate("G1_no_penetration", float(hover1.min()) >= -(G1_TOL_M + 1e-9),
              dict(min_clearance_mm=round(float(hover1.min()) * 1000, 4)), dict(min_clearance_mm=-G1_TOL_M * 1000)),
        _gate("G2_support_not_hovering", (np.nanpercentile(sup1, 50) <= G2_P50_M + 1e-9) and (np.nanpercentile(sup1, 95) <= G2_P95_M + 1e-9),
              dict(support_hover_mm=_pct(sup1)), dict(p50_mm=G2_P50_M * 1000, p95_mm=G2_P95_M * 1000)),
        _gate("G3_contact_structure_kept", (abs(n_st1 - n_st0) <= G3_MAX_STANCE_CHANGE * max(n_st0, 1)) and (n_fl1 == n_fl0),
              dict(stance_frames=[n_st0, n_st1], flight_frames=[n_fl0, n_fl1]), dict(max_stance_change=G3_MAX_STANCE_CHANGE)),
        _gate("G4a_ground_curve_dynamics", (float(np.abs(vz_c).max()) <= G4_VZ_MPS) and (float(np.abs(az_c).max()) <= G4A_AZ_MPS2),
              dict(max_vz_mps=round(float(np.abs(vz_c).max()), 4), max_az_mps2=round(float(np.abs(az_c).max()), 4)),
              dict(max_vz_mps=G4_VZ_MPS, max_az_mps2=G4A_AZ_MPS2)),
        _gate("G4b_total_correction_dynamics", (float(np.abs(vz).max()) <= G4_VZ_MPS) and (float(np.abs(az).max()) <= G4B_AZ_MPS2)
              and (n_az5 <= G4B_FRAC_ABOVE_5 * max(len(az), 1)),
              dict(max_vz_mps=round(float(np.abs(vz).max()), 4), max_az_mps2=round(float(np.abs(az).max()), 4),
                   frames_az_gt5=n_az5, max_lift_mm=round(float(max_lift), 4)),
              dict(max_vz_mps=G4_VZ_MPS, max_az_mps2=G4B_AZ_MPS2, max_frac_frames_az_gt5=G4B_FRAC_ABOVE_5)),
        _gate("G7_ground_confidence", bool(gi.get("rate_ok", False)) and conf_mean >= G7_CONF,
              dict(rate_ok=bool(gi.get("rate_ok", False)), conf_mean=round(conf_mean, 4)), dict(conf_mean=G7_CONF)),
    ]

    metrics = dict(
        frames=T, fps=fps, seconds=round(T / fps, 3),
        ground_range_mm=[round(float(g.min()) * 1000, 3), round(float(g.max()) * 1000, 3)],
        ground_rate_max_mps=round(float(np.abs(np.diff(g)).max() * fps), 4),
        static_frames=int(A0["ground"]["static"].sum()),
        ground_info={k: (round(v, 5) if isinstance(v, float) else v) for k, v in gi.items() if k != "method"},
        ground_method=gi.get("method"),
        dz_mm=_pct(applied), max_lift_mm=round(float(max_lift), 4),   # GR.lift already returns mm
        injected_vz_mps=dict(p95=round(float(np.percentile(np.abs(vz), 95)), 4), max=round(float(np.abs(vz).max()), 4)),
        injected_az_mps2=dict(p95=round(float(np.percentile(np.abs(az), 95)), 4), max=round(float(np.abs(az).max()), 4)),
        curve_vz_mps_max=round(float(np.abs(vz_c).max()), 4), curve_az_mps2_max=round(float(np.abs(az_c).max()), 4),
        hover_before_mm=_pct(hover0), hover_after_mm=_pct(hover1),
        support_hover_before_mm=_pct(sup0), support_hover_after_mm=_pct(sup1),
        frames_below_0mm_after=int((hover1 < 0).sum()), frames_below_5mm_after=int((hover1 < 0.005).sum()),
        stance_frames=[n_st0, n_st1], flight_frames=[n_fl0, n_fl1],
        stance_frac_before=[round(float(v), 4) for v in st0.mean(0)], stance_frac_after=[round(float(v), 4) for v in st1.mean(0)],
        no_stance_frac_before=round(float((~st0.any(1)).mean()), 4),
        flight_candidates=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in c.items()} for c in fl0["candidates"]],
        protected_windows=wins,
        root_z_before_mm=_pct(M["root_p"][:, 2]), root_z_after_mm=_pct(root2[:, 2]),
    )
    result = dict(version=VERSION, gates_version=GATES_VERSION, source=str(src), source_sha256=src_sha_before, mode=mode,
                  params=p.as_dict(), gates=gates, metrics=metrics, ok=all(x["ok"] for x in gates), paths={})
    if not result["ok"]:
        log(f"[groundcal] {src.name}: QA FAILED ({', '.join(x['name'] for x in gates if not x['ok'])}) - no file written")
        return result

    # ---- write (temp names), then verify the file-level gates on the written data, then move into place
    info_out = dict(version=VERSION, gates_version=GATES_VERSION, mode=mode, source=str(src), source_sha256=src_sha_before,
                    ground_range_mm=metrics["ground_range_mm"], max_lift_mm=metrics["max_lift_mm"],
                    note="rigid vertical translation only: every field except body_pos_w/body_lin_vel_w z is bit-identical to the source")
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.stem + ".tmp.npz")
    _write_shifted(src, tmp, applied, fps, info_out)
    z, zs = dict(np.load(tmp, allow_pickle=True)), dict(np.load(src, allow_pickle=True))
    unchanged = {k: bool(np.array_equal(z[k], zs[k])) for k in zs if k not in ("body_pos_w", "body_lin_vel_w")}
    xy_same = bool(np.array_equal(z["body_pos_w"][:, :, :2], zs["body_pos_w"][:, :, :2])
                   and np.array_equal(z["body_lin_vel_w"][:, :, :2], zs["body_lin_vel_w"][:, :, :2]))
    dz_err = float(np.abs((z["body_pos_w"][:, :, 2].astype(np.float64) - zs["body_pos_w"][:, :, 2].astype(np.float64)) - applied[:, None]).max())
    dvz_err = float(np.abs((z["body_lin_vel_w"][:, :, 2].astype(np.float64) - zs["body_lin_vel_w"][:, :, 2].astype(np.float64))
                           - np.gradient(applied, 1.0 / fps)[:, None]).max())
    g5 = bool(all(unchanged.values()) and xy_same and dz_err <= TOL_INV and dvz_err <= 1e-4 and "groundcal_info" in z)
    gates.append(_gate("G5_invariants", g5,
                       dict(bit_identical_fields=sorted(k for k, v in unchanged.items() if v),
                            changed_fields=sorted(k for k, v in unchanged.items() if not v),
                            body_xy_bit_identical=xy_same, applied_z_max_abs_err_m=dz_err, applied_vz_max_abs_err_mps=dvz_err),
                       dict(required="only body z / body z-velocity change, by exactly the applied correction")))
    paths = dict(npz=str(dst))
    if dst_padded is not None:
        dst_padded = Path(dst_padded)
        dst_padded.parent.mkdir(parents=True, exist_ok=True)
        tmpp = dst_padded.with_name(dst_padded.stem + ".tmp.npz")
        make_padded(str(tmp), str(tmpp))
        zp = dict(np.load(tmpp, allow_pickle=True))
        n = zp["joint_pos"].shape[0] - z["joint_pos"].shape[0]
        pad_ok = (n == 2 * PAD
                  and all(np.array_equal(zp[k][PAD:-PAD], z[k]) for k in ("joint_pos", "body_pos_w", "body_quat_w"))
                  and all(np.array_equal(zp[k][:PAD], np.repeat(z[k][:1], PAD, 0)) and np.array_equal(zp[k][-PAD:], np.repeat(z[k][-1:], PAD, 0))
                          for k in ("joint_pos", "body_pos_w", "body_quat_w"))
                  and all(float(np.abs(zp[k][:PAD]).max()) == 0.0 and float(np.abs(zp[k][-PAD:]).max()) == 0.0
                          for k in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")))
        gates.append(_gate("G5b_padding_convention", bool(pad_ok), dict(pad_frames=n // 2, frames=zp["joint_pos"].shape[0]),
                           dict(required=f"{PAD} head + {PAD} tail duplicates, zero velocities")))
        paths.update(padded_npz=str(dst_padded), padded_dir=str(dst_padded.parent))
    gates.append(_gate("G6_derived_only", sha256(src) == src_sha_before, dict(source_sha256=sha256(src)), dict(required="source unchanged")))
    ok = all(x["ok"] for x in gates)
    if ok:
        tmp.replace(dst)
        if dst_padded is not None:
            tmpp.replace(dst_padded)
    else:
        tmp.unlink(missing_ok=True)
        (dst_padded.with_name(dst_padded.stem + ".tmp.npz") if dst_padded is not None else Path("/nonexistent")).unlink(missing_ok=True)
        paths = {}
    result.update(gates=gates, ok=ok, paths=paths)
    result["metrics"]["seconds_elapsed"] = round(time.time() - t0, 1)
    (dst.parent / "GROUNDCAL.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    if not ok:
        log(f"[groundcal] {src.name}: QA FAILED after write ({', '.join(x['name'] for x in gates if not x['ok'])}) - nothing installed")
    return result


def run(dance: str, clip: str | None = None, tag: str = "gcal", force: bool = False, mode: str = "curve", p=None, log=print) -> dict:
    """Calibrate `results/<dance>/motions/<clip>/<clip>.npz` (default clip = dance name) into new derived directories."""
    d = RESULTS / dance / "motions"
    clip = clip or dance
    src = d / clip / f"{clip}.npz"
    if not src.exists():
        raise SystemExit(f"[groundcal] source clip not found: {src}")
    dst = d / f"{clip}_{tag}" / f"{clip}_{tag}.npz"
    dst_padded = d / f"{clip}_{tag}_padded" / f"{clip}_{tag}_padded.npz"
    if (dst.exists() or dst_padded.exists()) and not force:
        raise SystemExit(f"[groundcal] {dst} already exists (derived data is never overwritten without --force)")
    res = calibrate(src, dst, dst_padded, p=p, mode=mode, log=log)
    if res["ok"]:
        m = res["metrics"]
        log(f"[groundcal] {clip}: ground {m['ground_range_mm']} mm, lift {m['max_lift_mm']} mm, support hover p50 "
            f"{m['support_hover_after_mm'].get('p50')} mm (was {m['support_hover_before_mm'].get('p50')}), "
            f"stance {m['stance_frames'][0]}->{m['stance_frames'][1]}, flight {m['flight_frames'][0]}->{m['flight_frames'][1]}")
        log(f"[groundcal] wrote {res['paths'].get('npz')}\n            {res['paths'].get('padded_npz')}")
    return res

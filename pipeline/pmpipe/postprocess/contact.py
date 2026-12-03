"""postprocess.contact - contact phases (support / swing / uncertain / FLIGHT), protected airborne windows and before/after phase agreement.  Wraps contact_refine (nothing re-implemented).

FLIGHT is exactly contact_refine's validated flight (both feet airborne AND the CoM obeys a ballistic parabola: az in [-13.5,-3.5] m/s^2, fit RMS <= 12 mm, <= 1.2 s).  Stock validation is strict:
a real, retargeted jump whose CoM fit includes take-off / landing push-off (kun, dance frames 971-1003) is rejected as `false flight` (fit RMS 20 mm).  We do NOT loosen the validator; instead
every candidate that is ballistic-LIKE (az in range, apex rise >= 100 mm, no stance foot, duration ok) but fails the RMS test becomes an `AIRBORNE (unvalidated, protected)` window: it is never labelled
FLIGHT, but no post-processing step may reshape it (root / joint corrections inside it are replaced by a rigid, linearly interpolated shift).
"""
from __future__ import annotations

import numpy as np

from ..contact_refine import geometry as Gm, pipeline as PL
from ..contact_refine.config import Params

APEX_MIN_MM = 100.0
PHASE_NAMES = {0: "swing", 1: "support", 2: "uncertain", 3: "FLIGHT"}


def analyze(M: dict, p: Params | None = None, root_p=None, q=None, jv=None, g=None, log=lambda *a: None) -> dict:
    """contact identification of a motion dict (or of explicit root_p/q/jv); g=None -> own ground calibration (fair for any profile)."""
    p = p or Params()
    return PL.analyze_arrays(M["root_p"] if root_p is None else root_p, M["root_q"], M["q"] if q is None else q, M["jv"] if jv is None else jv, M["fps"], p, g=g, log=log)


def windows(A: dict, p: Params | None = None) -> list[dict]:
    """flight / airborne windows of an analysis: dict(start, end, kind='flight'|'airborne', apex_rise_mm, fit_az, fit_rms_mm)."""
    p = p or Params(); out = []
    for c in A["ident"]["flight"]["candidates"]:
        if c["true_flight"]:
            kind = "flight"
        elif p.flight_az_range[0] <= c["fit_az"] <= p.flight_az_range[1] and c["apex_rise_mm"] >= APEX_MIN_MM and c["duration_s"] <= p.flight_max_s:
            kind = "airborne"
        else:
            continue
        out.append(dict(start=int(c["start"]), end=int(c["end"]), kind=kind, apex_rise_mm=float(c["apex_rise_mm"]), fit_az=float(c["fit_az"]), fit_rms_mm=float(c["fit_rms_mm"])))
    return out


def phase_array(A: dict, wins: list[dict]) -> np.ndarray:
    """(T,2) int: 0 swing, 1 support, 2 uncertain, 3 validated FLIGHT (both feet)."""
    ph = A["ident"]["state"].astype(int).copy()
    for w in wins:
        if w["kind"] == "flight":
            ph[w["start"]:w["end"]] = 3
    return ph


def summary(A: dict, wins: list[dict], fps: float) -> dict:
    st, state = A["ident"]["stance"], A["ident"]["state"]; T = len(st)
    return dict(frames=T, support_frac=[float(st[:, f].mean()) for f in (0, 1)], swing_frac=[float((state[:, f] == 0).mean()) for f in (0, 1)], uncertain_frac=[float((state[:, f] == 2).mean()) for f in (0, 1)],
                double_support=float(st.all(1).mean()), single_support=float((st.sum(1) == 1).mean()), no_support=float((~st.any(1)).mean()), inferred_support_frac=float(A["ident"]["inferred"].any(1).mean()),
                flight_frames=int(A["ident"]["flight"]["mask"].sum()), windows=wins, false_flight_candidates=int(sum(1 for c in A["ident"]["flight"]["candidates"] if not c["true_flight"])),
                ground_range_mm=A["ground"]["info"].get("range_mm"))


def _edges(mask):
    d = np.diff(np.r_[False, mask, False].astype(int))
    return np.where(d == 1)[0], np.where(d == -1)[0]  # touch-down frames, lift-off frames


def agreement(A0: dict, A1: dict, w0: list[dict], w1: list[dict], max_match: int = 10) -> dict:
    """phase agreement between the identification of the ORIGINAL and of the processed motion (both with their own ground calibration)."""
    s0, s1 = A0["ident"]["stance"], A1["ident"]["stance"]; c0, c1 = A0["ident"]["state"], A1["ident"]["state"]
    shifts, unmatched, n0, n1, un0, un1 = [], 0, 0, 0, 0, 0; big = []
    for f in (0, 1):
        for e0, e1 in zip(_edges(s0[:, f]), _edges(s1[:, f])):  # touch-down edges, then lift-off edges
            n0 += len(e0); n1 += len(e1); used = set()
            for i, x in enumerate(e0):  # mutual-nearest pairing: an edge that has no partner is a run that appeared / vanished (threshold flicker), not a timing shift
                if len(e1) == 0:
                    continue
                j = int(np.argmin(np.abs(e1 - x)))
                if abs(int(e1[j] - x)) <= max_match and int(np.argmin(np.abs(e0 - e1[j]))) == i and j not in used:
                    shifts.append(int(e1[j] - x)); used.add(j)
                    if abs(int(e1[j] - x)) > 2:
                        big.append(dict(foot=f, frame=int(x), shift=int(e1[j] - x)))
            unmatched += (len(e0) - len(used)) + (len(e1) - len(used)); un0 += len(e0) - len(used); un1 += len(e1) - len(used)
    sh = np.abs(np.array(shifts)) if shifts else np.zeros(1)
    key = lambda w: [(x["start"], x["end"], x["kind"]) for x in w]
    wm = []
    for a in w0:
        b = min(w1, key=lambda x: abs(x["start"] - a["start"]), default=None)
        wm.append(dict(start=a["start"], end=a["end"], kind=a["kind"], matched=bool(b is not None and abs(b["start"] - a["start"]) <= 2 and abs(b["end"] - a["end"]) <= 2),
                       start_shift=None if b is None else int(b["start"] - a["start"]), end_shift=None if b is None else int(b["end"] - a["end"]), kind_after=None if b is None else b["kind"]))
    rec = [float((s1[:, f] & s0[:, f]).sum() / max(s0[:, f].sum(), 1)) for f in (0, 1)]; prec = [float((s1[:, f] & s0[:, f]).sum() / max(s1[:, f].sum(), 1)) for f in (0, 1)]
    return dict(support_frame_agreement=[float((s0[:, f] == s1[:, f]).mean()) for f in (0, 1)], support_recall=rec, support_precision=prec, edges_unpaired_before=int(un0), edges_unpaired_after=int(un1), state_frame_agreement=[float((c0[:, f] == c1[:, f]).mean()) for f in (0, 1)],
                edges_before=int(n0), edges_after=int(n1), edges_unmatched=int(unmatched), edge_shift_frames=dict(median_abs=float(np.median(sh)), p95_abs=float(np.percentile(sh, 95)), max_abs=int(sh.max())),
                flight_frames=[int(A0["ident"]["flight"]["mask"].sum()), int(A1["ident"]["flight"]["mask"].sum())], windows_before=key(w0), windows_after=key(w1), windows_matched=wm,
                windows_all_matched=bool(all(x["matched"] for x in wm)), shifted_edges=big)


def sidecar(padded_npz, unpadded_npz, label_set, out_dir, p=None, log=lambda *a: None):
    """trainable contact labels next to the REPORT (never inside the motion directory: a second *.npz there would break `motion_dir` resolution)."""
    from ..contact_refine import labels
    return labels.write_sidecar(padded_npz, unpadded_npz, label_set, out_dir, p, force=True, log=log)

"""refprep.ground - ground calibration -> root Z only.

The converter (`prepare`) aligns the WHOLE clip to the single lowest foot sample, so a static stance floats 20-30 mm and the floor drifts with the video root height.
Calibration here uses RELIABLE evidence only (contact_refine.ground: asymmetric-least-squares LOWER ENVELOPE of the lowest-foot height with heavy weight on static-stance frames,
zero weight in validated flights, curvature + drift-rate limits) - never the global minimum.  Because the envelope is a lower bound that ignores samples above it, SWING feet
(high above the floor) never pull the root down; the final no-penetration lift (`lift`) guarantees no sole sample is left below -0.5 mm.
  mode 'curve'  : root Z -= g(t)                      (time-varying floor)
  mode 'static' : root Z -= median(g over static frames)  (one constant; the simplest, keeps the root height profile of the video)
Only the root Z changes (joints, orientation, XY untouched).
"""
from __future__ import annotations

import numpy as np

from ..contact_refine import pipeline as PL
from ..contact_refine.config import Params


def calibrate(M: dict, mode: str = "curve", p: Params | None = None) -> tuple[np.ndarray, dict]:
    p = p or Params()
    A = PL.analyze_arrays(M["root_p"], M["root_q"], M["q"], M["jv"], M["fps"], p, log=lambda *a: None)
    g = A["g"].copy(); stat = A["ground"]["static"]
    if mode == "static":
        g0 = float(np.median(g[stat])) if stat.any() else float(np.median(g[:25])); g = np.full_like(g, g0)
    elif mode != "curve":
        raise ValueError(mode)
    info = dict(mode=mode, ground_range_mm=[float(g.min() * 1000), float(g.max() * 1000)], static_frames=int(stat.sum()), method=A["ground"]["info"].get("method"),
                curve_info={k: v for k, v in A["ground"]["info"].items() if k != "method"})
    return -g, info


def apply(M: dict, mode="curve", p: Params | None = None):
    dz, info = calibrate(M, mode, p)
    root = M["root_p"].copy(); root[:, 2] += dz
    return root, info


def lift(root_p, root_q, q, fps, p: Params | None = None):
    """hard no-penetration guarantee (smooth, never smaller than needed); returns (root, max_lift_mm)."""
    p = p or Params(); out = PL.lift_to_floor(np.asarray(root_p, float), root_q, q, p, fps)
    return out, float(np.abs(out[:, 2] - root_p[:, 2]).max() * 1000)

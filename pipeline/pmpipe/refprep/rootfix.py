"""refprep.rootfix - root-translation / foot-contact consistency (reuses repair.py and contact_refine; nothing re-implemented).

Modes
  xy      : root XY from the planted-foot reconstruction of contact_refine stage 1 (linear LS, root-only); root Z unchanged           (the "only fix XY drift" degradation)
  xyz     : root XYZ of contact_refine stage 1 (+ its no-penetration lift)                                                                        (joints / orientation untouched)
  repair  : V1.2 `repair.reconstruct` (contact-weighted, root XYZ only)                                                                           (joints / orientation untouched)
  pin-ik  : EXPLORATORY - root stays (almost) where the video put it (w_d0 large) and the planted feet are made consistent by leg IK (contact_refine solver, leg joints
            bounded to 10 deg, ankle 6 deg).  CHANGES LEG JOINTS (outside the "root only" mandate); reported separately.
Honest limitation (measured on shuo_ai_ni): a root-only reconstruction makes the reference root TRAVEL ~1.2 m because that is what the joint motion implies for planted
feet; it makes root and feet mutually consistent, but it cannot stop a policy that reproduces those joints from drifting.
"""
from __future__ import annotations

import numpy as np

from ..contact_refine import export, pipeline as PL
from ..contact_refine.config import Params

MODES = ("none", "xy", "xyz", "repair", "pin-ik")


def pin_ik_params() -> Params:
    return Params(ik=True, w_d0=30.0, leg_bound_deg=10.0, ankle_bound_deg=6.0, w_u0_stance=0.05, w_d2=30.0)


def fix(M: dict, mode: str, log=lambda *a: None):
    """-> (root_p, q, info).  M: loaded motion (common.load) carrying the CURRENT joints / root."""
    if mode == "none":
        return M["root_p"], M["q"], dict(mode=mode)
    if mode in ("xy", "xyz"):
        p = Params(ik=False); R = PL.refine(M, p, log=log)
        if mode == "xy":
            root = M["root_p"] + R["s1"]["d"] * np.array([1.0, 1.0, 0.0])
        else:
            root = R["root_p"]
        return root, M["q"], dict(mode=mode, params=p.as_dict(), seconds=R["seconds"], ground_range_mm=R["A0"]["ground"]["info"]["range_mm"])
    if mode == "repair":
        from .. import repair as RP
        z = dict(M["z"]); z.update(export.recompute_states(M["root_p"], M["root_q"], M["q"], M["fps"]))
        R = RP.reconstruct(z); return R["new_root"], M["q"], dict(mode=mode, params=R["params"], gap_frac=R["gap_frac"])
    if mode == "pin-ik":
        p = pin_ik_params(); R = PL.refine(M, p, log=log)
        return R["root_p"], R["q"], dict(mode=mode, params=p.as_dict(), seconds=R["seconds"], EXPLORATORY="changes leg joints")
    raise ValueError(mode)

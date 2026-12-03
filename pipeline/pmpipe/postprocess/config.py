"""postprocess.config - the step catalogue, the named profiles and the VALIDATION REGISTRY (what the repo history has / has not validated).

Rule (V2.4): post-processing is OFF unless asked for explicitly.  A step may enter a profile labelled "validated" only if the repo history validated it; everything else is EXPERIMENTAL
and says so in the log, the JSON, the Markdown report, the npz `postprocess_info`, the run metadata and (always, for a trained run) `package.grade_package`.
Evidence used (see README "动作后处理"): V1.9 B1 (shuo_ai_ni): ankle soft limit + velocity limit are the only refprep pieces with a positive closed-loop signal (ankle margin) and no regression;
ground calibration / root-only fixes make the reference self-consistent but do NOT stop drift (root-xyz drift 0.37 -> 1.14 m) and lower the evaluator fidelity against the original reference;
pin-ik changes legs; V1.6 contact_refine QA: PASS on diy / lafanjumps, FAIL blind on ythn / kun.  `smooth` is new in V2.4 (no history).
"""
from __future__ import annotations

from dataclasses import dataclass, field

VERSION = "postprocess v2.10.0"
DEFAULT_PROFILE = "conservative"
AVAILABLE_DANCES = ("kun", "diy", "shuo_ai_ni", "lztq")  # the references available for validation in V2.4

# canonical execution order (the individual flags never change the order)
STEPS = ("smooth", "velocity", "ankle", "selfcol", "contact", "slip", "root", "ground")

STEP_DOC = {
    "smooth": "local smoothing: only isolated spike frames of the upper-body joints are blended towards a median/Gaussian copy (Hann taper); everything else bit-identical",
    "velocity": "joint-velocity limit 0.9x hardware (refprep.velocity: local Gaussian blend, no new violations)",
    "ankle": "ankle-roll soft limit, margin 0.08 rad (refprep.ankle: C1 tanh, slope<=1)",
    "selfcol": "V2.10 self-collision / near-collision reconstruction: G1 capsule distance field + FK, windowed joint-space optimisation (smooth corrections, joint / speed limits, planted feet, CoM) -> clearance >= 10-15 mm on every monitored pair (arm-arm, leg-leg, hand-leg, arm-torso, leg-torso); root untouched",
    "contact": "contact identification (support / swing / FLIGHT; flight only if the CoM is ballistic) + contact label sidecar; does not move anything by itself",
    "slip": "foot-slip optimisation = contact_refine stage 1+2 (planted-foot pins, root XYZ + bounded leg IK, hard lift); judged by the frozen contact_refine QA gate",
    "root": "root-trajectory correction (refprep.rootfix; mode xy|xyz|repair|pin-ik, default xyz = contact_refine stage 1, root only); superseded by `slip` when both are selected",
    "ground": "ground correction (refprep.ground: ALS lower-envelope curve -> root Z only, protected airborne windows get a rigid shift) + final no-penetration lift",
}

# validation registry.  history_closed_loop = dances on which the repo history validated the step (closed loop / frozen QA gate); reference_checked_on = dances on which THIS module's reference-level
# validation (invariants + before/after table, `./pm postprocess <d> --profile conservative`, V2.4 report) was run clean.  A step is "validated" only if BOTH are non-empty and
# reference_checked_on covers every AVAILABLE dance; everything else (and every profile containing it) is EXPERIMENTAL.
VALIDATION = {
    "smooth":   dict(history_closed_loop=(), reference_checked_on=(), evidence="new in V2.4, no history"),
    "velocity": dict(history_closed_loop=("shuo_ai_ni",), reference_checked_on=AVAILABLE_DANCES, evidence="V1.9 B1 shuo_ai_ni: shoulder peak 43.7/49.3 -> 25.3/29.5 rad/s, no new violations, no closed-loop regression"),
    "ankle":    dict(history_closed_loop=("shuo_ai_ni",), reference_checked_on=AVAILABLE_DANCES, evidence="V1.9 B1 shuo_ai_ni: ankle-roll margin 0 -> 0.085; closed-loop margin 0.024 -> 0.065 (significant), MPJPE/survival unchanged"),
    "selfcol":  dict(history_closed_loop=(), reference_checked_on=(), evidence="new in V2.10 (research/v210): reference-level + fixed-policy closed-loop probes only, never trained on"),
    "contact":  dict(history_closed_loop=AVAILABLE_DANCES, reference_checked_on=AVAILABLE_DANCES, evidence="analysis + labels only (moves nothing); heuristic: label trust 21-63 % on shuo_ai_ni"),
    "slip":     dict(history_closed_loop=(), reference_checked_on=("diy",), evidence="V1.6 contact_refine QA gate PASS on diy (23/23), FAIL blind on ythn and kun; never trained on"),
    "root":     dict(history_closed_loop=(), reference_checked_on=(), evidence="V1.9 B1: root-only xy/xyz fixes make the reference self-consistent but do not stop drift (closed-loop drift 0.37 -> 1.14 m, significantly worse)"),
    "ground":   dict(history_closed_loop=(), reference_checked_on=(), evidence="V1.9 B1: reference-level floating 24 -> 1 mm, but closed-loop penetration unchanged and evaluator fidelity vs the original reference lower"),
}

PROFILES = {
    "conservative": dict(steps=("velocity", "ankle"), doc="V1.9 B1 recommendation: ankle-roll soft limit 0.08 + velocity limit 0.9x. Joint-only, monotone, local; no root / contact / ground change"),
    "ground": dict(steps=("velocity", "ankle", "contact", "ground"), doc="conservative + ground calibration (root Z only). EXPERIMENTAL"),
    "contact": dict(steps=("velocity", "ankle", "contact", "slip"), doc="conservative + contact_refine (slip optimisation incl. ground + root + bounded leg IK), QA-gated. EXPERIMENTAL"),
    "full": dict(steps=("smooth", "velocity", "ankle", "contact", "slip"), doc="every step (smooth + conservative + contact_refine). EXPERIMENTAL"),
    "feasible": dict(steps=("velocity", "ankle", "selfcol", "contact"), doc="V2.10: conservative + self-collision-free reconstruction (selfcol); root, contacts and flights untouched. EXPERIMENTAL"),
}


@dataclass
class Plan:
    steps: tuple
    profile: str                       # profile name or "custom"
    ankle_margin: float = 0.08
    ankle_knee: float = 0.10
    vel_ratio: float = 0.9
    root_mode: str = "xyz"
    ground_mode: str = "curve"
    smooth_sigma: float = 2.0          # frames (blend target)
    smooth_k: float = 10.0             # spike threshold = max(k * robust sigma of the median-5 residual, smooth_floor_rad)
    smooth_floor_rad: float = 0.05
    smooth_joints: str = "upper"       # upper = waist/arms/wrists (legs are never smoothed: they carry the contacts)
    selfcol_clearance_mm: float | None = None   # V2.10 selfcol: one target clearance for every pair class (None = defaults arm-arm 15 mm, others 10 mm)
    tag: str = ""
    notes: list = field(default_factory=list)

    @property
    def status(self) -> str:
        return "validated" if not self.experimental_reasons else "experimental"

    @property
    def experimental_reasons(self) -> list:
        why = []
        for s in self.steps:
            v = VALIDATION[s]
            if not (v["history_closed_loop"] and set(AVAILABLE_DANCES) <= set(v["reference_checked_on"])):
                why.append(f"step '{s}' is not validated on all available dances ({v['evidence']})")
        return why

    def as_dict(self) -> dict:
        return dict(steps=list(self.steps), profile=self.profile, status=self.status, experimental_reasons=self.experimental_reasons, ankle_margin=self.ankle_margin, ankle_knee=self.ankle_knee,
                    vel_ratio=self.vel_ratio, root_mode=self.root_mode, ground_mode=self.ground_mode, smooth=dict(sigma=self.smooth_sigma, k=self.smooth_k, floor_rad=self.smooth_floor_rad, joints=self.smooth_joints),
                    selfcol_clearance_mm=self.selfcol_clearance_mm,
                    tag=self.tag, notes=self.notes)


def parse_steps(spec: str) -> tuple:
    """`--pp-steps ankle,velocity,...` -> canonical-ordered tuple; unknown names are an error."""
    want = [s.strip() for s in str(spec).replace(";", ",").split(",") if s.strip()]
    bad = [s for s in want if s not in STEPS]
    if bad:
        raise ValueError(f"unknown post-processing step(s) {bad}; steps: {', '.join(STEPS)}")
    if not want:
        raise ValueError("empty --pp-steps")
    return tuple(s for s in STEPS if s in want)


def resolve(profile: str | None = None, steps: str | None = None, **over) -> Plan:
    """steps (explicit list) wins over profile; profile None + steps None -> DEFAULT_PROFILE (only reached when post-processing was requested)."""
    if steps:
        plan = Plan(steps=parse_steps(steps), profile="custom", **over)
    else:
        name = profile or DEFAULT_PROFILE
        if name not in PROFILES:
            raise ValueError(f"unknown profile '{name}'; profiles: {', '.join(PROFILES)}")
        plan = Plan(steps=tuple(PROFILES[name]["steps"]), profile=name, **over)
    if "slip" in plan.steps and "root" in plan.steps:
        plan.notes.append("both `slip` and `root` selected: `slip` (contact_refine stage 1+2) already optimises the root, `root` is superseded")
    if "slip" in plan.steps and "contact" not in plan.steps:
        plan.steps = tuple(s for s in STEPS if s in set(plan.steps) | {"contact"})
        plan.notes.append("`slip` needs contact identification: `contact` added")
    if not plan.tag:
        plan.tag = default_tag(plan)
    return plan


def default_tag(plan: Plan) -> str:
    base = plan.profile if plan.profile != "custom" else "steps-" + "-".join(plan.steps)  # never collides with a profile name
    if "root" in plan.steps and "slip" not in plan.steps and plan.root_mode != "xyz":
        base += f"-{plan.root_mode}"  # root xy / repair / pin-ik must not collide with root xyz
    if "selfcol" in plan.steps and plan.selfcol_clearance_mm is not None:
        base += f"-c{plan.selfcol_clearance_mm:g}"
    return base


def run_suffix(plan: Plan) -> str:
    """motion directory / run suffix: <dance>_pp<tag>"""
    return f"pp{plan.tag}"


def banner(plan: Plan) -> str:
    if plan.status == "validated":
        return (f"[postprocess] profile '{plan.profile}' ({'+'.join(plan.steps)}): validated at the REFERENCE level only (V1.9 B1, shuo_ai_ni closed-loop; this module's invariants on {', '.join(AVAILABLE_DANCES)}). "
                "No claim that it improves training; a run trained on it is graded EXPERIMENTAL.")
    return (f"[postprocess] EXPERIMENTAL: profile '{plan.profile}' ({'+'.join(plan.steps)}) contains unvalidated step(s): " + "; ".join(plan.experimental_reasons) + ". A run trained on it is graded EXPERIMENTAL.")


# ----------------------------------------------------------------------------------------------------------------------------- CLI glue (shared by `pm postprocess`, `pm run`, partymimic.sh)
def add_flags(p, default_profile_note=True):
    """`--postprocess [PROFILE]` + `--pp-steps a,b,c`: identical on `pm run`, `partymimic.sh run` and (as --profile) `pm postprocess`."""
    p.add_argument("--postprocess", nargs="?", const=DEFAULT_PROFILE, default=None, metavar="PROFILE",
                   help=f"opt-in motion post-processing of the reference before training (default OFF). profile: {' | '.join(PROFILES)} (bare flag = {DEFAULT_PROFILE}); only `conservative` is labelled validated, the rest EXPERIMENTAL; a run trained on it is graded EXPERIMENTAL")
    p.add_argument("--pp-steps", default=None, metavar="LIST", help=f"explicit steps (overrides the profile): comma list of {','.join(STEPS)}")
    p.add_argument("--pp-root-mode", default="xyz", choices=["xy", "xyz", "repair", "pin-ik"], help="mode of the `root` step")
    p.add_argument("--pp-selfcol-clearance", type=float, default=None, metavar="MM", help="V2.10 `selfcol` step: target clearance (mm) for every self-collision pair class (default: arm-arm 15, others 10)")


def plan_from_args(a) -> "Plan | None":
    """None = post-processing not requested (the default)."""
    prof, steps = getattr(a, "postprocess", None), getattr(a, "pp_steps", None)
    if prof is None and not steps:
        return None
    try:
        return resolve(prof, steps, root_mode=getattr(a, "pp_root_mode", "xyz") or "xyz", selfcol_clearance_mm=getattr(a, "pp_selfcol_clearance", None))
    except ValueError as e:
        from ..core import die
        die(str(e))

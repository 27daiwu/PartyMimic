"""postprocess.config - the step catalogue, the named profiles and the VALIDATION REGISTRY (what the repo history has / has not validated).

Rule (V2.4): post-processing is OFF unless asked for explicitly.  A step may enter a profile labelled "validated" only if the repo history validated it; everything else is EXPERIMENTAL
and says so in the log, the JSON, the Markdown report, the npz `postprocess_info`, the run metadata and (always, for a trained run) `package.grade_package`.
Evidence used (see README "动作后处理"): V1.9 B1 (shuo_ai_ni): ankle soft limit + velocity limit are the only refprep pieces with a positive closed-loop signal (ankle margin) and no regression;
ground calibration / root-only fixes make the reference self-consistent but do NOT stop drift (root-xyz drift 0.37 -> 1.14 m) and lower the evaluator fidelity against the original reference;
pin-ik changes legs; V1.6 contact_refine QA: PASS on diy / lafanjumps, FAIL blind on ythn / kun.  `smooth` is new in V2.4 (no history).
"""
from __future__ import annotations

from dataclasses import dataclass, field

VERSION = "postprocess v2.11.0"
DEFAULT_PROFILE = "conservative"
AVAILABLE_DANCES = ("kun", "diy", "shuo_ai_ni", "lztq")  # the references available for validation in V2.4

# canonical execution order (the individual flags never change the order)
STEPS = ("rootdyn", "smooth", "mapcheck", "velocity", "ankle", "selfcol", "balance", "dynfeas", "contactret", "contact", "slip", "root", "ground")

STEP_DOC = {
    "rootdyn": "V2.10 root plausibility: isolated pose glitches (incl. first / last frames) -> interpolation / hold; short root teleports -> interpolation; a lead / tail tracking-failure segment (dense teleports / abnormal pelvis height reaching the clip boundary) -> CROP (the only step that changes the frame count; reported)",
    "smooth": "local smoothing: only isolated spike frames of the upper-body joints are blended towards a median/Gaussian copy (Hann taper); everything else bit-identical",
    "velocity": "joint-velocity limit 0.9x hardware (refprep.velocity: local Gaussian blend, no new violations)",
    "ankle": "ankle-roll soft limit, margin 0.08 rad (refprep.ankle: C1 tanh, slope<=1)",
    "selfcol": "V2.10 self-collision / near-collision reconstruction: G1 capsule distance field + FK, windowed joint-space optimisation (smooth corrections, joint / speed limits, planted feet, CoM) -> clearance >= 30 mm (adaptive up to 45 mm for fast approaches; 45 mm in feasible_safe; verified with tol 0.5 mm, hard floor 10 mm) on every monitored pair (arm-arm, leg-leg, hand-leg, arm-torso, leg-torso); root untouched",
    "balance": "V2.10 CoM / support consistency: where the cart-table ZMP leaves the supporting feet's hull, joint + root-XY optimisation (planted feet -> leg IK, smooth root shift, ~rigid in airborne frames) moves it inside (margin 10 mm); self-collision targets kept; root height / orientation untouched",
    "mapcheck": "V2.11 joint-mapping anomaly detection + repair: elbows folded beyond straight (compressed), shoulders wound to a limit, temporal jumps, and - with the video SMPL-X track next to the source - left/right swap, front/back flip, feet pointing backwards, arm windows whose upper arm / forearm direction disagrees with the human's (two-point IK of the arm towards the scaled human elbow / wrist), reach excess; every frame outside the windows unchanged, report lists every flag",
    "contactret": "V2.12 CONTACT-CONSISTENT retarget: contact phases per foot (FLAT / TOE / SWING / FLIGHT) from the video SMPL-X track (fallback: the reference FK), stance feet pinned at touchdown with the sole on the floor (toe stands pivot about the toe points), swing feet follow the human's scaled ankle path, pelvis where the human's feet are (root_mode feet: the SMPL-X world-root glide is removed; reference: keep the reference root path), yaw from the reference; legs + pelvis height re-solved per stance phase (L-BFGS, joint limits, 0.9x speed, self-collision 12 mm, floor), flight windows untouched",
    "dynfeas": "V2.11 dynamics-FEASIBLE reconstruction of the airborne / high-tilt windows (purposeful fidelity loss, frame count kept): ground = no airborne phase (stance-height pelvis, pre-window support foot planted and pivoting, other leg scaled towards its stance pose) | lowjump = ballistic hop with CoM take-off <= vz cap, early landing + hold; tilt cap (root rotated upright, legs follow), optional yaw-rate cap (rest of the clip rotated about the pivot); joint limits / 0.9x speed (never worse than source) / floor / self-collision (10 mm floor, 30 mm targets with selfcol) kept",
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
    "rootdyn":  dict(history_closed_loop=(), reference_checked_on=(), evidence="new in V2.10: repairs retargeting / tracking defects (shuo_ai_ni_full frame-0 tilt + 63 s tracking-failure tail; diy_full frame-0 joint jump)"),
    "balance":  dict(history_closed_loop=(), reference_checked_on=(), evidence="new in V2.10: reference-level (ZMP inside support) only"),
    "contactret": dict(history_closed_loop=(), reference_checked_on=("tym_1", "ssb", "kun_v2", "tyt"), evidence="new in V2.12: reference-level checks on tym_1 / ssb / kun_v2 / tyt (slip 0.66->0.07, 0.19->0.05, 0.75->0.18, 0.67->0.37 m/s; soles on the floor; no closed-loop history yet)"),
    "dynfeas":  dict(history_closed_loop=(), reference_checked_on=(), evidence="new in V2.11: changes flight geometry, root orientation and contacts ON PURPOSE (KUN / TYT jump windows); closed-loop value is measured per dance in research/v211"),
    "mapcheck": dict(history_closed_loop=(), reference_checked_on=(), evidence="new in V2.11: joint-mapping checks against the video SMPL-X track (KUN / TYT / tym_1 / shuo_ai_ni_full reference-level only); the IK repair of arm windows is EXPERIMENTAL"),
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
    "feasible": dict(steps=("rootdyn", "velocity", "ankle", "selfcol", "contact"), doc="V2.10: conservative + self-collision-free reconstruction (selfcol, 30 mm adaptive clearance); root, contacts and flights untouched. EXPERIMENTAL"),
    "feasible_dyn": dict(steps=("rootdyn", "velocity", "ankle", "selfcol", "balance", "contact"), doc="V2.10 `feasible` + balance (ZMP / CoM inside the foot support via root-XY shift and leg IK). EXPERIMENTAL"),
    "feasible_safe": dict(steps=("rootdyn", "velocity", "ankle", "selfcol", "contact"), selfcol_clearance_mm=45.0, doc="V2.10 high-safety variant of `feasible`: 45 mm clearance on every pair class. EXPERIMENTAL"),
    "refined": dict(steps=("rootdyn", "mapcheck", "velocity", "ankle", "selfcol", "contact"), doc="V2.11: feasible + joint-mapping anomaly repair (mapcheck: backfold / limit / temporal checks, SMPL-X consistency, arm-window IK). EXPERIMENTAL"),
    "refined_dyn": dict(steps=("rootdyn", "mapcheck", "velocity", "ankle", "selfcol", "dynfeas", "contact"), doc="V2.11: dynfeas (ground) + mapcheck joint-mapping repair. EXPERIMENTAL"),
    "dynfeas": dict(steps=("rootdyn", "velocity", "ankle", "selfcol", "dynfeas", "contact"), doc="V2.11 `feasible` + dynamics-feasible jumps: airborne / high-tilt windows rewritten in ground mode (no flight, tilt <= 30 deg, swing leg at 50 %), support foot planted. EXPERIMENTAL"),
    "contactret": dict(steps=("rootdyn", "mapcheck", "velocity", "ankle", "selfcol", "dynfeas", "contactret", "contact"), doc="V2.12: feasible + dynfeas (ground) + contact-consistent retarget (feet planted, soles on the floor, steps from the video track, pelvis where the feet are). EXPERIMENTAL"),
    "dynfeas_jump": dict(steps=("rootdyn", "velocity", "ankle", "selfcol", "dynfeas", "contact"), dyn_mode="lowjump", doc="V2.11 `feasible` + dynamics-feasible jumps: ballistic hop with CoM take-off <= 1.3 m/s, early landing, tilt <= 30 deg. EXPERIMENTAL"),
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
    smooth_waist_sigma: float = 0.0    # V2.12 (frames at 50 Hz; 0 = off): Gaussian low-pass of the reference waist yaw/roll/pitch + shoulder pitch before the velocity step
                                       # (shuo_ai_ni_full: a +-0.45 rad waist-roll twist at 3-4 Hz / 6.7 rad/s made the real robot wobble at ~5 s; sigma 4 -> 3.2 rad/s, RMS change 0.03 rad)
    selfcol_clearance_mm: float | None = None   # V2.10 selfcol: one base target clearance for every pair class (None = profile value or the 30 mm default)
    selfcol_adaptive: bool = True               # V2.10 selfcol: per-frame / per-pair target raised for fast approaches (cap 45 mm), relaxed where unreachable (floor 10 mm)
    # ---- V2.11 mapcheck (step `mapcheck`)
    map_repair: bool = True                   # repair (IK windows + backfold compression); False = detection / report only
    map_dir_cos: float = 0.6                  # arm window: direction agreement with the human below this
    # ---- V2.11 dynfeas (step `dynfeas`)
    dyn_mode: str = "ground"                    # ground | lowjump
    dyn_vz: float = 1.3                         # m/s, lowjump: CoM take-off vertical speed cap
    dyn_tilt: float = 30.0                      # deg, pelvis tilt cap
    dyn_swing: float = 0.5                      # ground: swing-leg excursion towards its stance pose
    dyn_yaw: float = 0.0                        # rad/s, pelvis yaw-rate cap (0 = off)
    # ---- V2.12 contactret (step `contactret`)
    cr_mode: str = "feet"                       # feet: pelvis where the human's feet are (glide removed) | reference: keep the reference root path
    cr_reach: float = 0.26                      # m, ankle targets clipped to this horizontal distance from the pelvis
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
                    selfcol_clearance_mm=self.selfcol_clearance_mm, selfcol_adaptive=self.selfcol_adaptive,
                    contactret=dict(mode=self.cr_mode, reach_m=self.cr_reach), smooth_waist_sigma=self.smooth_waist_sigma, dyn=dict(mode=self.dyn_mode, vz=self.dyn_vz, tilt_deg=self.dyn_tilt, swing=self.dyn_swing, yaw_rate_cap=self.dyn_yaw), mapcheck=dict(repair=self.map_repair, dir_cos_min=self.map_dir_cos),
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
        prof = PROFILES[name]
        if prof.get("selfcol_clearance_mm") is not None and over.get("selfcol_clearance_mm") is None:
            over = dict(over, selfcol_clearance_mm=prof["selfcol_clearance_mm"])
        for k in ("dyn_mode",):
            if prof.get(k) is not None and over.get(k) is None:
                over = {**over, k: prof[k]}
        plan = Plan(steps=tuple(prof["steps"]), profile=name, **over)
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
    if "selfcol" in plan.steps and plan.selfcol_clearance_mm is not None and plan.selfcol_clearance_mm != PROFILES.get(plan.profile, {}).get("selfcol_clearance_mm"):
        base += f"-c{plan.selfcol_clearance_mm:g}"
    if "selfcol" in plan.steps and not plan.selfcol_adaptive:
        base += "-fixed"
    if "contactret" in plan.steps and plan.cr_mode != "feet":
        base += "-crref"
    if plan.smooth_waist_sigma > 0:
        base += f"-sw{plan.smooth_waist_sigma:g}"
    if "dynfeas" in plan.steps:   # V2.11: non-default dynfeas parameters get their own tag (profile `dynfeas` with --pp-dyn-* overrides must not collide with the default output)
        if plan.profile == "custom":
            base += f"-{plan.dyn_mode}"
        if plan.dyn_vz != 1.3:
            base += f"-vz{plan.dyn_vz:g}"
        if plan.dyn_swing != 0.5:
            base += f"-s{plan.dyn_swing:g}"
        if plan.dyn_tilt != 30.0:
            base += f"-t{plan.dyn_tilt:g}"
        if plan.dyn_yaw:
            base += f"-y{plan.dyn_yaw:g}"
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
    p.add_argument("--pp-selfcol-clearance", type=float, default=None, metavar="MM", help="V2.10 `selfcol` step: base target clearance (mm) for every self-collision pair class (default 30; profile feasible_safe 45)")
    p.add_argument("--pp-selfcol-fixed", action="store_true", help="V2.10 `selfcol`: constant target (no speed-adaptive raise up to 45 mm)")
    p.add_argument("--pp-map-detect-only", action="store_true", help="V2.11 `mapcheck`: detection / report only, no repair")
    p.add_argument("--pp-map-dir-cos", type=float, default=None, metavar="COS", help="V2.11 `mapcheck`: arm-window threshold on the direction agreement with the human (default 0.6)")
    p.add_argument("--pp-dyn-mode", default=None, choices=["ground", "lowjump"], help="V2.11 `dynfeas`: ground (no flight) | lowjump (ballistic hop with early landing)")
    p.add_argument("--pp-dyn-vz", type=float, default=None, metavar="M/S", help="V2.11 `dynfeas` lowjump: CoM take-off vertical speed cap (default 1.3)")
    p.add_argument("--pp-dyn-tilt", type=float, default=None, metavar="DEG", help="V2.11 `dynfeas`: pelvis tilt cap (default 30)")
    p.add_argument("--pp-dyn-swing", type=float, default=None, metavar="A", help="V2.11 `dynfeas` ground: swing-leg excursion towards its stance pose (default 0.5)")
    p.add_argument("--pp-dyn-yaw", type=float, default=None, metavar="RAD/S", help="V2.11 `dynfeas`: pelvis yaw-rate cap, 0 = off (default 0)")
    p.add_argument("--pp-smooth-waist", type=float, default=None, metavar="SIGMA", help="V2.12: Gaussian low-pass (frames) of the reference waist yaw/roll/pitch + shoulder pitch before the velocity step (shuo_ai_ni_full 5 s wobble; 0 = off)")
    p.add_argument("--pp-cr-mode", default=None, choices=["feet", "reference"], help="V2.12 `contactret`: feet = pelvis where the human's feet are (SMPL-X world-root glide removed, default) | reference = keep the reference root path")


def plan_from_args(a) -> "Plan | None":
    """None = post-processing not requested (the default)."""
    prof, steps = getattr(a, "postprocess", None), getattr(a, "pp_steps", None)
    if prof is None and not steps:
        return None
    try:
        over = dict(root_mode=getattr(a, "pp_root_mode", "xyz") or "xyz", selfcol_clearance_mm=getattr(a, "pp_selfcol_clearance", None), selfcol_adaptive=not getattr(a, "pp_selfcol_fixed", False))
        for k, arg in (("dyn_mode", "pp_dyn_mode"), ("dyn_vz", "pp_dyn_vz"), ("dyn_tilt", "pp_dyn_tilt"), ("dyn_swing", "pp_dyn_swing"), ("dyn_yaw", "pp_dyn_yaw"), ("map_dir_cos", "pp_map_dir_cos"), ("cr_mode", "pp_cr_mode"), ("smooth_waist_sigma", "pp_smooth_waist")):
            if getattr(a, arg, None) is not None:
                over[k] = getattr(a, arg)
        if getattr(a, "pp_map_detect_only", False):
            over["map_repair"] = False
        return resolve(prof, steps, **over)
    except ValueError as e:
        from ..core import die
        die(str(e))

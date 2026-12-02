"""V2.8 (T1) phase-aware training options (all OFF by default = the V2.7 reward / termination / reset sampling, bit for bit).

One flag per factor so that short single-factor experiments are possible:
  --pa_term    phase-aware termination   (mdp.MDP.termination / soft_termination)
  --pa_reward  phase-aware TRAINING reward (mdp.MDP.reward(train=True); the simulator / evaluation reward is unchanged)
  --pa_sample  phase-aware reset sampling (env.TrackingSim.sample_frames / reset noise) and imagination-start re-weighting
  --pa_all     the three above
Phase labels come from the ``X.phase.npz`` sidecar of the clip (``MotionLib.phase``: 0 support, 1 takeoff, 2 flight, 3 landing); a clip without a sidecar
has phase 0 everywhere, i.e. the original behaviour for that clip (the sampling flag still down-weights hold frames, which need no labels).

This module has no torch / MuJoCo import: ``train.py`` registers the arguments from the dataclass fields before the heavy imports.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields


@dataclass
class PhaseCfg:
    # ---- the factor switches (not hyper-parameters)
    term: bool = False
    reward: bool = False
    sample: bool = False

    # ---- --pa_term: inside the phase windows the absolute pelvis-z test becomes "distance to the (time-shifted) reference trajectory" with a wider, FINITE
    # threshold per window, and the pelvis-z-axis cosine test becomes the geodesic angle(R_ref^T R) with a per-window limit. Outside the windows: the original tests.
    term_h_takeoff: float = 0.35  # [m]  |z - z_ref(f+d)| limit (original 0.25)
    term_h_flight: float = 0.45  # [m]  wider but finite (the TYT policy plateaus ~0.27 m below the reference apex)
    term_h_land: float = 0.25  # [m]  landing keeps the original height limit
    term_tilt_takeoff: float = 1.2  # [rad] geodesic
    term_tilt_flight: float = 1.5  # [rad] wide but finite (a 3-frame lag at 10 rad/s is 0.6 rad)
    term_tilt_land: float = 0.6  # [rad] tightened (E: <= 0.5 .. 0.6)
    term_kz_takeoff: int = 2  # frames: the z error is the minimum over reference frames f-k .. f+k (a ballistic arc launched a few frames early / late)
    term_kz_flight: int = 3
    term_kz_land: int = 2
    term_yaw_free: bool = True  # the geodesic ignores the world-vertical (yaw) part of the relative rotation, like the yaw+XY anchoring of the tracking reward
    term_pad: int = 3  # frames: a window's limits also apply this many frames before / after it (the widest limit of the neighbourhood wins)
    term_ballistic: bool = True  # flight: the lower height limit is widened by the part of the reference CoM rise that free fall from the reference's own take-off state cannot reach (capped)
    term_excess_cap: float = 0.3  # [m]
    term_floor: float = 0.22  # [m] hard floor: pelvis below (local ground + floor) terminates inside every window (real collapse; WBST squat pelvis is ~0.30 above ground)
    soft_tilt_tau: float = 0.1  # [rad] sigmoid width of the geodesic test in soft_termination (the cosine test uses tt = 0.04)

    # ---- --pa_reward: training reward only
    k_takeoff: int = 2  # time-shift tolerance half-width [frames] of the tracking reward per window (support: 0 = unchanged)
    k_flight: int = 3
    k_land: int = 2
    shift_pen: float = 0.5  # reward lost at the largest shift (quadratic in d / k), so "always 3 frames late" is not free
    shift_tau: float = 0.1  # soft-max temperature over the shifts [reward units]
    w_am: float = 0.5  # flight: angular-momentum kernel weight (proxy: tracked-body momentum about the tracked-body CoM, per unit mass)
    am_std: float = 0.4  # [m^2/s]
    w_att: float = 0.5  # flight: wide root-attitude kernel weight (geodesic)
    att_std: float = 0.6  # [rad]
    w_zrel: float = 0.5  # flight: smooth pelvis-height kernel against the time-shifted reference (replaces "only the termination bounds z")
    zrel_std: float = 0.25  # [m]
    soft_factor_flight: float = 0.97  # soft joint-limit factor inside the flight window (original 0.9)
    rate_scale: float = 0.5  # action-rate penalty factor inside takeoff / landing windows
    wrist_widen: float = 2.0  # wrist kernel std multiplier inside the flight window
    contact_sidecar: bool = True  # contact reward label = sidecar contact (instead of the legacy label) where the clip has one
    v19_flight_off: bool = True  # v19 slip / swing terms are switched off inside the flight window

    # ---- --pa_sample
    hold_w: float = 0.1  # reset / start weight of the padded hold frames (frames equal to the first / last pose), except the edge frames
    hold_edge: int = 10  # hold frames next to the motion keep weight 1 (the hold -> motion edge)
    pre_takeoff: int = 25  # frames before the takeoff window that get win_w (0.5 s)
    pre_land: int = 15  # frames before the landing window that get win_w (0.3 s)
    win_w: float = 4.0
    phase_w: float = 2.0  # weight of the takeoff / landing frames themselves
    soft_temp: float = 8.0  # reset-bin softmax temperature (original 25)
    bin_cap: float = 0.35  # cap of one bin's share of the softmax part (raised to 2 / num_bins for short clips)
    reset_noise_scale: float = 0.2  # rot / lin-vel / ang-vel / joint-vel reset noise factor inside the phase windows (airborne resets carry the reference velocities, see env.reset)
    start_reweight: bool = True  # imagination starts: Gumbel top-k with the same frame weights (no effect with --start_alloc lp)

    @property
    def any(self) -> bool:
        return self.term or self.reward or self.sample

    @staticmethod
    def add_arguments(parser: argparse.ArgumentParser) -> None:
        for f in fields(PhaseCfg):
            name = "--pa_" + f.name
            if f.name in ("term", "reward", "sample"):
                parser.add_argument(name, action="store_true", help=f"V2.8 phase-aware {f.name} (see partymimic.phase_cfg)")
            elif f.type in ("bool", bool):
                parser.add_argument(name, action=argparse.BooleanOptionalAction, default=f.default, help="V2.8 phase-aware option (see partymimic.phase_cfg)")
            else:
                parser.add_argument(name, type=int if f.type in ("int", int) else float, default=f.default, help="V2.8 phase-aware hyper-parameter (see partymimic.phase_cfg)")
        parser.add_argument("--pa_all", action="store_true", help="--pa_term --pa_reward --pa_sample")
        parser.add_argument("--phase_dir", type=str, default="", help="V2.8: directory searched first for the <clip>.phase.npz sidecars (default: next to the clip, pmpipe.motionproc.sidecar_path)")

    @staticmethod
    def from_args(a) -> "PhaseCfg":
        kw = {f.name: getattr(a, "pa_" + f.name) for f in fields(PhaseCfg)}
        if getattr(a, "pa_all", False):
            kw.update(term=True, reward=True, sample=True)
        return PhaseCfg(**kw)

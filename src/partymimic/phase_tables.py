"""V2.8 (T1) per-frame tables of the phase-aware options (see phase_cfg). Everything here is a static tensor indexed by the reference frame f (gathers only: torch.compile /
CUDA-graph safe, no host sync). Built once by train.py (``PhaseAware(cfg, motion, kin, mjcf_path)``) and attached to ``MDP.pa`` / ``TrackingSim.pa``.

Frames of a clip without a sidecar have phase 0 (no window) -> the original thresholds, no shift tolerance, no weights != 1 (except the label-free hold weights).
"""

from __future__ import annotations

import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from .motion import CONTROL_DT, MotionLib
from .phase_cfg import PhaseCfg
from .rotations import mm3, mv3, yaw_mat

G = 9.81
ORIG_H, ORIG_TILT = 0.25, 0.8  # RewardCfg.term_height / term_tilt (used outside the windows; the MDP passes its own values)


def tracked_inertials(mjcf_path: str, names: list[str]):
    """mass (n,), CoM offset in the body frame (n,3), body-frame inertia about the CoM (n,3,3) of the tracked bodies."""
    m = mujoco.MjModel.from_xml_path(mjcf_path)
    mass, ipos, I = [], [], []
    for n in names:
        b = m.body(n).id
        Ri = np.zeros(9)
        mujoco.mju_quat2Mat(Ri, m.body_iquat[b])
        Ri = Ri.reshape(3, 3)
        mass.append(m.body_mass[b]), ipos.append(m.body_ipos[b].copy()), I.append(Ri @ np.diag(m.body_inertia[b]) @ Ri.T)
    return np.array(mass), np.array(ipos), np.array(I)


def geo_angle(R: torch.Tensor, Rref: torch.Tensor, yaw_free: bool = True) -> torch.Tensor:
    """Geodesic angle [rad] of angle(Rref^T R). yaw_free: the world-vertical part of the relative rotation R Rref^T is removed first (the same yaw the tracking reward's anchoring
    removes; well conditioned also in flips, because the relative rotation is small when tracking is good)."""
    rel = mm3(R, Rref.transpose(-1, -2))
    if yaw_free:
        rel = mm3(yaw_mat(rel).transpose(-1, -2), rel)
    tr = rel.diagonal(dim1=-2, dim2=-1).sum(-1)
    return torch.acos(torch.clamp((tr - 1) / 2, -1 + 1e-6, 1 - 1e-6))


def dilate_max(x: torch.Tensor, clip_start: torch.Tensor, clip_end: torch.Tensor, r: int) -> torch.Tensor:
    """per clip: max over the +-r neighbourhood (never crossing the clip boundary)"""
    out = x.clone()
    if r <= 0:
        return out
    for s, e in zip(clip_start.tolist(), clip_end.tolist()):
        seg = x[s : e + 1].float().view(1, 1, -1)
        out[s : e + 1] = F.max_pool1d(F.pad(seg, (r, r), value=-1e9), 2 * r + 1, 1).view(-1).to(x.dtype)
    return out


class PhaseAware:
    """Static per-frame tables. ``cfg`` selects which of them are used (flags), the tables themselves are cheap and always built."""

    def __init__(self, cfg: PhaseCfg, motion: MotionLib, kin, mjcf_path: str, term_height: float = ORIG_H, term_tilt: float = ORIG_TILT):
        self.cfg, self.motion = cfg, motion
        dev, N = motion.device, motion.num_frames
        self.device = dev
        ph = motion.phase if motion.phase is not None else torch.zeros(N, dtype=torch.long, device=dev)
        self.ph = ph
        self.has_labels = motion.phase is not None
        cs = motion.clip_start[motion.clip_id]
        ce = motion.clip_end[motion.clip_id]
        self.lo_f, self.hi_f = cs, ce  # per-frame clip bounds (shift clamping)
        is_to, is_fl, is_ld = (ph == 1), (ph == 2), (ph == 3)
        win = ph > 0
        c = cfg

        # ---------------- termination tables
        h = torch.full((N,), term_height, device=dev)
        lo_h = torch.where(is_to, c.term_h_takeoff, torch.where(is_fl, c.term_h_flight, torch.where(is_ld, c.term_h_land, term_height)))
        hi_h = lo_h.clone()
        extra = torch.zeros(N, device=dev)
        if c.term_ballistic and bool(is_fl.any()):
            extra = self._ballistic_excess(motion, is_fl, c.term_excess_cap)
        lo_h = lo_h + extra
        tilt = torch.where(is_to, c.term_tilt_takeoff, torch.where(is_fl, c.term_tilt_flight, torch.where(is_ld, c.term_tilt_land, 0.0)))
        kz = torch.where(is_to, c.term_kz_takeoff, torch.where(is_fl, c.term_kz_flight, torch.where(is_ld, c.term_kz_land, 0))).long()
        pad = c.term_pad
        self.z_lo = torch.maximum(dilate_max(lo_h, motion.clip_start, motion.clip_end, pad), h)
        self.z_hi = torch.maximum(dilate_max(hi_h, motion.clip_start, motion.clip_end, pad), h)
        self.tilt_thr = dilate_max(tilt, motion.clip_start, motion.clip_end, pad)
        self.tilt_gate = self.tilt_thr > 0
        self.kz = dilate_max(kz, motion.clip_start, motion.clip_end, pad)
        self.kzmax = int(self.kz.max())
        self.ground = motion.ph_ground if motion.ph_ground is not None else torch.zeros(N, device=dev)
        self.extra = extra

        # ---------------- reward tables
        kr = torch.where(is_to, c.k_takeoff, torch.where(is_fl, c.k_flight, torch.where(is_ld, c.k_land, 0))).long()
        self.k = kr
        self.kmax = int(kr.max())
        self.flight = is_fl
        self.flight_f = is_fl.float()
        self.rate_scale = torch.where(is_to | is_ld, c.rate_scale, 1.0)
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo_fl, self.soft_hi_fl = mid - half * c.soft_factor_flight, mid + half * c.soft_factor_flight
        names = [kin.body_names[i] for i in kin.tracked_idx]
        mass, ipos, Ib = tracked_inertials(mjcf_path, names)
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
        self.mass, self.ipos, self.Ib = t(mass), t(ipos), t(Ib)
        self.M = float(mass.sum())
        self.am_ref = self.centroidal_L(motion.body_p, motion.body_R, motion.body_v, motion.body_w)

        # ---------------- sampling tables
        self._build_sampling(motion)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _ballistic_excess(motion: MotionLib, is_fl: torch.Tensor, cap: float) -> torch.Tensor:
        """Per flight frame: how far the reference CoM is above a free-fall arc started at the reference's own first flight frame (CoM height and vertical velocity of the sidecar),
        floored at the take-off CoM height (below that the robot would have landed). 0 for ballistic references, large for references that rise without the speed to do so. [m], <= cap."""
        com, vz = motion.ph_com[:, 2], motion.ph_com_vel[:, 2]
        out = torch.zeros_like(com)
        fl = is_fl.cpu().numpy()
        for c in range(len(motion.names)):
            s0, e0 = int(motion.clip_start[c]), int(motion.clip_end[c]) + 1
            i = s0
            while i < e0:
                if fl[i]:
                    j = i
                    while j < e0 and fl[j]:
                        j += 1
                    z0, v0 = float(com[i]), float(vz[i])
                    tau = torch.arange(j - i, device=com.device) * CONTROL_DT
                    zb = torch.clamp(z0 + v0 * tau - 0.5 * G * tau * tau, min=z0)
                    out[i:j] = torch.clamp(com[i:j] - zb, 0.0, cap)
                    i = j
                else:
                    i += 1
        return out

    def centroidal_L(self, bp, bR, bv, bw) -> torch.Tensor:
        """angular momentum about the CoM of the tracked bodies per unit mass [m^2/s] (world axes), (..., 3). Same formula for the reference and the simulated state."""
        m = self.mass.view(-1, 1)
        off = mv3(bR, self.ipos)  # (..., n, 3) CoM offset in the world frame
        x = bp + off
        v = bv + torch.cross(bw, off, dim=-1)
        c = (m * x).sum(-2, keepdim=True) / self.M
        vc = (m * v).sum(-2, keepdim=True) / self.M
        orb = (m * torch.cross(x - c, v - vc, dim=-1)).sum(-2)
        Iw = mm3(mm3(bR, self.Ib), bR.transpose(-1, -2))
        spin = mv3(Iw, bw).sum(-2)
        return (orb + spin) / self.M

    def shifted(self, f: torch.Tensor, d: int) -> torch.Tensor:
        return f if d == 0 else torch.minimum(torch.maximum(f + d, self.lo_f[f]), self.hi_f[f])

    # ------------------------------------------------------------------ termination
    def term_margins(self, p: torch.Tensor, R: torch.Tensor, f: torch.Tensor, term_height: float, term_tilt: float):
        """(z_margin, tilt_margin, floor_margin): the episode terminates where a margin > 0. Outside the windows these are exactly |dz| - term_height and
        |dRzz| - term_tilt (the original tests); inside, signed height error vs the time-shifted reference against asymmetric limits, geodesic angle vs the window limit."""
        m = self.motion
        kz, lo, hi, thr, gate = self.kz[f], self.z_lo[f], self.z_hi[f], self.tilt_thr[f], self.tilt_gate[f]
        best_z = best_g = None
        big = torch.full_like(p[..., 2], 1e3)
        for d in range(-self.kzmax, self.kzmax + 1):
            ok = (kz >= abs(d))
            fd = self.shifted(f, d)
            dz = p[..., 2] - m.root_p[fd][..., 2]
            ez = torch.where(ok, torch.maximum(-dz - lo, dz - hi), big)
            best_z = ez if best_z is None else torch.minimum(best_z, ez)
            ang = torch.where(ok, geo_angle(R, m.root_R[fd], self.cfg.term_yaw_free), big)
            best_g = ang if best_g is None else torch.minimum(best_g, ang)
        e_tilt_cos = (m.root_R[f][..., 2, 2] - R[..., 2, 2]).abs()
        tilt_margin = torch.where(gate, best_g - thr, e_tilt_cos - term_tilt)
        floor_margin = torch.where(gate, self.ground[f] + self.cfg.term_floor - p[..., 2], torch.full_like(p[..., 2], -1.0))  # [m], only inside the windows
        return best_z, tilt_margin, floor_margin

    # ------------------------------------------------------------------ sampling tables
    def _build_sampling(self, motion: MotionLib) -> None:
        c, dev, N = self.cfg, self.device, motion.num_frames
        wf = torch.ones(N, device=dev)
        hold = torch.zeros(N, dtype=torch.bool, device=dev)
        for k in range(len(motion.names)):
            s0, e0 = int(motion.clip_start[k]), int(motion.clip_end[k]) + 1
            same = torch.cat((motion.q[s0:e0], motion.root_p[s0:e0], motion.root_R[s0:e0].flatten(1)), -1)
            lead = int(torch.cumprod(((same - same[0]).abs().amax(-1) < 1e-6).long(), 0).sum())
            trail = int(torch.cumprod(((same.flip(0) - same[-1]).abs().amax(-1) < 1e-6).long(), 0).sum())
            if lead > 1 + c.hold_edge:  # a motion that starts still for <= hold_edge frames has no padded hold
                hold[s0 : s0 + lead - c.hold_edge] = True
            if trail > 1 + c.hold_edge:
                hold[e0 - trail + c.hold_edge : e0] = True
        self.hold = hold
        wf = torch.where(hold, c.hold_w, wf)
        ph = self.ph
        cs, ce = motion.clip_start, motion.clip_end
        self.n_windows = 0
        if bool((ph > 0).any()):
            ph_np = ph.cpu().numpy()
            boost = torch.zeros(N, device=dev)
            for k in range(len(motion.names)):
                s0, e0 = int(cs[k]), int(ce[k]) + 1
                seg = ph_np[s0:e0]
                i = 0
                while i < len(seg):
                    if seg[i] == 0:
                        i += 1
                        continue
                    j = i
                    while j < len(seg) and seg[j] != 0:
                        j += 1
                    # [i, j) = one jump (takeoff .. landing): pre-takeoff window before it, pre-landing window before its landing frames
                    a = max(0, i - c.pre_takeoff)
                    boost[s0 + a : s0 + i] = 1.0
                    ld = np.where(seg[i:j] == 3)[0]
                    l0 = i + (int(ld[0]) if len(ld) else (j - i))
                    boost[s0 + max(i, l0 - c.pre_land) : s0 + l0] = 1.0
                    self.n_windows += 1
                    i = j
            wf = torch.where(boost > 0, torch.maximum(wf, torch.full_like(wf, c.win_w)), wf)
            wf = torch.where((ph == 1) | (ph == 3), torch.maximum(wf, torch.full_like(wf, c.phase_w)), wf)
        self.wf = wf
        # candidate weights for the within-bin frame draw: the last frame of a clip is never drawn (as in the original)
        wc = wf.clone()
        wc[ce] = 0.0
        self.cum = torch.cat((torch.zeros(1, device=dev, dtype=torch.float64), torch.cumsum(wc.double(), 0)))
        st = motion.bin_start
        en = torch.minimum(st + 50, ce[motion.bin_clip])
        self.bin_end = en
        tot = (self.cum[en] - self.cum[st]).float()
        n = (en - st).clamp(min=1).float()
        self.bin_scale = torch.where(en > st, tot / n, torch.ones_like(tot))
        self.noise_win = (ph > 0)
        self.noise_scale = torch.where(self.noise_win, c.reset_noise_scale, 1.0)

    # ------------------------------------------------------------------ sampling
    def cap_softmax(self, soft: torch.Tensor) -> torch.Tensor:
        """No bin keeps more than ``bin_cap`` (>= 2 / num_bins) of the softmax part: the excess goes uniformly to the bins below the cap (mass stays 1)."""
        cap = max(self.cfg.bin_cap, 2.0 / soft.shape[0])
        if cap >= 1.0:
            return soft
        for _ in range(4):
            capped = soft >= cap
            soft = torch.where(capped, torch.full_like(soft, cap), soft)
            free = (~capped).float()
            soft = soft + (1.0 - soft.sum()) * free / free.sum().clamp(min=1.0)
        return soft

    def draw_frames(self, bins: torch.Tensor, n: int, clip_end_b: torch.Tensor) -> torch.Tensor:
        m = self.motion
        st = m.bin_start[bins]
        en = self.bin_end[bins]
        a, b = self.cum[st], self.cum[en]
        u = torch.rand(n, device=self.device, dtype=torch.float64)
        t = a + u * (b - a)
        f = torch.searchsorted(self.cum, t, right=True) - 1
        f = torch.minimum(torch.maximum(f, st), torch.maximum(en - 1, st))
        return torch.minimum(f, clip_end_b - 1)

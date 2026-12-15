"""Reference motion library: retargeted clips resampled to 50 Hz, with FK of tracked bodies."""

from __future__ import annotations

import glob
import os
from typing import TYPE_CHECKING, Callable

import numpy as np
import torch

from . import phase_io
from . import terrain
from .rotations import mat_to_6d, mm3, mv3, quat_slerp, quat_to_mat, so3_log, yaw_mat

if TYPE_CHECKING:  # annotations only: robot -> dr -> grip -> motion would be an import cycle (upstream's grip imports
    # CONTROL_DT from here, and dr / env / mdp import grip), which broke `import partymimic.{dr,robot,kinematics,motion}`
    from .kinematics import Kinematics
    from .robot import MotionArrays, RobotSpec

CONTROL_DT = 0.02
BIN_FRAMES = 50  # 1 s bins for return-based reset sampling
LAZY_FK_FRAMES = 20_000_000  # above this many frames the tracked-body states are not stored (PM_LAZY_FK=0/1 forces)


GOAL_Q_OFFSET = 15  # index of the joint positions q(f+1) in the goal vector (first future frame: dp 3, rot 6, v 3, w 3, then q)

# --interface: what the policy is told about the reference. "joint": root motion + joint positions / velocities per goal
# frame (GOAL_Q_OFFSET layout). "sparse5": poses of five keypoints per goal frame in the reference's own current pelvis
# heading frame, pelvis position + 6D (9), head 6D (6), then left wrist, right wrist, left ankle, right ankle position
# + 6D (9 each); no joint or velocity channel.
INTERFACES = ("joint", "sparse5")
SPARSE5_FRAME = 9 + 6 + 4 * 9
# sparse5 observation block (mdp.MDP.kp_err): wrist / ankle position (4 x 3) and orientation (4 x 3, so3_log) errors and
# the head orientation error (3) of the robot against reference frame f, both relative to their own pelvis heading frame
SPARSE5_ERR = 4 * 3 + 4 * 3 + 3
# --obs_err (joint interface only): "kp" adds sparse5's keypoint-error block for the decoder
OBS_ERRS = ("none", "kp")


def sparse5_bodies(tracked: tuple[str, ...]) -> list[int]:
    """Tracked-body indices of pelvis, head, left / right wrist, left / right ankle. Neither robot has a head link: the
    head is rigid on the torso (G1 torso_link, RP1 waist_yaw_link, whose mesh carries the head)."""
    head = next(n for n in ("waist_yaw_link", "torso_link") if n in tracked)
    wrist = [n for n in tracked if "_wrist_" in n]
    names = [tracked[0], head, *(next(n for n in wrist if n.startswith(s)) for s in ("left", "right")),
             "left_ankle_roll_link", "right_ankle_roll_link"]  # fmt: skip
    return [tracked.index(n) for n in names]


class MotionLib:
    def __init__(self, files: list[str], kin: Kinematics, device: str, load_motion: Callable[[str], MotionArrays],
                 phase_dir: str | None = None):
        """``phase_dir`` (V2.8): optional directory searched first for the ``<clip>.phase.npz`` sidecars (see phase_io); the clip's own placement is the fallback."""
        self.device = device
        self.files = list(files)
        self.names = [os.path.splitext(os.path.basename(f))[0] for f in files]
        ps, qs, js = [], [], []
        lens = []
        sidecars = []  # V2.8: per clip the resampled phase sidecar dict or None
        for f in files:
            p, quat, j, src_fps = load_motion(f)
            p, quat, j = (torch.tensor(x, dtype=torch.float32) for x in (p, quat, j))
            # resample to 50 Hz
            T_src = p.shape[0]
            dur = (T_src - 1) / src_fps
            n = int(np.floor(dur / CONTROL_DT)) + 1
            t = torch.arange(n, dtype=torch.float32) * CONTROL_DT * src_fps
            i0 = torch.clamp(t.floor().long(), max=T_src - 2)
            a = (t - i0.float()).clamp(0, 1)
            p = p[i0] * (1 - a[:, None]) + p[i0 + 1] * a[:, None]
            j = j[i0] * (1 - a[:, None]) + j[i0 + 1] * a[:, None]
            quat = quat_slerp(quat[i0], quat[i0 + 1], a)
            ps.append(p), qs.append(quat), js.append(j)
            lens.append(n)
            sc = phase_io.find_sidecar(f, phase_dir)
            if sc is not None:
                d = phase_io.read_sidecar(sc, T_src, src_fps)
                sidecars.append((phase_io.resample_sidecar(d, t.numpy().astype(np.float64)), d["meta"], str(sc)))
            else:
                sidecars.append(None)
        self.clip_len = torch.tensor(lens, device=device)
        self.clip_start = torch.cumsum(torch.cat((torch.zeros(1, dtype=torch.long), torch.tensor(lens[:-1], dtype=torch.long))), 0).to(device)  # dtype: one clip gives an empty (float) tensor
        self.clip_end = self.clip_start + self.clip_len - 1  # last valid frame (inclusive)
        self.num_frames = int(sum(lens))
        self.clip_id = torch.cat([torch.full((n,), i, dtype=torch.long) for i, n in enumerate(lens)]).to(device)

        root_p, root_R, root_v, root_w, jq, jqd = [], [], [], [], [], []
        for p, quat, j in zip(ps, qs, js):
            R = quat_to_mat(quat)
            v = _gradient(p, CONTROL_DT)
            qd = _gradient(j, CONTROL_DT)
            # angular velocity (world) by central differences of rotations
            w = torch.zeros_like(p)
            w[1:-1] = so3_log(R[2:] @ R[:-2].transpose(-1, -2)) / (2 * CONTROL_DT)
            w[0] = so3_log(R[1] @ R[0].T) / CONTROL_DT
            w[-1] = so3_log(R[-1] @ R[-2].T) / CONTROL_DT
            root_p.append(p), root_R.append(R), root_v.append(v), root_w.append(w), jq.append(j), jqd.append(qd)
        cat = lambda xs: torch.cat(xs).to(device)  # noqa: E731
        self.root_p, self.root_R, self.root_v, self.root_w = cat(root_p), cat(root_R), cat(root_v), cat(root_w)
        self.q, self.qd = cat(jq), cat(jqd)
        del ps, qs, js, root_p, root_R, root_v, root_w, jq, jqd
        self.kin = kin
        lazy = os.environ.get("PM_LAZY_FK")
        # tracked-body states take 1.3 KB per frame (G1): large libraries recompute them from the root and joints
        self.lazy_fk = self.num_frames > LAZY_FK_FRAMES if lazy is None else lazy == "1"
        if self.lazy_fk:
            self.body_p, self.body_R, self.body_v, self.body_w = (_LazyBodies(self, k) for k in range(4))
        else:
            with torch.no_grad():
                bp, bR, bv, bw = [], [], [], []
                for s in range(0, self.num_frames, 65536):
                    e = min(s + 65536, self.num_frames)
                    out = kin.forward(self.root_p[s:e], self.root_R[s:e], self.root_v[s:e], self.root_w[s:e], self.q[s:e], self.qd[s:e])
                    bp.append(out[0]), bR.append(out[1]), bv.append(out[2]), bw.append(out[3])
                self.body_p, self.body_R, self.body_v, self.body_w = torch.cat(bp), torch.cat(bR), torch.cat(bv), torch.cat(bw)
        # per-frame static goal parts: q, qd, root velocities in the root frame
        Rt = self.root_R.transpose(-1, -2)
        self.root_v_local = (Rt @ self.root_v.unsqueeze(-1)).squeeze(-1)
        self.root_w_local = (Rt @ self.root_w.unsqueeze(-1)).squeeze(-1)
        self.root_gz = self.root_R[:, 2, 2]  # -(projected gravity z) of the reference root: g_b = R^T (0,0,-1)
        # 1 s bins
        bin_clip, bin_start = [], []
        for c in range(len(lens)):
            nb = int(np.ceil(lens[c] / BIN_FRAMES))
            for b in range(nb):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * BIN_FRAMES)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.num_bins = len(bin_start)
        # bins tile every clip from its first frame, so a frame's bin is the last bin starting at or before it
        # (upstream: searchsorted instead of the per-bin fill loop; same mapping, no Python loop over the bins)
        fr = torch.arange(self.num_frames, device=device)
        self.frame_bin = torch.searchsorted(self.bin_start, fr, right=True) - 1
        del fr
        self._attach_phase(sidecars)

    # ---- V2.8 (T1): per-frame phase labels of the `X.phase.npz` sidecar; None / absent = the V2.7 motion library, bit for bit
    phase = None  # (N,) long [0 support, 1 takeoff, 2 flight, 3 landing] (clips without a sidecar: 0)
    ph_flight_id = None  # (N,) long, -1 none
    ph_contact = None  # (N, 2) float [left, right foot contact]
    ph_ground = None  # (N,) local ground height [m]
    ph_com = None  # (N, 3) reference CoM of the labeller
    ph_com_vel = None
    ph_ang_mom = None
    ph_valid = None  # (N,) bool: the frame's clip has a sidecar
    phase_meta: dict | None = None  # clip name -> sidecar meta (label version, source sha, code head)

    def _attach_phase(self, sidecars: list) -> None:
        if not any(sc is not None for sc in sidecars):
            return
        dev, N = self.device, self.num_frames
        phase = torch.zeros(N, dtype=torch.long)
        fid = torch.full((N,), -1, dtype=torch.long)
        contact, prob = torch.zeros(N, 2), torch.zeros(N, 2)
        ground, com, cv, am = torch.zeros(N), torch.zeros(N, 3), torch.zeros(N, 3), torch.zeros(N, 3)
        valid = torch.zeros(N, dtype=torch.bool)
        self.phase_meta = {}
        for c, sc in enumerate(sidecars):
            if sc is None:
                continue
            d, meta, path = sc
            s0, e0 = int(self.clip_start[c]), int(self.clip_end[c]) + 1
            n = e0 - s0
            assert len(d["phase"]) == n, (self.names[c], len(d["phase"]), n)
            phase[s0:e0], fid[s0:e0] = torch.from_numpy(d["phase"]), torch.from_numpy(d["flight_id"])
            contact[s0:e0], prob[s0:e0] = torch.from_numpy(d["contact"]), torch.from_numpy(d["contact_prob"])
            ground[s0:e0], com[s0:e0] = torch.from_numpy(d["ground"]), torch.from_numpy(d["com"])
            cv[s0:e0], am[s0:e0] = torch.from_numpy(d["com_vel"]), torch.from_numpy(d["ang_mom"])
            valid[s0:e0] = True
            self.phase_meta[self.names[c]] = dict(meta, sidecar=path)
        self.phase, self.ph_flight_id, self.ph_contact, self.ph_contact_prob = phase.to(dev), fid.to(dev), contact.to(dev), prob.to(dev)
        self.ph_ground, self.ph_com, self.ph_com_vel, self.ph_ang_mom, self.ph_valid = ground.to(dev), com.to(dev), cv.to(dev), am.to(dev), valid.to(dev)

    def bin_features(self) -> torch.Tensor:
        """(num_bins, 5) per 1 s bin of the reference: root height mean and std, log(1 + horizontal root speed),
        |yaw rate|, log(1 + joint speed norm)."""
        fb, nb = self.frame_bin, self.num_bins
        cnt = torch.zeros(nb, device=self.device).index_add_(0, fb, torch.ones_like(fb, dtype=torch.float32))
        mean = lambda x: torch.zeros(nb, device=self.device).index_add_(0, fb, x) / cnt  # noqa: E731
        z = self.root_p[:, 2]
        mz = mean(z)
        sz = (mean(z * z) - mz**2).clamp(min=0).sqrt()
        sp = torch.log1p(mean(self.root_v[:, :2].norm(dim=-1)))
        return torch.stack((mz, sz, sp, mean(self.root_w[:, 2].abs()), torch.log1p(mean(self.qd.norm(dim=-1)))), -1)

    def bin_clusters(self, k: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
        """k-means labels (num_bins,) of the standardized bin_features."""
        x = self.bin_features()
        x = (x - x.mean(0)) / x.std(0).clamp(min=1e-6)
        g = torch.Generator(device="cpu").manual_seed(seed)
        c = x[torch.randperm(len(x), generator=g)[:k].to(x.device)]
        for _ in range(iters):
            lab = torch.cdist(x, c).argmin(1)
            for j in range(k):
                m = lab == j
                if m.any():
                    c[j] = x[m].mean(0)
        return torch.cdist(x, c).argmin(1)

    @staticmethod
    def from_dir(path: str, robot: RobotSpec, kin: Kinematics, device: str, phase_dir: str | None = None,
                 exclude: list[str] | None = None) -> MotionLib:
        """``exclude``: clip names (file stems) left out of the library - the clips a terrain build found unusable,
        which stay in the motion directory."""
        skip = set(exclude or ())
        files = sorted(glob.glob(os.path.join(path, robot.motion_glob)))
        load = robot.load_motion
        if not files:  # humanoid_s0 motion library: npz clips of world body states, pelvis first
            files, load = sorted(glob.glob(os.path.join(path, "*.npz"))), load_npz
        if skip:
            files = [f for f in files if os.path.splitext(os.path.basename(f))[0] not in skip]
        return MotionLib(files, kin, device, load, phase_dir)

    def set_ref_contact(self, feet: list[int], margin: float = 0.015, vmax: float = 0.5, q: float = 0.05) -> None:
        """Speed-branch reference foot contact (num_frames, len(feet)): height below the clip's own floor (the
        q-quantile of that foot's height in the clip) + margin, and horizontal speed below vmax. A fixed 4.5 cm
        threshold misses most stance frames of clips whose retargeted feet sit ~1 cm higher (LAFAN1 subject1:
        floor ~4.5 cm against ~3.5 cm for the others)."""
        z, vh = [], []
        with torch.no_grad():
            for s in range(0, self.num_frames, 65536):
                f = torch.arange(s, min(s + 65536, self.num_frames), device=self.device)
                bp, _, bv, _ = self.bodies(f)
                zf = bp[:, feet, 2]
                if self.terrain_boxes is not None:  # height above the terrain under the foot
                    zf = zf - terrain.top(self.terrain_boxes[self.clip_id[f]], bp[:, feet, 0], bp[:, feet, 1])
                z.append(zf), vh.append(bv[:, feet, :2].norm(dim=-1))
        z, vh = torch.cat(z), torch.cat(vh)
        floor = torch.zeros_like(z)
        for s, n in zip(self.clip_start.tolist(), self.clip_len.tolist()):
            floor[s : s + n] = z[s : s + n].quantile(q, dim=0)
        self.ref_contact = ((z < floor + margin) & (vh < vmax)).float()
        self.ref_floor, self.ref_margin = floor, margin  # --contact_floor

    def bodies(self, f: torch.Tensor):
        """Tracked-body positions, rotations, linear and angular velocities of reference frames f (any shape)."""
        if self.lazy_fk:
            return self.kin.forward(self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f])
        return self.body_p[f], self.body_R[f], self.body_v[f], self.body_w[f]

    terrain_boxes: torch.Tensor | None = None  # --terrain: (num_clips, terrain.BOXES, terrain.BOX), set_terrain

    def set_terrain(self, motion_dir: str) -> int:
        """Load the clips' terrain (terrain.load) before set_ref_contact; returns the number of terrain clips."""
        self.terrain_boxes, n = terrain.load(motion_dir, self.names, self.device)
        return n

    ref_conf = None  # V1.7: contact_refine labels (set_contact_labels); None = legacy labels only
    ref_contact_refine = None

    def set_contact_labels(self, per_clip: list[dict], feet: list[int], sole_loc, sole_r: float, hi_conf: float = 0.7, stable_k: int = 3,
                           zmp_lo: float = 0.02, zmp_hi: float = 0.10) -> None:
        """V1.7: attach contact_refine sidecar labels (one dict per clip in clip order: state (T,2) 0 swing / 1 stance / 2 uncertain, stance_prob, conf, zmp_margin_m, ground_mm), already
        frame-aligned with the (padded) clip. Sets, all (num_frames, 2) float unless noted:
          ref_contact_refine  hard 1 / 0 on certain stance / swing, the stance probability on uncertain frames (soft label)
          ref_conf            confidence of the decided state
          ref_hi_stance / ref_hi_swing   stance / swing with conf >= hi_conf
          ref_stable          high-confidence stance for frames t-k .. t+k within the clip (no transition nearby)
          ref_sole_h          lowest foot-sole point height of the reference [m] (tilt invariant)
          ref_up              reference foot clearly lifted (sole > 27 mm)
          ref_infeas (N,)     0..1 dynamic-infeasibility from the kinematic-ZMP margin (negative margin = ZMP outside the support polygon), 0.2 s box smoothed"""
        dev = self.device
        cat = lambda k, dt=torch.float32: torch.cat([torch.as_tensor(d[k]).to(dt) for d in per_clip]).to(dev)  # noqa: E731
        assert sum(len(d["state"]) for d in per_clip) == self.num_frames, "label frames != motion frames"
        state, prob, conf = cat("state", torch.int64), cat("stance_prob"), cat("conf")
        # label weight for --contact_conf_weight: confidence, x0.3 on uncertain frames, 0 within +-3 frames of a stance<->non-stance toggle of the foot (C1: those frames carry most label errors)
        st_b = (state == 1).float()
        near = torch.zeros_like(st_b)
        for c in range(len(self.names)):
            s0, e0 = int(self.clip_start[c]), int(self.clip_end[c]) + 1
            x = st_b[s0:e0].t().unsqueeze(0)
            tog = (x[..., 1:] != x[..., :-1]).float()
            tog = torch.nn.functional.pad(tog, (1, 0))
            near[s0:e0] = torch.nn.functional.max_pool1d(tog, 7, 1, 3).squeeze(0).t()
        self.ref_conf = conf * torch.where(state == 2, 0.3, 1.0) * (1 - near)
        self.ref_contact_refine = torch.where(state == 1, torch.ones_like(prob), torch.where(state == 0, torch.zeros_like(prob), prob))
        hs, hw = ((state == 1) & (conf >= hi_conf)).float(), ((state == 0) & (conf >= hi_conf)).float()
        self.ref_hi_stance, self.ref_hi_swing = hs, hw
        stable = torch.zeros_like(hs)
        for c in range(len(self.names)):
            s0, e0 = int(self.clip_start[c]), int(self.clip_end[c]) + 1
            x = hs[s0:e0].t().unsqueeze(0)  # (1,2,T)
            stable[s0:e0] = (-torch.nn.functional.max_pool1d(-x, 2 * stable_k + 1, 1, stable_k, ceil_mode=False)).squeeze(0).t()  # erosion with the clip edges treated as stance (+inf pad)
        self.ref_stable = stable
        # reference foot-sole height: ankle position + R sole_loc - r (lowest of the 14 points)
        loc = torch.as_tensor(sole_loc, dtype=torch.float32, device=dev)  # (2,14,3)
        fp, fR = self.body_p[:, feet], self.body_R[:, feet]  # (N,2,3), (N,2,3,3)
        z = fp[..., 2].unsqueeze(-1) + torch.einsum("nfk,fpk->nfp", fR[..., 2, :], loc)
        self.ref_sole_h = z.min(-1).values - sole_r - cat("ground_mm").unsqueeze(-1) / 1000  # over the calibrated ground curve (0 for the contact-fixed data)
        self.ref_up = (self.ref_sole_h > 0.027).float()
        zm = torch.nan_to_num(cat("zmp_margin_m"), nan=1.0)  # undefined (no support / flight) = not infeasible
        inf = ((-zm - zmp_lo) / (zmp_hi - zmp_lo)).clamp(0, 1)
        out = torch.zeros_like(inf)
        for c in range(len(self.names)):
            s0, e0 = int(self.clip_start[c]), int(self.clip_end[c]) + 1
            x = inf[s0:e0].view(1, 1, -1)
            out[s0:e0] = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(x, (5, 5), mode="replicate"), 11, 1).view(-1)
        self.ref_infeas = out

    interface = "joint"
    obs_err = "none"  # --obs_err: error block of the joint interface (mdp.obs_err_dim)
    kp: list[int] | None = None  # sparse5 / --obs_err kp: tracked-body indices of the keypoints (sparse5_bodies)

    def set_interface(self, interface: str, tracked: tuple[str, ...], obs_err: str = "none") -> None:
        assert interface in INTERFACES, interface
        assert obs_err in OBS_ERRS and (obs_err == "none" or interface == "joint"), (interface, obs_err)
        self.interface, self.obs_err = interface, obs_err
        if interface == "sparse5" or obs_err == "kp":
            self.kp = sparse5_bodies(tuple(tracked))
            if self.lazy_fk:
                self.kp_p, self.kp_R = _LazyBodies(self, 0, self.kp), _LazyBodies(self, 1, self.kp)
            else:
                self.kp_p, self.kp_R = self.body_p[:, self.kp].contiguous(), self.body_R[:, self.kp].contiguous()

    def goal_dim(self, K: int) -> int:
        if self.interface == "sparse5":
            return K * SPARSE5_FRAME
        return K * (3 + 6 + 3 + 3 + 2 * self.q.shape[-1])

    def future_frames(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Frames f+1..f+K clamped to the clip's last frame, shape (B, K)."""
        end = self.clip_end[self.clip_id[f]]
        fut = f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device)
        return torch.minimum(fut, end.unsqueeze(-1))

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        """Goal features from the reference only: K future frames relative to the current reference frame."""
        fut = self.future_frames(f, K)  # (B,K)
        H = yaw_mat(self.root_R[f])  # (B,3,3)
        Ht = H.transpose(-1, -2).unsqueeze(1)
        if self.interface == "sparse5":
            Hk = Ht.unsqueeze(2)
            p = mv3(Hk, self.kp_p[fut] - self.root_p[f][:, None, None])  # (B,K,6,3)
            r = mat_to_6d(mm3(Hk, self.kp_R[fut]))  # (B,K,6,6)
            feats = torch.cat((p[:, :, 0], r[:, :, 0], r[:, :, 1], torch.cat((p[:, :, 2:], r[:, :, 2:]), -1).flatten(-2)), -1)
            return feats.reshape(f.shape[0], -1)
        dp = mv3(Ht, self.root_p[fut] - self.root_p[f].unsqueeze(1))
        rot = mat_to_6d(mm3(Ht, self.root_R[fut]))
        feats = torch.cat(
            (dp, rot, self.root_v_local[fut], self.root_w_local[fut], self.q[fut], self.qd[fut] * 0.1), -1
        )  # (B,K,15+2J)
        return feats.reshape(f.shape[0], -1)

    def ref_state(self, f: torch.Tensor):
        return self.root_p[f], self.root_R[f], self.root_v[f], self.root_w[f], self.q[f], self.qd[f]


class _LazyBodies:
    """body_p / body_R / body_v / body_w (k = 0..3) of a library without stored body states: indexing with frames
    computes them by forward kinematics (``bodies``); ``sel`` keeps only those tracked bodies (keypoints)."""

    def __init__(self, lib: MotionLib, k: int, sel: list[int] | None = None):
        self.lib, self.k, self.sel = lib, k, sel

    def __getitem__(self, f):
        x = self.lib.bodies(f)[self.k]
        return x if self.sel is None else x[..., self.sel, :] if self.k != 1 else x[..., self.sel, :, :]


def load_npz(path: str):
    d = np.load(path)
    return d["body_pos_w"][:, 0], d["body_quat_w"][:, 0], d["joint_pos"], float(d["fps"].reshape(-1)[0])


def _gradient(x: torch.Tensor, dt: float) -> torch.Tensor:
    g = torch.zeros_like(x)
    g[1:-1] = (x[2:] - x[:-2]) / (2 * dt)
    g[0] = (x[1] - x[0]) / dt
    g[-1] = (x[-1] - x[-2]) / dt
    return g

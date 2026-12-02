"""motionproc.io - the ``Motion`` container of the unified motion-processing module and PartyMimic-native NPZ read / write.

* ``Motion.load(npz)``     reads the native schema (fps, joint_pos, joint_vel, body_pos_w, body_quat_w[wxyz], body_lin_vel_w, body_ang_vel_w, joint_names, body_names,
                           source, input_fps, root_z_offset_m, + any extra keys) and keeps ONLY the pose trajectory (root pose from body 0 + 29 joints) as the state;
                           padded clips (``*_padded.npz``, 50 hold frames each side, zero velocities) are stripped to the core by default.
* ``Motion.save(path)``    recomputes joint_vel / root velocity / SO(3) angular velocity / body states with the video2robot convention (np.gradient, central SO(3)
                           difference, MuJoCo FK + cvel; ``pmpipe.motion_fk``), writes the native schema (extra keys carried over, none removed) plus ONE additive key
                           ``mp_provenance`` (JSON: source sha256, steps, parameters, git HEAD), and the padded training clip (hold 50 frames, velocities 0).
* provenance: the source file is never touched; every output records the sha256 of the NPZ it came from (and the parent's provenance if that NPZ was itself an output).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PAD_FRAMES = 50
PROVENANCE_KEY = "mp_provenance"
# keys that save() recomputes; everything else of a loaded NPZ is carried over verbatim
STD_KEYS = ("fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w", "joint_names", "body_names", "source", "input_fps", "root_z_offset_m")
POS_KEYS = ("joint_pos", "body_pos_w", "body_quat_w")
VEL_KEYS = ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")
_HEAD: dict = {}


# ------------------------------------------------------------------------------------------------------------------------------ provenance helpers
def sha256_file(path, n: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(n):
            h.update(b)
    return h.hexdigest()


def git_head(repo: str | os.PathLike | None = None) -> dict:
    """{'head': <40 hex>, 'dirty': bool (uncommitted changes under pipeline/ src/)}; 'unknown' when git is unavailable.  Cached per process."""
    from ..core import REPO
    repo = str(repo or REPO)
    if repo in _HEAD:
        return _HEAD[repo]
    try:
        head = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20).stdout.strip() or "unknown"
        st = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--", "pipeline", "src"], capture_output=True, text=True, timeout=30).stdout.strip()
        out = dict(head=head, dirty=bool(st))
    except Exception:  # noqa: BLE001
        out = dict(head="unknown", dirty=False)
    _HEAD[repo] = out
    return out


def _as_str(x) -> str:
    return str(np.asarray(x).reshape(-1)[0]) if np.asarray(x).ndim else str(np.asarray(x))


# ------------------------------------------------------------------------------------------------------------------------------ Motion
@dataclass
class Motion:
    """Pose trajectory of a G1 clip.  ``root_quat_wxyz`` is stored as given (sign convention of the source is preserved)."""
    fps: float
    joint_pos: np.ndarray        # (T,29)  G1 SDK joint order
    root_pos: np.ndarray         # (T,3)
    root_quat_wxyz: np.ndarray   # (T,4)
    meta: dict = field(default_factory=dict)
    _loaded: dict | None = field(default=None, repr=False, compare=False)

    # ---------------------------------------------------------------- basics
    def __post_init__(self):
        self.joint_pos = np.asarray(self.joint_pos, np.float64); self.root_pos = np.asarray(self.root_pos, np.float64)
        self.root_quat_wxyz = np.asarray(self.root_quat_wxyz, np.float64); self.fps = float(self.fps)
        T = len(self.joint_pos)
        if self.joint_pos.shape != (T, 29) or self.root_pos.shape != (T, 3) or self.root_quat_wxyz.shape != (T, 4):
            raise ValueError(f"Motion shapes: joint_pos {self.joint_pos.shape}, root_pos {self.root_pos.shape}, root_quat {self.root_quat_wxyz.shape}")

    @property
    def num_frames(self) -> int:
        return int(self.joint_pos.shape[0])

    T = num_frames

    @property
    def duration(self) -> float:
        return self.num_frames / self.fps

    def copy(self) -> "Motion":
        meta = dict(self.meta)
        meta["extra_fields"] = {k: np.array(v) for k, v in meta.get("extra_fields", {}).items()}
        meta["steps"] = list(meta.get("steps", [])); meta["params"] = json.loads(json.dumps(meta.get("params", {}), default=str))
        return Motion(self.fps, self.joint_pos.copy(), self.root_pos.copy(), self.root_quat_wxyz.copy(), meta)

    def replace(self, joint_pos=None, root_pos=None, root_quat_wxyz=None) -> "Motion":
        m = self.copy()
        if joint_pos is not None: m.joint_pos = np.asarray(joint_pos, np.float64)
        if root_pos is not None: m.root_pos = np.asarray(root_pos, np.float64)
        if root_quat_wxyz is not None: m.root_quat_wxyz = np.asarray(root_quat_wxyz, np.float64)
        Motion.__post_init__(m)
        return m

    def pose_digest(self) -> str:
        h = hashlib.sha256()
        h.update(np.float64(self.fps).tobytes())
        for a in (self.joint_pos, self.root_pos, self.root_quat_wxyz):
            h.update(np.ascontiguousarray(a, np.float64).tobytes())
        return h.hexdigest()

    def sha256(self) -> str:
        """sha256 of the CONTENT (fps + float64 pose arrays) - independent of file format / provenance.  File hashes: ``meta['source_sha256']`` / ``sha256_file``."""
        return self.pose_digest()

    # ---------------------------------------------------------------- load
    @classmethod
    def load(cls, npz, strip_padding: str | bool = "auto") -> "Motion":
        """Read a native NPZ.  ``strip_padding``: 'auto' (strip when the file name ends in ``_padded`` and the 50-frame ends are exact holds), True (require), False."""
        path = Path(npz)
        with np.load(path, allow_pickle=True) as z:
            f = {k: z[k] for k in z.files}
        for k in ("fps", "joint_pos", "body_pos_w", "body_quat_w"):
            if k not in f:
                raise ValueError(f"{path}: missing key {k}")
        T = f["joint_pos"].shape[0]
        lo, hi = 0, T
        want = strip_padding is True or (strip_padding == "auto" and path.stem.endswith("_padded"))
        if want:
            n = PAD_FRAMES
            ok = T > 2 * n + 1 and all(np.array_equal(f[k][:n + 1], np.repeat(f[k][:1], n + 1, 0)) and np.array_equal(f[k][-n - 1:], np.repeat(f[k][-1:], n + 1, 0)) for k in POS_KEYS)
            ok = ok and all(not np.any(f[k][:n]) and not np.any(f[k][-n:]) for k in VEL_KEYS if k in f)
            if ok:
                lo, hi = n, T - n
            elif strip_padding is True:
                raise ValueError(f"{path}: not a {n}-frame hold-padded clip")
        sl = slice(lo, hi)
        extra = {}
        for k, v in f.items():
            if k in STD_KEYS:
                continue
            v = np.asarray(v)
            extra[k] = v[sl] if (v.ndim >= 1 and v.shape[0] == T and k not in ("joint_names", "body_names")) else v
        meta = dict(source_npz=str(path.resolve()), source_sha256=sha256_file(path), pad_stripped=int(lo), extra_fields=extra, steps=[], params={},
                    input_fps=np.asarray(f["input_fps"]) if "input_fps" in f else None, root_z_offset_m=np.asarray(f["root_z_offset_m"]) if "root_z_offset_m" in f else None,
                    source=np.asarray(f["source"]) if "source" in f else None, fps_array=np.asarray(f["fps"]),
                    joint_names=np.asarray(f["joint_names"]) if "joint_names" in f else None, body_names=np.asarray(f["body_names"]) if "body_names" in f else None)
        if PROVENANCE_KEY in f:
            try:
                meta["parent_provenance"] = json.loads(_as_str(f[PROVENANCE_KEY]))
            except Exception:  # noqa: BLE001
                meta["parent_provenance"] = None
            extra.pop(PROVENANCE_KEY, None)
        m = cls(float(np.asarray(f["fps"]).reshape(-1)[0]), f["joint_pos"][sl], f["body_pos_w"][sl, 0], f["body_quat_w"][sl, 0], meta)
        m._loaded = dict(digest=m.pose_digest(), joint_pos=f["joint_pos"][sl], body_pos_w=f["body_pos_w"][sl], body_quat_w=f["body_quat_w"][sl],
                         joint_vel=f["joint_vel"][sl] if "joint_vel" in f else None, body_lin_vel_w=f["body_lin_vel_w"][sl] if "body_lin_vel_w" in f else None,
                         body_ang_vel_w=f["body_ang_vel_w"][sl] if "body_ang_vel_w" in f else None)
        return m

    # ---------------------------------------------------------------- FK
    def fk(self):
        """Recomputed MuJoCo FK -> (body_pos_w (T,30,3), body_quat_w (T,30,4 wxyz)), float64."""
        from . import kin
        return kin.fk_poses(self.root_pos, self.root_quat_wxyz, self.joint_pos)

    def body_states(self, prefer_stored: bool = True):
        """(P, Q) float64.  For a motion that was loaded from an NPZ and not modified since, the STORED body states are returned (they are what the C-stream labels were
        computed from); otherwise FK is recomputed."""
        if prefer_stored and self._loaded is not None and self._loaded["digest"] == self.pose_digest():
            return self._loaded["body_pos_w"].astype(np.float64), self._loaded["body_quat_w"].astype(np.float64)
        return self.fk()

    def velocities(self):
        """float64 (root_lin_vel_w, root_ang_vel_w, joint_vel) in the video2robot convention."""
        from ..motion_fk import so3_derivative
        dt = 1.0 / self.fps
        quat = self.root_quat_wxyz / np.linalg.norm(self.root_quat_wxyz, axis=-1, keepdims=True)
        if self.num_frames >= 2:
            lin, jvel = np.gradient(self.root_pos, dt, axis=0), np.gradient(self.joint_pos, dt, axis=0)
        else:
            lin, jvel = np.zeros_like(self.root_pos), np.zeros_like(self.joint_pos)
        return lin, so3_derivative(quat, dt), jvel

    def fields(self) -> dict:
        """Native-schema dict (float32 per-frame arrays), velocities and body states recomputed."""
        from ..motion_fk import G1_JOINT_NAMES, ResampledMotion, forward_kinematics, load_g1_model
        model = load_g1_model()
        quat = self.root_quat_wxyz / np.linalg.norm(self.root_quat_wxyz, axis=-1, keepdims=True)
        lin, ang, jvel = self.velocities()
        rm = ResampledMotion(self.fps, self.root_pos, quat, self.joint_pos, lin, ang, jvel)
        b = forward_kinematics(model, rm)
        mt = self.meta
        out = {"fps": np.array([self.fps], dtype=np.float32), "joint_pos": self.joint_pos.astype(np.float32), "joint_vel": jvel.astype(np.float32),
               "body_pos_w": b.pos_w.astype(np.float32), "body_quat_w": b.quat_w.astype(np.float32), "body_lin_vel_w": b.lin_vel_w.astype(np.float32), "body_ang_vel_w": b.ang_vel_w.astype(np.float32),
               "joint_names": np.array(G1_JOINT_NAMES), "body_names": np.array(b.body_names)}
        for k in ("source", "input_fps", "root_z_offset_m"):
            if mt.get(k) is not None:
                out[k] = np.asarray(mt[k])
        for k, v in mt.get("extra_fields", {}).items():
            out[k] = np.asarray(v)
        return out

    def fields_stored(self) -> dict:
        """Native-schema dict assembled from the arrays exactly as loaded (only valid while the pose is unmodified)."""
        L, mt = self._loaded, self.meta
        out = {"fps": np.asarray(mt["fps_array"]), "joint_pos": L["joint_pos"], "joint_vel": L["joint_vel"],
               "body_pos_w": L["body_pos_w"], "body_quat_w": L["body_quat_w"], "body_lin_vel_w": L["body_lin_vel_w"], "body_ang_vel_w": L["body_ang_vel_w"],
               "joint_names": mt["joint_names"], "body_names": mt["body_names"]}
        for k in ("source", "input_fps", "root_z_offset_m"):
            if mt.get(k) is not None:
                out[k] = np.asarray(mt[k])
        for k, v in mt.get("extra_fields", {}).items():
            out[k] = np.asarray(v)
        return out

    # ---------------------------------------------------------------- save
    def provenance(self, extra: dict | None = None) -> dict:
        g = git_head()
        p = dict(tool="pmpipe.motionproc", source_npz=self.meta.get("source_npz"), source_npz_sha256=self.meta.get("source_sha256"), steps=list(self.meta.get("steps", [])),
                 params=self.meta.get("params", {}), code_head=g["head"], code_dirty=g["dirty"], parent_provenance=self.meta.get("parent_provenance"),
                 label_version=self.meta.get("label_version"), frames=self.num_frames, fps=self.fps)
        if extra:
            p.update(extra)
        return json.loads(json.dumps(p, default=str))

    def save(self, path, padded: bool = True, provenance: dict | None = None, padded_layout: str = "dir", pad: int = PAD_FRAMES, recompute: bool | None = None) -> dict:
        """Write ``path`` (native NPZ) and, when ``padded``, the padded training clip.

        ``recompute``: None (auto) = velocities / body states are recomputed from the pose (np.gradient + SO(3) central difference + MuJoCo FK, video2robot convention) EXCEPT
        when the pose is bit-identical to what was loaded, in which case the stored arrays are written verbatim (``load -> save`` is then bit-exact apart from the additive
        provenance key).  True = always recompute (differs from archived values by <= ~1.1e-5: float32 quantisation of the stored pose, see REPORT).  False = require verbatim.
        padded_layout 'dir' (default): ``<dir of path>/<stem>_padded/<stem>_padded.npz`` (a directory with one clip = usable as ``motion_dir``); 'flat': ``<dir>/<stem>_padded.npz``.
        Returns {'npz': Path, 'padded_npz': Path|None, 'fields': dict}."""
        path = Path(path)
        L = self._loaded
        verbatim = L is not None and L["digest"] == self.pose_digest() and all(L[k] is not None for k in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"))
        if recompute is False and not verbatim:
            raise ValueError("recompute=False needs an unmodified loaded motion")
        if verbatim and recompute is not True:
            fields = self.fields_stored()
        else:
            fields = self.fields()
        fields[PROVENANCE_KEY] = np.array(json.dumps(self.provenance(provenance), ensure_ascii=False, sort_keys=True))
        _write_npz(path, fields)
        res = dict(npz=path, padded_npz=None, fields=fields)
        if padded:
            pf = pad_fields(fields, pad)
            pp = path.parent / f"{path.stem}_padded" / f"{path.stem}_padded.npz" if padded_layout == "dir" else path.parent / f"{path.stem}_padded.npz"
            _write_npz(pp, pf); res["padded_npz"] = pp
        return res


def _write_npz(path: Path, fields: dict):
    """Uncompressed NPZ via tmp file + rename (readable by numpy and the C++/cnpy deploy chain)."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **fields)
    os.replace(tmp, path)


def pad_fields(fields: dict, n: int = PAD_FRAMES) -> dict:
    """Padded training clip: hold first / last pose for n frames, velocities zero (same recipe as ``pm prepare`` / ``prepare.make_padded``)."""
    T = fields["joint_pos"].shape[0]
    out = {k: np.asarray(v).copy() for k, v in fields.items()}
    for k in POS_KEYS:
        a = fields[k]; out[k] = np.concatenate([np.repeat(a[:1], n, 0), a, np.repeat(a[-1:], n, 0)], 0)
    for k in VEL_KEYS:
        a = fields[k]; z = np.zeros_like(a[:1]).repeat(n, 0); out[k] = np.concatenate([z, a, z], 0)
    for k, v in fields.items():
        v = np.asarray(v)
        if k not in POS_KEYS and k not in VEL_KEYS and k not in STD_KEYS and k != PROVENANCE_KEY and v.ndim >= 1 and v.shape[0] == T:
            out[k] = np.concatenate([np.repeat(v[:1], n, 0), v, np.repeat(v[-1:], n, 0)], 0)
    return out


def load_npz_fields(path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}

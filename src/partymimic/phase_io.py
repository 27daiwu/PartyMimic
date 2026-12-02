"""V2.8 (T1) phase sidecar I/O: `X.phase.npz` next to a motion clip (written by pmpipe.motionproc; numpy only, no torch / MuJoCo).

Placement rule = ``pmpipe.motionproc.phase.sidecar_path`` (copied, not imported: ``src/partymimic`` never imports ``pipeline/``; tests assert they agree): ``X.npz`` ->
``X.phase.npz`` in the same directory, except a clip that lives alone in a directory of the same stem (``<d>/X_padded/X_padded.npz``) whose sidecar sits NEXT TO
that directory (``<d>/X_padded.phase.npz``: a second ``*.npz`` in a motion directory would break every ``motion_dir/*.npz`` glob).

Arrays (BRIEF): fps, phase (T,) int8 [0 support, 1 takeoff, 2 flight, 3 landing], sub (T,), flight_id (T,) int16 [-1 none], contact (T,2) bool [left, right],
contact_prob (T,2), ground (T,) m, com (T,3), com_vel (T,3), ang_mom (T,3), meta (JSON string).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PH_SUPPORT, PH_TAKEOFF, PH_FLIGHT, PH_LANDING = 0, 1, 2, 3
REQUIRED = ("fps", "phase", "contact", "ground", "com", "flight_id")


def sidecar_path(npz) -> Path:
    p = Path(npz)
    if p.parent.name == p.stem and p.stem.endswith("_padded"):
        return p.parent.parent / f"{p.stem}.phase.npz"
    return p.with_name(p.stem + ".phase.npz")


def find_sidecar(npz, phase_dir: str | None = None) -> Path | None:
    """`phase_dir/<stem>.phase.npz` first (explicit override, e.g. a read-only motion tree), then the standard placement."""
    p = Path(npz)
    cands = []
    if phase_dir:
        cands.append(Path(phase_dir) / f"{p.stem}.phase.npz")
    cands += [p.with_name(p.stem + ".phase.npz"), sidecar_path(p)]
    for c in cands:
        if c.is_file():
            return c
    return None


def read_sidecar(path, n_frames: int, src_fps: float | None = None) -> dict:
    """Load and validate; the frame count must equal the motion's own (source-rate) frame count."""
    z = np.load(str(path), allow_pickle=True)
    miss = [k for k in REQUIRED if k not in z.files]
    if miss:
        raise ValueError(f"{path}: sidecar lacks {miss}")
    d = {k: np.asarray(z[k]) for k in z.files if k != "meta"}
    T = len(d["phase"])
    if T != n_frames:
        raise ValueError(f"{path}: {T} phase frames vs {n_frames} motion frames (sidecar made for another clip / padding?)")
    fps = float(np.ravel(d["fps"])[0])
    if src_fps is not None and abs(fps - src_fps) > 1e-3:
        raise ValueError(f"{path}: sidecar fps {fps} vs motion fps {src_fps}")
    try:
        d["meta"] = json.loads(str(z["meta"])) if "meta" in z.files else {}
    except Exception:
        d["meta"] = {"unparsed": str(z["meta"])[:200]}
    for k in ("contact_prob", "com_vel", "ang_mom"):
        if k not in d:
            d[k] = np.zeros_like(d["com"]) if k != "contact_prob" else d["contact"].astype(np.float32)
    return d


def resample_sidecar(d: dict, t: np.ndarray) -> dict:
    """The MotionLib's 50 Hz resampling (frame positions t in source frames): discrete labels -> nearest source frame, continuous -> linear. Identity when t = 0..T-1."""
    T = len(d["phase"])
    near = np.clip(np.floor(t + 0.5).astype(np.int64), 0, T - 1)
    i0 = np.clip(np.floor(t).astype(np.int64), 0, T - 2) if T > 1 else np.zeros_like(near)
    a = np.clip(t - i0, 0.0, 1.0)[:, None] if T > 1 else np.zeros((len(t), 1))
    lin = lambda x: (x[i0] * (1 - a) + x[np.minimum(i0 + 1, T - 1)] * a).astype(np.float32)  # noqa: E731
    return dict(
        phase=d["phase"][near].astype(np.int64),
        flight_id=d["flight_id"][near].astype(np.int64),
        contact=d["contact"][near].astype(np.float32),
        contact_prob=lin(d["contact_prob"].astype(np.float32)),
        ground=lin(d["ground"].astype(np.float32)[:, None])[:, 0],
        com=lin(d["com"].astype(np.float32)),
        com_vel=lin(d["com_vel"].astype(np.float32)),
        ang_mom=lin(d["ang_mom"].astype(np.float32)),
    )


def describe(meta: dict) -> str:
    return f"label {meta.get('label_version', '?')} src_sha {str(meta.get('source_npz_sha256', '?'))[:8]} head {str(meta.get('code_head', '?'))[:8]}"


__all__ = ["sidecar_path", "find_sidecar", "read_sidecar", "resample_sidecar", "describe", "PH_SUPPORT", "PH_TAKEOFF", "PH_FLIGHT", "PH_LANDING"]

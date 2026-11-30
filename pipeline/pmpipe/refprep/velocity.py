"""refprep.velocity - local, smooth joint-velocity limiting (frame count / fps unchanged).

For every joint with a known hardware limit v_lim, frames whose speed exceeds ratio*v_lim (speed = max(|central gradient|, |forward difference|); the central gradient is what the
npz `joint_vel` holds, the forward difference is how an external QA sees a one-frame spike) are repaired LOCALLY: the joint trajectory in a window around the violating run is
blended towards a Gaussian-smoothed copy (sigma escalated 1, 1.5, 2 ... frames until the window meets the limit), with a Hann taper so that the correction fades to zero
outside the window.  Nothing else changes (other joints, other frames).  After the pass the result is verified: no frame exceeds the threshold, and no frame that was
below the threshold before is above it now (reported as `new_exceed_frames`).  The effect on the end-effector trajectory is measured by the caller (FK).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def speed(q, dt):
    """(T,) or (T,J) conservative speed: max(|central|, |forward|)."""
    q = np.asarray(q, float); c = np.gradient(q, dt, axis=0); f = np.empty_like(q); f[:-1] = np.diff(q, axis=0) / dt; f[-1] = f[-2]
    return np.maximum(np.abs(c), np.abs(f))


def _segments(idx, gap=3):
    segs = []
    for i in idx:
        if segs and i - segs[-1][1] <= gap:
            segs[-1][1] = i
        else:
            segs.append([i, i])
    return segs


def limit_one(x, dt, thr, max_sigma=12.0, step=0.5):
    """x (T,) -> (x_new, info)"""
    T = len(x); x = x.copy(); info = dict(segments=[], unresolved=0)
    for _ in range(6):
        s = speed(x, dt); viol = np.where(s > thr + 1e-9)[0]
        if len(viol) == 0:
            break
        progressed = False
        for a, b in _segments(viol):
            best = None
            for sigma in np.arange(1.0, max_sigma + 1e-9, step):
                m = int(np.ceil(3 * sigma)); xs = gaussian_filter1d(x, sigma, mode="nearest")
                core = np.zeros(T); core[max(0, a - m):min(T, b + m + 1)] = 1.0
                win = np.hanning(2 * m + 3)[1:-1]; w = np.clip(np.convolve(core, win / win.sum(), "same"), 0, 1)
                xn = x + w * (xs - x); lo, hi = max(0, a - 2 * m - 2), min(T, b + 2 * m + 3)
                ok = speed(xn[lo:hi], dt).max() <= thr + 1e-9 if hi - lo > 2 else True
                best = (xn, sigma, ok)
                if ok:
                    break
            x, sigma, ok = best; progressed = True
            info["segments"].append(dict(frames=[int(a), int(b)], sigma_frames=float(sigma), resolved=bool(ok)))
        if not progressed:
            break
    s = speed(x, dt); info["unresolved"] = int((s > thr + 1e-9).sum())
    return x, info


def limit(q, fps, vlim, ratio=0.9, names=None, max_sigma=12.0):
    """q (T,J) -> (q_new, info).  vlim (J,) with 0 = no limit."""
    dt = 1.0 / fps; q = np.asarray(q, float); qn = q.copy(); info = dict(ratio=ratio, joints={})
    s0 = speed(q, dt)
    for j in range(q.shape[1]):
        if vlim[j] <= 0:
            continue
        thr = ratio * vlim[j]
        if s0[:, j].max() <= thr + 1e-9:
            continue
        x, ji = limit_one(q[:, j], dt, thr, max_sigma)
        qn[:, j] = x
        ji.update(max_speed_before=float(s0[:, j].max()), max_speed_after=float(speed(x, dt).max()), threshold=float(thr), max_change_rad=float(np.abs(x - q[:, j]).max()),
                  frames_over_before=int((s0[:, j] > thr + 1e-9).sum()))
        info["joints"][names[j] if names is not None else str(j)] = ji
    s1 = speed(qn, dt); thr_all = ratio * np.where(vlim > 0, vlim, np.inf)
    info["frames_over_before"] = int((s0 > thr_all).any(1).sum()); info["frames_over_after"] = int((s1 > thr_all + 1e-9).any(1).sum())
    info["new_exceed_frames"] = int(((s1 > thr_all + 1e-9) & ~(s0 > thr_all)).any(1).sum())
    info["max_change_rad"] = float(np.abs(qn - q).max())
    return qn, info

"""synthetic g1mj dance with KNOWN ground truth for the contact_refine tests (no result files needed).

Truth: marching in place (single-support phases with the stance foot planted exactly: lowest sole point at z=0 and fixed in xy), mirrored-leg double-support hand-overs, one ballistic jump
(both feet in the air, root follows z = z0 + v t - g t^2/2 with constant joints => CoM acceleration exactly -9.81), arms waving (upper-body style that must not change).
corrupt(): adds what the video retargeting adds: a slowly varying hover/ground offset on the root height, cumulative root-xy skating drift, plus small joint noise-free.
"""
from __future__ import annotations

import numpy as np

from pmpipe.contact_refine import geometry as Gm

FPS = 50.0


def _stance_cfg(q, side, sway, bend):
    q = q.copy(); li = Gm.leg_idx(side); q[li[0]] += -0.10 * bend; q[li[3]] += 0.25 * bend; q[li[4]] += -0.15 * bend; q[li[1]] += (0.05 if side == 0 else -0.05) * sway
    return q


def make_truth(n_steps=6, step_frames=40, jump=True, seed=0):
    rng = np.random.default_rng(seed); ji = Gm.joint_index(); base = np.zeros(29)
    for s in (0, 1):
        li = Gm.leg_idx(s); base[li[0]] = -0.2; base[li[3]] = 0.45; base[li[4]] = -0.25
    qs, mode = [], []  # mode: 0 left stance, 1 right stance, 2 flight, 3 double (hold)
    hold = 25
    for _ in range(hold): qs.append(base.copy()); mode.append(3)
    for k in range(n_steps):
        stance = k % 2  # 0 -> left planted, right swings
        swing = 1 - stance
        for i in range(step_frames):
            u = i / step_frames; q = base.copy(); lift = np.sin(np.pi * u) ** 2
            sl = Gm.leg_idx(swing); st = Gm.leg_idx(stance)
            q[sl[0]] += -0.45 * lift; q[sl[3]] += 0.9 * lift; q[sl[4]] += -0.35 * lift
            sway = np.sin(np.pi * u) * (1 if stance == 0 else -1); q[st[1]] += (0.04 if stance == 0 else -0.04) * np.sin(np.pi * u) * 1.0; q[st[3]] += 0.10 * np.sin(np.pi * u); q[st[0]] += -0.05 * np.sin(np.pi * u)
            qs.append(q); mode.append(stance)
        if jump and k == n_steps // 2 - 1:
            for _ in range(10): qs.append(base.copy()); mode.append(3)
            for i in range(15): qs.append(base.copy()); mode.append(2)  # flight (0.30 s)
            for _ in range(10): qs.append(base.copy()); mode.append(3)
    for _ in range(hold): qs.append(base.copy()); mode.append(3)
    q = np.array(qs); mode = np.array(mode); T = len(q)
    # arms: wave (style)
    t = np.arange(T) / FPS
    for nm, a, f in (("left_shoulder_pitch_joint", 0.6, 0.7), ("right_shoulder_roll_joint", -0.5, 0.5), ("left_elbow_joint", 0.5, 1.1), ("waist_yaw_joint", 0.15, 0.4), ("right_wrist_pitch_joint", 0.4, 1.3)):
        q[:, ji[nm]] += a * np.sin(2 * np.pi * f * t)
    rq = np.tile([1.0, 0, 0, 0], (T, 1)); rp = np.zeros((T, 3))
    F = Gm.fk(np.zeros((T, 3)), rq, q); sole = F["sole"]; low = (sole[..., 2] - F["radius"])  # root at origin
    anchors = {}
    for i in range(T):
        m = mode[i]
        if m in (0, 1):
            f = m; j = int(np.argmin(low[i, f])); key = (f, i // 100000)
            rp[i, 2] = -low[i, f, j]
        else:
            rp[i, 2] = -low[i].min()
    # hold/double frames: both feet at the same height by symmetry; xy anchoring: stance foot lowest sample's xy kept constant per stance phase
    cur = {}
    prev = None
    for i in range(T):
        m = mode[i]
        if m in (0, 1):
            f = m; j = int(np.argmin(low[i, f] + 1e-9 * np.arange(14)))
            if prev != (m, "run"):
                pass
            P = sole[i, f, j, :2]
            if not (prev is not None and prev[0] == m and prev[1] == i - 1): cur[m] = None
            if cur.get(m) is None:
                anchor_world = (rp[i - 1, :2] + sole[i - 1, f, j, :2]) if i > 0 else P  # continue from the previous frame's world foot position (mirrored hand-over keeps it)
                cur[m] = (anchor_world, j)
            rp[i, :2] = cur[m][0] - sole[i, f, cur[m][1], :2]
            prev = (m, i)
        else:
            rp[i, :2] = rp[i - 1, :2] if i else 0
            prev = (m, i)
    # ballistic flight root z
    fl = np.where(mode == 2)[0]
    if len(fl):
        i0 = fl[0] - 1; z0 = rp[i0, 2]; v0 = 9.81 * (len(fl) + 1) / FPS / 2
        for k, i in enumerate(fl): tt = (k + 1) / FPS; rp[i, 2] = z0 + v0 * tt - 0.5 * 9.81 * tt * tt
        for i in range(fl[-1] + 1, min(T, fl[-1] + 3)): pass
        # landing: after flight the hold frames use the support formula already (z from lowest foot) -> continuity error of a few mm is part of the truth
    return dict(root_p=rp, root_q=rq, q=q, mode=mode, fps=FPS)


def corrupt(tr, hover_mm=35.0, drift_mm=25.0, skate=0.15):
    T = len(tr["q"]); t = np.arange(T) / FPS; rp = tr["root_p"].copy()
    hov = hover_mm / 1000 + drift_mm / 1000 * np.sin(2 * np.pi * 0.12 * t + 0.7)
    rp[:, 2] += hov
    v = skate * np.stack([np.sin(2 * np.pi * 0.3 * t), np.cos(2 * np.pi * 0.2 * t)], 1)  # m/s skating velocity of the root
    rp[:, :2] += np.cumsum(v, 0) / FPS
    return dict(tr, root_p=rp, hover=hov)


def to_npz(path, m, src_name="synthetic"):
    """write the motion as a prepare-compatible npz (same converter path as `./pm prepare` velocities)."""
    from pmpipe.contact_refine import export
    st = export.recompute_states(m["root_p"], m["root_q"], m["q"], FPS); M = Gm.model()
    out = dict(fps=np.array([FPS], np.float32), joint_names=np.array(M["joint_names"]), body_names=np.array(M["body_names"]), source=np.array(src_name), input_fps=np.array([FPS], np.float32), root_z_offset_m=np.array([0.0]))
    out.update(st); np.savez(path, **out); return path

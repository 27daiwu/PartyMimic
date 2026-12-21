"""Generate the synthetic phase-aware evaluation fixtures in this directory.

No source-video, source-audio or training-run data is used: the five clips are
analytic root trajectories / orientations with known phases, and the training
log is a constant-term synthetic series.  Run this script after changing the
fixture design; the unit tests consume the generated files.

    python pipeline/tests/fixtures/evalpa/make_fixtures.py
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
PAD = 50


def smooth(t, a, b):
    x = np.clip((t - a) / (b - a), 0.0, 1.0)
    return x * x * x * (10 + x * (-15 + 6 * x))


def q_yaw_pitch(yaw, pitch):
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    return np.stack([cy * cp, cy * sp, sy * sp, sy * cp], -1)


def clip(T, phase_ranges, pitch_fn, yaw_fn, z_fn, contact_flights):
    t = np.arange(T, dtype=float)
    phase = np.zeros(T, np.int8)
    for a, b, v in phase_ranges:
        phase[a:b] = v
    root_q = q_yaw_pitch(yaw_fn(t), pitch_fn(t))
    root_p = np.zeros((T, 3), float)
    root_p[:, 2] = z_fn(t)
    contact = np.ones((T, 2), bool)
    for a, b in contact_flights:
        contact[a:b] = False
    return dict(root_p=root_p.astype(np.float32), root_q=root_q.astype(np.float32), phase=phase,
                com=root_p.astype(np.float32), contact=contact)


def make_clips():
    out = {}
    # FLIP_A: 327 frames; take-off at dance frame 100; a 180-degree turn during the flip.
    T = 327
    z = lambda t: 0.75 + 0.30 * smooth(t, 150, 160) * (1 - smooth(t, 200, 250))
    pitch = lambda t: 1.558 * smooth(t, 150, 175) * (1 - smooth(t, 235, 275))
    yaw = lambda t: 1.6 * np.pi * smooth(t, 150, 275)
    out['FLIP_A'] = clip(T, [(150, 170, 1), (170, 250, 2), (250, 275, 3)], pitch, yaw, z, [(170, 250)])

    # FLIP_B: 272 frames; take-off at dance frame 50; pelvis dips to 0.352 m during the launch.
    T = 272
    z = lambda t: (0.75 - 0.398 * smooth(t, 100, 108) * (1 - smooth(t, 108, 120))
                   + 0.30 * smooth(t, 120, 130) * (1 - smooth(t, 150, 170)))
    pitch = lambda t: 2.934 * smooth(t, 100, 130) * (1 - smooth(t, 155, 195))
    yaw = lambda t: 1.2 * np.pi * smooth(t, 100, 200)
    out['FLIP_B'] = clip(T, [(100, 120, 1), (120, 170, 2), (170, 195, 3)], pitch, yaw, z, [(120, 170)])

    # HOP_A: 1944 frames; two small flights. Upright pelvis (max tilt 0.45 rad), so the legacy rule accepts it.
    T = 1944
    z = lambda t: (0.75 + 0.35 * (smooth(t, 270, 276) * (1 - smooth(t, 304, 310))
                                  + smooth(t, 720, 726) * (1 - smooth(t, 764, 770))))
    pitch = lambda t: 0.45 * (smooth(t, 250, 270) * (1 - smooth(t, 290, 310))
                              + smooth(t, 700, 720) * (1 - smooth(t, 740, 770)))
    yaw = lambda t: 0.6 * np.pi * smooth(t, 200, 400) + 0.6 * np.pi * smooth(t, 650, 850)
    out['HOP_A'] = clip(T, [(250, 270, 1), (270, 310, 2), (310, 335, 3), (700, 720, 1), (720, 770, 2), (770, 795, 3)],
                        pitch, yaw, z, [(270, 310), (720, 770)])

    # UPRIGHT_A / B: support-only clips with a slow yaw turn (>15 deg so rotation retention is defined).
    for name, T in (('UPRIGHT_A', 1009), ('UPRIGHT_B', 2371)):
        out[name] = clip(T, [], lambda t: 0.0 * t, lambda t: 0.4 * np.pi * smooth(t, 0, T - 1),
                         lambda t: np.full_like(t, 0.75), [])
    return out


def write_clips():
    clips = make_clips()
    arrays = {}
    for name, c in clips.items():
        for key in ('root_p', 'root_q', 'phase', 'com', 'contact'):
            arrays[f'{name}__{key}'] = c[key]
    np.savez(OUT / 'synthetic_refs.npz', **arrays)
    return clips


def write_log():
    rows = []
    for i, it in enumerate(range(25, 4001, 25)):
        rows.append(dict(iteration=it, wm_loss=0.1, pi_loss=-9.0, v_loss=0.01, imag_rew=0.3, sim_rew=0.4,
                         pi_gradnorm=3.0, term_frac=0.747 + 0.003 * math.sin(2 * math.pi * i / 40.0)))
    with open(OUT / 'train_log_min.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['iteration', 'wm_loss', 'pi_loss', 'v_loss', 'imag_rew', 'sim_rew',
                                          'pi_gradnorm', 'term_frac'])
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    write_clips()
    write_log()
    print('wrote synthetic_refs.npz and train_log_min.csv in', OUT)

"""postprocess.figure - before/after time-series PNG (foot clearance, slip, root height / xy, joint velocity, ankle roll, contact-state bands, CoM + airborne windows, size of the change)."""
from __future__ import annotations

import numpy as np

from ..refprep import velocity as VE
from ..refprep.common import joint_limits, load_vel_lim

BAND = {0: "#d9534f", 1: "#5cb85c", 2: "#f0ad4e", 3: "#337ab7"}  # swing, support, uncertain, FLIGHT


def slip_per_frame(series, k):
    s, o = series[f"slip{k}"], series[f"o{k}"]; v = np.where(o, s, 0).max(axis=(1, 2)); return np.r_[0.0, v]


def figure(title, arr, doc, path, params=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    M0, M1, A0, A1, S = arr["M0"], arr["M1"], arr["A0"], arr["A1"], arr["series"]; fps = M0["fps"]; T = len(M0["q"]); t = np.arange(T) / fps; vl = load_vel_lim(params); known = vl > 0
    wins = doc["windows_before"]; lo, hi = joint_limits(); names = M0["joint_names"]; idx = {n: i for i, n in enumerate(names)}
    fig, ax = plt.subplots(3, 3, figsize=(19, 11.5))
    shade = lambda a: [a.axvspan(w["start"] / fps, w["end"] / fps, color="#337ab7", alpha=0.12, lw=0) for w in wins]
    a = ax[0, 0]
    for f, c, n in ((0, "C0", "L"), (1, "C3", "R")):
        a.plot(t, A0["low"][:, f] * 1000, c + "-", lw=0.7, alpha=0.45, label=f"{n} before"); a.plot(t, A1["low"][:, f] * 1000, c + "-", lw=1.1, label=f"{n} after")
    a.axhline(0, color="k", lw=0.6); a.set_ylim(-15, 90); a.set_title("lowest sole point over z=0 (mm): floating / penetration"); a.legend(fontsize=6, ncol=2); shade(a)
    a = ax[0, 1]; a.plot(t, np.minimum(slip_per_frame(S, 0), 1.2), color="0.5", lw=0.8, label="before"); a.plot(t, np.minimum(slip_per_frame(S, 1), 1.2), color="C2", lw=0.9, label="after")
    a.set_title("contact-point slip on stance frames (m/s, clipped 1.2)"); a.legend(fontsize=6); shade(a)
    a = ax[0, 2]; a.plot(t, M0["root_p"][:, 2], color="0.5", label="before"); a.plot(t, M1["root_p"][:, 2], color="C2", label="after"); a.set_title("root height (m)"); a.legend(fontsize=6); shade(a)
    a = ax[1, 0]; a.plot(M0["root_p"][:, 0], M0["root_p"][:, 1], color="0.5", label="before"); a.plot(M1["root_p"][:, 0], M1["root_p"][:, 1], color="C2", label="after"); a.axis("equal"); a.set_title("root XY (m)"); a.legend(fontsize=6)
    a = ax[1, 1]; r0 = (VE.speed(M0["q"], 1 / fps)[:, known] / vl[known]).max(1); r1 = (VE.speed(M1["q"], 1 / fps)[:, known] / vl[known]).max(1)
    a.plot(t, r0, color="0.5", lw=0.8, label="before"); a.plot(t, r1, color="C2", lw=0.9, label="after"); a.axhline(1.0, color="k", ls="--", lw=0.8); a.axhline(0.9, color="gray", ls=":", lw=0.8)
    a.set_title("max joint speed / hardware limit (1.0 = limit, 0.9 = target)"); a.legend(fontsize=6); shade(a)
    a = ax[1, 2]
    for n, c in (("left_ankle_roll_joint", "C0"), ("right_ankle_roll_joint", "C3")):
        i = idx[n]; a.plot(t, M0["q"][:, i], c + "-", lw=0.7, alpha=0.45); a.plot(t, M1["q"][:, i], c + "-", lw=1.1, label=n.split("_")[0] + " roll")
    for v in (lo[idx["left_ankle_roll_joint"]], hi[idx["left_ankle_roll_joint"]]):
        a.axhline(v, color="k", ls="--", lw=0.8)
    a.set_title("ankle roll (thin = before, dashed = hardware limit)"); a.legend(fontsize=6)
    a = ax[2, 0]
    for k, (lab, ph) in enumerate((("before L", arr["ph0"][:, 0]), ("before R", arr["ph0"][:, 1]), ("after L", arr["ph1"][:, 0]), ("after R", arr["ph1"][:, 1]))):
        y = 3 - k; i = 0
        while i < T:
            j = i
            while j < T and ph[j] == ph[i]:
                j += 1
            a.fill_between([i / fps, j / fps], y - 0.4, y + 0.4, color=BAND[int(ph[i])], lw=0); i = j
        a.text(-0.01 * t[-1], y, lab, ha="right", va="center", fontsize=7)
    a.set_yticks([]); a.set_title("contact phases: red swing | green support | amber uncertain | blue FLIGHT"); a.set_xlim(0, t[-1]); shade(a)
    a = ax[2, 1]; a.plot(t, A0["F"]["com"][:, 2], color="0.5", label="CoM z before"); a.plot(t, A1["F"]["com"][:, 2], color="C2", label="CoM z after"); a.set_title("CoM height (m); blue = flight / airborne window"); a.legend(fontsize=6); shade(a)
    a = ax[2, 2]; dq = np.degrees(np.abs(M1["q"] - M0["q"])); a.plot(t, dq.max(1), label="max |dq| any joint (deg)"); a.plot(t, np.degrees(np.abs(M1["q"] - M0["q"])[:, :12]).max(1), lw=0.8, label="legs")
    a.plot(t, np.linalg.norm(M1["root_p"] - M0["root_p"], axis=1) * 1000, lw=0.8, label="|d root| (mm)"); a.set_title("size of the change"); a.legend(fontsize=6); shade(a)
    for x in ax.flat:
        if x is not ax[1, 0]:
            x.grid(alpha=0.3)
        if x not in (ax[1, 0],):
            x.set_xlabel("t (s)", fontsize=7)
    fig.suptitle(title, fontsize=11); fig.tight_layout(); fig.savefig(path, dpi=90); plt.close(fig)
    return path

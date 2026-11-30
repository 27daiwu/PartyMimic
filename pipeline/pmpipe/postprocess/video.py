"""postprocess.video - optional side-by-side ORIGINAL vs POST-PROCESSED kinematic replay (--video), reusing contact_refine.video.render (MuJoCo EGL; no GPU)."""
from __future__ import annotations

import numpy as np

from ..contact_refine import diagnostics as D, video as V
from .figure import slip_per_frame  # noqa: F401


def render(arr, path, lo=None, hi=None, step=2, play_fps=25, title="original vs post-processed", wins=None, log=print):
    M0, M1, A0, A1, S = arr["M0"], arr["M1"], arr["A0"], arr["A1"], arr["series"]; T = len(M0["q"])
    s0, o0, s1, o1 = S["slip0"], S["o0"], S["slip1"], S["o1"]
    ser = dict(low0=A0["low"], e1=A1["low"], o0=o0, slip0=s0, o1=o1, slip1=s1, root0=M0["root_p"], root1=M1["root_p"], sole0=A0["F"]["sole"], sole1=A1["F"]["sole"], state0=A0["ident"]["state"],
               state1=arr["A1c"]["ident"]["state"], pin=np.zeros((T, 2, 14), bool))
    if lo is None:
        lo, hi = (max(1, wins[0]["start"] - 40), min(T - 1, wins[0]["end"] + 40)) if wins else (1, T - 1)
    tilt = D.tilt_series(M0["root_q"])
    V.render(ser, M0["root_q"], M0["q"], M1["q"], path, int(lo), int(hi), int(step), int(play_fps), title, tilt=tilt, label_note="   | left = original, right = post-processed", titles=("ORIGINAL", "POST-PROCESSED (V2.4)"))
    log("video", path)
    return path

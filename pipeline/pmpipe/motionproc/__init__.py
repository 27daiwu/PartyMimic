"""pmpipe.motionproc - unified motion-processing module (V2.8): load / FK / phase labelling / dynamics diagnostics / (pluggable) refinement and reconstruction.

Entry points: ``motionproc.api.process(npz, out_dir, steps=("phase", "diag"), cfg=None)``, ``python -m pmpipe.motionproc run ...``, ``./pm motionproc <dance>``.
Original NPZ files are never modified: every output is a new file carrying the source sha256, parameters and git HEAD (``mp_provenance`` key / sidecar ``meta``).
"""
from __future__ import annotations

__all__ = ["Motion", "process", "STEPS", "register_step"]


def __getattr__(name):  # lazy: importing the package must stay cheap (no MuJoCo load)
    if name == "Motion":
        from .io import Motion
        return Motion
    if name in ("process", "STEPS", "register_step"):
        from . import api
        return getattr(api, name)
    raise AttributeError(name)

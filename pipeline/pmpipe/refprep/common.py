"""refprep.common - shared constants and motion I/O (prepare-compatible npz; body states recomputed with the SAME converter code as `./pm prepare`)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VERSION = "refprep v1.9.0"
PAD = 50
# hardware velocity limits (deployment policy_params vel_lim; 0 = unknown / not limited: waist roll / pitch) - same table as prepare.qa
VEL_LIM = np.array([32, 32, 32, 20, 37, 37, 32, 32, 32, 20, 37, 37, 32, 0, 0, 37, 37, 37, 37, 37, 22, 22, 37, 37, 37, 37, 37, 22, 22], float)
ANKLE_ROLL = ("left_ankle_roll_joint", "right_ankle_roll_joint")
ANKLE_PITCH = ("left_ankle_pitch_joint", "right_ankle_pitch_joint")


def load_vel_lim(params_txt=None) -> np.ndarray:
    """vel_lim from a deployment policy_params.txt (line `vel_lim 29 ...`) or the built-in table."""
    if params_txt:
        for line in open(params_txt):
            if line.startswith("vel_lim"):
                return np.array([float(x) for x in line.split()[2:]], float)
    return VEL_LIM.copy()


def joint_limits():
    """MuJoCo/URDF hard position limits (lo, hi) of the 29 joints in npz order (== deployment pos_lo/pos_hi)."""
    from ..contact_refine import geometry as Gm
    jr = Gm.model()["jr"]; return jr[:, 0].copy(), jr[:, 1].copy()


def joint_index(names) -> dict:
    return {str(n): i for i, n in enumerate(names)}


def load(path) -> dict:
    from ..contact_refine import geometry as Gm
    return Gm.load_motion(path)


def with_joints(M: dict, q=None, root_p=None, root_q=None) -> dict:
    """copy of the loaded motion with new q / root (joint velocity re-derived with np.gradient like the converter).  root_q (V2.11 dynfeas) = new root orientation (wxyz)."""
    N = dict(M)
    if q is not None:
        N["q"] = np.asarray(q, float); N["jv"] = np.gradient(N["q"], 1.0 / M["fps"], axis=0)
    if root_p is not None:
        N["root_p"] = np.asarray(root_p, float)
    if root_q is not None:
        N["root_q"] = np.asarray(root_q, float)
    return N


def write_motion(src: Path, dst: Path, root_p, q, info: dict) -> dict:
    """write a prepare-compatible npz: every state recomputed from (root_p, original root orientation, q) by the converter code; original fields kept."""
    from ..contact_refine import export
    from ..core import sha256
    z = dict(np.load(src, allow_pickle=True)); names = [str(n) for n in z["body_names"]]; r = names.index("pelvis")
    root_q = z["body_quat_w"][:, r].astype(float); fps = float(np.ravel(z["fps"])[0])
    st = export.recompute_states(np.asarray(root_p, float), root_q, np.asarray(q, float), fps)
    st["body_quat_w"] = export.sign_align(st["body_quat_w"], z["body_quat_w"]).astype(np.float32)
    out = dict(z); out.update(st)
    for k in z:
        if k in st:
            assert out[k].shape == z[k].shape and out[k].dtype == z[k].dtype, k
    info = dict(info); info["source_sha256"] = sha256(src); info["version"] = VERSION
    out["refprep_info"] = np.array(json.dumps(info, default=str))
    dst = Path(dst); dst.parent.mkdir(parents=True, exist_ok=True); np.savez(dst, **out)
    return out


def paths(dance, tag: str) -> dict:
    n = f"{dance.name}_{tag}"
    return dict(name=n, npz=dance.motions / n / f"{n}.npz", padded_dir=dance.motions / f"{n}_padded", padded_npz=dance.motions / f"{n}_padded" / f"{n}_padded.npz")


def report_dir(dance, tag: str, root: Path | None = None) -> Path:
    from ..core import RESULTS
    return Path(root or RESULTS) / dance.name / "v19" / "B_ref" / "refprep" / tag

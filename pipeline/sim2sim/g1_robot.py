"""Repo-owned Unitree G1 (29-DoF Rev 1.0) constants + MuJoCo Sim2Sim model: joint order, limits, effort / velocity limits, armature, friction loss, safe PD gains
(vendored from the former external simulator checkout, which the pipeline no longer needs) and `load_sim_model()` (collision-only MJCF assets/g1/g1_mode_13_15.xml + one motor
actuator per joint).  Pure numpy + mujoco; runs in the repo's main .venv."""
import re
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
MJCF = REPO / "assets/g1/g1_mode_13_15.xml"

JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

POS_LOWER = {
    "left_hip_pitch_joint": -2.5307, "right_hip_pitch_joint": -2.5307, "waist_yaw_joint": -2.6180, "waist_pitch_joint": -0.52, "waist_roll_joint": -0.52,
    "left_hip_roll_joint": -0.5236, "right_hip_roll_joint": -2.9671, "left_hip_yaw_joint": -2.7576, "right_hip_yaw_joint": -2.7576, "left_knee_joint": -0.0873, "right_knee_joint": -0.0873,
    "left_shoulder_pitch_joint": -3.0892, "right_shoulder_pitch_joint": -3.0892, "left_ankle_pitch_joint": -0.8727, "right_ankle_pitch_joint": -0.8727,
    "left_shoulder_roll_joint": -1.5882, "right_shoulder_roll_joint": -2.2515, "left_ankle_roll_joint": -0.2618, "right_ankle_roll_joint": -0.2618,
    "left_shoulder_yaw_joint": -2.6180, "right_shoulder_yaw_joint": -2.6180, "left_elbow_joint": -1.0472, "right_elbow_joint": -1.0472,
    "left_wrist_roll_joint": -1.9722, "right_wrist_roll_joint": -1.9722, "left_wrist_pitch_joint": -1.6144, "right_wrist_pitch_joint": -1.6144,
    "left_wrist_yaw_joint": -1.6144, "right_wrist_yaw_joint": -1.6144,
}
POS_UPPER = {
    "left_hip_pitch_joint": 2.8798, "right_hip_pitch_joint": 2.8798, "waist_yaw_joint": 2.6180, "waist_pitch_joint": 0.52, "waist_roll_joint": 0.52,
    "left_hip_roll_joint": 2.9671, "right_hip_roll_joint": 0.5236, "left_hip_yaw_joint": 2.7576, "right_hip_yaw_joint": 2.7576, "left_knee_joint": 2.8798, "right_knee_joint": 2.8798,
    "left_shoulder_pitch_joint": 2.6704, "right_shoulder_pitch_joint": 2.6704, "left_ankle_pitch_joint": 0.5236, "right_ankle_pitch_joint": 0.5236,
    "left_shoulder_roll_joint": 2.2515, "right_shoulder_roll_joint": 1.5882, "left_ankle_roll_joint": 0.2618, "right_ankle_roll_joint": 0.2618,
    "left_shoulder_yaw_joint": 2.6180, "right_shoulder_yaw_joint": 2.6180, "left_elbow_joint": 2.0944, "right_elbow_joint": 2.0944,
    "left_wrist_roll_joint": 1.9722, "right_wrist_roll_joint": 1.9722, "left_wrist_pitch_joint": 1.6144, "right_wrist_pitch_joint": 1.6144,
    "left_wrist_yaw_joint": 1.6144, "right_wrist_yaw_joint": 1.6144,
}
# V2.11 (2026-12-04 real-robot loop): every velocity / effort limit below is the Unitree G1 29-DoF Rev 1.0 URDF rating (pipeline/configs/hardware/g1_29dof_rev1_0.yaml, the single
# source of truth; == mjlab training constants).  Before V2.11 the inherited sim2real table had hip roll at 88 N.m / 32 rad/s (the hip-pitch values) and no velocity entry for the
# waist roll / pitch: the C++ clipped the hip-roll torque 36 % below the hardware (and below what the policy was trained with: on the real robot the hip roll saturated at
# 0.88-1.01 of 88 N.m in every 2026-12-04 fault) while allowing 60 % more hip-roll speed than rated.  tools/check_joint_mapping.py asserts this table == URDF == yaml.
VEL_LIMIT = {
    "left_hip_pitch_joint": 32.0, "right_hip_pitch_joint": 32.0, "waist_yaw_joint": 32.0, "left_hip_roll_joint": 20.0, "right_hip_roll_joint": 20.0, "left_hip_yaw_joint": 32.0, "right_hip_yaw_joint": 32.0,
    "left_knee_joint": 20.0, "right_knee_joint": 20.0, "left_shoulder_pitch_joint": 37.0, "right_shoulder_pitch_joint": 37.0, "left_ankle_pitch_joint": 37.0, "right_ankle_pitch_joint": 37.0,
    "left_shoulder_roll_joint": 37.0, "right_shoulder_roll_joint": 37.0, "left_ankle_roll_joint": 37.0, "right_ankle_roll_joint": 37.0, "left_shoulder_yaw_joint": 37.0, "right_shoulder_yaw_joint": 37.0,
    "left_elbow_joint": 37.0, "right_elbow_joint": 37.0, "left_wrist_roll_joint": 37.0, "right_wrist_roll_joint": 37.0, "left_wrist_pitch_joint": 22.0, "right_wrist_pitch_joint": 22.0,
    "left_wrist_yaw_joint": 22.0, "right_wrist_yaw_joint": 22.0, "waist_roll_joint": 37.0, "waist_pitch_joint": 37.0,
}
EFFORT_LIMIT = {
    "left_hip_pitch_joint": 88.0, "left_hip_roll_joint": 139.0, "left_hip_yaw_joint": 88.0, "left_knee_joint": 139.0, "left_ankle_pitch_joint": 50.0, "left_ankle_roll_joint": 50.0,
    "right_hip_pitch_joint": 88.0, "right_hip_roll_joint": 139.0, "right_hip_yaw_joint": 88.0, "right_knee_joint": 139.0, "right_ankle_pitch_joint": 50.0, "right_ankle_roll_joint": 50.0,
    "waist_yaw_joint": 88.0, "waist_roll_joint": 50.0, "waist_pitch_joint": 50.0,
    "left_shoulder_pitch_joint": 25.0, "left_shoulder_roll_joint": 25.0, "left_shoulder_yaw_joint": 25.0, "left_elbow_joint": 25.0, "left_wrist_roll_joint": 25.0, "left_wrist_pitch_joint": 5.0, "left_wrist_yaw_joint": 5.0,
    "right_shoulder_pitch_joint": 25.0, "right_shoulder_roll_joint": 25.0, "right_shoulder_yaw_joint": 25.0, "right_elbow_joint": 25.0, "right_wrist_roll_joint": 25.0, "right_wrist_pitch_joint": 5.0, "right_wrist_yaw_joint": 5.0,
}


def _reflected_inertia(rotor, gear):
    assert gear[0] == 1
    return rotor[0] * (gear[1] * gear[2]) ** 2 + rotor[1] * gear[2] ** 2 + rotor[2]


_A5020 = _reflected_inertia((0.139e-4, 0.017e-4, 0.169e-4), (1, 1 + (46 / 18), 1 + (56 / 16)))
_A7520_14 = _reflected_inertia((0.489e-4, 0.098e-4, 0.533e-4), (1, 4.5, 1 + (48 / 22)))
_A7520_22 = _reflected_inertia((0.489e-4, 0.109e-4, 0.738e-4), (1, 4.5, 5))
_A5010 = _reflected_inertia((0.084e-4, 0.015e-4, 0.068e-4), (1, 4, 4))  # kept for reference
# V2.13 M1: the wrist pitch/yaw motor in the TRAINED model is the 4010 (mjlab ARMATURE_4010 =
# 0.00425, see src/partymimic/g1/g1_constants.py:28), not the 5010. The 5010 value above is
# 0.0021812 and made wrist_pitch/yaw 2x too fast and over-damped in Sim2Sim. The kp/kd shipped in
# policy_params.txt are exact for the 4010 (16.778 = 0.00425*(2*pi*10)^2).
_A4010 = 0.00425


def _armature():
    a = {}
    for s in ("left", "right"):
        # V2.13 M1: hip_pitch is the 7520-14 (0.010178, mjlab/src g1_constants ARMATURE_7520_14), not the
        # 7520-22 (0.025102) the file used before; hip_roll/knee keep the 22 and hip_yaw the 14 (audited equal).
        a[f"{s}_hip_pitch_joint"] = _A7520_14; a[f"{s}_hip_roll_joint"] = _A7520_22; a[f"{s}_hip_yaw_joint"] = _A7520_14; a[f"{s}_knee_joint"] = _A7520_22
        a[f"{s}_ankle_pitch_joint"] = 2.0 * _A5020; a[f"{s}_ankle_roll_joint"] = 2.0 * _A5020
        for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll"):
            a[f"{s}_{j}_joint"] = _A5020
        a[f"{s}_wrist_pitch_joint"] = _A4010; a[f"{s}_wrist_yaw_joint"] = _A4010   # V2.13 M1: was _A5010 (0.51x)
    a["waist_yaw_joint"] = _A7520_14; a["waist_roll_joint"] = 2.0 * _A5020; a["waist_pitch_joint"] = 2.0 * _A5020
    return a


ARMATURE = _armature()
FRICTIONLOSS = {k: 0.01 for k in ARMATURE}


def resolve_matching_names_values(data, names, preserve_order=False, strict=True):
    """Regex-dict -> (indices, names, values) exactly as the former external helper (full-match, one pattern per name, optional query-order result, strict = every pattern matched)."""
    if not isinstance(data, dict):
        raise TypeError(f"`data` must be a dictionary, got {data!r}")
    idx, nm, val, kidx = [], [], [], []
    found = [None] * len(names); keys_found = [[] for _ in range(len(data))]
    for ti, s in enumerate(names):
        for ki, (rk, v) in enumerate(data.items()):
            if re.fullmatch(rk, s):
                if found[ti]:
                    raise ValueError(f"Multiple matches for '{s}': '{found[ti]}' and '{rk}'!")
                found[ti] = rk; idx.append(ti); nm.append(s); val.append(v); kidx.append(ki); keys_found[ki].append(s)
    if preserve_order:
        order = [None] * len(idx); g = 0
        for ki in range(len(data)):
            for pos, ke in enumerate(kidx):
                if ke == ki:
                    order[pos] = g; g += 1
        i2, n2, v2 = [None] * len(idx), [None] * len(idx), [None] * len(idx)
        for k, r in enumerate(order):
            i2[r], n2[r], v2[r] = idx[k], nm[k], val[k]
        idx, nm, val = i2, n2, v2
    if strict and not all(keys_found):
        raise ValueError("Not all regular expressions are matched: " + "; ".join(f"{k}: {v}" for k, v in zip(data, keys_found)))
    return idx, nm, val


def _add_motor_actuator(spec, name, effort, armature, frictionloss):
    a = spec.add_actuator(name=name, target=name)
    a.trntype = mujoco.mjtTrn.mjTRN_JOINT; a.dyntype = mujoco.mjtDyn.mjDYN_NONE; a.gaintype = mujoco.mjtGain.mjGAIN_FIXED; a.biastype = mujoco.mjtBias.mjBIAS_NONE
    a.gear[0] = 1.0; a.forcelimited = True; a.forcerange[:] = np.array([-effort, effort], np.float64); a.ctrllimited = True; a.ctrlrange[:] = np.array([-effort, effort], np.float64)
    spec.joint(name).armature = float(armature); spec.joint(name).frictionloss = float(frictionloss)


def load_sim_model() -> mujoco.MjModel:
    """Sim2Sim MuJoCo model: collision-only G1 MJCF (+ ground plane) with one motor actuator per joint (force/ctrl range = EFFORT_LIMIT, armature, friction loss)."""
    spec = mujoco.MjSpec.from_file(str(MJCF))
    have = {j.name for j in spec.joints}; acts = {a.name for a in spec.actuators}
    for jn in JOINT_NAMES:
        if jn in have and jn not in acts:
            _add_motor_actuator(spec, jn, EFFORT_LIMIT[jn], ARMATURE.get(jn, 0.0), FRICTIONLOSS.get(jn, 0.0))
    return spec.compile()


def limits_arrays(names=JOINT_NAMES):
    """(pos_lo, pos_hi, vel_lim (NaN = unknown), effort_lim) in policy joint order."""
    f = lambda d: np.array([d.get(n, np.nan) for n in names], float)
    return f(POS_LOWER), f(POS_UPPER), f(VEL_LIMIT), f(EFFORT_LIMIT)

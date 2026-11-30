"""Minimal G1 motion tooling vendored from the former external converter (the supermimic checkout): G1 joint order, MuJoCo model (the mjlab G1 MJCF that ships
with the repo's own dependency), world-frame FK of a 50 Hz clip (poses + velocities in the conventions of the PartyMimic NPZ), SO(3) central-difference angular velocity and
the ground-clearance check.  Numerically identical to the original functions (same formulas, same MuJoCo calls)."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from .core import REPO  # noqa: F401  (keeps the package-relative import style uniform)

G1_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
NUM_JOINTS = len(G1_JOINT_NAMES)


def load_g1_model(xml_path=None) -> mujoco.MjModel:
    """CPU MjModel of the G1 (free joint + 29 joints; bodies = the 30 tracked links after `world`). Asserts the joint order."""
    if xml_path is None:
        from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML
        xml_path = G1_XML
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(model.njnt)]
    assert model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE, "first joint must be the free joint"
    assert tuple(names[1:]) == G1_JOINT_NAMES, f"joint order mismatch: {names[1:]}"
    assert model.nq == 7 + NUM_JOINTS and model.nv == 6 + NUM_JOINTS
    return model


# ------------------------------------------------------------------------------------------------------------------------------ quaternions (wxyz)
def quat_mul(a, b):
    w1, x1, y1, z1 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    w2, x2, y2, z2 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2], axis=-1)


def quat_conjugate(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def rotvec_from_quat(q):
    """Rotation vector (angle * axis) of wxyz quaternions, numerically stable near identity."""
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q[..., :1] < 0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    angle = 2.0 * np.arctan2(s, q[..., 0])
    scale = np.where(s > 1e-9, angle / np.where(s > 1e-9, s, 1.0), 2.0)
    return v * scale[..., None]


def quat_rotate_inverse(q, v):
    """World vectors -> body frame: R(q)^T v."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q[..., [1, 2, 3, 0]]).inv().apply(v)


def so3_derivative(q, dt):
    """World-frame angular velocity by central differences; first / last sample repeated."""
    n = q.shape[0]
    if n < 3:
        return np.zeros((n, 3), dtype=q.dtype)
    omega = rotvec_from_quat(quat_mul(q[2:], quat_conjugate(q[:-2]))) / (2.0 * dt)
    return np.concatenate([omega[:1], omega, omega[-1:]], axis=0)


# ------------------------------------------------------------------------------------------------------------------------------ FK
@dataclass
class ResampledMotion:
    fps: float
    root_pos: np.ndarray        # (T,3)
    root_quat: np.ndarray       # (T,4) wxyz
    joint_pos: np.ndarray       # (T,29)
    root_lin_vel_w: np.ndarray  # (T,3)
    root_ang_vel_w: np.ndarray  # (T,3)
    joint_vel: np.ndarray       # (T,29)

    @property
    def num_frames(self) -> int:
        return int(self.root_pos.shape[0])


@dataclass
class BodyStates:
    body_names: list
    pos_w: np.ndarray
    quat_w: np.ndarray
    lin_vel_w: np.ndarray
    ang_vel_w: np.ndarray


def forward_kinematics(model: mujoco.MjModel, motion: ResampledMotion) -> BodyStates:
    """Body link poses and velocities for every frame via CPU MuJoCo (no contacts)."""
    data = mujoco.MjData(model)
    T, nb = motion.num_frames, model.nbody - 1
    pos_w, quat_w, lin_w, ang_w = np.empty((T, nb, 3)), np.empty((T, nb, 4)), np.empty((T, nb, 3)), np.empty((T, nb, 3))
    root_id = model.jnt_bodyid[0]
    ang_vel_b = quat_rotate_inverse(motion.root_quat, motion.root_ang_vel_w)  # free-joint qvel: world linear velocity, BODY-frame angular velocity
    qpos, qvel = np.zeros(model.nq), np.zeros(model.nv)
    for t in range(T):
        qpos[0:3], qpos[3:7], qpos[7:] = motion.root_pos[t], motion.root_quat[t], motion.joint_pos[t]
        qvel[0:3], qvel[3:6], qvel[6:] = motion.root_lin_vel_w[t], ang_vel_b[t], motion.joint_vel[t]
        data.qpos[:] = qpos
        data.qvel[:] = qvel
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        mujoco.mj_comVel(model, data)
        pos_w[t], quat_w[t] = data.xpos[1:], data.xquat[1:]
        cvel = data.cvel[1:]
        offset = data.subtree_com[root_id][None, :] - data.xpos[1:]
        lin_w[t] = cvel[:, 3:6] - np.cross(cvel[:, 0:3], offset)
        ang_w[t] = cvel[:, 0:3]
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, model.nbody)]
    return BodyStates(names, pos_w, quat_w, lin_w, ang_w)


def ground_clearance(model: mujoco.MjModel, root_pos, root_quat, joint_pos):
    """Minimum collision sphere / capsule clearance from the z=0 plane over all frames -> (clearance, (frame, geom name))."""
    data = mujoco.MjData(model)
    minimum, worst = np.inf, (-1, "")
    for t in range(len(root_pos)):
        data.qpos[:3], data.qpos[3:7], data.qpos[7:] = root_pos[t], root_quat[t], joint_pos[t]
        mujoco.mj_kinematics(model, data)
        for g in range(model.ngeom):
            if model.geom_group[g] != 3:
                continue
            gt, r = model.geom_type[g], model.geom_size[g, 0]
            if gt == mujoco.mjtGeom.mjGEOM_CAPSULE:
                axis = data.geom_xmat[g].reshape(3, 3)[:, 2]
                c, hl = data.geom_xpos[g], model.geom_size[g, 1]
                z_min = min((c + hl * axis)[2], (c - hl * axis)[2]) - r
            elif gt == mujoco.mjtGeom.mjGEOM_SPHERE:
                z_min = data.geom_xpos[g, 2] - r
            else:
                continue
            if z_min < minimum:
                minimum, worst = float(z_min), (t, mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g))
    return minimum, worst

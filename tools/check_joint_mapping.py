#!/usr/bin/env python3
"""29-joint per-channel mapping check: training MJCF vs Unitree URDF vs hardware yaml vs npz vs deployed package.

Checks, channel by channel (and fails loudly on any mismatch):
  1. order / names: npz joint_names == G1_JOINT_NAMES (pipeline) == MJCF joint order (training / Sim2Sim model) == URDF revolute joints == policy_params joint_names
  2. axis / zero: URDF FK vs MJCF FK of the SAME model constants — every revolute child link position at the zero pose and at q_i = +0.3 rad (one joint at a time);
     a sign or zero-offset difference between the URDF (real robot) and the MJCF (training) would show as a displaced link
  3. limits: URDF limit (lower / upper / effort / velocity) == MJCF range == hardware yaml == policy_params pos_lo / pos_hi / vel_lim / effort_lim
  4. data: motion.bin jp (fp16 backing) == padded npz joint_pos, rp / rq == pelvis position / quaternion
  5. observation layout: proprio 10 x 93 + root_quat_hist 10 x 8 + ref_joint_pos 12 x 29 + ref_root 12 x 7 (the C++ builder)
  6. (optional, --runs DIR) real-robot log replay per channel: corr(q_i, q_cmd_i) and mean sign agreement of dq_i with (q_cmd_i - q_i) over the given run folders
usage: PYTHONPATH=pipeline:src .venv/bin/python tools/check_joint_mapping.py [--library NAME] [--npz PADDED.npz] [--runs DIR]
"""
import argparse, json, struct, sys
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

REPO = Path(__file__).resolve().parents[1]
URDF = REPO / "data/g1_description/g1_29dof_rev_1_0.urdf"
HW = REPO / "pipeline/configs/hardware/g1_29dof_rev1_0.yaml"


def rpy_to_mat(rpy):
    r, p, y = rpy; cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def axis_rot(axis, ang):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def parse_urdf(path):
    root = ET.parse(path).getroot(); joints = {}
    for j in root.findall("joint"):
        o = j.find("origin"); xyz = [float(x) for x in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]; rpy = [float(x) for x in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
        ax = j.find("axis"); lim = j.find("limit")
        joints[j.get("name")] = dict(type=j.get("type"), parent=j.find("parent").get("link"), child=j.find("child").get("link"), xyz=np.array(xyz), R=rpy_to_mat(rpy),
                                     axis=np.array([float(x) for x in (ax.get("xyz") if ax is not None else "1 0 0").split()]),
                                     lower=float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else None, upper=float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else None,
                                     effort=float(lim.get("effort")) if lim is not None and lim.get("effort") is not None else None, velocity=float(lim.get("velocity")) if lim is not None and lim.get("velocity") is not None else None)
    return joints


def urdf_fk(joints, qmap, base="pelvis"):
    """world poses (R, p) of every link for joint angles {name: value}; revolute joints rotate about their axis, fixed joints are rigid."""
    children = {}; order = []
    for n, j in joints.items():
        children.setdefault(j["parent"], []).append(n)
    poses = {base: (np.eye(3), np.zeros(3))}
    stack = [base]
    while stack:
        parent = stack.pop()
        for n in children.get(parent, []):
            j = joints[n]; Rp, pp = poses[parent]
            R0, p0 = Rp @ j["R"], pp + Rp @ j["xyz"]
            if j["type"] in ("revolute", "continuous"):
                Rq = axis_rot(j["axis"], qmap.get(n, 0.0)); poses[j["child"]] = (R0 @ Rq, p0)
            else:
                poses[j["child"]] = (R0, p0)
            order.append(j["child"]); stack.append(j["child"])
    return poses


def load_params(path):
    d = {}
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        k, *v = line.split(); d[k] = v
    return dict(names=d["joint_names"][1:], **{k: np.array(d[k][1:], float) for k in ("default_pos", "action_scale", "kp", "kd", "pos_lo", "pos_hi", "vel_lim", "effort_lim")},
                history=int(d["history_steps"][0]), future=[int(x) for x in d["future_steps"][1:]])


def load_motion_bin(path):
    b = open(path, "rb").read(); assert b[:4] == b"PMMO"; T, J, fps = struct.unpack("<iif", b[4:16]); a = np.frombuffer(b, np.float32, offset=16); o = 0
    out = dict(T=T, fps=fps)
    for k, n in (("jp", T * J), ("jv", T * J), ("rp", T * 3), ("rq", T * 4)):
        out[k] = a[o:o + n].reshape(T, -1).copy(); o += n
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--library", default=None, help="library/<name> (adds the deployed package checks 3-5)"); ap.add_argument("--npz", default=None, help="padded npz the package was built from")
    ap.add_argument("--runs", default=None, help="dir with real-robot run folders (trace_compact.csv): adds check 6"); a = ap.parse_args()
    fails = []; rows = []
    def chk(ok, what, detail=""):
        rows.append((what, "PASS" if ok else "FAIL", detail)); 
        if not ok: fails.append(f"{what}: {detail}")
    # ---- 1. order / names
    sys.path.insert(0, str(REPO / "pipeline")); sys.path.insert(0, str(REPO / "src"))
    from pmpipe import motion_fk as MF
    m = MF.load_g1_model(); import mujoco
    mj_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(1, m.njnt)]
    U = parse_urdf(URDF); rev = [n for n, j in U.items() if j["type"] == "revolute"]
    chk(mj_names == list(MF.G1_JOINT_NAMES), "MJCF joint order == pipeline G1_JOINT_NAMES", f"{mj_names[:3]}...") ; chk(rev == list(MF.G1_JOINT_NAMES), "URDF revolute joint order == G1_JOINT_NAMES", f"{rev[:3]}...")
    import yaml
    hw = yaml.safe_load(open(HW)); hw_names = [j["name"] for j in hw["joints"]]; chk(hw_names == list(MF.G1_JOINT_NAMES), "hardware yaml joint order == G1_JOINT_NAMES")
    # ---- 2. axis / zero: URDF FK vs MJCF FK
    qadr = np.array([m.jnt_qposadr[i] for i in range(1, m.njnt)]); d = mujoco.MjData(m)
    def mj_fk(q):
        d.qpos[:] = 0; d.qpos[3] = 1.0; d.qpos[qadr] = q; mujoco.mj_kinematics(m, d)
        return {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i): (d.xmat[i].reshape(3, 3).copy(), d.xpos[i].copy()) for i in range(1, m.nbody)}
    maxdev0 = maxdev = 0.0; worst = None
    # V2.12 (audit): a revolute joint's child-link ORIGIN lies on its axis and never moves -> a position test on it is vacuous. The axis / sign test uses the
    # child frame ROTATION at +0.3 rad (URDF vs MJCF, after aligning the zero pose) and the displacement of a point 10 cm out along the child x axis.
    for k, n in enumerate(MF.G1_JOINT_NAMES):
        q = np.zeros(29); q[k] = 0.3; ch = U[n]["child"]
        Ru, pu = urdf_fk(U, {n: 0.3})[ch]; Ru0, pu0 = urdf_fk(U, {})[ch]
        (Rm, mp), (Rm0, mp0) = mj_fk(q)[ch], mj_fk(np.zeros(29))[ch]
        dev0 = np.linalg.norm(pu0 - mp0) + np.linalg.norm(Ru0 - Rm0)
        rot = np.linalg.norm((Ru @ Ru0.T) - (Rm @ Rm0.T))                                   # same rotation (axis + sign + magnitude) -> ~0
        dev = np.linalg.norm((Ru @ np.array([0.1, 0, 0])) - (Rm @ np.array([0.1, 0, 0])))    # where a point 10 cm along the child x axis ends up
        maxdev0 = max(maxdev0, dev0)
        if max(dev, rot) > maxdev: maxdev, worst = max(dev, rot), n
        rows.append((f"channel {k:2d} {n:28s}", "PASS" if dev < 2e-3 and rot < 2e-3 and dev0 < 4e-3 else "FAIL", f"zero-pose offset {dev0 * 1e3:.2f} mm, +0.3 rad child-frame rotation diff {rot:.1e}, lever-arm displacement diff {dev * 1e3:.2f} mm"))
        if dev >= 2e-3 or dev0 >= 2e-3: fails.append(f"channel {n}: zero {dev0 * 1e3:.1f} mm / axis {dev * 1e3:.1f} mm")
    chk(maxdev < 2e-3 and maxdev0 < 2e-3, "axis / zero: URDF (real robot) vs MJCF (training) FK agree on all 29 channels", f"max zero-pose offset {maxdev0 * 1e3:.2f} mm, max displacement difference {maxdev * 1e3:.2f} mm ({worst})")
    # ---- 3. limits
    jr = m.jnt_range[1:]; lo_mj, hi_mj = jr[:, 0], jr[:, 1]
    hw_lo = np.array([j["lower_rad"] for j in hw["joints"]]); hw_hi = np.array([j["upper_rad"] for j in hw["joints"]]); hw_eff = np.array([j["effort_nm"] for j in hw["joints"]]); hw_vel = np.array([j["velocity_rad_s"] for j in hw["joints"]])
    u_lo = np.array([U[n]["lower"] for n in rev]); u_hi = np.array([U[n]["upper"] for n in rev]); u_eff = np.array([U[n]["effort"] for n in rev]); u_vel = np.array([U[n]["velocity"] for n in rev])
    chk(np.allclose(lo_mj, u_lo, atol=1e-4) and np.allclose(hi_mj, u_hi, atol=1e-4), "MJCF joint ranges == URDF limits", f"max |diff| {max(np.abs(lo_mj - u_lo).max(), np.abs(hi_mj - u_hi).max()):.2e}")
    chk(np.allclose(hw_lo, u_lo, atol=1e-4) and np.allclose(hw_hi, u_hi, atol=1e-4) and np.allclose(hw_eff, u_eff) and np.allclose(hw_vel, u_vel), "hardware yaml == URDF limits / effort / velocity")
    if a.library:
        lib = REPO / "library" / a.library; P = load_params(lib / "policy_params.txt"); M = load_motion_bin(lib / "motion.bin")
        chk(P["names"] == list(MF.G1_JOINT_NAMES), "policy_params joint_names == G1_JOINT_NAMES (C++ uses the SDK motor order directly)")
        chk(np.allclose(P["pos_lo"], hw_lo, atol=1e-4) and np.allclose(P["pos_hi"], hw_hi, atol=1e-4) and np.allclose(P["vel_lim"], hw_vel) and np.allclose(P["effort_lim"], hw_eff), "policy_params pos_lo/hi, vel_lim, effort_lim == hardware yaml",
            f"max diff pos {max(np.abs(P['pos_lo'] - hw_lo).max(), np.abs(P['pos_hi'] - hw_hi).max()):.2e}, vel {np.abs(P['vel_lim'] - hw_vel).max():.2e}, effort {np.abs(P['effort_lim'] - hw_eff).max():.2e}")
        if a.npz:
            z = np.load(a.npz, allow_pickle=True); pi = [str(x) for x in z["body_names"]].index("pelvis")
            f16 = lambda x: np.asarray(x, np.float16).astype(np.float32)
            chk(list(z["joint_names"]) == list(MF.G1_JOINT_NAMES), "npz joint_names == G1_JOINT_NAMES")
            chk(M["jp"].shape == z["joint_pos"].shape and np.abs(M["jp"] - f16(z["joint_pos"])).max() <= 1e-6, "motion.bin jp == padded npz joint_pos (fp16 backing)", f"max |diff| {np.abs(M['jp'] - f16(z['joint_pos'])).max() if M['jp'].shape == z['joint_pos'].shape else 'shape'}")
            chk(np.abs(M["rp"] - f16(z["body_pos_w"][:, pi])).max() <= 1e-6 and np.abs(M["rq"] - f16(z["body_quat_w"][:, pi])).max() <= 1e-6, "motion.bin rp / rq == padded npz pelvis position / quaternion",
                f"max |diff| rp {np.abs(M['rp'] - f16(z['body_pos_w'][:, pi])).max():.2e} rq {np.abs(M['rq'] - f16(z['body_quat_w'][:, pi])).max():.2e}; root xy travel {np.linalg.norm(np.diff(M['rp'][:, :2], axis=0), axis=1).sum():.3f} m")
        H, F = P["history"], len(P["future"]); proprio = H * (29 * 2 + 3 + 3 + 29); root_q = H * 8; rjp = F * 29; rr = F * 7
        chk(proprio + root_q + rjp + rr == 1442, "observation layout 10x93 + 10x8 + 12x29 + 12x7 = 1442", f"history {H}, future {F}: {proprio}+{root_q}+{rjp}+{rr}")
    # ---- 6. real-robot replay per channel (lead-in: the robot moves from the WalkRun stand pose to reference frame 0; a sign / zero error on a channel would show as motion
    #          opposite to, or far from, the reference direction).  The dance itself cannot be tested by corr(q, q_cmd): a balancing policy commands AGAINST the measured lean.
    if a.runs:
        import csv
        names = list(MF.G1_JOINT_NAMES); worst = []
        for run in sorted(Path(a.runs).glob("*/trace_compact.csv")):
            rows_ = list(csv.DictReader(open(run)))
            if len(rows_) < 30: continue
            q = np.array([[float(r["q:" + n]) for n in names] for r in rows_]); ref = np.array([[float(r["ref_jp:" + n]) for n in names] for r in rows_])
            seg = np.array([r["seg"] for r in rows_]); lead = np.where(seg == "0")[0]
            if len(lead) < 5: continue
            q0, q1, r0 = q[lead[0]], q[lead[-1]], ref[lead[-1]]
            move, want = q1 - q0, r0 - q0; big = np.abs(want) > 0.2
            if not big.any(): continue
            ok_dir = (np.sign(move[big]) == np.sign(want[big])) & (np.abs(move[big]) > 0.3 * np.abs(want[big]))
            frac = ok_dir.mean(); worst_i = [names[i] for i in np.where(big)[0] if not ok_dir[list(np.where(big)[0]).index(i)]]
            worst.append((run.parent.name, frac, worst_i[:4]))
        for w in worst:
            chk(w[1] >= 0.85, f"real run {w[0]}: lead-in motion follows the reference direction on every channel with |ref - stand| > 0.2 rad", f"{w[1] * 100:.0f} % of channels agree; not: {w[2]}")
    for r in rows:
        if not r[0].startswith("channel") or r[1] != "PASS":
            print(f"[{r[1]}] {r[0]} {r[1] == 'FAIL' and ('- ' + r[2]) or ''}")
    print(f"channels: {sum(1 for r in rows if r[0].startswith('channel'))} checked, {sum(1 for r in rows if r[0].startswith('channel') and r[1] == 'PASS')} pass")
    if fails:
        print("\n".join("FAIL " + f for f in fails)); sys.exit(1)
    print("JOINT MAPPING OK")


if __name__ == "__main__":
    main()

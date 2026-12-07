"""Python replica of the C++ deployment observation/action stack (deploy/partymimic_cpp/src/policy.cpp), used for P4 forensics + Sim2Sim.
Validated against real-robot traces (replay_parity.py). float16 yaw projection of the reference quaternion as in the frozen Python stack."""
import struct, numpy as np, onnxruntime as ort
import os
PM = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # repo root
PKG = PM + "/deploy/partymimic_cpp/assets/ssb"  # the example dance of the dev tree (defaults only: every real run passes its own params / motion)
N = 29

# V2.13 M2: the dev-tree example `deploy/partymimic_cpp/assets/ssb/policy_params.txt` is a STALE V2.10
# table (hip_roll effort 88 vs the shipped 139 N.m, hip_roll vel 32 vs 20, waist vel "unknown"->20 vs 37;
# research/v213/audit/CONSISTENCY.md M2). Any run that relied on this default was validated against the
# wrong robot. Resolution order now is: explicit argument > $PM_PARAMS > library/ssb (the shipped table)
# > the dev-tree example (with a loud warning). Use `resolved_params_path()` to record which one applied.
_WARNED = False

def resolved_params_path(path=None) -> str:
    if path:
        return path
    env = os.environ.get("PM_PARAMS")
    if env:
        return env
    shipped = PM + "/library/ssb/policy_params.txt"
    if os.path.exists(shipped):
        return shipped
    global _WARNED
    if not _WARNED:
        _WARNED = True
        import sys as _sys
        print("WARNING: pm_stack.load_params() fell back to the STALE dev-tree table "
              + PKG + "/policy_params.txt (V2.13 audit M2); pass an explicit path or set $PM_PARAMS",
              file=_sys.stderr)
    return PKG + "/policy_params.txt"

def params_digest(path) -> dict:
    """provenance for the run artefact: which table was used and what is in it."""
    import hashlib
    raw = open(path, "rb").read()
    P = load_params(path)
    return dict(params_path=os.path.relpath(os.path.abspath(path), PM), params_sha256=hashlib.sha256(raw).hexdigest()[:16],
                effort_lim=[float(x) for x in P["effort_lim"]], vel_lim=[float(x) for x in P["vel_lim"]])

def load_params(path=None):
    path = resolved_params_path(path)
    d = {}
    for line in open(path):
        if line.startswith("#") or not line.strip(): continue
        k, *v = line.split()
        d[k] = v
    P = {}
    P["names"] = d["joint_names"][1:]
    for k in ("default_pos", "action_scale", "kp", "kd", "pos_lo", "pos_hi", "vel_lim", "effort_lim"):
        P[k] = np.array(d[k][1:], float)
    P["history"] = int(d["history_steps"][0]); P["future"] = [int(x) for x in d["future_steps"][1:]]
    return P

def load_motion(path=PKG + "/motion.bin"):
    b = open(path, "rb").read()
    assert b[:4] == b"PMMO"
    T, J, fps = struct.unpack("<iif", b[4:16])
    a = np.frombuffer(b, np.float32, offset=16)
    o = 0; M = {"T": T, "fps": fps}
    for k, n in (("jp", T * J), ("jv", T * J), ("rp", T * 3), ("rq", T * 4)):
        M[k] = a[o:o + n].reshape(T, -1).copy(); o += n
    return M

def qmul(a, b):
    w1, x1, y1, z1 = a; w2, x2, y2, z2 = b
    return np.array([w1*w2-x1*x2-y1*y2-z1*z2, w1*x2+x1*w2+y1*z2-z1*y2, w1*y2-x1*z2+y1*w2+z1*x2, w1*z2+x1*y2-y1*x2+z1*w2])
def qconj(q): return np.array([q[0], -q[1], -q[2], -q[3]])
def rot(q, v):
    R = quat_to_mat(q); return R @ v
def quat_to_mat(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)], [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)], [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])
def rot_inv(q, v): return quat_to_mat(q).T @ v
def proj_yaw(q, dt=np.float64):
    q = np.asarray(q, dt)
    R = quat_to_mat(q.astype(np.float64))
    xw, zw = R[:, 0], R[:, 2]
    xn = np.hypot(xw[0], xw[1])
    h = xw[:2] if xn > 0.1 else (zw[:2] if xw[2] < 0 else -zw[:2])
    yaw = np.arctan2(h[1], h[0]); return np.array([np.cos(yaw/2), 0, 0, np.sin(yaw/2)])
def proj_yaw_f16(q):
    # numpy float16 version (frozen python stack keeps the reference quat as float16); approximate via rounding of inputs/outputs
    q = np.asarray(q, np.float16).astype(np.float64)
    r = proj_yaw(q)
    return np.asarray(r, np.float16).astype(np.float64)

class Stack:
    def __init__(self, onnx_path, P=None, M=None, threads=1):
        self.P = P or load_params(); self.M = M or load_motion()
        so = ort.SessionOptions(); so.intra_op_num_threads = threads; so.inter_op_num_threads = 1
        self.s = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
        self.H = self.P["history"]; self.fut = self.P["future"]
    def _slice(self, t, paused):
        T = self.M["T"]
        idx = [int(np.clip(t + (0 if paused else f), 0, T - 1)) for f in self.fut]
        jp = self.M["jp"][idx]; root = np.concatenate([self.M["rp"][idx], self.M["rq"][idx]], 1)
        return jp.astype(np.float32).reshape(-1), root.astype(np.float32).reshape(-1)
    def _proprio(self, q, dq, gyro, quat):
        g = rot_inv(np.asarray(quat, np.float64), np.array([0, 0, -1.0]))
        return np.concatenate([np.asarray(q, np.float32) - self.P["default_pos"].astype(np.float32), np.asarray(dq, np.float32), np.asarray(gyro, np.float32), g.astype(np.float32), self.prev]).astype(np.float32)
    def reset(self, q, dq, gyro, quat, paused=True):
        self.t = 0; self.paused = paused; self.prev = np.zeros(N, np.float32)
        self.hp = np.tile(self._proprio(q, dq, gyro, quat), (self.H, 1))
        ref0 = self.M["rq"][0]
        self.off = qmul(proj_yaw_f16(ref0), qconj(proj_yaw(np.asarray(quat, np.float64))))
        qf = np.concatenate([qmul(self.off, np.asarray(quat, np.float64)), self.M["rq"][0]]).astype(np.float32)
        self.hq = np.tile(qf, (self.H, 1))
    def tick(self, q, dq, gyro, quat):
        paused = self.paused
        if not paused:
            self.t += 1
            if self.t >= self.M["T"]: self.t = self.M["T"] - 1; self.paused = True
        jp, root = self._slice(self.t, paused)
        self.hp = np.roll(self.hp, -1, 0); self.hp[-1] = self._proprio(q, dq, gyro, quat)
        ri = int(np.clip(self.t + (0 if paused else -1), 0, self.M["T"] - 1))
        self.hq = np.roll(self.hq, -1, 0)
        self.hq[-1] = np.concatenate([qmul(self.off, np.asarray(quat, np.float64)), self.M["rq"][ri]]).astype(np.float32)
        a = self.s.run(["action"], {"proprio": self.hp.reshape(-1), "root_quat_hist": self.hq.reshape(-1), "ref_joint_pos": jp, "ref_root": root})[0].reshape(-1)
        self.prev = a.astype(np.float32)
        return self.prev.copy(), self.P["default_pos"] + a.astype(np.float64) * self.P["action_scale"]

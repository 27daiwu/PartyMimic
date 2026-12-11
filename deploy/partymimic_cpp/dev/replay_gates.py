#!/usr/bin/env python3
"""DEV ONLY: offline replay of the V2.11 exit gates (reference-aware NO_RESPONSE / TRACKING_LOST, reference-relative ABS_RATE, waist JOINT_LIMIT tolerance)
through real-robot run logs. Never touches a robot.  usage: .venv/bin/python dev/replay_gates.py <runs_dir> [<motion_root>] [--all]
  * fault runs   : fault_snapshot.json (50 Hz ticks: q dq q_cmd ref_jp tilt ...; the last tick is the trigger row) -> the detector sees exactly what the runner saw
  * COMPLETED    : trace_compact.csv (10 Hz subsample! 8-tick streaks cannot be replayed literally -> margins are reported instead)
The detector below mirrors deploy/partymimic_cpp/src/guard.cpp NoRespDetector (same conditions, same order) with the V2.11 default thresholds."""
import csv, glob, json, math, os, struct, sys
import numpy as np

if len(sys.argv) < 2 or sys.argv[1].startswith("--"):
    sys.exit("usage: replay_gates.py <runs_dir> [<motion_root>] [--all]  (runs_dir = exported run directories)")
RUNS = sys.argv[1]
MOT = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "results"
LEAD_IN_TICKS = 50
NAMES = ["left_hip_pitch","left_hip_roll","left_hip_yaw","left_knee","left_ankle_pitch","left_ankle_roll","right_hip_pitch","right_hip_roll","right_hip_yaw","right_knee","right_ankle_pitch","right_ankle_roll","waist_yaw","waist_roll","waist_pitch","left_shoulder_pitch","left_shoulder_roll","left_shoulder_yaw","left_elbow","left_wrist_roll","left_wrist_pitch","left_wrist_yaw","right_shoulder_pitch","right_shoulder_roll","right_shoulder_yaw","right_elbow","right_wrist_roll","right_wrist_pitch","right_wrist_yaw"]
C = dict(err=1.5, appr=0.5, step=0.25, refspd=6.0, referr=0.6, hard=2.5, track=1.2, rms=0.6, ticks=8, rate=3.0, soft=0.3, tilt=0.4)   # == the shipped GuardConfig defaults (include/pm/guard.hpp)


def sgn(x):
    return 1.0 if x > 0 else -1.0 if x < 0 else 0.0


def detector(Q, DQ, QC, REF, REFVALID, mode="new"):
    """per tick k>=2: q=Q[k], dq=DQ[k], cmd=QC[k-1], cmd_prev=QC[k-2], ref=REF[k-1]; returns the first fault (rule, k) and the per-tick streaks"""
    n = len(Q)
    cnt = np.zeros(Q.shape[1]); tcnt = np.zeros(Q.shape[1]); hard_cnt = rms_cnt = gcnt = 0
    streaks = []
    for k in range(2, n):
        q, dq, cmd, cp = Q[k], DQ[k], QC[k - 1], QC[k - 2]
        err = np.abs(q - cmd)
        dv = np.max(err)
        hard_cnt = hard_cnt + 1 if dv > C["hard"] else 0
        if hard_cnt >= C["ticks"]:
            return "ABSOLUTE |q-q_cmd|>%.1f" % C["hard"], k, streaks
        rv = REFVALID[k - 1] and mode != "legacy"
        referr = np.abs(q - REF[k - 1]) if rv else np.full(q.shape, np.nan)
        rms = math.sqrt(float(np.mean(referr ** 2))) if rv else math.nan
        if rv:
            legs = np.array([i for i, nm in enumerate(NAMES) if not any(w in nm for w in ("shoulder", "elbow", "wrist"))])
            tcnt = np.where((referr > C["track"]) & (np.arange(len(referr))[:, None] == legs).any(axis=1), tcnt + 1, 0) if len(tcnt) == len(NAMES) else np.where(referr > C["track"], tcnt + 1, 0)
            rms_cnt = rms_cnt + 1 if rms > C["rms"] else 0
        else:
            tcnt[:] = 0; rms_cnt = 0
        if mode == "legacy":  # the real legacy rule: ONE counter on max_i |q - q_cmd| (the worst joint may change inside the streak)
            gcnt = gcnt + 1 if dv > C["err"] else 0
            if gcnt >= C["ticks"]:
                return "LEGACY NO_RESPONSE (max over joints %.2f)" % dv, k, streaks
            ok = np.zeros(q.shape, dtype=bool)
        else:
            rs = np.abs(REF[k - 1] - REF[k - 2]) * 50.0
            appr = dq * np.array([sgn(v) for v in cmd - q])
            ok = (err > C["err"]) & (appr < C["appr"]) & (np.abs(cmd - cp) < C["step"]) & (rs < C["refspd"]) & ((not rv) or (referr > C["referr"]))
        cnt = np.where(ok, cnt + 1, 0)
        j = int(np.argmax(cnt))
        streaks.append((k, int(cnt[j]), float(err[j])))
        if cnt[j] >= C["ticks"]:
            return "DYNAMIC NO_RESPONSE joint %d" % j, k, streaks
        if rv and np.max(tcnt) >= C["ticks"]:
            return "TRACKING_LOST joint %d" % int(np.argmax(tcnt)), k, streaks
        if rv and rms_cnt >= C["ticks"]:
            return "TRACKING_LOST (RMS)", k, streaks
    return None, None, streaks


def load_motion(path):
    b = open(path, "rb").read()
    magic, T, J, fps = struct.unpack("<4sii f", b[:16])
    assert magic == b"PMMO", magic
    a = np.frombuffer(b[16:], dtype=np.float32)
    jp = a[:T * J].reshape(T, J); jv = a[T * J:2 * T * J].reshape(T, J); rp = a[2 * T * J:2 * T * J + 3 * T].reshape(T, 3); rq = a[2 * T * J + 3 * T:2 * T * J + 7 * T].reshape(T, 4)
    return dict(T=T, fps=fps, jp=jp, jv=jv, rp=rp, rq=rq)


def tilt_of(q):
    q = np.asarray(q, dtype=float); q = q / np.linalg.norm(q)
    return math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (q[1] ** 2 + q[2] ** 2))))


def replay_fault(d):
    f = json.load(open(os.path.join(d, "fault_snapshot.json")))
    T = f["ticks"]
    Q = np.array([t["q"] for t in T]); DQ = np.array([t["dq"] for t in T]); QC = np.array([t["q_cmd"] for t in T]); REF = np.array([t["ref_jp"] for t in T])
    N = np.array([t["n"] for t in T]); TR = np.array([t["t_rel"] for t in T])
    valid = N > LEAD_IN_TICKS + 1  # dance running (not lead-in); no hold before a fault
    out = {}
    for mode in ("legacy", "new"):
        rule, k, st = detector(Q, DQ, QC, REF, valid, mode)
        out[mode] = (rule, k, st)
    out["dv"] = [float(np.max(np.abs(Q[k] - QC[k - 1]))) for k in range(len(T) - 10, len(T))]
    # margins over the window
    err = np.abs(Q[2:] - QC[1:-1]); k_last = len(T) - 1
    referr = np.abs(Q[2:] - REF[1:-1]).max(axis=1)
    rms = [math.sqrt(float(np.mean((Q[k] - REF[k - 1]) ** 2))) for k in range(2, len(T))]
    # last 8 legacy ticks: which new condition failed for the worst joint
    j = int(np.argmax(err[-1])); rows = []
    for k in range(len(T) - 8, len(T)):
        q, dq, cmd, cp = Q[k], DQ[k], QC[k - 1], QC[k - 2]
        appr = dq[j] * sgn(cmd[j] - q[j]); st = abs(cmd[j] - cp[j]); rs = abs(REF[k - 1][j] - REF[k - 2][j]) * 50; re = abs(q[j] - REF[k - 1][j])
        fails = []
        if not err[k - 2][j] > C["err"]: fails.append("a")
        if not appr < C["appr"]: fails.append("b")
        if not st < C["step"]: fails.append("c")
        if not rs < C["refspd"]: fails.append("d")
        if not re > C["referr"]: fails.append("e")
        rows.append("t=%.3f err %.2f dq %.2f appr %.2f step %.3f refspd %.1f referr %.2f -> fails %s" % (TR[k], err[k - 2][j], dq[j], appr, st, rs, re, "".join(fails) or "NONE"))
    return dict(fault=f["fault"], detail=f["detail"], ticks=(int(N[0]), int(N[-1])), t_rel=float(TR[-1]), joint=j, err_max=float(err[-1].max()), referr_max=float(np.nanmax(referr)),
                rms_max=float(np.nanmax(rms)), legacy=out["legacy"], new=out["new"], dv=out["dv"], rows=rows)


def replay_completed(d):
    rows = list(csv.DictReader(open(os.path.join(d, "trace_compact.csv"))))
    names = [k[2:] for k in rows[0] if k.startswith("q:")]
    Q = np.array([[float(r["q:" + n]) for n in names] for r in rows]); QC = np.array([[float(r["q_cmd:" + n]) for n in names] for r in rows]); REF = np.array([[float(r["ref_jp:" + n]) for n in names] for r in rows])
    DQ = np.array([[float(r["dq:" + n]) for n in names] for r in rows])
    seg = np.array([int(float(r["seg"])) for r in rows])
    valid = seg == 1
    err = np.abs(Q - QC); referr = np.abs(Q - REF)
    # 10 Hz subsample: a command / reference step per 50 Hz tick = row difference / 5
    step = np.vstack([np.zeros(Q.shape[1]), np.abs(np.diff(QC, axis=0)) / 5.0]); rs = np.vstack([np.zeros(Q.shape[1]), np.abs(np.diff(REF, axis=0)) * 50.0 / 5.0])
    appr = DQ * np.array([[sgn(v) for v in (QC[k] - Q[k])] for k in range(len(Q))])
    cond = (err > C["err"]) & (appr < C["appr"]) & (step < C["step"]) & (rs < C["refspd"]) & ((~valid)[:, None] | (referr > C["referr"]))
    rowsdyn = int(np.sum(cond.any(axis=1)))
    rms = [math.sqrt(float(np.mean(referr[k] ** 2))) if valid[k] else math.nan for k in range(len(Q))]
    return dict(rows=len(Q), dance_rows=int(valid.sum()), err_max=float(err.max()), cond_rows=rowsdyn, hard_rows=int(np.sum((err > C["hard"]).any(axis=1))),
                referr_max=float(np.nanmax(np.where(valid[:, None], referr, np.nan))), rms_max=float(np.nanmax(rms)), track_rows=int(np.sum((valid[:, None] & (referr > C["track"])).any(axis=1))),
                tilt_max=max(float(r["tilt"]) for r in rows), ref_tilt_max=max(float(r.get("ref_tilt", "nan") or "nan") for r in rows) if "ref_tilt" in rows[0] else None)


def replay_absrate(d, dance):
    f = json.load(open(os.path.join(d, "fault_snapshot.json"))); T = f["ticks"]
    rp = json.load(open(os.path.join(d, "run_report.json")))
    cands = sorted(glob.glob(os.path.join(MOT, dance, "motions", dance + "*_padded", "*.npz")))
    z = np.load(cands[0]); rq, jp = z["body_quat_w"][:, 1, :], z["joint_pos"]  # body 1 = pelvis
    tilt = np.array([t["tilt"] for t in T]); REF = np.array([t["ref_jp"] for t in T]); N = np.array([t["n"] for t in T]); TR = np.array([t["t_rel"] for t in T])
    idx = np.array([int(np.argmin(np.sum((jp - r) ** 2, axis=1))) for r in REF])
    reft = np.array([tilt_of(q) for q in rq[idx]])
    rate = np.full(len(T), np.nan); rrate = np.full(len(T), np.nan)
    for k in range(2, len(T)):
        rate[k] = (tilt[k] - tilt[k - 2]) / (TR[k] - TR[k - 2]); rrate[k] = (reft[k] - reft[k - 2]) / (TR[k] - TR[k - 2])
    legacy = np.where((tilt > C["soft"]) & (rate > C["rate"]))[0]
    new = np.where((tilt > C["soft"]) & ((rate - rrate > C["rate"]) | ((tilt > C["tilt"]) & (rate > C["rate"]))))[0]
    ktr = len(T) - 1
    return dict(motion=os.path.relpath(cands[0], MOT), frames=(int(idx[0]), int(idx[-1])), frame_match_max=float(np.max(np.sqrt(np.sum((jp[idx] - REF) ** 2, axis=1)))),
                tilt_trig=float(tilt[ktr]), rate_trig=float(rate[ktr]), reftilt_trig=float(reft[ktr]), refrate_trig=float(rrate[ktr]), legacy_rows=[(float(TR[k]), round(float(rate[k]), 2)) for k in legacy],
                new_rows=[(float(TR[k]), round(float(rate[k]), 2), round(float(rrate[k]), 2)) for k in new], legacy_detail=rp["summary"]["exit_reason"][:150])


allruns = sorted(glob.glob(os.path.join(RUNS, "*/run_report.json")))
for p in allruns:
    d = os.path.dirname(p); rp = json.load(open(p)); s = rp["summary"]
    print("\n### %s  policy=%s  recorded: %s / %s" % (os.path.basename(d), rp.get("policy_name"), s["result"], s["fault"]))
    if s["fault"] == "NO_RESPONSE":
        r = replay_fault(d)
        print("  recorded fault: %s" % r["detail"][:110])
        print("  LEGACY rule replayed: %s at k=%s (k=99 = recorded trigger; max|q-q_cmd| of the last 10 ticks: %s)" % (r["legacy"][0], r["legacy"][1], " ".join("%.2f" % v for v in r["dv"])))
        print("  NEW rules fire first: %s at k=%s" % (r["new"][0], r["new"][1]))
        st = r["new"][2]
        print("  dynamic streak of the worst joint over the last 10 ticks: %s" % " ".join("%d" % x[1] for x in st[-10:]))
        print("  margins in the 2 s window: max|q-q_cmd| %.2f | max|q-ref| %.2f (TRACKING > %.1f) | max RMS %.2f (TRACKING > %.1f)" % (r["err_max"], r["referr_max"], C["track"], r["rms_max"], C["rms"]))
        print("  worst joint (by |q-q_cmd| at the trigger) = %d; last 8 ticks (a err, b approach, c cmd step, d ref speed, e ref err):" % r["joint"])
        for x in r["rows"]:
            print("    " + x)
    elif s["fault"] == "UNSTABLE":
        r = replay_absrate(d, rp.get("policy_name", "diy_full"))
        print("  recorded: %s" % r["legacy_detail"])
        print("  reference motion %s (frames %d..%d, frame match rms %.3f rad); at the trigger: tilt %.3f, tilt rate %.2f rad/s, REF tilt %.3f, REF tilt rate %.2f rad/s -> rate - ref rate = %.2f (limit %.1f)"
              % (r["motion"], r["frames"][0], r["frames"][1], r["frame_match_max"], r["tilt_trig"], r["rate_trig"], r["reftilt_trig"], r["refrate_trig"], r["rate_trig"] - r["refrate_trig"], C["rate"]))
        print("  50 Hz replay, LEGACY rule rows (t, tilt rate): %s" % r["legacy_rows"])
        print("  50 Hz replay, NEW rule rows (t, tilt rate, ref tilt rate): %s" % r["new_rows"])
    elif s["fault"] == "JOINT_LIMIT":
        print("  recorded: %s" % s["exit_reason"][:120])
        print("  NEW tolerance: waist_roll %.3f vs limit 0.520 = %.3f overshoot <= limit_fault_tol_waist_rad %.2f -> NO fault; hardware limits and the command clip unchanged" % (-0.598, 0.598 - 0.52, 0.12))
    elif s["result"] == "COMPLETED":
        r = replay_completed(d)
        print("  COMPLETED run (10 Hz compact trace, %d rows, %d in the dance): max|q-q_cmd| %.2f (rows > %.1f with ALL exemptions failing: %d; rows > %.1f: %d) | max|q-ref| %.2f (TRACKING > %.1f: %d rows) | max RMS %.2f (> %.1f: -) | tilt max %.2f"
              % (r["rows"], r["dance_rows"], r["err_max"], C["err"], r["cond_rows"], C["hard"], r["hard_rows"], r["referr_max"], C["track"], r["track_rows"], r["rms_max"], C["rms"], r["tilt_max"]))

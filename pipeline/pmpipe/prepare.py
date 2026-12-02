"""prepare / preview: adopt the native PartyMimic NPZ of a dance (Video2Robot output, see native.py), kinematic QA, padded training clip helper.

V2.3: the legacy robot_motion.pkl converter (which needed an external converter checkout) is removed; native Video2Robot NPZ input (`./video2robot.sh <video>`) is the supported
input. The QA / FK tooling is vendored in motion_fk.py; nothing outside this repository is imported.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from .core import DATASETS, Dance, Logger, die, now, read_json, sha256, write_json

PAD = 50  # hold frames before / after the dance (matches evaluator PAD and the C++ lead-in of 1 s)
DURATION_CHECK = "duration_ok(2s..60s)"


def make_padded(src: str, dst: str, n: int = PAD):
    z = np.load(src, allow_pickle=True)
    out = {k: z[k] for k in z.files}

    def pad(a, zero=False):
        h, t = np.repeat(a[:1], n, 0), np.repeat(a[-1:], n, 0)
        if zero:
            h, t = np.zeros_like(h), np.zeros_like(t)
        return np.concatenate([h, a, t], 0)
    for k in ("joint_pos", "body_pos_w", "body_quat_w"):
        out[k] = pad(z[k])
    for k in ("joint_vel", "body_lin_vel_w", "body_ang_vel_w"):
        out[k] = pad(z[k], zero=True)
    np.savez(dst, **out)
    return out["joint_pos"].shape


def long_training_override(report: dict, allow_long: bool = False) -> bool:
    """True only for an explicitly requested >60 s training reference whose sole QA failure is duration.

    The QA verdict remains FAIL and packaging still enforces the frozen 60 s template ceiling.  This is a
    training-only admission, never a claim that the long sequence is inside the validated deployment envelope.
    """
    checks = report.get("checks") or {}
    return bool(allow_long and report.get("verdict") == "FAIL" and float((report.get("clip") or {}).get("duration_s", 0)) > 60.0
                and checks.get(DURATION_CHECK) is False and all(v for k, v in checks.items() if k != DURATION_CHECK))


def qa(dance: Dance, src, src_sha: str, trimmed: int, glitch_ev: list) -> dict:
    """Kinematic QA of the native 50 Hz clip. verdict FAIL blocks training; WARN is reported."""
    from .motion_fk import G1_JOINT_NAMES, ground_clearance, load_g1_model
    z = np.load(dance.npz, allow_pickle=True)
    jp, jv = z["joint_pos"], z["joint_vel"]
    fps = float(z["fps"][0])
    T = len(jp)
    bi = list(z["body_names"]).index("pelvis")
    rp, rq = z["body_pos_w"][:, bi], z["body_quat_w"][:, bi]
    model = load_g1_model()

    clr, worst = ground_clearance(model, rp, rq, jp)
    dots = np.abs(np.sum(rq[1:] * rq[:-1], -1))
    flips = int(np.sum(np.sum(rq[1:] * rq[:-1], -1) < 0))
    lim = model.jnt_range[1:]
    viol = float(np.max(np.maximum(lim[:, 0] - jp, jp - lim[:, 1])))
    vel_lim = np.array([32, 32, 32, 20, 37, 37, 32, 32, 32, 20, 37, 37, 32, 0, 0, 37, 37, 37, 37, 37, 22, 22, 37, 37, 37, 37, 37, 22, 22], float)  # G1 hardware (deploy policy_params)
    known = vel_lim > 0
    over = float(np.max(np.abs(jv)[:, known] / vel_lim[known]))
    root_lin = np.linalg.norm(z["body_lin_vel_w"][:, bi], axis=-1)
    root_ang = np.linalg.norm(z["body_ang_vel_w"][:, bi], axis=-1)
    checks = {
        "finite": bool(all(np.isfinite(z[k]).all() for k in ("joint_pos", "joint_vel", "body_pos_w", "body_quat_w"))),
        "joint_order_exact": list(z["joint_names"]) == list(G1_JOINT_NAMES),
        "pelvis_first": list(z["body_names"])[0] == "pelvis",
        "fps_50": abs(fps - 50.0) < 1e-6,
        DURATION_CHECK: 2.0 <= T / fps <= 60.0,
        "ground_clearance_ok": clr >= -1e-6,
        "joint_limit_violation_ok(<=0.05rad)": viol <= 0.05,
    }
    warns = []
    if over > 1.0:
        warns.append(f"joint velocity reaches {over:.2f}x the hardware limit (feasibility risk)")
    if T / fps > 12.0:
        warns.append(f"dance is {T / fps:.1f}s > 12 s (default site.conf max_run_s): `pm package` writes an explicit per-package max_run_s override (recorded in ADMISSION.json run_caps); dances > 60 s (compile-time ABS_MAX_RUN_S) are refused. Long dances are outside the validated envelope")
    if root_lin.max() > 5.0:
        warns.append(f"root linear speed up to {root_lin.max():.1f} m/s")
    if flips:
        warns.append(f"{flips} quaternion sign flips (harmless for matrix-based metrics)")
    if trimmed:
        warns.append(f"dropped {trimmed} leading source frame(s): tracker-init glitch")
    verdict = "FAIL" if not all(checks.values()) else ("WARN" if warns else "PASS")
    out = dict(dance=dance.name, time=now(), verdict=verdict, checks=checks, warnings=warns,
               source=dict(path=str(src), sha256=src_sha, trimmed_leading_frames=trimmed, glitch_evidence=glitch_ev),
               clip=dict(frames=T, fps=fps, duration_s=T / fps, root_z_offset_m=float(z["root_z_offset_m"][0]) if "root_z_offset_m" in z.files else None,
                         min_ground_clearance_m=float(clr), worst_geom=str(worst), joint_limit_violation_rad=viol,
                         max_joint_vel_rad_s=float(np.abs(jv).max()), max_joint_vel_over_hw_limit=over, max_root_lin_vel=float(root_lin.max()),
                         max_root_ang_vel=float(root_ang.max()), quat_sign_flips=flips, quat_adjacent_min_abs_dot=float(dots.min()),
                         root_xy_travel_m=float(np.linalg.norm(rp[-1, :2] - rp[0, :2])), root_height_min=float(rp[:, 2].min()), root_height_max=float(rp[:, 2].max())),
               npz_sha256=sha256(dance.npz))
    return out


def prepare(dance: Dance, source: str | None = None, trim: str = "auto", force: bool = False, log=None, use: str = "auto", allow_long: bool = False) -> dict:
    """Adopt the native NPZ of `dance` (see native.import_native). `source` = .npz file / Video2Robot project dir; default = <dataset root>/<dance>/partymimic, or the
    already imported files of the dance (re-import only with --force). `trim` is accepted for CLI compatibility and ignored (Video2Robot already trims).
    allow_long is a training-only override for a >60 s reference with no other QA failure; it never relaxes packaging."""
    log = log or Logger(dance.dir / "logs" / "prepare.log")
    from .native import import_native
    if source:
        return import_native(dance, source, use=use, force=force, log=log, allow_long=allow_long)
    prev = read_json(dance.metrics / "prepare.json")
    if prev and not force and dance.npz.exists() and dance.padded_npz.exists() and sha256(dance.npz) == prev.get("npz_sha256"):
        return prev
    if (dance.src_dir / "partymimic").is_dir():
        return import_native(dance, str(dance.src_dir), use=use, force=force, log=log, allow_long=allow_long)
    if prev:
        die(f"native motion files of '{dance.name}' are missing or changed ({dance.npz}); re-import with `./pm prepare {dance.name} --source <project or npz> --force`")
    die(f"no native motion for '{dance.name}': expected {dance.src_dir / 'partymimic'} (Video2Robot output of `./video2robot.sh <video>`) or pass --source <npz | project dir>. "
        "The legacy robot_motion.pkl converter was removed in V2.3.")


def preview(dance: Dance, video: bool = False, log=None) -> dict:
    """QA text summary + overview figure (+ optional MuJoCo EGL video). Needs `prepare` to have run."""
    if not dance.npz.exists():
        die(f"{dance.npz} missing: run `./pm prepare {dance.name}` first")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(dance.npz, allow_pickle=True)
    jp, jv = z["joint_pos"], z["joint_vel"]
    T, fps = len(jp), float(z["fps"][0])
    t = np.arange(T) / fps
    bi = list(z["body_names"]).index("pelvis")
    rp = z["body_pos_w"][:, bi]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7))
    ax[0, 0].plot(rp[:, 0], rp[:, 1]); ax[0, 0].set_title("root XY (m)"); ax[0, 0].axis("equal"); ax[0, 0].plot(*rp[0, :2], "go"); ax[0, 0].plot(*rp[-1, :2], "rs")
    ax[0, 1].plot(t, rp[:, 2]); ax[0, 1].set_title("root height (m)")
    ax[0, 2].plot(t, np.linalg.norm(z["body_lin_vel_w"][:, bi], axis=-1), label="lin m/s"); ax[0, 2].plot(t, np.linalg.norm(z["body_ang_vel_w"][:, bi], axis=-1), label="ang rad/s"); ax[0, 2].legend(); ax[0, 2].set_title("root speed")
    ax[1, 0].plot(t, jp); ax[1, 0].set_title("joint pos (29)")
    ax[1, 1].plot(t, np.abs(jv).max(-1)); ax[1, 1].set_title("max |joint vel| (rad/s)")
    names = [str(n) for n in z["joint_names"]]
    top = np.argsort(-np.abs(jv).max(0))[:6]
    for i in top:
        ax[1, 2].plot(t, jv[:, i], label=names[i].replace("_joint", ""))
    ax[1, 2].legend(fontsize=6); ax[1, 2].set_title("fastest joints (rad/s)")
    for a in ax.flat:
        a.set_xlabel("t (s)") if a is not ax[0, 0] else None; a.grid(alpha=.3)
    fig.suptitle(f"{dance.name}: {T} frames @ {fps:.0f} Hz = {T / fps:.2f} s"); fig.tight_layout()
    png = dance.dir / "reports" / f"{dance.name}_preview.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=110); plt.close(fig)
    rep = read_json(dance.metrics / "qa_kinematic.json", {})
    print(f"== {dance.name}  QA {rep.get('verdict')}  {T} frames, {T / fps:.2f}s, root travel {rep.get('clip', {}).get('root_xy_travel_m', 0):.2f} m")
    for w in rep.get("warnings", []):
        print("  WARN:", w)
    print("  preview figure:", png)
    out = {"png": str(png)}
    if video:
        out["video"] = _render_video(dance, z)
    return out


def _render_video(dance: Dance, z) -> str | None:
    """Best-effort MuJoCo EGL render of the reference clip (G1 MJCF of the converter). Returns the mp4 path or None."""
    try:
        import os
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco
        from .motion_fk import load_g1_model
        import imageio.v2 as imageio
        m = load_g1_model()
        d = mujoco.MjData(m)
        r = mujoco.Renderer(m, 480, 640)
        cam = mujoco.MjvCamera(); cam.distance, cam.elevation, cam.azimuth = 3.2, -12, 140
        bi = list(z["body_names"]).index("pelvis")
        out = dance.dir / "reports" / f"{dance.name}_preview.mp4"
        w = imageio.get_writer(str(out), fps=25)
        for k in range(0, len(z["joint_pos"]), 2):
            d.qpos[:3], d.qpos[3:7], d.qpos[7:] = z["body_pos_w"][k, bi], z["body_quat_w"][k, bi], z["joint_pos"][k]
            mujoco.mj_forward(m, d); cam.lookat[:] = d.qpos[:3]
            r.update_scene(d, cam); w.append_data(r.render())
        w.close()
        return str(out)
    except Exception as e:  # headless / missing imageio: not fatal
        print(f"  (video skipped: {type(e).__name__}: {e})")
        return None

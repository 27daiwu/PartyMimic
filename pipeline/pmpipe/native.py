"""Native-NPZ input (V2.1): discover and import the PartyMimic-native motion files written by Video2Robot (`./video2robot.sh`).

Video2Robot already does the conversion work: 50 Hz resampling, leading-glitch trim, ground alignment, optional GUI crop and the padded training clip.
This module therefore NEVER resamples, trims, crops or pads again when a finished product exists:

  <project>/partymimic/<n>/<n>.npz                      raw 50 Hz clip
  <project>/partymimic/<n>_padded/<n>_padded.npz        1 s hold + clip + 1 s hold (training clip)
  <project>/partymimic/<n>_crop/<n>_crop.npz            cropped clip   (+ <n>_crop_padded/)

Selection: the cropped clip when one exists (it is the user's final cut), else the raw clip; `use="raw"|"crop"` overrides.
A padded twin is adopted when it is consistent with the unpadded clip (shape T+100, hold frames == edge frames, zero hold velocities, interior bit-identical);
a missing or inconsistent twin is regenerated with the pipeline's own `make_padded` recipe (never from a resampled / re-trimmed clip); a lone padded file is un-padded by slicing.
Files are copied byte-for-byte into results/<dance>/motions/ (the layout every later stage reads); the originals are never modified.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .core import DATASETS, Dance, Logger, die, now, read_json, say, sha256, write_json

PAD = 50
POS_KEYS = ("joint_pos", "body_pos_w", "body_quat_w")
VEL_KEYS = ("joint_vel", "body_lin_vel_w", "body_ang_vel_w")


# ----------------------------------------------------------------------------------------------------------------------------- discovery
def _clip_dirs(motion_root: Path) -> dict[str, dict]:
    """{variant: {npz, padded}} found in a Video2Robot `partymimic/` directory (variants: raw, crop)."""
    out: dict[str, dict] = {}
    for d in sorted(p for p in motion_root.iterdir() if p.is_dir()):
        n = d.name
        if n.endswith("_padded"):
            continue
        f = d / f"{n}.npz"
        if not f.exists():
            continue
        pad = motion_root / f"{n}_padded" / f"{n}_padded.npz"
        out["crop" if n.endswith("_crop") else "raw"] = dict(name=n, npz=f, padded=pad if pad.exists() else None)
    return out


def discover(spec: str, name: str | None = None, use: str = "auto") -> dict:
    """Resolve `spec` (dance name under the dataset root | project dir | partymimic/ dir | clip dir | .npz file) to a selection:
    dict(name, variant, npz|None, padded|None, found={...}). Raises SystemExit with a hint when nothing usable is there."""
    p = Path(spec).expanduser()
    if not p.exists() and "/" not in spec:
        p = DATASETS / spec
    if not p.exists():
        die(f"input not found: {spec} (a dance name under {DATASETS}, a Video2Robot project dir, or an .npz file)")
    found: dict[str, dict] = {}
    proj_name = None
    if p.is_file() and p.suffix == ".npz":
        stem = p.stem
        base = stem[:-7] if stem.endswith("_padded") else stem
        sib = p.parent.parent
        twin_dir = sib / (base + "_padded") if not stem.endswith("_padded") else p.parent
        twin = twin_dir / f"{base}_padded.npz"
        if stem.endswith("_padded"):
            raw = sib / base / f"{base}.npz"
            found["raw" if not base.endswith("_crop") else "crop"] = dict(name=base, npz=raw if raw.exists() else None, padded=p)
        else:
            found["raw" if not base.endswith("_crop") else "crop"] = dict(name=base, npz=p, padded=twin if twin.exists() else None)
        proj_name = p.parent.parent.parent.name if p.parent.parent.name == "partymimic" else base.removesuffix("_crop")
    else:
        root = p / "partymimic" if (p / "partymimic").is_dir() else (p if p.name == "partymimic" else None)
        if root is not None:
            found = _clip_dirs(root)
            proj_name = (root.parent.name)
        elif any(p.glob("*.npz")):  # a single clip directory (<n>/ or <n>_padded/)
            f = sorted(p.glob("*.npz"))[0]
            return discover(str(f), name, use)
        if not found:
            hint = f"no `partymimic/` output in {p}: run `./video2robot.sh <video>` (Video2Robot) first" if p.is_dir() else ""
            die(f"no native PartyMimic NPZ found for '{spec}'. {hint}")
    if use == "raw" and "raw" not in found:
        die(f"--use raw requested but no raw clip found (have: {', '.join(found)})")
    if use == "crop" and "crop" not in found:
        die(f"--use crop requested but no cropped clip found (have: {', '.join(found)})")
    variant = use if use in ("raw", "crop") else ("crop" if "crop" in found else "raw")
    sel = found[variant]
    nm = name or proj_name or sel["name"].removesuffix("_crop")
    return dict(name=nm, variant=variant, npz=sel["npz"], padded=sel["padded"], found={k: {kk: str(vv) if vv else None for kk, vv in v.items()} for k, v in found.items()})


# ----------------------------------------------------------------------------------------------------------------------------- padding logic
def _is_per_frame(z, k: str, T: int) -> bool:
    a = z[k]
    return a.ndim >= 1 and a.shape[0] == T and k not in ("fps", "joint_names", "body_names", "source", "input_fps", "root_z_offset_m", "crop_source", "crop_range", "crop_input_frames", "trimmed_leading_frames")


def _load(path) -> dict:
    with np.load(path, allow_pickle=True) as z:
        return {k: z[k] for k in z.files}


def padded_consistency(unp: dict, pad: dict) -> list[str]:
    """Problems that make `pad` unusable as the padded twin of `unp` (empty list = adopt as is)."""
    T = len(unp["joint_pos"])
    bad = []
    if len(pad["joint_pos"]) != T + 2 * PAD:
        return [f"padded has {len(pad['joint_pos'])} frames, expected {T + 2 * PAD}"]
    for k in POS_KEYS:
        if not np.array_equal(pad[k][PAD:PAD + T], unp[k]):
            bad.append(f"{k}: interior differs from the unpadded clip")
        if not (np.array_equal(pad[k][:PAD], np.repeat(unp[k][:1], PAD, 0)) and np.array_equal(pad[k][-PAD:], np.repeat(unp[k][-1:], PAD, 0))):
            bad.append(f"{k}: hold frames are not the edge frames")
    for k in VEL_KEYS:
        if not np.array_equal(pad[k][PAD:PAD + T], unp[k]):
            bad.append(f"{k}: interior differs from the unpadded clip")
        if np.abs(pad[k][:PAD]).max() > 0 or np.abs(pad[k][-PAD:]).max() > 0:
            bad.append(f"{k}: hold velocities are not zero")
    return bad


def looks_padded(z: dict) -> bool:
    T = len(z["joint_pos"])
    if T <= 2 * PAD + 2:
        return False
    return all(np.array_equal(z[k][:PAD], np.repeat(z[k][PAD:PAD + 1], PAD, 0)) and np.array_equal(z[k][-PAD:], np.repeat(z[k][-PAD - 1:-PAD], PAD, 0)) for k in POS_KEYS) \
        and all(np.abs(z[k][:PAD]).max() == 0 and np.abs(z[k][-PAD:]).max() == 0 for k in VEL_KEYS)


def unpad(z: dict) -> dict:
    T = len(z["joint_pos"])
    return {k: (v[PAD:T - PAD].copy() if _is_per_frame(z, k, T) else v) for k, v in z.items()}


# ----------------------------------------------------------------------------------------------------------------------------- import
def refuse_motion_source_change(dance: Dance, prev: dict, sel: dict, sha_in: str | None, sha_pad_in: str | None):
    """A dance's existing runs keep their old reference; never silently retrain a new crop on old checkpoints/evaluations."""
    if not prev or prev.get("input_npz_sha256") is None:
        return
    changed = (prev.get("input_npz_sha256") != sha_in or prev.get("input_padded_sha256") != sha_pad_in or prev.get("variant") != sel.get("variant"))
    runs = sorted((dance.index().get("runs") or {}).keys())
    if changed and runs:
        die(f"motion input of '{dance.name}' changed while existing run(s) {runs} are bound to the previous reference. Refusing to overwrite the shared motion or reuse old checkpoints/evaluations. "
            f"Use a NEW --name (for example '{dance.name}_crop') for the corrected motion; keep the old run as evidence.", 6)


def import_native(dance: Dance, spec: str, use: str = "auto", force: bool = False, log=None, allow_long: bool = False) -> dict:
    """Adopt the native NPZ(s) of `spec` as the dance's motion files + kinematic QA. Idempotent: unchanged inputs (sha256) are not touched again.
    allow_long only permits a >60 s, otherwise-valid reference to continue to training; the FAIL QA verdict and experimental grade remain.  V2.9 deployment needs separate duration configuration/admission."""
    from .prepare import make_padded, qa, long_training_override
    log = log or Logger(dance.dir / "logs" / "prepare.log")
    sel = discover(spec, dance.name, use)
    npz, padded = sel["npz"], sel["padded"]
    steps: list[str] = []
    unp = pad = None
    raw_was_padded = False
    if npz is not None:
        unp = _load(npz)
    elif padded is not None:  # only the padded file: slice the holds off (no re-trim, no resample)
        pad = _load(padded)
        if not looks_padded(pad):
            die(f"{padded}: only a padded file was found but it does not look padded (no 1 s holds): cannot recover the unpadded clip")
        unp = unpad(pad); steps.append("unpadded by slicing the 1 s holds")
    fps = float(np.asarray(unp["fps"]).reshape(-1)[0])
    if abs(fps - 50.0) > 1e-3:
        die(f"{npz or padded}: fps is {fps:g}, PartyMimic needs 50 Hz. This pipeline never resamples: re-export with `./video2robot.sh` (50 Hz native output)")
    if npz is not None and looks_padded(unp):  # a "raw" file that is in fact padded (e.g. a padded file passed alone, sibling missing)
        pad, unp = unp, unpad(unp); raw_was_padded = True; steps.append("input was already padded: unpadded by slicing, not padded twice")
    if pad is None and padded is not None:
        pad = _load(padded)
    problems = padded_consistency(unp, pad) if pad is not None else ["no padded twin found"]
    if problems:
        steps.append(f"padded twin regenerated with the pipeline recipe ({'; '.join(problems[:2])})")
    else:
        steps.append("padded twin adopted unchanged")
    sha_in = sha256(npz) if npz is not None else None
    sha_pad_in = sha256(padded) if (padded is not None and not problems) else None
    prev = read_json(dance.metrics / "prepare.json")
    refuse_motion_source_change(dance, prev, sel, sha_in, sha_pad_in)
    if (prev and not force and prev.get("origin") == "native" and prev.get("input_npz_sha256") == sha_in and prev.get("input_padded_sha256") == sha_pad_in
            and prev.get("variant") == sel["variant"] and dance.npz.exists() and dance.padded_npz.exists() and sha256(dance.npz) == prev.get("npz_sha256")):
        if allow_long:
            current_qa = read_json(dance.metrics / "qa_kinematic.json", {})
            if long_training_override(current_qa, True):
                current_qa["training_override"] = "duration_only: training only; V2.9 deployment requires separate duration config and admission"
                write_json(dance.metrics / "qa_kinematic.json", current_qa)
                prev = dict(prev, long_reference=True, training_override=current_qa["training_override"])
                write_json(dance.metrics / "prepare.json", prev)
        log("import: up to date (native inputs unchanged)")
        return prev
    dance.npz.parent.mkdir(parents=True, exist_ok=True)
    dance.padded_dir.mkdir(parents=True, exist_ok=True)
    # byte-for-byte copies whenever the file is used as is; otherwise write the recovered / regenerated arrays
    import shutil
    if npz is not None and not raw_was_padded:
        shutil.copy2(npz, dance.npz)
    else:
        np.savez(dance.npz, **unp)
    if not problems and padded is not None:
        shutil.copy2(padded, dance.padded_npz)
    else:
        make_padded(str(dance.npz), str(dance.padded_npz))
    trimmed = int(np.asarray(unp["trimmed_leading_frames"]).reshape(-1)[0]) if "trimmed_leading_frames" in unp else 0
    sha_src = sha256(dance.npz)
    rep = qa(dance, npz or padded, sha_src, trimmed, [])
    rep["input"] = dict(origin="native", variant=sel["variant"], found=sel["found"], steps=steps, cropped=sel["variant"] == "crop" or "crop_range" in unp,
                        crop_range=np.asarray(unp["crop_range"]).tolist() if "crop_range" in unp else None, resampled=False, retrimmed=False,
                        padded_twin_adopted=not problems, padded_problems=problems)
    long_override = long_training_override(rep, allow_long)
    if long_override:
        rep["training_override"] = "duration_only: training only; V2.9 deployment requires separate duration config and admission"
    write_json(dance.metrics / "qa_kinematic.json", rep)
    meta = dict(time=now(), origin="native", source=str(npz or padded), variant=sel["variant"], source_sha256=sha_src, input_npz_sha256=sha_in, input_padded_sha256=sha_pad_in,
                trim="native", trimmed=trimmed, npz=str(dance.npz), padded=str(dance.padded_npz), npz_sha256=sha_src, padded_sha256=sha256(dance.padded_npz),
                qa_verdict=rep["verdict"], steps=steps, cropped=rep["input"]["cropped"], found=sel["found"],
                long_reference=long_override, training_override=rep.get("training_override"))
    write_json(dance.metrics / "prepare.json", meta)
    (dance.metrics / "source_sha256.txt").write_text(f"{sha_src}  {npz or padded}\n")
    log("import native", variant=sel["variant"], steps=steps, QA=rep["verdict"], frames=rep["clip"]["frames"], seconds=round(rep["clip"]["duration_s"], 2), long_training_override=long_override)
    if rep["verdict"] == "FAIL" and not long_override:
        die(f"kinematic QA FAILED: {[k for k, v in rep['checks'].items() if not v]} (see {dance.metrics / 'qa_kinematic.json'})", 4)
    return meta

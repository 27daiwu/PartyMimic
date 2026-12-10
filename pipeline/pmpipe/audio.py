#!/usr/bin/env python3
"""V2.14: timeline-aware dance AUDIO - the music of a motion file stays in sync after a clip, a local time stretch or a refine.

The problem
  A dance's music is one track aligned to the dance's own reference (frame 0 = t 0, 50 Hz). `pmpipe.clip` keeps frames [a, b) of that reference and puts min-jerk blend frames in front and / or
  behind it; `research/v211/real/tyt/stretch.py` resamples a local window [a, b) by a factor s (slow motion / speed-up); the post-process / refine steps rewrite the joint curves WITHOUT touching
  the timeline. Shipping the untouched full track with a clip therefore plays the wrong music at the wrong time, and shipping it with a stretched clip drifts a little per stretched frame.

The model
  Every motion file carries a TIMELINE PLAN: the piecewise-linear map  output frame -> SOURCE frame  (in the frame domain of the reference the music is aligned to), where `null` means
  silence.  A plan is plain JSON (stored next to the motion as `<name>.audio.json` and inside the package's admission record); it never touches the joint curves, so an existing trained model
  keeps working - only the audio the package ships changes.

    * clip        [0, blend_in) silence -> [blend_in, +clip) copy of source frames [a, b) -> [.., total) silence
    * stretch     frames [a, b) -> round((b - a) * s) frames, source frame of output x is a + (x - a) / s; everything else unchanged
    * refine      identity (byte-identical copy of the source audio - a refined reference has the same length, so its audio must not change)
    * padded      the training / Sim2Sim layout (lead_in_frames + tail frames of frozen holds) -> silence around the core

Audio is rendered as 16 kHz mono signed 16-bit little-endian - exactly the format the deployment template plays (`audio/<dance>.pcm`, config.yaml `dances[].audio`). Copy segments are copied
sample for sample; scaled segments go through a WSOLA time-scaler (waveform-similarity overlap-add), which changes the duration but NOT the pitch (a time stretch, not a resample).

CLI:  python -m pmpipe.audio build --npz X.npz [--dance N] [--src FILE] [--out FILE]     (see also `./pm audio <dance>`)
"""
from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

RATE = 16000                  # template format: 16 kHz mono s16le (pm::PCM_RATE)
SPS = RATE / 50.0             # samples per dance frame (50 Hz native)
PLAN_VERSION = 1
AUDIO_EXTS = (".pcm", ".wav")
CONTAINER_EXTS = (".mp4", ".mov", ".mkv", ".m4a", ".aac", ".mp3", ".flac", ".ogg", ".webm")

# clip blend / padding conventions (pmpipe.clip.make_padded defaults)
PAD_LEAD, PAD_TAIL = 50, 25
SILENT_PEAK = 16              # int16 peak below which a track is treated as silent (= -66 dBFS): a video whose audio stream is empty must not become "music"


class AudioError(RuntimeError):
    """A plan / source / format problem that the caller turns into a pipeline error (never a crash)."""


# ============================================================================================================================= plans
def plan_identity(frames: int, fps: float = 50.0, kind: str = "identity", note: str = "") -> dict:
    """1:1 map: output frame k <- source frame k. Rendered as an exact copy of the source audio."""
    return _plan(kind, fps, int(frames), [[0.0, 0.0], [float(frames), float(frames)]], note)


def plan_clip(clip: dict, fps: float = 50.0) -> dict:
    """Plan of `pmpipe.clip.build_clip`'s output. clip = its info dict (start_frame / end_frame / blend_in_frames / blend_out_frames / total_frames)."""
    a, b = int(clip["start_frame"]), int(clip["end_frame"])
    nin, nout = int(clip.get("blend_in_frames", 0)), int(clip.get("blend_out_frames", 0))
    total = int(clip.get("total_frames", nin + (b - a) + nout))
    if total != nin + (b - a) + nout:
        raise AudioError(f"clip timeline is inconsistent: total {total} != blend_in {nin} + clip {b - a} + blend_out {nout}")
    pts = [[0.0, None]] if nin else []
    pts += [[float(nin), float(a)], [float(nin + (b - a)), float(b)]]
    if nout:
        pts += [[float(total), None]]
    return _plan("clip", fps, total, pts, f"source frames [{a}, {b}) of a {fps:g} Hz reference; blend-in {nin} / blend-out {nout} frames = silence")


def plan_stretch(plan: dict, window: tuple[int, int], factor: float) -> dict:
    """Compose a local time warp onto an existing plan: output frames [a, b) of the NEW file are the old [a, b) resampled to round((b - a) * s) frames (same convention as stretch.py)."""
    a, b = int(window[0]), int(window[1]); s = float(factor)
    if not (s > 0) or not (0 <= a < b <= int(plan["frames"])):
        raise AudioError(f"time stretch window [{a}, {b}) x {s:g} is invalid for a {plan['frames']}-frame plan")
    n_new = int(round((b - a) * s)); base = int(plan["frames"]); total = base - (b - a) + n_new

    def back(x: float) -> float:                     # new frame -> base frame
        if x < a:
            return x
        if x < a + n_new:
            return a + (x - a) / s
        return x - n_new + (b - a)

    xs = {0.0, float(total), float(a), float(a + n_new)}
    for x, _ in plan["points"]:                      # images of the base break points under back()
        if x <= a:
            xs.add(float(x))
        elif x < b:
            xs.add(a + (x - a) * s)
        else:
            xs.add(float(x) - (b - a) + n_new)
    pts = [[x, _eval(plan["points"], back(x))] for x in sorted(x for x in xs if 0.0 <= x <= total)]
    return _plan("stretch", plan["fps"], total, _dedupe(pts), f"frames [{a}, {b}) x {s:g} -> {n_new} frames ({b - a} before); composed on '{plan['kind']}'")


def plan_padded(plan: dict, lead: int = PAD_LEAD, tail: int = PAD_TAIL) -> dict:
    """Wrap a core plan in the training / Sim2Sim layout: `lead` + `tail` frozen frames -> silence (no music is played during a hold)."""
    lead, tail = int(lead), int(tail)
    if lead == 0 and tail == 0:
        return plan
    core = int(plan["frames"]); total = lead + core + tail
    pts = ([[0.0, None]] if lead else []) + [[float(lead) + x, y] for x, y in plan["points"]]
    if plan["points"][-1][1] is not None:
        pts.append([float(lead + core), None])       # the tail hold starts where the core's content ends
    pts.append([float(total), None])
    return _plan(plan["kind"] + "+padded", plan["fps"], total, _dedupe(pts), f"{lead} lead / {tail} tail frozen frames = silence")


def _plan(kind: str, fps: float, frames: int, points, note: str = "") -> dict:
    p = dict(version=PLAN_VERSION, kind=str(kind), fps=float(fps), rate=RATE, frames=int(frames), points=[[float(x), (None if y is None else float(y))] for x, y in points], note=note)
    check_plan(p)
    return p


def _dedupe(pts):
    out = []
    for x, y in pts:
        if out and abs(out[-1][0] - x) < 1e-9:
            continue
        out.append([float(x), (None if y is None else float(y))])
    return out


def _eval(points, x: float):
    """Value of the piecewise-linear map at x (None inside a silence segment). A break point belongs to the segment it starts."""
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 - 1e-9 <= x <= x1 + 1e-9:
            if abs(x - x0) < 1e-9:
                return y0
            if abs(x - x1) < 1e-9:
                return y1
            if y0 is None or y1 is None:
                return None
            if x1 - x0 < 1e-12:
                return y0
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return points[-1][1]


def check_plan(p: dict) -> dict:
    """Structural + semantic check (monotone output axis, source axis monotone where it is not silent, every frame covered). Raises AudioError."""
    pts = p.get("points") or []
    if not pts:
        raise AudioError("plan has no points")
    if int(p["frames"]) < 0 or float(p["fps"]) <= 0:
        raise AudioError(f"plan: frames {p.get('frames')} / fps {p.get('fps')} are invalid")
    if abs(pts[0][0]) > 1e-9 or abs(pts[-1][0] - p["frames"]) > 1e-6:
        raise AudioError(f"plan must start at frame 0 and end at frame {p['frames']} (it starts at {pts[0][0]} and ends at {pts[-1][0]})")
    last_y = None
    for i, (x, y) in enumerate(pts):
        if i and x <= pts[i - 1][0] - 1e-9:
            raise AudioError(f"plan: the output axis is not increasing at point {i} ({x} after {pts[i - 1][0]})")
        if y is not None and (y < -1e-9 or y > 1e9):
            raise AudioError(f"plan: source frame {y} at point {i} is outside the reference")
        if y is not None and last_y is not None and y < last_y - 1e-9:
            raise AudioError(f"plan: the source axis goes backwards at point {i} ({last_y} -> {y})")
        if y is not None:
            last_y = y
    return p


def summarize(plan: dict, fps: float | None = None) -> dict:
    """Frames / seconds / leading + trailing silence / number of time-scaled segments - what a log line and the package record need."""
    fps = float(fps or plan["fps"])
    pts = plan["points"]; lead = tail = 0.0; scaled = []
    for i in range(len(pts) - 1):
        (x0, y0), (x1, y1) = pts[i], pts[i + 1]
        if y0 is None or y1 is None:
            if i == 0:
                lead = x1 - x0
            if i == len(pts) - 2:
                tail = x1 - x0
            continue
        if abs((x1 - x0) - (y1 - y0)) > 1e-6:
            scaled.append(dict(out_frames=[x0, x1], src_frames=[y0, y1], factor=float((x1 - x0) / (y1 - y0))))
    return dict(kind=plan["kind"], frames=int(plan["frames"]), seconds=plan["frames"] / fps, lead_silence_frames=lead, tail_silence_frames=tail,
                lead_silence_s=lead / fps, scaled_segments=scaled, identity=not scaled and not lead and not tail)


def plan_fingerprint(plan: dict) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


# ============================================================================================================================= plans from a motion file
def plan_from_npz(npz) -> dict:
    """Timeline plan of a native 50 Hz motion file, from (in this order) its own `<stem>.audio.json`, its `<stem>.clip.json`, the padded sibling's plan, the `postprocess_info` time-stretch
    record, else identity (the file's own timeline = the reference the music is aligned to)."""
    npz = Path(npz)
    z = np.load(npz, allow_pickle=True)
    frames = int(len(z["joint_pos"])); fps = float(np.ravel(z["fps"])[0])
    side = npz.with_suffix(".audio.json")
    if side.is_file():                                   # explicitly recorded plan (written by build_for_npz)
        try:
            p = json.loads(side.read_text()).get("plan")
        except Exception:
            p = None
        if p and int(p.get("frames", -1)) == frames:
            return check_plan(p)
    clip = npz.with_suffix(".clip.json")
    if clip.is_file():
        try:
            c = json.loads(clip.read_text())
            p = plan_clip(c, fps)
        except Exception:
            p = None
        if p and int(p["frames"]) == frames:
            return p
    if npz.stem.endswith("_padded"):                     # training / Sim2Sim layout: the frozen lead / tail holds are silence
        base = npz.stem[: -len("_padded")]
        cands = [npz.with_name(base + ".npz")]
        if npz.parent.name.endswith("_padded"):           # clip layout: motions/<name>_padded/<name>_padded.npz -> motions/<name>/<name>.npz
            cands.append(npz.parent.parent / npz.parent.name[: -len("_padded")] / (base + ".npz"))
        for core in cands:
            if core.is_file():
                try:
                    p = plan_padded(plan_from_npz(core), PAD_LEAD, PAD_TAIL)
                    if int(p["frames"]) == frames:
                        return p
                except (AudioError, ValueError):
                    pass
    events = timestretch_events(z)
    frames0 = frames
    for (a, b), s in reversed(events):                   # each record is expressed in the frame domain of ITS input
        frames0 = frames0 - int(round((b - a) * s)) + (b - a)
    if frames0 < 1:
        raise AudioError(f"{npz.name}: the time-stretch record does not fit the {frames}-frame file")
    plan = plan_identity(frames0, fps)
    for win, s in events:
        plan = plan_stretch(plan, win, s)
    if int(plan["frames"]) != frames:
        raise AudioError(f"{npz.name}: the time-stretch record gives {plan['frames']} frames but the file has {frames}")
    return plan


def timestretch_events(z) -> list[tuple[tuple[int, int], float]]:
    """[(window, factor)] from a native npz's `postprocess_info` (single record or a list), in the order it was applied. Empty when the timeline was never changed."""
    if "postprocess_info" not in getattr(z, "files", []):
        return []
    raw = z["postprocess_info"]
    try:
        info = json.loads(str(np.ravel(raw)[0]) if getattr(raw, "ndim", 0) else str(raw))
    except Exception:
        return []
    rec = (info or {}).get("timestretch") or (info or {}).get("timestretches") or []
    rec = rec if isinstance(rec, list) else [rec]
    out = []
    for r in rec:
        if not isinstance(r, dict):
            continue
        w = r.get("window") or [r.get("a"), r.get("b")]
        s = r.get("factor", r.get("s"))
        if w and len(w) == 2 and s:
            out.append(((int(w[0]), int(w[1])), float(s)))
    return out


# ============================================================================================================================= source audio
def audio_dir_env() -> Path:
    return Path(os.environ.get("PM_AUDIO_DIR") or Path.home() / "motion_datasets" / "audio")


def find_sources(dance: str | None, src: str | Path | None = None, prefer: tuple[str, ...] = ("dataset_pcm", "library", "video")) -> list[dict]:
    """Resolve the music of a dance, in the order the rest of the pipeline uses it:
         dataset_pcm  $PM_AUDIO_DIR/<dance>.pcm|.wav    (the existing audio dataset, already aligned to the dance reference)
         library      <library>/<dance>/music.pcm|wav   (music shipped / rendered with a registered model)
         video        <DATASETS>/<dance>/original.mp4   (V2.14: the dance's own video track - the source a clip crops)
    `src` (a file) wins over everything (CLI --audio-src). Returns EVERY candidate, best first (each dict(kind, path, dance)); empty when the dance has no audio."""
    from .core import DATASETS, REPO
    if src:
        p = Path(src).expanduser()
        if not p.is_file():
            raise AudioError(f"audio source {p} does not exist")
        return [dict(kind="explicit", path=str(p), dance=dance)]
    if not dance:
        return []
    lib = Path(os.environ.get("PM_LIBRARY") or os.environ.get("PM_REGISTRY") or REPO / "library") / dance
    ds = Path(os.environ.get("PM_DATASETS") or DATASETS) / dance
    cands = {"dataset_pcm": [audio_dir_env() / f"{dance}{e}" for e in AUDIO_EXTS],
             "library": [lib / f"music{e}" for e in AUDIO_EXTS],
             "video": [ds / f"original{e}" for e in CONTAINER_EXTS] + [ds / f"video{e}" for e in CONTAINER_EXTS] + [ds / f"{dance}{e}" for e in CONTAINER_EXTS]}
    out = []
    for kind in prefer:
        for c in cands.get(kind, []):
            if c.is_file():
                out.append(dict(kind=kind, path=str(c), dance=dance))
    return out


def find_source(dance: str | None, src: str | Path | None = None, prefer: tuple[str, ...] = ("dataset_pcm", "library", "video")) -> dict | None:
    """The best existing music source of a dance (first of `find_sources`), or None."""
    c = find_sources(dance, src, prefer)
    return c[0] if c else None


# ============================================================================================================================= audio IO
def ffmpeg_exe() -> str | None:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def read_pcm(path) -> tuple[np.ndarray, dict]:
    """Read a 16 kHz mono s16le .pcm / .wav into int16. Another rate / channel count / container is converted through ffmpeg (and the conversion is reported)."""
    path = Path(path)
    info = dict(path=str(path), source_rate=RATE, source_channels=1, converted=False)
    if path.suffix.lower() == ".pcm":
        b = path.read_bytes()
        if len(b) % 2:
            raise AudioError(f"{path}: a raw .pcm must be 16 kHz mono s16le (odd byte count {len(b)})")
        return np.frombuffer(b, "<i2").copy(), info
    if path.suffix.lower() == ".wav":
        try:
            with wave.open(str(path), "rb") as w:
                ch, sw, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
                if (ch, sw, rate) == (1, 2, RATE):
                    return np.frombuffer(w.readframes(n), "<i2").copy(), info
                info.update(source_rate=rate, source_channels=ch)
        except Exception:
            pass
    ff = ffmpeg_exe()
    if not ff:
        raise AudioError(f"{path.name}: not 16 kHz mono 16-bit PCM and no ffmpeg available to convert it (pip install imageio-ffmpeg)")
    probe = probe_streams(path)
    r = subprocess.run([ff, "-v", "error", "-i", str(path), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
                       capture_output=True)
    if r.returncode or not r.stdout:
        raise AudioError(f"{path.name}: ffmpeg could not decode the audio track ({r.stderr.decode(errors='replace').strip()[:300]})")
    info.update(converted=True, source_rate=probe.get("audio_rate", info.get("source_rate")), source_channels=probe.get("audio_channels", info.get("source_channels")),
                container_seconds=probe.get("container_seconds"))
    return np.frombuffer(r.stdout, "<i2").copy(), info


def probe_streams(path) -> dict:
    """Best effort read of an ffmpeg banner: {container_seconds, audio_rate, audio_channels}. Empty dict when ffmpeg is unavailable / cannot read the file."""
    ff = ffmpeg_exe()
    out = {}
    if not ff:
        return out
    r = subprocess.run([ff, "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    for line in r.stderr.splitlines():
        t = line.strip()
        if t.startswith("Duration:"):
            try:
                h, m, s = t.split("Duration:")[1].split(",")[0].strip().split(":")
                out["container_seconds"] = int(h) * 3600 + int(m) * 60 + float(s)
            except Exception:
                pass
        if "Audio:" in t:
            try:
                tail = t.split("Audio:")[1]
                parts = [p.strip() for p in tail.split(",")]
                for p in parts:
                    if p.endswith("Hz"):
                        out.setdefault("audio_rate", int(float(p.split()[0])))
                    if p.split()[0] in ("mono", "stereo") or p.endswith("channels"):
                        out.setdefault("audio_channels", 1 if p.startswith("mono") else (2 if p.startswith("stereo") else int(p.split()[0])))
            except Exception:
                pass
    return out


def container_duration(path) -> float | None:
    """Duration of the file in seconds (video / audio container), via ffmpeg's banner - None when it cannot be read."""
    return probe_streams(path).get("container_seconds")


def write_pcm(path, x: np.ndarray) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(np.asarray(x, "<i2").tobytes())
    return path


# ============================================================================================================================= time scale (WSOLA)
def wsola(x: np.ndarray, factor: float, n: int = 1024, hs: int = 512, tol: int = 160) -> np.ndarray:
    """Pitch-preserving time scale: output length = factor x input length, the WAVEFORM is resampled by overlap-add (the spectrum - hence the pitch - is unchanged).
    1.0 returns the input unchanged. n = 64 ms frame, hs = 32 ms synthesis hop, tol = +-10 ms similarity search (SoundTouch-like)."""
    x = np.asarray(x, np.float32)
    if abs(factor - 1.0) < 1e-9 or len(x) == 0:
        return x.copy()
    if factor <= 0:
        raise AudioError(f"time scale factor {factor} must be > 0")
    if len(x) < 4 * n:                                  # too short to overlap-add: linear interpolation of the envelope-free signal
        i = np.arange(max(1, int(round(len(x) * factor)))) / factor
        return np.interp(i, np.arange(len(x)), x).astype(np.float32)
    out_len = int(round(len(x) * factor)); ha = hs / factor
    win = (np.hanning(n + 1)[:-1]).astype(np.float32)
    L = out_len + n
    acc = np.zeros(L, np.float32); wsum = np.zeros(L, np.float32)
    prev = None; k = 0
    while k * hs < out_len:
        o = k * hs; nominal = int(round(k * ha)); a = nominal
        if prev is not None:                            # pick the analysis frame that continues the previous one most smoothly
            target = x[prev + hs:prev + hs + n]
            if len(target) == n:
                lo = max(0, nominal - tol); hi = min(len(x) - n, nominal + tol)
                if hi > lo:
                    seg = x[lo:hi + n].astype(np.float32)
                    num = np.correlate(seg, target, "valid")
                    e = np.sqrt(np.convolve(seg * seg, np.ones(n, np.float32), "valid")) + 1e-9
                    a = lo + int(np.argmax(num / e))
        a = min(max(a, 0), max(0, len(x) - n))
        blk = x[a:a + n]
        if len(blk) < n:
            blk = np.pad(blk, (0, n - len(blk)))
        acc[o:o + n] += win * blk; wsum[o:o + n] += win
        prev = a; k += 1
    out = acc[:out_len] / np.maximum(wsum[:out_len], 1e-6)
    return out.astype(np.float32)


# ============================================================================================================================= render
def render(plan: dict, x: np.ndarray, fps: float | None = None) -> np.ndarray:
    """Render a plan over a source signal (int16 @ RATE). Output = `plan['frames']` frames of audio; copy segments are bit-exact, scaled segments go through `wsola`."""
    check_plan(plan)
    fps = float(fps or plan["fps"]); spf = RATE / fps
    total = int(round(plan["frames"] * spf))
    out = np.zeros(total, np.int16)
    for i in range(len(plan["points"]) - 1):
        (x0, y0), (x1, y1) = plan["points"][i], plan["points"][i + 1]
        k0, k1 = int(round(x0 * spf)), int(round(x1 * spf))
        k1 = min(k1, total); k0 = min(k0, total)
        if k1 <= k0 or y0 is None or y1 is None:
            continue
        s0, s1 = int(round(y0 * spf)), int(round(y1 * spf))
        s0, s1 = max(0, min(s0, len(x))), max(0, min(s1, len(x)))
        n_out = k1 - k0; n_src = s1 - s0
        if n_src <= 0:
            continue
        if n_out == n_src:                              # pure copy: sample for sample identical
            out[k0:k1] = x[s0:s1]
        else:
            seg = wsola(x[s0:s1].astype(np.float32) / 32768.0, n_out / n_src)
            seg = np.asarray(seg[:n_out], np.float32)
            if len(seg) < n_out:
                seg = np.pad(seg, (0, n_out - len(seg)))
            out[k0:k1] = np.clip(seg * 32767.0, -32768, 32767).astype(np.int16)
    return out


def verify(pcm: np.ndarray, plan: dict, exact: bool = True) -> dict:
    """Integrity check of a file against its plan: length, leading / trailing silence, and the audio content where the plan says it is silent.
    `exact=False`: the source was copied as it is (an unchanged timeline keeps its music untouched, and the original track may be a little longer than the dance)."""
    spf = RATE / float(plan["fps"]); summ = summarize(plan)
    want = int(round(plan["frames"] * spf))
    lead = int(round(summ["lead_silence_frames"] * spf)); tail = int(round(summ["tail_silence_frames"] * spf))
    head = pcm[:lead] if lead else np.zeros(0, np.int16)
    body = pcm[len(pcm) - tail:] if tail else np.zeros(0, np.int16)
    peak = int(np.abs(pcm.astype(np.int32)).max()) if len(pcm) else 0
    head_peak = int(np.abs(head.astype(np.int32)).max()) if len(head) else 0
    tail_peak = int(np.abs(body.astype(np.int32)).max()) if len(body) else 0
    len_ok = (len(pcm) == want) if exact else (len(pcm) >= want - 1)
    return dict(ok=bool(len_ok and head_peak <= 1 and tail_peak <= 1), exact=bool(exact),
                samples=int(len(pcm)), expected_samples=int(want), delta_samples=int(len(pcm) - want), seconds=len(pcm) / RATE, expected_seconds=want / RATE,
                covers_motion=bool(len(pcm) >= want - 1), lead_silence_samples=lead, lead_silence_peak=head_peak, tail_silence_samples=tail, tail_silence_peak=tail_peak,
                peak=peak, peak_dbfs=(round(20 * math.log10(peak / 32768.0), 1) if peak else None))


# ============================================================================================================================= build
def audio_timing(audio_s: float, dance_s: float | None, window_s: float | None = None, offset_s: float = 0.0, tol: float = 0.25) -> dict:
    """Playback timing of one shipped music file: does it COVER the dance? (`offset_s > 0` starts the music later, so the music must be that much longer; a longer track is fine - the run
    stops it at the end.) `tol` absorbs the 0.1 s window rounding of config.yaml's run_s."""
    d = float(dance_s if dance_s is not None else (window_s or 0.0))
    have = float(audio_s) + float(offset_s)
    delta = float(audio_s) - d
    return dict(audio_s=round(float(audio_s), 3), dance_s=round(d, 3), window_s=(None if window_s is None else round(float(window_s), 3)), offset_s=float(offset_s),
                delta_s=round(delta, 3), covers_dance=bool(have >= d - float(tol)), ok=bool(have >= d - float(tol)))


def build_for_npz(npz, dance: str | None = None, src=None, out=None, plan: dict | None = None, prefer=("dataset_pcm", "library", "video")) -> dict:
    """Render the audio of one motion file and write `<stem>.pcm` + `<stem>.audio.json` next to it (or to `out`). The motion file itself is never modified.
    Identity plans over an already 16 kHz mono source are copied BIT EXACTLY, so an existing pack / trained model keeps its music unchanged."""
    npz = Path(npz)
    plan = plan or plan_from_npz(npz)
    z = np.load(npz, allow_pickle=True); frames, fps = int(len(z["joint_pos"])), float(np.ravel(z["fps"])[0])
    if int(plan["frames"]) != frames:
        raise AudioError(f"{npz.name}: plan covers {plan['frames']} frames, the motion has {frames}")
    dest = Path(out) if out else npz.with_suffix(".pcm")
    info = dict(npz=str(npz), dance=dance, motion=dict(frames=frames, fps=fps, seconds=frames / fps), plan=plan, plan_summary=summarize(plan),
                plan_sha256=plan_fingerprint(plan), output=dict(path=str(dest), format="16 kHz mono s16le"))
    cands = find_sources(dance, src, prefer=prefer)
    if not cands:
        raise AudioError(f"{npz.name}: no audio for {dance or 'this motion'}: no $PM_AUDIO_DIR/{dance}.pcm|wav, no library music, no {dance}/original.mp4 (pass --audio-src)")
    skipped, found, x, sinfo = [], None, None, None
    for c in cands:                                      # a silent track (some videos ship an empty aac stream) is not music: try the next candidate
        try:
            xc, ic = read_pcm(c["path"])
        except AudioError as e:
            skipped.append(dict(path=c["path"], kind=c["kind"], reason=str(e)[:160])); continue
        pk = int(np.abs(xc.astype(np.int32)).max()) if len(xc) else 0
        if pk < SILENT_PEAK:
            skipped.append(dict(path=c["path"], kind=c["kind"], reason=f"silent audio track (peak {pk})")); continue
        found, x, sinfo = c, xc, ic
        break
    if found is None:
        raise AudioError(f"{npz.name}: no USABLE audio for {dance or 'this motion'} - " + "; ".join(f"{Path(s['path']).name}: {s['reason']}" for s in skipped) + " (pass --audio-src)")
    info["skipped_sources"] = skipped
    probe = probe_streams(found["path"]) if Path(found["path"]).suffix.lower() in CONTAINER_EXTS else {}
    sinfo.update({k: v for k, v in probe.items() if k not in sinfo})
    info["source"] = dict({k: v for k, v in sinfo.items() if k != "path"}, kind=found["kind"], path=found["path"], dance=found.get("dance"),
                          seconds=len(x) / RATE, sha256=_sha(x), container_seconds=probe.get("container_seconds"))
    if plan["kind"] == "identity":
        y = x                                            # V2.14: an unchanged timeline (refine / post-process) keeps the music EXACTLY as it is - not one sample is touched
        info["copy"] = "bit-exact"
    else:
        y = render(plan, x, fps)                         # clip / time stretch: cropped, silent blend frames, exact length of the motion
        info["copy"] = "rendered"
    write_pcm(dest, y)
    info["output"].update(sha256=_sha(y), bytes=int(len(y) * 2), samples=int(len(y)), seconds=len(y) / RATE)
    info["check"] = verify(y, plan, exact=info["copy"] == "rendered")
    if info["copy"] == "rendered":
        info["check"]["ok"] = bool(info["check"]["ok"] and abs(info["output"]["seconds"] - info["motion"]["seconds"]) < 0.05)
    info["check"]["ok"] = bool(info["check"]["ok"] and peak_ok(y))
    meta = npz.with_suffix(".audio.json")
    meta.write_text(json.dumps(info, indent=1, ensure_ascii=False, default=str))
    info["meta_path"] = str(meta)
    return info


def ensure_for_npz(npz, dance: str | None = None, src=None, prefer=("dataset_pcm", "library", "video")) -> dict | None:
    """Build the audio of a motion file only when it does not exist yet or its plan changed (idempotent, never fatal: returns None when the dance has no audio at all)."""
    npz = Path(npz)
    try:
        if not npz.is_file():
            return None
        plan = plan_from_npz(npz)
        pcm, meta = npz.with_suffix(".pcm"), npz.with_suffix(".audio.json")
        if pcm.is_file() and meta.is_file():
            old = json.loads(meta.read_text())
            if old.get("plan_sha256") == plan_fingerprint(plan) and old.get("output", {}).get("sha256") == _sha(read_pcm(pcm)[0]):
                return old
        return build_for_npz(npz, dance=dance, src=src, plan=plan, prefer=prefer)
    except (AudioError, FileNotFoundError, OSError, ValueError):
        return None


def peak_ok(x: np.ndarray) -> bool:
    return bool(len(x) and int(np.abs(x.astype(np.int32)).max()) >= SILENT_PEAK)


def _sha(a: np.ndarray) -> str:
    import hashlib
    return hashlib.sha256(np.ascontiguousarray(a, "<i2").tobytes()).hexdigest()


# ============================================================================================================================= CLI
def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m pmpipe.audio", description="V2.14: timeline-aware dance audio (clip / time stretch / refine -> 16 kHz PCM that stays in sync)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="render <stem>.pcm + <stem>.audio.json for one motion npz")
    b.add_argument("--npz", required=True); b.add_argument("--dance", default=None); b.add_argument("--src", default=None, help="explicit audio source (pcm / wav / mp4 ...); default: $PM_AUDIO_DIR, library, <dataset>/original.mp4")
    b.add_argument("--out", default=None); b.add_argument("--prefer", default="dataset_pcm,library,video")
    p = sub.add_parser("plan", help="print the timeline plan of a motion npz (json)")
    p.add_argument("--npz", required=True); p.add_argument("--json", action="store_true")
    v = sub.add_parser("verify", help="verify an existing <stem>.pcm against its plan")
    v.add_argument("--pcm", required=True)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            info = build_for_npz(a.npz, a.dance, a.src, a.out, prefer=tuple(s.strip() for s in a.prefer.split(",") if s.strip()))
            print(json.dumps({k: info[k] for k in ("output", "plan_summary", "source", "check", "copy")}, indent=1, ensure_ascii=False, default=str))
            return 0 if info["check"]["ok"] else 3
        if a.cmd == "plan":
            pl = plan_from_npz(a.npz)
            print(json.dumps(dict(plan=pl, summary=summarize(pl)), indent=1) if a.json else summarize(pl))
            return 0
        if a.cmd == "verify":
            pcm = Path(a.pcm); z = pcm.with_suffix(".audio.json")
            if not z.is_file():
                raise AudioError(f"{z} missing: build the plan first")
            info = json.loads(z.read_text()); x, _ = read_pcm(pcm)
            c = verify(x, info["plan"]); print(json.dumps(c, indent=1)); return 0 if c["ok"] else 3
    except AudioError as e:
        print(f"[audio] ERROR: {e}", file=sys.stderr); return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())

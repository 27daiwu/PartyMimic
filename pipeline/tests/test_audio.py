#!/usr/bin/env python3
"""V2.14 audio timeline regression tests (CPU only, no robot, no GPU).

Covers the audio half of the clip / time-stretch / refine chain:
  * identity (refine, unchanged timeline) -> BIT-EXACT copy of the existing 16 kHz PCM
  * clip -> leading / trailing SILENCE for the blend frames, the cropped source segment bit-exact at the right offset
  * local time stretch -> duration x factor, PITCH preserved (a time stretch, not a resample) and the content still aligned
  * padded twin (lead / tail holds) -> silence
  * original.mp4 (container) is decoded to 16 kHz mono s16le, the same plan is applied
  * packaging: library music <- registered model, config.yaml audio block, audio file in the zip, duration vs window, pack-info integrity
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from pmpipe import audio as A

RATE = A.RATE


def sine(seconds, freq=440.0, amp=0.5, rate=RATE):
    n = int(round(seconds * rate))
    return (amp * 32767 * np.sin(2 * np.pi * freq * np.arange(n) / rate)).astype("<i2")


def burst_signal(total_s=4.0, burst=(1.0, 2.0), freq=440.0, rate=RATE):
    """440 Hz tone only during [burst) - the envelope locates a source instant unambiguously, which is what alignment is about."""
    n = int(round(total_s * rate)); x = np.zeros(n, np.int16)
    i0, i1 = int(burst[0] * rate), int(burst[1] * rate)
    x[i0:i1] = (0.5 * 32767 * np.sin(2 * np.pi * freq * np.arange(i1 - i0) / rate)).astype("<i2")
    return x


def envelope(x, win=160):
    a = np.abs(x.astype(np.float64))
    return np.convolve(a, np.ones(win) / win, "same")


def pitch_of(x, rate=RATE):
    """Dominant frequency of a slice (Hz), parabolic-interpolated FFT peak."""
    n = 1 << 14
    seg = x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))
    w = np.hanning(len(seg))
    sp = np.abs(np.fft.rfft(seg * w))
    k = int(np.argmax(sp[1:]) + 1)
    a, b, c = sp[k - 1], sp[k], sp[k + 1]
    d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
    return (k + d) * rate / n


def write_npz(path, frames, fps=50.0, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    d = dict(fps=np.array([fps], np.float32), joint_pos=np.zeros((frames, 29), np.float32),
             joint_vel=np.zeros((frames, 29), np.float32), body_pos_w=np.zeros((frames, 3), np.float32), body_quat_w=np.zeros((frames, 4), np.float32),
             body_names=np.array(["pelvis"]), joint_names=np.array([f"j{i}" for i in range(29)]), source=np.array("test"))
    d.update(extra or {})
    np.savez(path, **d)
    return path


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.t = Path(self._td.name)
        self._env = {k: os.environ.get(k) for k in ("PM_AUDIO_DIR", "PM_LIBRARY", "PM_REGISTRY", "PM_RESULTS")}
        os.environ.pop("PM_LIBRARY", None); os.environ.pop("PM_REGISTRY", None)

    def tearDown(self):
        for k, v in self._env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        self._td.cleanup()


# ============================================================================================================================= plans
class TestPlans(Base):
    def test_clip_plan_is_silence_copy_silence(self):
        info = dict(start_frame=100, end_frame=200, blend_in_frames=25, blend_out_frames=30, total_frames=155)
        p = A.plan_clip(info, 50.0)
        s = A.summarize(p)
        self.assertEqual(s["frames"], 155); self.assertEqual(s["lead_silence_frames"], 25); self.assertEqual(s["tail_silence_frames"], 30)
        self.assertEqual(p["points"], [[0.0, None], [25.0, None], [25.0, 100.0], [125.0, 200.0], [125.0, None], [155.0, None]])   # the blend frames are silence, the content steps in at frame 25
        self.assertEqual(s["scaled_segments"], [])                       # a clip is a copy, never a time scale
        self.assertFalse(s["identity"])

    def test_clip_plan_without_blend(self):
        p = A.plan_clip(dict(start_frame=0, end_frame=50, blend_in_frames=0, blend_out_frames=0, total_frames=50), 50.0)
        self.assertEqual(p["points"], [[0.0, 0.0], [50.0, 50.0]])
        self.assertTrue(A.summarize(p)["identity"])

    def test_clip_plan_rejects_inconsistent_timeline(self):
        with self.assertRaises(A.AudioError):
            A.plan_clip(dict(start_frame=0, end_frame=50, blend_in_frames=10, blend_out_frames=10, total_frames=999), 50.0)

    def test_stretch_plan_scales_only_the_window(self):
        p = A.plan_identity(200)
        q = A.plan_stretch(p, (50, 100), 1.5)                            # 50 -> 75 frames
        s = A.summarize(q)
        self.assertEqual(s["frames"], 225)
        self.assertEqual(len(s["scaled_segments"]), 1)
        seg = s["scaled_segments"][0]
        self.assertAlmostEqual(seg["factor"], 1.5)
        self.assertEqual(seg["out_frames"], [50.0, 125.0]); self.assertEqual(seg["src_frames"], [50.0, 100.0])
        # output frame 50 + k -> source frame 50 + k / 1.5
        self.assertAlmostEqual(A._eval(q["points"], 50 + 15), 50 + 15 / 1.5)
        # frames after the window keep their own content, shifted
        self.assertAlmostEqual(A._eval(q["points"], 200), 175.0)

    def test_stretch_composes_on_a_clip(self):
        p = A.plan_clip(dict(start_frame=100, end_frame=200, blend_in_frames=10, blend_out_frames=10, total_frames=120), 50.0)
        q = A.plan_stretch(p, (10, 110), 2.0)
        self.assertEqual(q["frames"], 220)
        self.assertAlmostEqual(A._eval(q["points"], 10), 100.0)          # clip starts where it did
        self.assertAlmostEqual(A._eval(q["points"], 210), 200.0)         # clip ends where it did
        self.assertIsNone(A._eval(q["points"], 5))                       # blend-in silence untouched
        self.assertIsNone(A._eval(q["points"], 215))                     # blend-out silence untouched

    def test_padded_plan_is_silent_in_the_holds(self):
        core = A.plan_clip(dict(start_frame=10, end_frame=60, blend_in_frames=0, blend_out_frames=0, total_frames=50), 50.0)
        p = A.plan_padded(core, 50, 25)
        s = A.summarize(p)
        self.assertEqual(s["frames"], 125); self.assertEqual(s["lead_silence_frames"], 50); self.assertEqual(s["tail_silence_frames"], 25)
        self.assertAlmostEqual(A._eval(p["points"], 50), 10.0); self.assertAlmostEqual(A._eval(p["points"], 100), 60.0)

    def test_check_plan_rejects_backwards_and_uncovered_timelines(self):
        bad = dict(version=1, kind="x", fps=50.0, rate=RATE, frames=10, points=[[0.0, 5.0], [10.0, 3.0]], note="")
        with self.assertRaises(A.AudioError):
            A.check_plan(bad)                                            # source axis goes backwards
        with self.assertRaises(A.AudioError):
            A.check_plan(dict(bad, points=[[0.0, 0.0], [9.0, 9.0]], frames=10))   # last point != frames
        with self.assertRaises(A.AudioError):
            A.check_plan(dict(bad, points=[[0.0, 0.0], [0.0, 0.0]], frames=10))   # output axis not increasing


# ============================================================================================================================= render
class TestRender(Base):
    def test_identity_render_is_bit_exact(self):
        x = sine(2.0)
        y = A.render(A.plan_identity(100), x)
        self.assertEqual(y.tobytes(), x[:100 * 320].tobytes())            # 100 frames = 2 s

    def test_clip_render_crops_and_pads_with_silence(self):
        src = burst_signal(6.0, burst=(0.5, 1.5))                         # 1 s of tone starting at 0.5 s
        info = dict(start_frame=0, end_frame=300, blend_in_frames=25, blend_out_frames=10, total_frames=335)
        p = A.plan_clip(info, 50.0)
        # source segment = frames [0, 300) = 0 .. 6 s -> the burst must start 0.5 s (25 blend frames) later in the output
        y = A.render(p, src)
        self.assertEqual(len(y), 335 * 320)
        self.assertEqual(int(np.abs(y[:25 * 320]).max()), 0)              # blend-in = silence
        self.assertEqual(int(np.abs(y[-10 * 320:]).max()), 0)             # blend-out = silence
        env = envelope(y)
        first = int(np.argmax(env > 1000))
        self.assertAlmostEqual(first / RATE, 0.5 + 0.5, delta=0.02)       # 0.5 s of tone start + 25 frames of blend
        self.assertEqual(y[25 * 320:25 * 320 + 320 * 300].tobytes(), src[:320 * 300].tobytes())   # copy: sample for sample

    def test_stretch_keeps_pitch_and_scales_duration(self):
        src = burst_signal(4.0, burst=(1.0, 2.0), freq=440.0)              # exactly 1 s of 440 Hz
        p = A.plan_stretch(A.plan_identity(200), (50, 100), 2.0)           # 1 s -> 2 s
        y = A.render(p, src)
        self.assertEqual(len(y), 250 * 320)
        env = envelope(y)
        on = np.where(env > 1000)[0]
        self.assertAlmostEqual(on[0] / RATE, 1.0, delta=0.03)
        self.assertAlmostEqual((on[-1] + 1) / RATE, 3.0, delta=0.03)      # the 1 s burst now lasts 2 s
        mid = y[on[len(on) // 4]: on[len(on) // 4] + 8192]
        self.assertAlmostEqual(pitch_of(mid), 440.0, delta=8.0)           # pitch preserved (a resample would give 220 Hz)
        self.assertEqual(int(np.abs(y[:50 * 320]).max()) == int(np.abs(src[:50 * 320]).max()), True)   # untouched head keeps its content

    def test_slow_down_and_speed_up_both_preserve_pitch(self):
        for s in (0.5, 0.8, 1.25, 2.0):
            src = sine(3.0, freq=330.0)
            y = A.render(A.plan_stretch(A.plan_identity(150), (25, 125), s), src)
            self.assertEqual(len(y), int(round((150 - 100 + 100 * s) * 320)))
            core = y[30 * 320: 30 * 320 + 8192]
            self.assertAlmostEqual(pitch_of(core), 330.0, delta=8.0, msg=f"factor {s}")

    def test_wsola_output_length(self):
        x = sine(1.0)
        for s in (0.5, 1.5, 2.0, 3.0):
            self.assertEqual(len(A.wsola(x, s)), int(round(len(x) * s)))
        self.assertEqual(A.wsola(x, 1.0).tobytes(), x.astype(np.float32).tobytes())

    def test_verify_reports_length_and_silence(self):
        p = A.plan_clip(dict(start_frame=100, end_frame=200, blend_in_frames=20, blend_out_frames=20, total_frames=140), 50.0)
        ok = A.verify(A.render(p, sine(6.0)), p)
        self.assertTrue(ok["ok"]); self.assertEqual(ok["samples"], 140 * 320); self.assertEqual(ok["lead_silence_samples"], 20 * 320)
        bad = A.verify(np.full(140 * 320, 9000, "<i2"), p)                # sound inside the blend-in
        self.assertFalse(bad["ok"])


# ============================================================================================================================= npz -> pcm
class TestBuildForNpz(Base):
    def test_identity_is_a_bit_exact_copy_of_the_dataset_pcm(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        src = sine(2.0); (self.t / "audio" / "d.pcm").write_bytes(src.tobytes())
        npz = write_npz(self.t / "motions" / "d" / "d.npz", 100)
        info = A.build_for_npz(npz, "d")
        self.assertEqual(info["copy"], "bit-exact")
        self.assertEqual(info["plan"]["kind"], "identity")
        self.assertEqual(npz.with_suffix(".pcm").read_bytes(), src.tobytes())          # untouched: a refined reference keeps its audio
        self.assertTrue(info["check"]["ok"])
        self.assertTrue(json.loads(npz.with_suffix(".audio.json").read_text())["plan_sha256"])

    def test_identity_copy_is_never_truncated(self):
        """A refine / post-process reference has the same timeline: the shipped music must be the very same bytes (even when the track is 0.1 s longer than the dance)."""
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        src = sine(2.5)                                                   # 2.5 s of music for a 2.0 s dance
        (self.t / "audio" / "d.pcm").write_bytes(src.tobytes())
        npz = write_npz(self.t / "motions" / "d_pp" / "d_pp.npz", 100)
        out = A.build_for_npz(npz, "d")
        self.assertEqual(out["copy"], "bit-exact")
        self.assertEqual(npz.with_suffix(".pcm").read_bytes(), src.tobytes())
        self.assertEqual(out["check"]["delta_samples"], len(src) - 100 * 320)
        self.assertTrue(out["check"]["covers_motion"]); self.assertTrue(out["check"]["ok"])

    def test_clip_npz_uses_its_clip_sidecar(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        src = burst_signal(4.0, burst=(1.0, 2.0)); (self.t / "audio" / "d.pcm").write_bytes(src.tobytes())
        info = dict(start_frame=50, end_frame=150, blend_in_frames=25, blend_out_frames=10, total_frames=135)
        npz = write_npz(self.t / "motions" / "c" / "c.npz", 135)
        (npz.parent / "c.clip.json").write_text(json.dumps(info))
        out = A.build_for_npz(npz, "d")
        self.assertEqual(out["plan"]["kind"], "clip")
        self.assertEqual(out["plan"]["points"], [[0.0, None], [25.0, None], [25.0, 50.0], [125.0, 150.0], [125.0, None], [135.0, None]])
        y = np.frombuffer(npz.with_suffix(".pcm").read_bytes(), "<i2")
        self.assertAlmostEqual(len(y) / RATE, 135 / 50, places=3)
        self.assertEqual(int(np.abs(y[:25 * 320]).max()), 0)
        self.assertEqual(y[25 * 320:(25 + 100) * 320].tobytes(), src[50 * 320:150 * 320].tobytes())   # the cropped span, sample for sample

    def test_stretched_npz_reads_postprocess_info(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(4.0).tobytes())
        pp = json.dumps(dict(timestretch=dict(window=[50, 100], factor=1.5)))
        npz = write_npz(self.t / "motions" / "s" / "s.npz", 225, extra=dict(postprocess_info=np.array(pp)))
        p = A.plan_from_npz(npz)
        self.assertEqual(p["kind"], "stretch"); self.assertEqual(p["frames"], 225)
        self.assertEqual(len(A.summarize(p)["scaled_segments"]), 1)

    def test_padded_twin_is_silent_in_the_holds(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(4.0).tobytes())
        core = write_npz(self.t / "motions" / "c" / "c.npz", 100)                                      # clip layout: motions/<name>/ + motions/<name>_padded/
        pad = write_npz(self.t / "motions" / "c_padded" / "c_padded.npz", 100 + A.PAD_LEAD + A.PAD_TAIL)
        p = A.plan_from_npz(pad)
        s = A.summarize(p)
        self.assertEqual(s["frames"], 175); self.assertEqual(s["lead_silence_frames"], A.PAD_LEAD); self.assertEqual(s["tail_silence_frames"], A.PAD_TAIL)
        self.assertTrue(core.is_file())

    def test_missing_source_is_a_reported_error_not_a_crash(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "none")
        npz = write_npz(self.t / "m.npz", 50)
        with self.assertRaises(A.AudioError):
            A.build_for_npz(npz, "nope")
        self.assertIsNone(A.ensure_for_npz(npz, "nope"))                  # the packaging path: None = the dance simply has no music

    def test_ensure_is_idempotent(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(2.0).tobytes())
        npz = write_npz(self.t / "motions" / "d" / "d.npz", 100)
        a = A.ensure_for_npz(npz, "d"); b = A.ensure_for_npz(npz, "d")
        self.assertEqual(a["output"]["sha256"], b["output"]["sha256"])

    def test_silent_track_is_skipped_in_favour_of_the_next_source(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(2.0).tobytes())
        from pmpipe import core
        ds = self.t / "ds" / "d"; ds.mkdir(parents=True)
        (ds / "original.mp4").write_bytes(b"not a video")                  # unreadable: skipped, reported
        npz = write_npz(self.t / "motions" / "d" / "d.npz", 100)
        self._datasets = core.DATASETS; core.DATASETS = self.t / "ds"
        try:
            info = A.build_for_npz(npz, "d")
        finally:
            core.DATASETS = self._datasets
        self.assertEqual(info["source"]["kind"], "dataset_pcm")           # the broken video candidate never wins
        self.assertFalse(info["skipped_sources"])

    def test_all_sources_silent_is_a_reported_error(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(np.zeros(32000, "<i2").tobytes())   # an empty (silent) track
        npz = write_npz(self.t / "motions" / "d" / "d.npz", 100)
        with self.assertRaises(A.AudioError) as cm:
            A.build_for_npz(npz, "d")
        self.assertIn("silent", str(cm.exception))

    def test_source_priority_dataset_beats_video(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(1.0).tobytes())
        lib = self.t / "lib" / "d"; lib.mkdir(parents=True); (lib / "music.pcm").write_bytes(sine(1.0).tobytes())
        os.environ["PM_LIBRARY"] = str(self.t / "lib")
        self.assertEqual(A.find_source("d")["kind"], "dataset_pcm")
        os.environ["PM_AUDIO_DIR"] = str(self.t / "empty")
        self.assertEqual(A.find_source("d")["kind"], "library")
        with self.assertRaises(A.AudioError):
            A.find_source("d", str(self.t / "nope.pcm"))
        self.assertEqual(A.find_source("d", str(lib / "music.pcm"))["kind"], "explicit")


# ============================================================================================================================= container source
class TestVideoSource(Base):
    def test_original_mp4_is_decoded_to_16k_mono_and_synced(self):
        ff = A.ffmpeg_exe()
        if not ff:
            self.skipTest("no ffmpeg (pip install imageio-ffmpeg)")
        # exactly what a phone / download gives us: 44.1 kHz STEREO aac in mp4, tone only during 1.5-2.5 s
        n = 4 * 44100; sig = 0.5 * 32767 * np.sin(2 * np.pi * 440 * np.arange(n) / 44100)
        sig[: int(1.5 * 44100)] = 0; sig[int(2.5 * 44100):] = 0
        import wave
        wav = self.t / "s.wav"
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(2); w.setsampwidth(2); w.setframerate(44100)
            w.writeframes(np.column_stack([sig, sig]).astype("<i2").tobytes())
        mp4 = self.t / "ds" / "d" / "original.mp4"; mp4.parent.mkdir(parents=True)
        r = subprocess.run([ff, "-v", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=64x64:r=30:d=4", "-i", str(wav), "-c:v", "libx264", "-c:a", "aac", "-shortest", str(mp4)], capture_output=True)
        if r.returncode:
            self.skipTest("ffmpeg cannot mux aac here: " + r.stderr.decode()[:200])
        from pmpipe import core
        os.environ["PM_AUDIO_DIR"] = str(self.t / "empty")                 # no pcm: the video track is the source
        self._datasets = core.DATASETS; core.DATASETS = self.t / "ds"      # the dance's own Video2Robot directory
        x, info = A.read_pcm(mp4)
        self.assertEqual(info["source_channels"], 2); self.assertEqual(info["source_rate"], 44100); self.assertTrue(info["converted"])
        self.assertAlmostEqual(len(x) / RATE, 4.0, delta=0.1)
        npz = write_npz(self.t / "motions" / "c" / "c.npz", 135)
        (npz.parent / "c.clip.json").write_text(json.dumps(dict(start_frame=50, end_frame=150, blend_in_frames=25, blend_out_frames=10, total_frames=135)))
        out = A.build_for_npz(npz, "d")
        self.assertEqual(out["source"]["kind"], "video"); self.assertTrue(out["source"]["converted"])
        y = np.frombuffer(npz.with_suffix(".pcm").read_bytes(), "<i2")
        self.assertEqual(int(np.abs(y[:25 * 320]).max()), 0)               # blend-in = silence
        env = envelope(y)
        on = np.where(env > 1000)[0]
        # clip = source frames [50, 150) = 1.0 .. 3.0 s, so the tone (1.5 s) starts 0.5 s into the clip and 0.5 s of blend precedes it
        self.assertAlmostEqual(on[0] / RATE, 1.0, delta=0.05)
        core.DATASETS = self._datasets


# ============================================================================================================================= multi-level timelines
class TestComposition(Base):
    """V2.14 acceptance: clip / time-stretch stacks. The plan of every level is expressed in that level's own frames, so the levels must COMPOSE, not overwrite each other."""

    def _clip(self, src=None, a=0, b=None, nin=0, nout=0, name=None):
        """A clip npz of `src` frames [a,b) + blend frames, with the sidecar `pmpipe.clip` writes."""
        b = b if b is not None else a + 100
        total = (b - a) + nin + nout
        d = self.t / (name or f"c{len(list(self.t.glob('c*')))}")
        npz = write_npz(d / "x.npz", total)
        p = npz.parent / "x.clip.json"
        d = dict(start_frame=a, end_frame=b, blend_in_frames=nin, blend_out_frames=nout, total_frames=total)
        if src:
            d["src"] = str(src)
        p.write_text(json.dumps(d))
        return npz

    def test_clip_of_a_clip_composes(self):
        song = write_npz(self.t / "song.npz", 400)                         # the music reference: 400 frames = 8 s
        c1 = self._clip(song, a=100, b=300, nin=0, nout=0, name="k1")       # clip 1 = song frames [100,300)
        c2 = self._clip(c1, a=50, b=150, nin=10, nout=10, name="k2")        # clip 2 = clip 1 frames [50,150)
        p1, p2 = A.plan_from_npz(c1), A.plan_from_npz(c2)
        self.assertEqual(p1["kind"], "clip")
        self.assertEqual(p2["kind"], "clip>clip")                          # both levels are in the plan
        self.assertAlmostEqual(A._eval(p2["points"], 10), 150.0)           # c2 f10 = c1 f50 = song f150
        self.assertAlmostEqual(A._eval(p2["points"], 60), 200.0)
        self.assertAlmostEqual(A._eval(p2["points"], 110), 250.0)
        self.assertIsNone(A._eval(p2["points"], 5))                        # blend frames are still silence
        self.assertIsNone(A._eval(p2["points"], 115))
        # and it renders the right music at the right place
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(8.0).tobytes())
        info = A.build_for_npz(c2, "d")
        self.assertEqual(info["plan"]["kind"], "clip>clip")
        y = np.frombuffer(c2.with_suffix(".pcm").read_bytes(), "<i2")
        self.assertEqual(len(y), 120 * 320)
        self.assertEqual(int(np.abs(y[:10 * 320]).max()), 0)

    def test_three_levels_and_the_fingerprint_is_stable(self):
        song = write_npz(self.t / "song.npz", 400)
        c1 = self._clip(song, a=100, b=300, name="k1")
        c2 = self._clip(c1, a=50, b=150, nin=10, nout=10, name="k2")
        c3 = self._clip(c2, a=20, b=100, name="k3")
        p3 = A.plan_from_npz(c3)
        self.assertEqual(p3["kind"], "clip>clip>clip")
        self.assertAlmostEqual(A._eval(p3["points"], 0), 160.0)            # c3 f0 = c2 f20 = c1 f60 = song f160
        self.assertEqual(A.plan_fingerprint(p3), A.plan_fingerprint(A.plan_from_npz(c3)))   # deterministic

    def test_stretch_of_a_clip_stacks_both_levels(self):
        song = write_npz(self.t / "song.npz", 400)
        c1 = self._clip(song, a=100, b=300, name="k1")
        st = write_npz(self.t / "st" / "st.npz", 250)                      # c1 frames [50,150) x 2.0 -> 250 frames
        pp = json.dumps(dict(timestretch=dict(window=[50, 150], factor=2.0, source=str(c1))))
        np.savez(st, fps=np.array([50.0], np.float32), joint_pos=np.zeros((250, 29), np.float32), postprocess_info=np.array(pp))
        p = A.plan_from_npz(st)
        self.assertEqual(p["kind"], "stretch>clip")
        self.assertAlmostEqual(A._eval(p["points"], 50), 150.0)            # c1 f50 = song f150
        self.assertAlmostEqual(A._eval(p["points"], 250), 250.0)           # 100 stretched frames -> c1 frame 150 = song 250
        self.assertAlmostEqual(A._eval(p["points"], 150), 200.0)           # half way: c1 frame 100 = song 200

    def test_clip_of_a_stretch_stacks_both_levels(self):
        song = write_npz(self.t / "song.npz", 400)
        st = write_npz(self.t / "st" / "st.npz", 250)
        pp = json.dumps(dict(timestretch=dict(window=[50, 150], factor=2.0, source=str(song))))
        np.savez(st, fps=np.array([50.0], np.float32), joint_pos=np.zeros((250, 29), np.float32), postprocess_info=np.array(pp))
        c = self._clip(st, a=50, b=150, name="k4")                          # clip of the stretched file
        p = A.plan_from_npz(c)
        self.assertEqual(p["kind"], "clip>stretch")
        self.assertAlmostEqual(A._eval(p["points"], 0), 50.0)               # st f50  -> song 50 (the window starts here)
        self.assertAlmostEqual(A._eval(p["points"], 50), 75.0)              # st f100 -> song 100 (2x: half way through the window)
        self.assertAlmostEqual(A._eval(p["points"], 100), 100.0)            # st f150 -> song 100 (window end)

    def test_identity_source_is_not_renamed(self):
        song = write_npz(self.t / "song.npz", 200)                          # no sidecar -> identity
        c = self._clip(song, a=20, b=120, name="k5")
        self.assertEqual(A.plan_from_npz(c)["kind"], "clip")
        self.assertTrue(A.summarize(A.plan_from_npz(song))["identity"])

    def test_circular_chain_is_reported(self):
        a = write_npz(self.t / "a" / "x.npz", 100)
        b = write_npz(self.t / "b" / "x.npz", 100)
        (a.parent / "x.clip.json").write_text(json.dumps(dict(src=str(b), start_frame=0, end_frame=100, blend_in_frames=0, blend_out_frames=0, total_frames=100)))
        (b.parent / "x.clip.json").write_text(json.dumps(dict(src=str(a), start_frame=0, end_frame=100, blend_in_frames=0, blend_out_frames=0, total_frames=100)))
        with self.assertRaises(A.PlanCycle):
            A.plan_from_npz(a)


# ============================================================================================================================= repeated processing
class TestIdempotency(Base):
    """Rendering the same motion twice must not crop twice, shift by a frame or re-encode the audio."""

    def test_clip_build_twice_is_byte_identical(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(burst_signal(6.0, (2.0, 3.0)).tobytes())
        npz = write_npz(self.t / "c" / "c.npz", 135)
        (npz.parent / "c.clip.json").write_text(json.dumps(dict(start_frame=50, end_frame=150, blend_in_frames=25, blend_out_frames=10, total_frames=135)))
        a1 = A.build_for_npz(npz, "d")
        f1 = npz.with_suffix(".pcm").read_bytes()
        a2 = A.build_for_npz(npz, "d")                                      # the sidecar now carries the plan
        self.assertEqual(a2["plan_sha256"], a1["plan_sha256"])
        self.assertEqual(npz.with_suffix(".pcm").read_bytes(), f1)          # no second crop, not one sample moved
        self.assertEqual(a2["plan"]["kind"], "clip")
        self.assertEqual(a2["output"]["seconds"], a1["output"]["seconds"])

    def test_ensure_twice_does_not_reprocess(self):
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(3.0).tobytes())
        npz = write_npz(self.t / "c" / "c.npz", 135)
        (npz.parent / "c.clip.json").write_text(json.dumps(dict(start_frame=20, end_frame=120, blend_in_frames=15, blend_out_frames=0, total_frames=135)))
        a = A.ensure_for_npz(npz, "d"); b = A.ensure_for_npz(npz, "d"); c = A.ensure_for_npz(npz, "d")
        self.assertEqual(a["output"]["sha256"], c["output"]["sha256"])
        self.assertEqual(a["plan_sha256"], b["plan_sha256"])
        self.assertTrue(c["check"]["ok"])

    def test_a_plan_of_an_older_version_is_recomputed(self):
        """A cached plan written by an older build must not be trusted (the silence <-> content coding changed with V2.14 acceptance)."""
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(4.0).tobytes())
        npz = write_npz(self.t / "c" / "c.npz", 110)
        (npz.parent / "c.clip.json").write_text(json.dumps(dict(start_frame=50, end_frame=150, blend_in_frames=10, blend_out_frames=0, total_frames=110)))
        stale = dict(version=1, kind="clip", fps=50.0, rate=16000, frames=110, points=[[0.0, None], [110.0, None]], note="stale")
        (npz.parent / "c.audio.json").write_text(json.dumps(dict(plan=stale)))
        p = A.plan_from_npz(npz)                                          # stale (wrong: all silence) -> ignored
        self.assertEqual(p["version"], A.PLAN_VERSION)
        self.assertFalse(A.summarize(p)["identity"])
        self.assertAlmostEqual(A._eval(p["points"], 10), 50.0)

    def test_stretch_applied_to_a_stretched_file_composes_once_per_level(self):
        song = write_npz(self.t / "song.npz", 400)
        pp1 = json.dumps(dict(timestretch=dict(window=[100, 200], factor=1.5, source=str(song))))
        s1 = write_npz(self.t / "s1" / "s1.npz", 250, extra=dict(postprocess_info=np.array(pp1)))
        pp2 = json.dumps(dict(timestretch=dict(window=[50, 150], factor=2.0, source=str(s1))))
        s2 = write_npz(self.t / "s2" / "s2.npz", 350, extra=dict(postprocess_info=np.array(pp2)))
        p = A.plan_from_npz(s2)
        self.assertEqual(p["kind"], "stretch>stretch")
        self.assertAlmostEqual(A._eval(p["points"], 50), 50.0)              # s2 f50 = s1 f50 = song 50 (before both windows)
        self.assertAlmostEqual(A._eval(p["points"], 150), 100.0)            # s2 f150 = s1 f100 = song 100 (start of the first window)
        self.assertAlmostEqual(A._eval(p["points"], 250), 100 + (150 - 100) / 1.5)   # s2 f250 = s1 f150 = 133.33 (inside the first window)
        self.assertEqual(A.plan_fingerprint(p), A.plan_fingerprint(A.plan_from_npz(s2)))


# ============================================================================================================================= packaging
SSB = Path(__file__).resolve().parents[2] / "deploy" / "partymimic_cpp" / "assets" / "ssb"


class TestPackaging(Base):
    """The rendered audio must reach the deployment package: library copy -> config.yaml -> audio/ -> integrity checks."""

    def _library(self):
        from pmpipe.core import sha256, write_json
        from pmpipe import registry as REG
        root = self.t / "lib"; os.environ["PM_LIBRARY"] = str(root)
        d = root / "cl"; d.mkdir(parents=True)
        for f in REG.FILES:
            shutil.copy2(SSB / f, d / f)
        write_json(d / "meta.json", dict(name="cl", dance="d", run="r", iteration=1, grade="formal", admitted=True, window_s=3.0, dance_s=2.7, frames=135, fps=50.0,
                                         onnx_sha256=sha256(d / "policy.onnx"), params_sha256=sha256(d / "policy_params.txt"), motion_sha256=sha256(d / "motion.bin")))
        return d

    def test_packaged_music_is_the_clip_audio_and_is_checked(self):
        from pmpipe import package as P
        d = self._library()
        y = A.render(A.plan_clip(dict(start_frame=0, end_frame=135, blend_in_frames=0, blend_out_frames=0, total_frames=135), 50.0), burst_signal(4.0, (1.0, 2.0)))
        (d / "music.pcm").write_bytes(y.tobytes())
        m = P.REG.load("cl")
        mu = P.music_source(m, None)
        self.assertEqual(mu["src"], str(d / "music.pcm"))                  # library music (the clip's own render) wins
        ents = [dict(m, _music=mu)]
        base = self.t / "out"
        res = P.build_package(ents, {"name": "t", "template": True, "_sha256": "0"}, "pkg", base, grade="formal", allow_unadmitted=True, build_check=False)
        staged = res["info"]["audio"]
        with zipfile.ZipFile(res["zip"]) as zf:
            names = set(zf.namelist())
            self.assertIn("partymimic_cpp/audio/cl.pcm", names)
            self.assertEqual(zf.read("partymimic_cpp/audio/cl.pcm"), y.tobytes())
            cfg = zf.read("partymimic_cpp/config.yaml").decode()
        self.assertIn("music: true\n      pcm: cl.pcm", cfg)
        self.assertEqual(staged["cl"]["seconds"], len(y) / RATE)
        self.assertAlmostEqual(staged["cl"]["seconds"], 2.7, delta=0.05)
        self.assertTrue(staged["cl"]["timing"]["ok"]); self.assertEqual(staged["cl"]["timing"]["dance_s"], 2.7)
        i = P.pack_info(Path(res["zip"]))
        self.assertEqual(i["problems"], [])
        self.assertTrue(i["dances"][0]["music"])

    def test_audio_shorter_than_the_dance_is_reported(self):
        from pmpipe import package as P
        d = self._library()
        (d / "music.pcm").write_bytes(sine(1.0).tobytes())                 # 1 s for a 2.7 s dance: the tail would be silent
        m = P.REG.load("cl")
        base = self.t / "out"
        res = P.build_package([dict(m, _music=P.music_source(m, None))], {"name": "t", "template": True, "_sha256": "0"}, "pkg2", base, grade="formal", allow_unadmitted=True, build_check=False)
        i = P.pack_info(Path(res["zip"]))
        self.assertTrue(any("music" in p and "stop before" in p for p in i["problems"]), i["problems"])

    def test_historical_model_without_music_gets_it_on_repack(self):
        """A model registered before V2.14 (no music.pcm, no audio record) must get its music at the next pack - identity timeline, no retraining, no results/ needed."""
        from pmpipe import package as P, registry as REG
        d = self._library()                                               # policy + motion.bin + meta.json only
        self.assertFalse((d / "music.pcm").is_file())
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        src = sine(2.7)
        (self.t / "audio" / "d.pcm").write_bytes(src.tobytes())
        base = self.t / "out"
        res = P.bundle(["cl"], {"name": "t", "template": True, "_sha256": "0"}, out_dir=base, build_check=False, allow_unadmitted=True)
        self.assertTrue((d / "music.pcm").is_file())                      # backfilled into the library entry
        self.assertEqual((d / "music.pcm").read_bytes(), src.tobytes())   # a full-dance model keeps its track sample for sample
        a = res["info"]["audio"]["cl"]
        self.assertAlmostEqual(a["seconds"], 2.7, delta=1e-3)
        self.assertEqual(a["plan_kind"], "identity")
        self.assertTrue(a["timing"]["ok"])
        self.assertEqual(a["playback"]["start_at_s"], 0.0)                # music starts with dance frame 0
        self.assertGreaterEqual(a["playback"]["stop_at_s"], a["playback"]["dance_s"] - 0.25)
        self.assertTrue(REG.load("cl")["audio"]["plan"]["points"])        # the plan travels in meta.json

    def test_single_dance_package_attaches_the_music(self):
        """`./pm package <dance>` (and therefore the one-click pipeline) must ship the music too - only `pack --dances` used to attach it."""
        from unittest import mock
        from pmpipe import package as P, registry as REG
        d = self._library()
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(2.7).tobytes())
        meta = dict(REG.load("cl"))
        run = mock.MagicMock(); run.dance.name = "d"; run.id = "r"; run.deploy = self.t / "deploy"
        seen = {}
        with mock.patch.object(P.REG, "register", return_value=meta), mock.patch.object(P, "build_package", side_effect=lambda entries, *a, **k: seen.setdefault("entries", entries) or dict(zip="x", sha256="x", size=1, admitted=True, selfcheck=True)):
            P.package(run, {"name": "t", "template": True, "_sha256": "0"}, allow_unadmitted=True)
        e = seen["entries"][0]
        self.assertIsNotNone(e.get("_music"), "a single-dance package must carry the model's music")
        self.assertEqual(e["_music"]["file"], "cl.pcm")

    def test_historical_clip_without_its_npz_is_not_invented(self):
        """A clip model whose clip npz is gone must NOT get the full track (that would be the wrong music at the wrong time): it stays music-less, with a warning."""
        from pmpipe import package as P, registry as REG
        from pmpipe.core import read_json, write_json
        d = self._library()
        m = read_json(d / "meta.json"); m["clip"] = dict(label="x", start_s=5.0, end_s=9.0, clip_npz=str(self.t / "gone.npz")); write_json(d / "meta.json", m)
        os.environ["PM_AUDIO_DIR"] = str(self.t / "audio"); (self.t / "audio").mkdir()
        (self.t / "audio" / "d.pcm").write_bytes(sine(2.7).tobytes())
        base = self.t / "out"
        res = P.bundle(["cl"], {"name": "t", "template": True, "_sha256": "0"}, out_dir=base, build_check=False, allow_unadmitted=True)
        self.assertFalse((d / "music.pcm").is_file())
        self.assertNotIn("cl", res["info"]["audio"])                      # music: false in config.yaml, the dance still runs
        self.assertFalse(REG.load("cl").get("audio"))

    def test_meta_records_the_audio_plan(self):
        from pmpipe import package as P
        d = self._library()
        (d / "music.pcm").write_bytes(sine(2.7).tobytes())
        base = self.t / "out"
        res = P.build_package([dict(P.REG.load("cl"), _music=P.music_source(P.REG.load("cl"), None))], {"name": "t", "template": True, "_sha256": "0"}, "pkg3", base, grade="formal", allow_unadmitted=True, build_check=False)
        a = res["info"]["audio"]["cl"]
        self.assertEqual(a["file"], "cl.pcm"); self.assertEqual(a["offset_s"], 0.0); self.assertEqual(a["volume"], P.DEFAULT_VOLUME)
        self.assertAlmostEqual(a["timing"]["dance_s"], 2.7, delta=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

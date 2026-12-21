<div align="right">

**English** | [中文](README_CN.md)

</div>

# PartyMimic

**Video → Sim → Real: turn a dance video into a humanoid policy and a deployable C++ package.**

This repository is an engineering extension of [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic).
The upstream project provides the motion-tracking algorithm and the training recipe; this repository completes the
path from a monocular video to hardware: Video2Robot ingestion, one-command training and model selection,
closed-loop simulation validation, C++ real-robot deployment, multi-dance packaging and audio synchronisation.

```
MP4 ── Video2Robot ──▶ NPZ (50 Hz) ── training ──▶ Sim2Sim ──▶ C++ package ──▶ real robot
```

## Demo

Upstream demos (not verification results of this repository): [G1 dance](docs/static/videos/g1_dance.mp4) ·
[G1 locomotion](docs/static/videos/g1_locomotion.mp4) · [G1 sit-stand, real robot](docs/static/videos/real_g1_sit_stand.mp4) ·
[RP1 backflip, real robot](docs/static/videos/real_rp1_backflip.mp4). Upstream project page: [roboparty.github.io/PartyMimic](https://roboparty.github.io/PartyMimic/).

## 1. Introduction

### 1.1 What this repository adds to upstream

| Capability | Upstream | This repository |
|---|---|---|
| Tracking algorithm and training recipe | Original (mjlab + MuJoCo Warp) | Used as-is, algorithm unchanged |
| Video2Robot ingestion | — | Native 50 Hz NPZ input, kinematic QA ([video2robot](https://github.com/27daiwu/video2robot)) |
| One-command training and selection | Training entry point by hand | `./partymimic.sh run`: import → train → select → export → Sim2Sim → package |
| Sim2Sim validation | External `sim2real` checkout | Built-in closed-loop Sim2Sim (deployment control chain) |
| C++ deployment template | — | Fixed `deploy/partymimic_cpp` template, `config.yaml`, remote chords, guardian, exit policy |
| Multi-dance packaging | — | Model library, `pack` (up to 16 dances, add a dance without recompiling) |
| Motion refinement and diagnostics | — | Optional reference post-processing, independent `pm validate` report |
| Audio synchronisation | — | Timeline-aware audio (clip, time stretch, padding) with music-free operation |

### 1.2 Pipeline

| Stage | What happens |
|---|---|
| Video → motion | Monocular MP4 → native 50 Hz NPZ (external Video2Robot repository) |
| Import + QA | Kinematic quality gate; the source file is never modified |
| Training | Whole-body tracking policy, default recipe `robust_d_v1`, 40,000 iterations, warm start from a pretrained G1 checkpoint |
| Selection | Hard re-evaluation on an independent seed set, balance-first selection |
| Sim2Sim | Closed-loop deployment chain (C++-equivalent guards, 200 Hz PD, MuJoCo) |
| Packaging | Fixed C++ template + `config.yaml` + model files + optional music → zip |
| Real robot | Compile once on board, arm with the remote controller |

Nothing before the last row connects to a robot. **Offline admission is not a real-robot result.**

### 1.3 Hardware and tested environment

- **The end-to-end pipeline (Video → Sim → Real) has been exercised on Unitree G1 (29 DoF). This is not a claim that every shipped policy passed real-robot validation.**
- Training / Sim2Sim / evaluation: Unitree G1 and upstream's RP1 support.
- **Measured on: NVIDIA RTX 4090 (24 GB), x86_64 Linux, Intel Core i9-14900KF.** No compatibility
  promise is made for other GPUs or robot models. A different GPU, motion length or recipe changes the numbers.
- Other robots supported by upstream are upstream results and are not this repository's verification.

## 2. Installation

### 2.1 Requirements

- Linux x86_64 for training / Sim2Sim / packaging
- NVIDIA GPU, CUDA 12.8 driver (installs torch 2.9.0 + warp-lang 1.16.0 by default)
- [uv](https://docs.astral.sh/uv/) (manages Python 3.10–3.13)
- Only training needs a GPU; Sim2Sim, packaging and C++ compilation run on CPU.
- On-board computer (deployment): aarch64, g++ ≥ 7, cmake ≥ 3.16, Eigen3, Unitree SDK2 + CycloneDDS in `/usr/local`,
  ONNX Runtime (system or bundled aarch64 build); no root, no network at runtime.

### 2.2 Clone and install

A shallow clone is recommended (the full history is not needed to use the project):

```bash
git clone --depth 1 https://github.com/27daiwu/PartyMimic.git partymimic
cd partymimic
uv sync                        # mjlab, MuJoCo Warp, torch (CUDA 12.8), onnxruntime ...
tools/download_data.sh         # pretrained weights + G1 description + LAFAN1 clips + RP1 meshes (one time, needs network)
./pm doctor                    # self-check: venv, Sim2Sim stack, C++ template, GPU, data root
```

`tools/download_data.sh` pins upstream commits and the LAFAN1 dataset revision, verifies weight checksums, fetches only
public artifacts and is safe to re-run. Weights and datasets are not tracked in this repository. Optional training
libraries built by `tools/data/build_library.sh` fetch additional third-party datasets at the revisions pinned in that
script (frozen on 2026-12-21). The original training runs did not record all optional dataset revisions, so these pins
make the download reproducible from this date rather than necessarily reproducing the exact original snapshots.

### 2.3 Video2Robot (video → motion)

Installation and configuration are documented in [27daiwu/video2robot](https://github.com/27daiwu/video2robot).
PartyMimic consumes its output directory:

```
<data root>/<dance>/partymimic/<dance>/<dance>.npz                    original clip, 50 Hz
<data root>/<dance>/partymimic/<dance>_padded/<dance>_padded.npz    1 s hold + clip + 1 s hold
<data root>/<dance>/partymimic/<dance>_crop/<dance>_crop.npz        optional cropped variant
```

### 2.4 Data locations

| Variable | Default | Content |
|---|---|---|
| `PM_DATASETS` | `~/motion_datasets/video` | `<dance>/partymimic/...`, one directory per dance |
| `PM_AUDIO_DIR` | `~/motion_datasets/audio` | `<dance>.pcm` or `.wav`, 16 kHz mono 16-bit (optional) |
| `PM_RESULTS` | `results/` | runs, reports, packages |
| `PM_LIBRARY` | `library/` | admitted models (independent of `results/`) |

Input may be a dance name, a Video2Robot project directory, a `partymimic/` directory, or a single `.npz`.
The pipeline never resamples or re-pads: input must be a native 50 Hz NPZ.

## 3. Usage

### 3.1 Video to motion

Run inside the Video2Robot checkout:

```bash
./video2robot.sh mydance.mp4      # -> <data root>/mydance/partymimic/mydance/mydance.npz (50 Hz)
```

### 3.2 One command: train, validate, package

```bash
./partymimic.sh run mydance
```

Stages: `import → train → select → export → sim2sim → package → report`, in a background tmux session. Running the
command again resumes from `last.pt` and skips finished stages. When Sim2Sim admission passes, the final model is
registered in the library automatically.

Artifacts:

| What | Path |
|---|---|
| Run directory (git-ignored) | `results/mydance/` |
| Deploy package | `results/mydance/runs/<run>/deploy/*.zip` |
| Reports | `results/mydance/runs/<run>/reports/` |
| Admission record | `results/mydance/runs/<run>/pm/admission.json` |

### 3.3 Automatic anomaly handling

Training is supervised by `./pm`:

- the adaptive short-run gate stops obviously failing runs before a long training session;
- numeric anomalies (NaN / collapse / no progress) are detected from the training log and handled by the supervisor
  (restart from the last checkpoint, keep backups);
- periodic evaluation runs alongside training and model selection uses hard re-evaluation on an independent seed set;
- a failed Sim2Sim or evaluation gate prevents packaging.

### 3.4 Selection, simulation validation and packaging

```bash
./pm eval mydance --select          # hard re-evaluation + balance-first selection
./pm export mydance                 # ONNX + parity check + deploy assets
./pm sim2sim mydance                # closed-loop Sim2Sim + admission record
./partymimic.sh pack mydance        # build the C++ package (admission required)
./pm validate mydance               # independent report (does not change admission)
```

`pack` also accepts multiple dances:

```bash
./partymimic.sh pack --dances mydance,mydance2
```

The package is built from the fixed `deploy/partymimic_cpp` template. A dance that is not admitted is refused
(`--allow-unadmitted` produces an explicitly marked UNADMITTED package for inspection only). `pack` also accepts
`--root-name <dir>` to choose the single top-level directory inside the zip; packages built without it use
`partymimic_cpp/`, while the example package uses `partymimic_example/`.

### 3.5 Deploy on the robot

```bash
# On the PC: check, then copy (use your own IP / user)
./partymimic.sh pack-info dist/<package>.zip
scp dist/<package>.zip dist/<package>.zip.sha256 unitree@<robot-ip>:~/

# On the robot: verify -> unpack -> build -> start
ssh unitree@<robot-ip>
sha256sum -c <package>.zip.sha256 && rm -rf ~/pm_new && mkdir ~/pm_new \
  && unzip -q <package>.zip -d ~/pm_new && cd ~/pm_new/<package-root>
./build.sh --jobs 4      # build + check + offline self-test
./start.sh               # start the service: listens to the remote only, the robot does not move
```

The zip contains one top-level directory; enter it (`partymimic_cpp/` by default, `partymimic_example/` for the
example). `./build.sh` and `./start.sh` are the only two scripts in the package; every other operation is a `start.sh` flag.
`./start.sh --uninstall` stops the service, removes the user-level autostart unit and deletes this deployment
directory; it does not touch the stock services.

### 3.6 Remote controller

First stand the robot up in the factory WalkRun with the stock remote.

| Keys | Effect |
|---|---|
| `F1+F3` | Enter dance selection and run the real-time admission check (read-only) |
| That dance's own chord | Load the dance and play (the chord is the go key) |
| Double-tap `START` | Interrupt at any stage and hand back to WalkRun immediately |
| `L2+B` (≥ 0.1 s) | Emergency damping (PASSIVE) while running |

The original safety protections are kept unchanged: no additional authorisation or confirmation flow was added.

## 4. Example package

The short example is distributed as a **GitHub Release asset**, not in the source repository:

- `partymimic_example.zip` — one package with two short dances: `kun` (`L1+A`) and `shuo_ai_ni` (`L1+B`). It unpacks
  to `partymimic_example/`; press `F1+F3` first, then the dance chord. Both dances share one C++ framework, one
  `config.yaml`, one `build.sh` and one `start.sh`.

The package uses the current C++ deployment template (one-command build, start, remote-controller dance selection and
fault recovery). It ships **without music**; add your own local audio file and set its timeline in `config.yaml` if
you want sound. Both dances are marked **EXPERIMENTAL**, and neither short clip has been run on a robot.

> Release link: https://github.com/27daiwu/PartyMimic/releases
>
> The repository does not contain the third-party training datasets, full dances, original source videos, original
> music or SMPL-X data; it ships only the small self-owned motion set and synthetic test fixtures described in
> `THIRD_PARTY_NOTICES.md`.

**Verification status of the examples**

| Example | Simulation | Real robot |
|---|---|---|
| `kun` | Sim2Sim PASS for this short clip | the short clip has not been run on a robot; the earlier full-length policy run ended with an exit, **not a stable verified policy** |
| `shuo_ai_ni` | Sim2Sim PASS for this short clip | the short clip has not been run on a robot; an earlier full-length run of the same policy completed |

Both short clips are in the single package `partymimic_example.zip`; their status is stated in its release notes. A
policy that has not passed real-robot verification is not described as stable or ready for use. Short duration does not
automatically grant redistribution rights; material with unclear ownership or licensing is not published. No extra
authorisation flow is added to the existing safety protections.

## 5. FAQ and known limitations

- **Only RTX 4090 + Unitree G1 were actually measured.** Other GPUs and robot models are not covered by any
  compatibility promise.
- **Offline admission is not a real-robot guarantee.** Sim2Sim, ONNX parity and the evaluator can pass while a
  real run still fails. Keep a safe distance and follow the first-run procedure.
- **Motion quality depends on the source video and retargeting.** Global translation is not fully observable by the
  policy; large root motion or fast spins can be hard.
- **No music in the example package.** Audio is optional; add a 16 kHz mono 16-bit `.pcm` / `.wav` file.
- **First run on hardware**: stand the robot up in WalkRun first, keep a safety tether and the e-stop within reach;
  use `./start.sh --mode check`, then `hold`, `exit`, `clip2`, `clip4`, then the full dance.

## 6. Acknowledgements

Thanks to upstream [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic) and its contributors, and to the
projects it builds on:

- [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Fuyi Chen, MIT), [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed),
  [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) — code lineage; notices in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
- [mjlab](https://github.com/mujocolab/mjlab), MuJoCo, MuJoCo Warp, NVIDIA Warp, PyTorch, ONNX Runtime, Eigen, CycloneDDS, Unitree SDK2.
- [video2robot](https://github.com/27daiwu/video2robot), built on PromptHMR and GMR.
- Motion data sources and licences: see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## 7. License

Code is MIT — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
Pretrained checkpoints and built motion libraries are derived from third-party datasets (LAFAN1 is CC BY-NC-ND 4.0, etc.)
and are not covered by this repository's MIT licence. Videos under `docs/static` follow the terms of their source data.
Review each dataset's terms before commercial use.

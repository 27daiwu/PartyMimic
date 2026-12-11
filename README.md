<div align="right">

**English** | [中文](README_CN.md)

</div>

# PartyMimic

**Turn a dance video into a humanoid policy, and a deployable C++ package — Video → Sim → Real, end to end.**

Take one monocular MP4 of a person dancing. PartyMimic retargets it to the robot, trains a whole-body tracking policy, verifies the complete deployment chain in simulation, and packages the result into a C++ binary you compile once on the robot and trigger with the stock remote controller. Nothing in the offline pipeline ever connects to a robot.

```
MP4 ── Video2Robot ──▶ NPZ (50 Hz) ── training ──▶ Sim2Sim ──▶ C++ package ──▶ real robot
```

PartyMimic is an **engineering pipeline built on excellent open-source work**, not a from-scratch method. The learning recipe comes from the SuperMimic family; the code is derived from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (which builds on [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) and [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)); simulation is [mjlab](https://github.com/mujocolab/mjlab) + [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp); video-to-motion is our [video2robot](https://github.com/27daiwu/video2robot), which wraps [PromptHMR](https://github.com/yufu-wang/PromptHMR) and [GMR](https://github.com/YanjieZe/GMR). See [Acknowledgements](#5-acknowledgements). Please respect the original authors and their licenses.

## Demo

| | |
|---|---|
| [▶ G1 · full-body dance](docs/static/videos/g1_dance.mp4) | [▶ G1 · locomotion](docs/static/videos/g1_locomotion.mp4) |
| [▶ G1 · sit-stand, real robot](docs/static/videos/real_g1_sit_stand.mp4) | [▶ RP1 · backflip, real robot](docs/static/videos/real_rp1_backflip.mp4) |

More videos, the data-diversity analysis, the recipe ablation and the held-out benchmark: [project page](https://roboparty.github.io/PartyMimic/) (`docs/index.html`).

---

## 1. Introduction

### What it does

| Stage | What happens | Entry point |
|---|---|---|
| Video → motion | Monocular MP4 → 50 Hz native NPZ for the robot | [video2robot](https://github.com/27daiwu/video2robot) (separate repo, §2.1) |
| Import + QA | Kinematic quality gate; the source file is never modified | `./partymimic.sh run <dance>` |
| Training | Whole-body tracking policy, default 40,000 iterations, warm start from the shipped G1 checkpoint | same |
| Selection | Re-evaluate candidates on an independent seed set, pick the best balanced one | same |
| Sim2Sim | Closed-loop deployment chain in MuJoCo: 15 conditions × 24 initial states | same |
| Packaging | Fixed C++ template + `config.yaml` + model triple + music → zip | same |
| Real robot | Compile once on board, arm with the remote controller | `./build.sh`, `./start.sh` |

Everything before the last row is offline. Offline admission **is not** a real-robot conclusion — see the safety notes in [§3.5](#35-remote-controller).

### Core features

- **One command end to end.** `./partymimic.sh run <dance>` does import → train → select → export → Sim2Sim → package → report, in a tmux session, resumable and idempotent.
- **One GPU, minutes to hours.** A 37 s dance trains in about 1.5 h on a single RTX 4090. The default recipe warm-starts from the pretrained checkpoint fetched by `tools/download_data.sh`.
- **An admission gate, not a demo.** A package is only produced if Sim2Sim passes on the C++-equivalent control chain (200 Hz PD + MuJoCo). Failures block packaging instead of being shipped silently.
- **Multi-dance packages.** Up to 16 dances per package, each on its own remote chord. Adding a dance to an installed package needs no recompile.
- **Audio that stays in sync.** Music is sliced, time-stretched (pitch-preserving) and frame-aligned with the motion it belongs to; refinement that does not change the timeline leaves the audio bit-identical.
- **Reproducible by construction.** Every run freezes its configuration, hashes its inputs, and can be snapshotted with `./pm snapshot`.

### Supported robots

| Stage | Robots |
|---|---|
| Deploy package (real robot) | **Unitree G1** — 29 DoF, Unitree SDK2 + CycloneDDS, onboard aarch64 computer |
| Training / Sim2Sim / evaluation | **Unitree G1** (29 DoF), **RoboParty RP1** (28 DoF) |

The video side of the chain supports more robots; see the [video2robot supported robots](https://github.com/27daiwu/video2robot/blob/main/README.md#6-supported-robots-and-output-formats) table.

---

## 2. Installation

### 2.1 Video2Robot (video → motion)

Use [27daiwu/video2robot](https://github.com/27daiwu/video2robot). Install and configure it following **its** README — the two conda environments, the model downloads and the PromptHMR/GMR setup all live there and are not repeated here.

```bash
git clone https://github.com/27daiwu/video2robot.git
cd video2robot            # installation: see that repository's README
```

What PartyMimic consumes is only its output directory:

```
<data root>/<dance>/partymimic/<dance>/<dance>.npz              raw clip, 50 Hz
<data root>/<dance>/partymimic/<dance>_padded/<dance>_padded.npz  1 s hold + clip + 1 s hold
<data root>/<dance>/partymimic/<dance>_crop/<dance>_crop.npz    optional cropped variant
```

### 2.2 PartyMimic (training and packaging)

**Requirements**

- Linux x86_64 for training, Sim2Sim and packaging
- NVIDIA GPU with a CUDA 12.8 driver (installs torch 2.9.0 + warp-lang 1.16.0 by default)
- [uv](https://docs.astral.sh/uv/); Python 3.10–3.13 is provisioned by uv
- Only training needs the GPU

```bash
git clone https://github.com/27daiwu/PartyMimic.git partymimic && cd partymimic
uv sync                    # mjlab, MuJoCo Warp, torch (CUDA 12.8), onnxruntime, ...
tools/download_data.sh     # pretrained checkpoints + G1 description + LAFAN1 clips + RP1 meshes and MJCF (one-off, needs network)
./pm doctor                # self-check: venv, Sim2Sim stack, C++ template, GPU, dataset roots
```

`tools/download_data.sh` pins its sources by commit, verifies the checkpoint checksums and fetches only public artifacts; it is safe to re-run. Model weights and datasets are deliberately not tracked in this repository.

### 2.3 Where motion data lives

Results from Video2Robot are addressed **by dance name** under a dataset root:

| Variable | Default | Contents |
|---|---|---|
| `PM_DATASETS` | `~/motion_datasets/video` | `<dance>/partymimic/...` — one directory per dance |
| `PM_AUDIO_DIR` | `~/motion_datasets/audio` | `<dance>.pcm` or `<dance>.wav`, 16 kHz mono 16-bit (optional) |
| `PM_RESULTS` | `results/` | run products, reports, deploy packages |
| `PM_LIBRARY` | `library/` | admitted models, decoupled from `results/` |

Video2Robot's own data root defaults to the same `~/motion_datasets/video`, so with default settings the output of `./video2robot.sh input.mp4` is immediately addressable as the dance `input`. If the two roots differ, link a project directory into the dataset root:

```bash
mkdir -p ~/motion_datasets/video
ln -s ~/video2robot/mydance ~/motion_datasets/video/mydance    # directory name = dance name
```

PartyMimic accepts four input forms — a dance name, a Video2Robot project directory, a `partymimic/` directory, or a single `.npz`. It never resamples, re-trims or re-pads an existing clip: a 50 Hz native NPZ is required, and a non-50 Hz file is rejected with a hint to re-export from Video2Robot.

### 2.4 Onboard computer (deployment runtime)

Only needed on the robot, and only after you have a package:

- aarch64, `g++` ≥ 7, `cmake` ≥ 3.16, Eigen3, Unitree SDK2 + CycloneDDS installed under `/usr/local`
- ONNX Runtime: the system one if present, otherwise the aarch64 build bundled in the package
- No root, no network access at run time

---

## 3. Quick start

Every command runs from the PartyMimic repository root unless noted. Example dance name: `mydance`.

### 3.1 Video → robot motion

In the Video2Robot checkout:

```bash
./video2robot.sh input.mp4     # -> <data root>/input/partymimic/input/input.npz (50 Hz)
```

### 3.2 One-click training + Sim2Sim + packaging

```bash
./partymimic.sh run mydance    # equivalent: ./partymimic.sh mydance
```

Stages: `import → train → select → export → sim2sim → package → report`. Runs in tmux; re-running the same command resumes from `last.pt` and skips completed stages.

```bash
./partymimic.sh status mydance     # rounds, eval score, admission, package path
./partymimic.sh logs mydance -f    # follow the pipeline log
tmux attach -t pm1c-mydance        # attach to the session (Ctrl-b d detaches)
./partymimic.sh stop mydance       # pause, keeping last.pt
```

Products: `results/mydance/` (git-ignored). The package lands in `results/mydance/runs/<run>/deploy/*.zip`.

### 3.3 Multi-dance package

```bash
./partymimic.sh pack                 # choose 1..16 dances interactively
./partymimic.sh pack mydance kun     # or name them directly
./partymimic.sh pack-info dist/<package>.zip   # grade / chords / checksum / size, without unzipping
```

Chords are assigned automatically (`L2+B` is **never** used — it is the emergency damping combo). The package is written to `dist/<package>.zip` plus `.sha256` and an admission record. At most 16 dances per package.

### 3.4 Onboard build and start

```bash
# on the PC: inspect, then copy (IP / user as appropriate)
./partymimic.sh pack-info dist/<package>.zip
scp dist/<package>.zip dist/<package>.zip.sha256 unitree@<robot-ip>:~/

# on the onboard computer: verify -> unpack -> build -> start
ssh unitree@<robot-ip>
sha256sum -c <package>.zip.sha256 && rm -rf ~/pm_new && mkdir ~/pm_new \
  && unzip -q <package>.zip -d ~/pm_new && cd ~/pm_new/partymimic_cpp
./build.sh --jobs 4        # compile + check + selfcheck; everything must PASS
./start.sh                 # start the service: it only listens, the robot does not move
```

`./build.sh` and `./start.sh` are the only scripts in a package; all operations are flags of `start.sh`:

```
./start.sh --list          # chord ↔ dance table
./start.sh --status        # service / state / e-stop latch / autostart / last run summary
./start.sh --stop | --restart | --estop | --clear-estop
./start.sh --autostart [on|off|status]     # user-level systemd service, no sudo
./start.sh --export-logs   # -> export/partymimic_logs_<host>_<time>.tar.gz
./start.sh --mode check|hold|exit|clip2|clip4|dance
./start.sh --keytest       # listen and log chords only, never arms
```

### 3.5 Remote controller

```bash
./start.sh                 # service listening: "program started"
# F1+F3  -> enter dance-pending (admission checks only, the robot does not move)
# <dance chord> -> loads, announces, takes over and plays
# double START -> abort at any stage, hand back to WalkRun
# L2+B (≥0.1 s) -> emergency damping (PASSIVE), independent channel
```

There is no separate run key and no second confirmation: after `F1+F3`, pressing the dance's own chord starts it. Every exit path hands the robot back to WalkRun and returns the service to listening — press `F1+F3` again, no restart needed.

**First time on hardware:** stand the robot in WalkRun with the stock controller, with a gantry and the e-stop at hand. Run `./start.sh --mode hold` first (take over, hold the first frame, hand back), then `--mode exit` (verify the mid-motion exit), and only then a full dance. `./start.sh --stop` between modes.

Safety first: the package does not switch the robot's FSM for you, and passing Sim2Sim, ONNX consistency and the evaluator **does not** mean the motion is safe on hardware. Keep clear of the robot.

---

## 4. Advanced usage

Tags: **default** = part of the one-click pipeline; **optional** = off unless you ask for it; **experimental** = available, produces an `_EXPERIMENTAL` package grade, and is not claimed to improve tracking.

### 4.1 Motion preview and cropping — optional

```bash
./pm prepare mydance            # import + kinematic QA only (the one-click pipeline does this for you)
./pm preview mydance --video    # preview video -> results/mydance/reports/mydance_preview.mp4
```

To keep just a few seconds, crop on the Video2Robot side — PartyMimic automatically prefers the cropped variant when one exists:

```bash
./video2robot.sh crop mydance                      # GUI: I/O set start/end, S saves
./video2robot.sh crop mydance --start 100 --end 600    # headless, frames
./video2robot.sh crop mydance --start-time 8 --end-time 12   # headless, seconds
```

The crop is written to `<dance>_crop/` next to the original, never over it, and its music is sliced on the same frame grid at packaging time. Then train it under its own name:

```bash
./partymimic.sh run mydance --use crop --name mydance_intro
```

(`--use raw` forces the untouched original; `--name` keeps the cropped model in its own run.)

### 4.2 Motion refinement — optional / experimental

```bash
./partymimic.sh postprocess mydance --profile conservative   # write new reference files only, no training
./partymimic.sh run mydance --postprocess conservative       # train on the refined reference
./pm postprocess mydance --pp-steps ankle,velocity,ground    # pick individual steps
```

Steps (fixed execution order): `smooth, velocity, ankle, selfcol, contact, slip, root, ground`. Profiles `conservative` (velocity + ankle soft limits — the only step set with a positive closed-loop signal), `ground`, `contact`, `full`, `feasible*` (self-collision reconstruction at 30 mm / 45 mm), `refined*` (+ joint-mapping repair), `dynfeas*`, `contactret` (contact-consistent re-retargeting). Source files are never rewritten; every run asserts hard invariants (frame count, 50 Hz, contacts, rhythm, joint limits, protected flight windows) and refuses to write on failure. Compare before/after in `results/<dance>/postprocess/<tag>/POSTPROCESS_<tag>.md`.

Any run trained on a refined reference is graded **experimental**.

### 4.3 Dynamics feasibility — experimental

Reference motions whose jumps are not physical (the human stays airborne far longer than the pelvis height implies) make the policy jump, land early and get cut off mid-flight. `dynfeas` rewrites those windows instead of pretending they are reachable:

```bash
./pm postprocess mydance --profile dynfeas --pp-dyn-yaw 4 --pp-dyn-swing 0.3 --pp-dyn-tilt 25
./pm postprocess mydance --profile dynfeas_jump --pp-dyn-vz 1.0    # ballistic low jump instead
```

Frame count, 50 Hz, and all frames outside the window stay bit-identical. The trade-off is explicit: the policy then tracks the "landed" version of the dance, not the original retarget. Self-collision (`selfcol`) and balance (`balance`, only in `feasible_dyn`) are in the same opt-in family.

### 4.4 Training parameters

Defaults come from `pipeline/configs/train/robust_d_v1.yaml`; copy that file to change them rather than editing it in place — every run freezes a copy and its sha256.

```bash
./partymimic.sh run mydance --iters 60000     # deviate from the default recipe -> experimental run name
./partymimic.sh run mydance --num-envs 2048   # lower memory footprint
./partymimic.sh run mydance --gpu 1
./partymimic.sh run mydance --eval-cfg staged_40k_v1   # evaluation ladder, recorded with the run
./partymimic.sh run mydance --no-gate         # skip the short-horizon gate (-> experimental)
./partymimic.sh run mydance --smoke           # 100 iterations, pipeline check only
./partymimic.sh run mydance --init-from checkpoints/g1_mlp.pt   # warm start (or <dance>/<run>@<iter>)
```

Any deviation from the formal recipe is automatically given its own `exp_*` run name, so it cannot contaminate the formal run. For research-style runs (`scripts/train.sh`, `--ref_enc xattn`, `--interface sparse5`, the project-page recipe) see [Training on the full library](#training-on-the-full-library).

### 4.5 Resume and staged execution — default

```bash
./partymimic.sh stop mydance                  # graceful stop, keeps last.pt
./partymimic.sh run mydance                   # re-run = idempotent resume
./partymimic.sh run mydance --iters 60000     # or extend the budget and continue
./pm resume mydance --iters 60000
./partymimic.sh run mydance --from sim2sim    # only the stages after `export`
./partymimic.sh run mydance --only export
./partymimic.sh run mydance --stages train,select,export
./partymimic.sh stages                        # list the stage names
./partymimic.sh repack mydance                # repackage the final model: no retrain, no re-eval
```

| Stage | Content | Equivalent `./pm` command |
|---|---|---|
| `import` | NPZ discovery + kinematic QA (FAIL blocks training) | `pm prepare` |
| `train` | Training + short-horizon gate + periodic evaluation | `pm train` |
| `select` | Hard re-evaluation + balanced-first selection | `pm eval --select` |
| `export` | ONNX + PyTorch consistency check + deploy assets | `pm export` |
| `sim2sim` | 15 conditions × 24 initial states, closed loop | `pm sim2sim` |
| `package` | C++ package (only on admission PASS) | `pm package` |
| `report` | Training analysis + quality/playback report | `pm analyze`, `pm quality` |

### 4.6 Sim2Sim and independent validation — default

Sim2Sim runs the deployment chain itself (C++ guard equivalent + 200 Hz PD + MuJoCo) and is the gate: `pm/admission.json` reports `real_robot_admission: PASS` only when evaluation, ONNX consistency and Sim2Sim all pass.

`./pm validate` is a **separate, report-only** closed-loop evaluation (18 conditions × 16 initial states, CPU, ~6 min) that does not change admission:

```bash
./pm validate mydance --run-id <run> --it <iteration>
./pm validate mydance --run-id <run> --it <iteration> --conds nominal --n-ref 8 --n-real 8 --procs 8
```

Report: `reports/UNIFIED_EVAL.md`. It separates **XY/yaw-anchored 14-link MPJPE** (translation and heading aligned, root height kept) from the **global trajectory error** — the first does not replace the second — plus tilt, foot penetration, foot slip, root drift, torque saturation and per-condition diagnostics.

### 4.7 Music sync — default

Put audio at `~/motion_datasets/audio/<dance>.pcm|wav` (16 kHz mono 16-bit; `ffmpeg -i song.mp3 -ar 16000 -ac 1 -f s16le song.pcm`). Or pass it explicitly: `./partymimic.sh pack --dances mydance --music mydance=song.pcm`.

Each motion carries a timeline plan (output frame → source frame, `null` = silence) stored in `<name>.audio.json` and inside the package metadata:

| Case | Audio result |
|---|---|
| Cropped clip | Only the music of that segment, silence padded at both ends, frame-aligned |
| Local speed change / stretch | Time-stretched with pitch preserved (WSOLA), not resampled |
| Refinement that keeps the timeline | Original audio copied bit for bit |
| Padded training clip | Hold segments are silent |

Inspect or rebuild without retraining: `./pm audio mydance` (`--build` recomputes, `--src` changes the source). Music or light failures are logged and never affect the dance.

### 4.8 Package details — default

```bash
./partymimic.sh list                                   # dance library: source, rounds, length, grade, admission
./partymimic.sh pack --dances a,b,c                    # 1..16, chords auto-assigned
./partymimic.sh pack --dances a,b,c --chords a:L1+A,b:L1+B,c:L1+X
./partymimic.sh pack --dances a,b,c --disable b        # ship but disabled
./pm dance-entry <library-name> --config <unpacked>/partymimic_cpp/config.yaml   # print the YAML block
./pm dance-entry <library-name> --apply  <unpacked>/partymimic_cpp             # apply it in place
```

The first dance is the default after `F1+F3`; the rest each get their own chord. Adding a dance to an installed package means copying `assets/<name>/` (+ music) and one YAML block, then `./start.sh --restart` — never a recompile. The C++ code contains no dance-to-chord mapping. Package grade is the worst grade among its enabled members: training iterations other than the recipe default, a failed short-horizon gate, or a refined reference make a member `EXPERIMENTAL`, and the package inherits it (filename suffix `_EXPERIMENTAL`).

### 4.9 Log analysis — default

```bash
./start.sh --export-logs                                    # on the robot
./pm analyze mydance --run-id <run> --logs partymimic_logs_<host>_<time>.tar.gz
./pm analyze mydance                                        # training/evaluation analysis
./pm quality mydance                                        # motion quality + closed-loop playback grid
./pm replay mydance --run-id <run>                          # only the four-panel playback video
```

A run directory contains `run_report.json` (result, exit reason, admission details), `field_summary.txt` (one page), `manifest.json` (versions and model hashes), `events.jsonl` (state transitions, faults, audio/light events), `trace_compact.csv` (10 Hz; critical ticks always kept), `safety_clips.csv`, `dance_t0.json` and, on fault, `fault_snapshot.json`. `log_mode: full` additionally keeps the 50 Hz `trace.csv`, `obs.bin` and `state_stream.bin` used for replay and Sim2Sim initial states.

### 4.10 Reproducibility and tests — optional

```bash
./pm snapshot mydance                          # git HEAD + full patch + untracked files + environment + input hashes + REPRODUCE.md
./pm snapshot mydance --verify                 # rebuild in a temp dir and check it
./pm-test                                      # Python regression suite (pipeline, packaging, refinement, audio, ...)
deploy/partymimic_cpp/dev/exit_paths.sh <build_dir> [scenario...]   # C++ loopback exit paths, no robot
```

### Training on the full library

Beyond one dance, the repository also holds the method and data recipe for training a generalist policy on a multi-dataset library (LAFAN1, a diversity-selected BONES-SEED subset, KungfuAthlete, XtremeMotion, plus our own kneeling and crawling clips — 41 h, 10,745 clips).

```bash
tools/data/build_library.sh g1                 # build data/motions/g1_mix from the public sources
bash scripts/train.sh logs/g1_s0 --robot g1mj --motion_dir data/motions/g1_mix --seed 0
uv run python -m partymimic.train -h           # all options
```

Held-out benchmark tables, the recipe ablation, the diversity analysis and the evaluation protocol are on the [project page](https://roboparty.github.io/PartyMimic/).

---

## 5. Acknowledgements

PartyMimic stands on the shoulders of other people's work. Inheritance and reference are listed separately on purpose:

**This code is derived from**

- [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Fuyi Chen) — the immediate ancestor. Portions of `src/partymimic/` and `tools/` come from it, under MIT.
- [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (Chong Zhang, ETH Zurich) and [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (Huy-Quang-Dao) — BlinkMimic is derived from these; their MIT notices are reproduced in full in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and in [`LICENSE`](LICENSE).

**Methods referenced**

- **SuperMimic** (Liao et al.) — the model-based learner family this recipe belongs to.
- **SHAC** (Xu et al., 2022) — short-horizon actor-critic with a learned world model.
- **BeyondMimic** (Liao et al., 2025) — the ONNX/deploy layout used by the single-motion exporter.
- **Muon** (Jordan et al., 2024) — the optimizer used for the policy and the world model.

**Libraries and simulators**

- [mjlab](https://github.com/mujocolab/mjlab) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) — training and Sim2Sim simulation.
- MuJoCo, NVIDIA Warp, PyTorch, ONNX Runtime, Eigen, CycloneDDS — all under their own licenses.
- Unitree SDK2 for the G1 onboard interface.

**Motion data and retargeting**

- [human-humanoid-tools](https://github.com/Roboparty/human-humanoid-tools) (Apache-2.0) — HHT robot-to-robot IK used for the G1 → RP1 retargeting.
- [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Ubisoft La Forge), [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), [KungfuAthlete](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot), [XtremeMotion](https://github.com/Perkins729/OmniXtreme), [MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode) — see the license table below.
- [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) and [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) — robot descriptions.

**Video side of the chain**

- [video2robot](https://github.com/27daiwu/video2robot) (this project's sibling) — itself built on [PromptHMR](https://github.com/yufu-wang/PromptHMR) (Meshcapade) and [GMR](https://github.com/YanjieZe/GMR). Both are credited and licensed in that repository.

---

## 6. License

| Scope | Terms |
|---|---|
| **This repository's code** (`pipeline/`, `src/`, `tools/`, `deploy/partymimic_cpp/`, scripts) | MIT — see [`LICENSE`](LICENSE). Derived portions keep their original MIT notices. |
| **Third-party notices** | Reproduced verbatim in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). |
| **Kneeling / crawling clips** in `assets/motions/kneel_crawl` | Ours, MIT. |
| **Python dependencies** | Not redistributed here; installed from their own distributions under their own licenses (Apache-2.0, BSD-3-Clause and others). |
| **Unitree G1 description** (downloaded by `tools/download_data.sh`) | BSD-3-Clause. |
| **RP1 model** (`assets/rp1_28dof_mjlab`, meshes via `download_data.sh`) | [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) terms. |
| **Bundled ONNX Runtime** (in deploy packages) | MIT, license file shipped inside the package. |

**Motion datasets are not redistributed by this repository's MIT license.** They are downloaded by `tools/download_data.sh` / `tools/data/build_library.sh` and keep their own terms:

| Dataset | Used for | License |
|---|---|---|
| LAFAN1 (G1 retarget by [lvhaidong](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset)) | training (40 clips) | CC BY-NC-ND 4.0 |
| BONES-SEED ([bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed), gated) | training (10,000 clips) | [BONES-SEED license](https://bones.studio/info/seed-license) |
| KungfuAthlete | training + Extreme test | Apache-2.0 |
| XtremeMotion ([OmniXtreme](https://github.com/Perkins729/OmniXtreme) curated subset) | training (14 clips) | Apache-2.0 (that repository's license) |
| MotionDecode | Loco / Mani / Dance / Ground tests | non-commercial access terms |

**Trained weights.** The pretrained checkpoints (fetched by `tools/download_data.sh`, not tracked here) and any checkpoint or built motion library you produce are derived from the datasets above. They are **not** covered by this repository's MIT license and follow the terms of their training data (LAFAN1's CC BY-NC-ND 4.0 in particular rules out commercial use of derived artifacts). The same holds for the videos in `docs/static/videos/`. If you plan commercial use, review each dataset's terms and obtain permission where required.

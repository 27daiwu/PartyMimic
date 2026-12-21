<div align="right">

**English** | [中文](README_CN.md)

</div>

# PartyMimic

**Turn a dance video into a humanoid policy and a deployable C++ package — Video → Sim → Real, end to end.**

This repository is an **engineering extension of [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic)**: upstream provides the motion-tracking algorithm and the training recipe; this repository completes the path from video to hardware on top of it (Video2Robot ingestion → one-command training and model selection → Sim2Sim verification → C++ real-robot deployment → multi-dance packaging and audio sync). **It does not propose a new training algorithm** — the recipe is upstream's; what is new here is the engineering chain, the offline verification and the deployment layer. See [§1.2 What this repository adds](#12-what-this-repository-adds) for the diff, and [6. Acknowledgements](#6-acknowledgements) / [7. License](#7-license) for provenance and terms.

```
MP4 ── Video2Robot ──▶ NPZ (50 Hz) ── training ──▶ Sim2Sim ──▶ C++ package ──▶ real robot
```

## Demo

Upstream demos (not verification results of this repository): [G1 dance](docs/static/videos/g1_dance.mp4) · [G1 locomotion](docs/static/videos/g1_locomotion.mp4) · [G1 sit-stand, real robot](docs/static/videos/real_g1_sit_stand.mp4) · [RP1 backflip, real robot](docs/static/videos/real_rp1_backflip.mp4). Upstream method and ablations: [project page](https://roboparty.github.io/PartyMimic/). This repository's own runs, reports and packages live in `results/` (git-ignored).

---

## 1. Introduction

### 1.1 Positioning

- **Goal:** one monocular dance video all the way to hardware, with an offline gate and a traceable artifact at every step.
- **Limits:** upstream's algorithm and recipe are unchanged; offline admission is not a real-robot conclusion. Nothing from video to package connects to a robot — only `./start.sh` in the package waits for remote-controller keys.

### 1.2 What this repository adds

| Capability | Upstream Roboparty/PartyMimic | This repository |
|---|---|---|
| Tracking algorithm and training recipe | Original (mjlab + MuJoCo Warp, 41 h library generalist, G1 / RP1) | Used as is, algorithm unchanged |
| Single-motion ONNX export | `tools/export_deploy_onnx.py` | Wired into the pipeline (`pm export`), plus a PyTorch / ONNX parity check |
| Sim2Real evaluation | Needs an external `sim2real` checkout + `tools/sim2real.patch` | Built-in deployment-chain Sim2Sim loop (15 conditions × 24 initial states) and a standalone `pm validate` |
| Video2Robot ingestion | Absent | **Added:** native 50 Hz NPZ input, data-root convention, kinematic QA |
| One-command training and selection | Absent (`scripts/train.sh` by hand) | **Added:** `./partymimic.sh run` (import → … → report), short-run gate, balance-first selection |
| Motion refinement | Absent | **Added:** `postprocess` steps and profiles (source files read-only + hard-invariant assertions) |
| Dynamics feasibility | Absent | **Added:** the `dynfeas` family (rewrites unreachable flight windows) |
| C++ real-robot deployment | Absent | **Added:** `deploy/partymimic_cpp` fixed template + `config.yaml`, remote chords, guardian, exit policy |
| Multi-dance management | Absent | **Added:** model library + `pack` (≤ 16 dances per package, add a dance without recompiling; packing auto-registers admitted models) |
| Audio sync | Absent | **Added:** timeline plan + pitch-preserving time stretch + `dance_t0` alignment |
| Training-side engineering fixes | Already has torsional-friction DR, terrain curriculum, etc. | Fixes / additions on top (`ground_weld`, torsional-friction condim fix, read-only terrain inference; all config-gated) |

### 1.3 What the pipeline does

| Stage | What happens | Entry point |
|---|---|---|
| Video → motion | Monocular MP4 → native 50 Hz NPZ for the robot | [video2robot](https://github.com/27daiwu/video2robot) (separate repo, §2.1) |
| Import + QA | Kinematic quality gate; the source file is never modified | `./partymimic.sh run <dance>` |
| Training | Whole-body tracking policy, 40,000 iterations by default, warm start from the shipped G1 checkpoint | same |
| Selection | Hard re-evaluation on an independent seed set, balance-first filtering | same |
| Sim2Sim | Closed-loop deployment chain (C++-equivalent guards + 200 Hz PD + MuJoCo), 15 conditions × 24 initial states | same |
| Packaging | Fixed C++ template + `config.yaml` + model triple + music → zip | same |
| Real robot | Compile once on board, arm with the remote controller | `./build.sh`, `./start.sh` |

Everything before the last row is offline. Offline admission **is not** a real-robot conclusion — see [§3.5 Remote controller](#35-remote-controller) and [§4.8 First time on hardware](#48-first-time-on-hardware).

### 1.4 Robots and test environment

| Scope | Robots |
|---|---|
| Full pipeline of this repository (Video → Sim → Real, including the C++ package) | **Unitree G1 only** (29 DoF, Unitree SDK2 + CycloneDDS, on-board aarch64) has actually been verified |
| Training / Sim2Sim / evaluation (upstream capability) | Unitree G1 (29 DoF), RoboParty RP1 (28 DoF) |

The RP1 real-robot demo and any other robot upstream supports are upstream results and are **not counted as this repository's real-robot verification**. The video side supports more robots; see [video2robot](https://github.com/27daiwu/video2robot).

**Test environment** (what this repository actually measured on; not a general performance promise): CPU Intel Core i9-14900KF; GPU NVIDIA GeForce RTX 4090 (24 GB). On that machine a ~37 s dance trains in about 1.5 h with the default recipe; a different machine, motion length or recipe changes the number.

---

## 2. Setup

### 2.1 Video2Robot (video → motion)

Installation and configuration (two conda envs, model downloads, PromptHMR / GMR setup) are documented in [27daiwu/video2robot](https://github.com/27daiwu/video2robot). PartyMimic only consumes its output directory:

```
<data root>/<dance>/partymimic/<dance>/<dance>.npz                  original clip, 50 Hz
<data root>/<dance>/partymimic/<dance>_padded/<dance>_padded.npz    1 s hold + clip + 1 s hold
<data root>/<dance>/partymimic/<dance>_crop/<dance>_crop.npz        optional cropped variant
```

### 2.2 PartyMimic (training and packaging)

**Requirements**

- Training / Sim2Sim / packaging: Linux x86_64
- NVIDIA GPU + CUDA 12.8 driver (installs torch 2.9.0 + warp-lang 1.16.0 by default; ONNX Runtime is pinned to 1.23.2 for all supported Python versions)
- [uv](https://docs.astral.sh/uv/) (Python 3.10–3.13 managed by uv)
- Only training needs a GPU

```bash
git clone https://github.com/27daiwu/PartyMimic.git partymimic && cd partymimic
uv sync                    # mjlab, MuJoCo Warp, torch (CUDA 12.8), onnxruntime ...
tools/download_data.sh     # default: G1 warm-start checkpoint + G1 description/MJCF (safe to re-run)
./pm doctor                # self-check: venv, Sim2Sim stack, C++ template, GPU, data root
```

`tools/download_data.sh` downloads **only what the default G1 video pipeline needs**: `checkpoints/g1_mlp.pt` first, then the G1 URDF/meshes and the generated MJCF. It pins sources by commit, verifies file SHA-256, resumes partial files, retries timeout/stall failures, and skips files that already verify. The pipeline checks these resources before training and prints the exact completion command if one is missing. LAFAN1, RP1, RP1H and the diversity-analysis model are opt-in:

```bash
tools/download_data.sh lafan1     # 40 G1-retargeted LAFAN1 clips: full-library/generalist training, LAFAN1 demos
tools/download_data.sh rp1        # RP1 meshes + MJCF + RP1 pretrained policy
tools/download_data.sh rp1h       # RP1 + DH116S hand meshes and policy
tools/download_data.sh diversity  # G1 MJCF + meshes for tools/diversity
tools/download_data.sh all        # every group (full download)
```

For the custom-video G1 pipeline the default command is sufficient. Sim2Sim reads the tracked `assets/g1/g1_mode_13_15.xml`, and packaging uses the tracked `deploy/partymimic_cpp`; neither adds another download. LAFAN1, RP1 and RP1H are not used by that pipeline; RP1 training motions are not downloaded here and are built separately by `tools/data/build_library.sh`.

To use a Hugging Face mirror or a proxy, set the environment for the same command. `HF_MIRROR` is accepted as an alias for `HF_ENDPOINT`; `curl` and `uv` inherit `HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY` and `NO_PROXY`.

```bash
HF_ENDPOINT=https://hf-mirror.com tools/download_data.sh
HTTPS_PROXY=http://127.0.0.1:7890 tools/download_data.sh
```

**WSL2:** `./pm` and `./partymimic.sh` handle the WSL2 CUDA library path automatically; run `./pm doctor` before training. See §4.10 for `Warp CUDA error 100` and stale-tmux fixes.

### 2.3 Where motion data lives

| Variable | Default | Content |
|---|---|---|
| `PM_DATASETS` | `~/motion_datasets/video` | `<dance>/partymimic/...`, one directory per dance |
| `PM_AUDIO_DIR` | `~/motion_datasets/audio` | `<dance>.pcm` or `.wav`, 16 kHz mono 16-bit (optional) |
| `PM_RESULTS` | `results/` | runs, reports, deploy packages |
| `PM_LIBRARY` | `library/` | admitted models (decoupled from `results/`) |

Video2Robot's data root is also `~/motion_datasets/video` by default, so with default settings its output is addressable by dance name. If the two roots differ, symlink the project directory into the data root (directory name = dance name):

```bash
mkdir -p ~/motion_datasets/video
ln -s ~/video2robot/mydance ~/motion_datasets/video/mydance
```

Four input forms are accepted: a dance name, a Video2Robot project directory, a `partymimic/` directory, or a single `.npz`. The pipeline **never resamples, re-crops or re-pads**: input must be a native 50 Hz NPZ, and anything else is rejected with a message telling you to re-export from Video2Robot.

### 2.4 On-board computer (deployment runtime)

Only needed once you have a package: aarch64, `g++` ≥ 7, `cmake` ≥ 3.16, Eigen3, Unitree SDK2 + CycloneDDS (in `/usr/local`); ONNX Runtime from the system or the bundled aarch64 build; no root, no network at runtime.

---

## 3. Quick start (Video → Sim → Real)

Unless stated otherwise, run commands from the PartyMimic repository root. The example dance is called `mydance` throughout.

### 3.1 Video to motion

Run this **inside the Video2Robot checkout** (the script does not live in this repository):

```bash
./video2robot.sh mydance.mp4      # -> <data root>/mydance/partymimic/mydance/mydance.npz (50 Hz)
```

### 3.2 Train, Sim2Sim and package in one command

```bash
./partymimic.sh run mydance       # same as ./partymimic.sh mydance
```

Stages: `import → train → select → export → sim2sim → package → report`, in a background tmux session; running the same command again resumes from `last.pt` and skips finished stages. When the `sim2sim` stage finds offline admission PASS, the final model is registered in the library (`library/<dance>/`) automatically — no manual `register`.

Artifacts:

| What | Path |
|---|---|
| Run directory (git-ignored) | `results/mydance/` |
| Deploy package | `results/mydance/runs/<run>/deploy/partymimic_cpp_*.zip` (the newest one is recorded in `latest.json` next to it) |
| Selection / gate / validation reports | `results/mydance/runs/<run>/reports/` |
| Admission record | `results/mydance/runs/<run>/pm/admission.json` |

Operations commands (status, logs, resuming) are in [chapter 4](#4-operations-debugging-and-troubleshooting).

### 3.3 Multi-dance packaging

```bash
./partymimic.sh pack mydance             # pack one dance
./partymimic.sh pack mydance mydance2    # or several
./partymimic.sh pack --dances mydance,mydance2
./partymimic.sh pack                     # interactive selection of 1..16 dances from the library
```

A name that is not in the library yet is resolved to the best **offline-admitted** run of that dance (`pm/admission.json`: Sim2Sim + ONNX parity + evaluation gate PASS), registered and packed in one step — no manual `register`. No admitted run, or an unadmitted library entry, is refused (`--allow-unadmitted` still produces an explicitly marked UNADMITTED package).

Artifacts: `dist/partymimic_cpp_pack_<dances…>_cpp_g1_v4.zip` + `.zip.sha256` + `.admission.json` + `.info.md` (the file name gains `_EXPERIMENTAL` when the grade is experimental). Each dance is assigned a remote chord automatically; `L2+B` is never assigned because it is the emergency damping chord. Inspect a package without unpacking: `./partymimic.sh pack-info dist/<package>.zip`. `pack` accepts `--root-name <dir>` for the single top-level directory inside the zip: the default is `partymimic_cpp/`, while the example package uses `partymimic_example/`. Chords, adding dances and grades are covered in [§5.5 Multi-dance package details](#55-multi-dance-package-details).

### 3.4 Deploy on the robot

```bash
# On the PC: check, then copy (use your own IP / user)
./partymimic.sh pack-info dist/<package>.zip
scp dist/<package>.zip dist/<package>.zip.sha256 unitree@<robot-ip>:~/

# On the robot: verify -> unpack -> build -> start
ssh unitree@<robot-ip>
sha256sum -c <package>.zip.sha256 && rm -rf ~/pm_new && mkdir ~/pm_new \
  && unzip -q <package>.zip -d ~/pm_new && cd ~/pm_new/<package-root>
./build.sh --jobs 4      # build + check + offline self-test, must be all PASS
./start.sh               # start the service: listens to the remote only, the robot does not move
```

`./build.sh` and `./start.sh` are the only two scripts in the package; every other operation is a `start.sh` flag, see [§4.6 Service management](#46-service-management).

### 3.5 Remote controller

First stand the robot up in the factory WalkRun with the stock remote.

| Keys | Effect |
|---|---|
| `F1+F3` | Enter dance selection and run the real-time admission check (read-only, the robot does not move); announces "checking" → "dance ready" |
| That dance's own chord | Load the dance → announce "starting the dance, keep a safe distance" → take over from WalkRun and play (the chord *is* the go key, there is no second confirmation) |
| Double-tap `START` | Interrupt at any stage and hand back to WalkRun immediately |
| `L2+B` (≥ 0.1 s) | Emergency damping (PASSIVE) while running, independent channel |

After a run the service returns to listening by itself, so pressing `F1+F3` again is enough — no restart. A dance chord pressed while idle does nothing.

**Safety:** the package does not switch the robot's FSM for you, and passing Sim2Sim, ONNX parity and the evaluator **does not** mean the motion is safe on hardware. For the first run on hardware follow [§4.8](#48-first-time-on-hardware) and keep clear of the robot.

### 3.6 Example package

The short example is distributed only as a GitHub Release asset (not in the source tree): `partymimic_example.zip` contains two short dances, `kun` (`L1+A`) and `shuo_ai_ni` (`L1+B`), unpacking to `partymimic_example/`. It ships **without music** (`audio/.keep`), reuses the admitted full-length models (no retraining on the short clips), and is marked **EXPERIMENTAL**. Both short clips pass offline Sim2Sim; neither short clip has been run on a robot. Release: https://github.com/27daiwu/PartyMimic/releases/tag/v1.0.0

---

## 4. Operations, debugging and troubleshooting

### 4.1 Training status and resuming

```bash
./partymimic.sh status mydance               # iteration, eval score, admission state, package path
./pm status mydance --watch                  # refresh continuously
./partymimic.sh stop mydance                 # stop training, keep last.pt
./partymimic.sh run mydance                  # rerun = idempotent resume
./partymimic.sh run mydance --iters 60000    # continue with a larger budget
./pm resume mydance --iters 60000            # resume training only
./partymimic.sh run mydance --from sim2sim   # only the stages after export
./partymimic.sh run mydance --only export
./partymimic.sh run mydance --stages train,select,export
./partymimic.sh stages                       # list stage names
./partymimic.sh repack mydance               # repackage the final model (no retraining, no re-evaluation)
```

Stage to `./pm` mapping: `import` = `pm prepare`, `train` = `pm train`, `select` = `pm eval --select`, `export` = `pm export`, `sim2sim` = `pm sim2sim`, `package` = `pm package`, `report` = `pm analyze` + `pm quality`.

### 4.2 Logs

```bash
./partymimic.sh logs mydance -f      # follow the pipeline log
tmux attach -t pm1c-mydance          # attach (Ctrl-b d to detach); the session is pm1c-mydance-<run> when the run id differs
```

Training curves are in `results/mydance/runs/<run>/tb/`; reports are in `reports/` next to it (`SELECTION_REPORT.md`, `SHORT_RUN_GATE.md`, `UNIFIED_EVAL.md`) and `analysis/TRAINING_ANALYSIS.md`. TensorBoard opens in a `tensorboard` tmux window; its URL is announced (and shown by `./pm status`) only after the trainer has written its first valid row. A run that fails before its first valid row never prints an access URL.

### 4.3 Motion preview and cropping

```bash
./pm prepare mydance                 # import + kinematic QA only
./pm preview mydance --video         # -> results/mydance/reports/mydance_preview.mp4
```

Cropping happens on the Video2Robot side (written to `<dance>_crop/`, never over the original); the pipeline prefers the cropped variant when one exists:

```bash
./video2robot.sh crop mydance --start 100 --end 600          # headless, frames
./video2robot.sh crop mydance --start-time 8 --end-time 12   # headless, seconds
./partymimic.sh run mydance --use crop --name mydance_intro  # train the crop under its own name
```

`--use raw` forces the untouched original.

### 4.4 Simulation validation

**Admission Sim2Sim** (the pipeline's `sim2sim` stage): closed-loop deployment chain, 15 conditions × 24 initial states. Only when the evaluation passes, ONNX parity holds and Sim2Sim is fully green does `pm/admission.json` record `real_robot_admission: PASS`; otherwise nothing is packaged.

Standalone Sim2Sim on an existing export: `./pm sim2sim mydance --run-id <run> --it <iter>`. If `<run>/final/onnx/...onnx` and `final/assets/it.../policy_params.txt` exist, it reuses them; it does not require a training checkpoint or the G1 download set.

**Independent validation** (report only, never changes admission):

```bash
./pm validate mydance --run-id <run> --it <iter>       # 18 conditions × 16 initial states, CPU, about 6 minutes
./pm validate mydance --run-id <run> --it <iter> --conds envelope --n-ref 8 --n-real 8 --procs 8
```

Report: `results/mydance/runs/<run>/reports/UNIFIED_EVAL.md`. It reports **XY/yaw-anchored 14-link MPJPE** (translation and heading aligned, root height kept) separately from **global trajectory error** — the former cannot stand in for the latter — plus tilt, foot penetration (5 mm threshold), slip, root drift, torque saturation and per-condition diagnostics. GPU physics is not bit-reproducible: differences between repeated runs are numerical reproducibility differences.

### 4.5 Package inspection

```bash
./partymimic.sh pack-info dist/<package>.zip   # grade / dances / chords / sha256 / size, without unpacking
./partymimic.sh list                           # library: source, iterations, duration, grade, admission
./start.sh --list                              # on the robot: chord <-> dance
./start.sh --keytest                           # on the robot: listen and log chords, never arm
```

Packaging uses the admitted exported model and the tracked C++ template; it does not require training checkpoints or the G1 download resources.

### 4.6 Service management

```bash
./start.sh --status                       # service / state / e-stop latch / autostart / last-run summary
./start.sh --stop                         # stop the service (hands back to WalkRun at once, cleans stale processes)
./start.sh --restart
./start.sh --estop                        # latch the operator e-stop and stop the service
./start.sh --clear-estop                  # clear the latch
./start.sh --autostart [on|off|status]    # user-level systemd unit, no sudo
./start.sh --uninstall                    # stop, remove the autostart unit, delete this package directory (including logs)
./start.sh --mode check|hold|exit|clip2|clip4|dance
```

`./start.sh --uninstall` applies to an unpacked deployment package, not this repository. It stops the managed service (handing back WalkRun if it is running), removes the user-level autostart unit only when that unit points to this package, then deletes this package directory including `logs/`. It refuses (leaving the package directory in place) if the directory is not a package, if the autostart unit points elsewhere or cannot be identified, or if the service cannot be stopped/cleaned up. It never touches the factory service. Export logs first; if your shell was inside the package, run `cd ~` after uninstall.

### 4.7 Log export and analysis

```bash
./start.sh --export-logs        # on the robot: -> export/partymimic_logs_<host>_<time>.tar.gz
./pm analyze mydance --run-id <run> --logs partymimic_logs_<host>_<time>.tar.gz
./pm analyze mydance            # training / evaluation analysis
./pm quality mydance            # motion quality + closed-loop replay quadrants
./pm replay mydance --run-id <run>   # replay video only
```

A run directory contains `run_report.json` (outcome and exit reason), `field_summary.txt` (one-page summary), `manifest.json` (versions and model hashes), `events.jsonl` (state transitions, faults, audio / lighting events), `trace_compact.csv` (10 Hz, key frames always kept), `safety_clips.csv`, `dance_t0.json`, and `fault_snapshot.json` when a fault occurred; `log_mode: full` additionally keeps 50 Hz `trace.csv`, `obs.bin` and `state_stream.bin`.

### 4.8 First time on hardware

Stand the robot up in the factory WalkRun first, with a safety tether and the e-stop within reach. The modes are independent and can be run in any order; go from light to heavy:

```bash
./start.sh --mode check     # read-only checks, never arms
./start.sh --stop
./start.sh --mode hold      # take over, hold the first frame, hand back to WalkRun
./start.sh --stop
./start.sh --mode exit      # verify the mid-motion exit
./start.sh --stop
./start.sh --mode clip2     # play only the first 2 seconds
./start.sh --stop
./start.sh                  # default dance mode: the full dance
```

### 4.9 Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Training exits immediately, QA FAIL | A hard kinematic gate failed. `--allow-qa-fail` only admits experimental training when every other hard QA check passes and only the duration exceeds 60 s; the package stays EXPERIMENTAL |
| "not 50 Hz" / motion not found | The pipeline does not resample: re-export from Video2Robot; check `PM_DATASETS` and that the directory name equals the dance name; `./pm doctor` checks the data root |
| Refuses to reuse old checkpoints (exit code 6) | The reference motion changed (hash or import time mismatch). Train again under a new `--name` instead of reusing old evaluations |
| Training does not start / GPU busy | An existing task with the same recipe is taken over rather than started twice; use `--allow-concurrent` if you really need concurrency |
| Short-run gate FAIL, training not continued | Read `reports/SHORT_RUN_GATE.md`; `--no-gate` skips it, but the package grade becomes EXPERIMENTAL |
| Package grade EXPERIMENTAL | `pack-info` lists the reasons (iterations off the default recipe, gate skipped, refined reference motion, …); the package grade is the worst grade among enabled members |
| `pack <dance>` says no model and no admitted run | The dance has no run with offline admission PASS yet (evaluation + ONNX parity + Sim2Sim). Run `./partymimic.sh run <dance>` first; an unverified model is never packaged and `./pm register` cannot bypass this |
| Service refuses to start | `config.yaml` is parsed strictly: unknown key, altered model file, missing file, key conflict or YAML error; all dances in one package must share the robot-level parameters (kp / kd / joint limits / torque and velocity caps) |
| Keys do nothing | `F1+F3` only works while idle and a dance chord only during dance selection; use `./start.sh --keytest` to confirm the keys are seen |
| New package fails to start / stale processes | Run `./start.sh --stop` before unpacking the new package; the service carefully cleans its own stale processes (and never touches them while the control lock is held) |
| No music, or music out of sync | Files in `audio/` must be 16 kHz mono 16-bit `.pcm` / `.wav`; calibrate on-robot audio buffer latency with `offset_s`; audio / lighting failures are logged only and never affect the dance |
| Evaluation is slow | `pm validate` is a CPU-only independent evaluation, tune `--procs`; run `pm quality` / `pm replay` only when you need the videos |

### 4.10 WSL2 and CUDA

- Use `./pm` and `./partymimic.sh`; on WSL2 they prepend `/usr/lib/wsl/lib` to `LD_LIBRARY_PATH` before Python starts when `/usr/lib/wsl/lib/libcuda.so.1` exists. New tmux windows, the supervisor and training/eval children inherit it. Native Linux and your shell configuration are untouched; the pipeline still selects the GPU (do not hardcode `CUDA_VISIBLE_DEVICES=0`).
- `./pm doctor` runs the training import chain (`torch -> partymimic.env -> mujoco_warp -> warp -> mjlab`) and actually initializes PyTorch and Warp on `cuda:0`. Check it before a long run; `nvidia-smi` success alone is not sufficient.
- `Warp CUDA error 100` / "no CUDA-capable device": verify the WSL2 libcuda file, run `./pm doctor`, and restart any training window started before this fix. A long-lived tmux server keeps its old environment; new windows created by the current `./pm` export the correct one.
- "Found no NVIDIA driver" or driver mismatch: update the Windows NVIDIA driver with WSL support; do not install a Linux display driver inside the distro.
- `ModuleNotFoundError` / missing shared library: run `uv sync`, then `./pm doctor`; on WSL2 verify the driver library path. `pm package` resolves ONNX Runtime through the active interpreter and checks the C API version required by the bundled C++ headers, so a fresh install needs no manual `libonnxruntime.so` link; `./pm doctor` prints the version and resolved library path. A deterministic CUDA, dependency or missing-file failure stops the supervisor immediately and prints the original error and fix; it is not restarted in a loop.
- GPU memory: lower `--num-envs` or stop other jobs; a CUDA out-of-memory failure is also reported without automatic retries.

---

## 5. Advanced usage

Tags: **default** = part of the one-click pipeline; **optional** = off unless you ask for it; **experimental** = available, produces an `_EXPERIMENTAL` package grade, and is not claimed to improve tracking.

### 5.1 Motion refinement

**Optional / experimental**

```bash
./partymimic.sh postprocess mydance --profile conservative    # write new reference files only, no training
./partymimic.sh run mydance --postprocess conservative        # train on the refined reference
./pm postprocess mydance --pp-steps ankle,velocity,ground     # pick individual steps
```

Steps (fixed order): `rootdyn, smooth, mapcheck, velocity, ankle, selfcol, balance, dynfeas, contactret, contact, slip, root, ground`; `--pp-steps` picks a subset. Profiles: `conservative` (joint velocity 0.9× the hardware limit + ankle soft limit — **the only validated one**), `ground`, `contact`, `full`, `feasible` (+ 30 mm self-collision reconstruction), `feasible_safe` (45 mm), `feasible_dyn` (+ `balance`), `refined` / `refined_dyn` (+ `mapcheck` joint-mapping repair), `dynfeas` / `dynfeas_jump`, `contactret` (contact-consistent re-retargeting) — all others are experimental.

Source files are never rewritten: the new reference goes to `results/mydance/motions/mydance_pp<tag>/` (and `_padded/`), and every run asserts hard invariants (50 Hz, contacts, rhythm, joint limits, protected flight windows) and refuses to write on failure; only `rootdyn` crops a lead / tail tracking-failure segment and changes the frame count, and it is always reported. Before/after comparison: `results/mydance/postprocess/<tag>/POSTPROCESS_<tag>.md` (with `metrics.json` and a comparison figure next to it). Any run trained on a refined reference is graded experimental and defaults to `exp_pp<tag>`, so it never overwrites the formal run.

### 5.2 Dynamics feasibility

**Experimental**

Reference motions whose jumps are not physical (the human stays airborne far longer than the pelvis height implies) make the policy jump, land early and get cut off mid-flight. `dynfeas` rewrites those windows instead of pretending they are reachable:

```bash
./pm postprocess mydance --profile dynfeas --pp-dyn-yaw 4 --pp-dyn-swing 0.3 --pp-dyn-tilt 25
./pm postprocess mydance --profile dynfeas_jump --pp-dyn-vz 1.0     # ballistic low jump instead
```

The `dynfeas` step itself keeps the frame count, 50 Hz and every frame outside the window bit-identical (`rootdyn`, which the profile also runs, may still crop a lead / tail tracking-failure segment — see §5.1). The trade-off is explicit: the policy tracks the "landed" version of the dance, not the original retarget. Self-collision (`selfcol`) and balance (`balance`, only in `feasible_dyn`) are in the same opt-in family.

### 5.3 Custom training parameters

**Optional**

Defaults come from `pipeline/configs/train/robust_d_v1.yaml`; copy that file to change them rather than editing it in place — every run freezes a copy and its sha256.

```bash
./partymimic.sh run mydance --iters 60000        # deviate from the default recipe -> exp_* run name
./partymimic.sh run mydance --num-envs 2048      # lower memory footprint
./partymimic.sh run mydance --gpu 1
./partymimic.sh run mydance --eval-cfg staged_40k_v1
./partymimic.sh run mydance --no-gate            # skip the short-run gate (-> experimental)
./partymimic.sh run mydance --smoke              # 100 iterations, pipeline check only
./partymimic.sh run mydance --init-from checkpoints/g1_mlp.pt
./pm finetune mydance --from-ckpt 40000 --iters 20000   # fine-tune on the full state of an existing run
```

Any deviation from the formal recipe automatically gets its own `exp_*` run name, so it cannot contaminate the formal run. Research-style training (`scripts/train.sh`, `--ref_enc xattn`, `--interface sparse5`) is covered in [§5.7](#57-training-on-the-full-library).

### 5.4 Music sync and lighting

**Optional**

Put the audio in `~/motion_datasets/audio/mydance.pcm|wav` (16 kHz mono 16-bit; `ffmpeg -i song.mp3 -ar 16000 -ac 1 -f s16le song.pcm`), or name it explicitly at packaging time: `./partymimic.sh pack --dances mydance --music mydance=song.pcm`.

Every motion carries a timeline plan (output frame → source frame, `null` = silence) stored in `mydance.audio.json` and in the package metadata:

| Case | Audio result |
|---|---|
| Cropped clip | Only that span of music, silence padded on both sides, frame aligned |
| Local speed change / stretch | Pitch-preserving stretch (WSOLA), not resampling |
| Refinement that does not change the timeline | Original audio copied bit for bit |
| Padded training clip | Hold segments are silent |

Inspect or recompute (no retraining): `./pm audio mydance` (`--build` recomputes, `--src` swaps the source). Audio and lighting failures are logged only and never affect the dance.

### 5.5 Multi-dance package details

**Default**

```bash
./partymimic.sh pack --dances mydance,mydance2,mydance3                              # 1..16, chords assigned automatically
./partymimic.sh pack --dances mydance,mydance2,mydance3 --chords mydance:L1+A,mydance2:L1+B,mydance3:L1+X
./partymimic.sh pack --dances mydance,mydance2 --disable mydance2                    # shipped but enabled: false
./pm dance-entry <library-name> --config <unpacked>/partymimic_cpp/config.yaml       # print the YAML block and the copy commands
./pm dance-entry <library-name> --apply  <unpacked>/partymimic_cpp                    # edit the package directory in place
```

The first enabled dance is the default one (pre-warmed at service start) and each of the others takes one chord; the chords live in `config.yaml`, and the C++ code contains no dance ↔ key mapping. Adding a dance to an installed package = copy `assets/<name>/` (+ music) + one YAML block + `./start.sh --restart`; no recompile. The package grade is the worst grade among enabled members: iterations off the default recipe, a skipped gate or a refined reference turn a member EXPERIMENTAL and the package file name gains `_EXPERIMENTAL`.

### 5.6 Reproducibility and tests

**Optional**

```bash
./pm snapshot mydance [--verify]      # git HEAD + full patch + untracked files + environment + input hashes + REPRODUCE.md; --verify rebuilds in a temp dir and compares
./pm-test                             # Python regression tests (pipeline, packaging, refinement, audio ...)
deploy/partymimic_cpp/dev/exit_paths.sh <build_dir> [scenario...]   # C++ loopback exit paths, no robot
```

### 5.7 Training on the full library

**Upstream recipe**

Besides single dances, the repository keeps upstream's method and data recipe for training a generalist policy on a multi-dataset motion library (LAFAN1, a diversity-filtered BONES-SEED subset, KungfuAthlete, XtremeMotion, plus the bundled kneeling / crawling clips — 41 hours, 10,745 clips):

```bash
tools/download_data.sh lafan1   # LAFAN1 clips are opt-in; the default G1 install does not download them
tools/data/build_library.sh g1
bash scripts/train.sh logs/g1_s0 --robot g1mj --motion_dir data/motions/g1_mix --seed 0
uv run python -m partymimic.train -h
```

Held-out benchmarks, recipe ablations and the evaluation protocol are on the upstream [project page](https://roboparty.github.io/PartyMimic/).

---

## 6. Acknowledgements

**First and foremost, thanks to the upstream open-source project [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic) and its contributors.** This repository is an engineering extension built on upstream's results (tracking algorithm, training recipe, simulation and data toolchain): upstream answers "how to learn the motion", this repository answers "how to get it from video to hardware". Upstream's demos, robot support and benchmark results belong to upstream and are not counted as this repository's verification results.

**Code lineage**

- [BlinkMimic](https://github.com/fuyichen0725/blinkmimic) (Fuyi Chen, MIT) — the direct upstream; parts of `src/partymimic/` and `tools/` come from it.
- [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) (Chong Zhang, ETH Zurich) and [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) (Huy-Quang-Dao) — BlinkMimic derives from them; the full MIT notices are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) and [`LICENSE`](LICENSE).

**Referenced methods**

- **SuperMimic** (Liao et al.) — the model-based learner family this recipe belongs to.
- **SHAC** (Xu et al., 2022) — short-horizon actor-critic with a learned world model.
- **BeyondMimic** (Liao et al., 2025) — the ONNX / deployment layout used by the single-motion exporter.
- **Muon** (Jordan et al., 2024) — the optimizer used by policy and world model.

**Libraries and simulators**

- [mjlab](https://github.com/mujocolab/mjlab) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) — training and Sim2Sim simulation.
- MuJoCo, NVIDIA Warp, PyTorch, ONNX Runtime, Eigen, CycloneDDS — each under its own license.
- Unitree SDK2 — the on-board G1 interface.

**Motion data and retargeting**

- [human-humanoid-tools](https://github.com/Roboparty/human-humanoid-tools) (Roboparty, Apache-2.0) — the HHT robot-to-robot IK used for G1 → RP1 retargeting.
- [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Ubisoft La Forge), [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed), [KungfuAthlete](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot), [XtremeMotion](https://github.com/Perkins729/OmniXtreme), [MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode) — licenses in the table below.
- [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) and [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) — robot descriptions.

**Video side**

- [video2robot](https://github.com/27daiwu/video2robot) (sister repository) — itself built on [PromptHMR](https://github.com/yufu-wang/PromptHMR) (Meshcapade) and [GMR](https://github.com/YanjieZe/GMR); acknowledgements and licenses live in that repository.

---

## 7. License

This repository's code is MIT, see [`LICENSE`](LICENSE); third-party notices are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). The kneeling / crawling clips under `assets/motions/kneel_crawl` are MIT. Python dependencies are not distributed here and keep their own licenses. The G1 robot model is BSD-3-Clause (Unitree); the RP1 model follows [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description); the bundled ONNX Runtime is MIT.

Motion datasets:

| Dataset | Use | License |
|---|---|---|
| LAFAN1 ([lvhaidong retargeted release](https://huggingface.co/datasets/lvhaidong/LAFAN1-G1)) | training | CC BY-NC-ND 4.0 (Ubisoft La Forge) |
| BONES-SEED (gated, [dataset page](https://huggingface.co/datasets/bones-studio/seed)) | training (10,000 clips) | [BONES-SEED license](https://bones.studio/info/seed-license) |
| KungfuAthlete | training + Extreme test | Apache-2.0 |
| XtremeMotion ([OmniXtreme](https://github.com/Perkins729/OmniXtreme) curated subset) | training (14 clips) | Apache-2.0 (that repository's license) |
| MotionDecode | Loco / Mani / Dance / Ground tests | non-commercial access terms |

**Trained weights.** The pretrained checkpoints (fetched by `tools/download_data.sh`, not tracked here) and any checkpoint or built motion library you produce are derived from the datasets above. They are **not** covered by this repository's MIT license and follow the terms of their training data (LAFAN1's CC BY-NC-ND 4.0 in particular rules out commercial use of derived artifacts). The same holds for the videos in `docs/static/videos/`. If you plan commercial use, review each dataset's terms and obtain permission where required.

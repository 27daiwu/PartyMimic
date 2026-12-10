# 技术资料归档：PartyMimic 完整版 README（截至 V2.14，2026-12-10）

> 本文件是 `README.md` 精简前（V2.14，2026-12-10）的**完整原文归档**，面向开发者与研究者。
> 仓库根目录的 `README.md` 现在只面向普通使用者（项目介绍 / 环境部署 / 流水线使用方法）。
> 这里保留的内容：方法说明与消融、全部版本历史（V1.x–V2.14）、指标定义与口径、数据集与许可细节、
> 训练配置与奖励项、动作后处理与诊断工具、Sim2Sim 与准入规则、音频同步实现细节、真机运行与日志规范等。
> 相关内容若与当前代码不一致，以代码与 `--help` 为准。

---

# PartyMimic

**General humanoid motion tracking in minutes on one GPU.** PartyMimic trains one whole-body tracking policy for a
41 h motion library on a single RTX 4090 and tracks motions it has never seen, on two humanoids (Unitree G1 and
RoboParty RP1). This repository is the method: the training code, the data recipe (public datasets plus our own
kneeling and crawling clips, shipped here), the RP1 retargeting, the diversity analysis and the evaluation. Two
trained checkpoints are included.

- **Fast:** 28 min of training on 1× RTX 4090 (24 GB).
- **Diverse data:** 41 h from LAFAN1, a diversity-selected 10k subset of BONES-SEED, KungfuAthlete, XtremeMotion and
  our own kneeling and crawling clips.
- **Generalizes:** zero-shot on five held-out test sets (Loco, Mani, Dance, Ground, Extreme martial arts).
- **Precise:** 21.4 mm on the held-out manipulation clips (G1), the lowest error of every method we compared.
- **Two architectures:** an MLP reference encoder (default) or a cross-attention encoder (`--ref_enc xattn`).
- **Two modalities:** joint-angle references (default) or the pelvis and five keypoints (`--interface sparse5`).

PartyMimic is a model-based learner in the SuperMimic family. It fits an online MLP world model, trains the policy
by backpropagating through 32 imagined steps of that model, and uses a critic beyond the horizon. Project page:
[roboparty.github.io/PartyMimic](https://roboparty.github.io/PartyMimic/) ([`docs/index.html`](docs/index.html)),
with videos, the data-diversity analysis, the recipe ablation, the SuperMimic full-factor ablation, training to
320k iterations, a sim2real-oriented evaluation with real-robot videos, and PartyMimic under a task agent.

![Mean held-out error against training compute](docs/static/hero.png)

## 快速启动：Video2Robot 动作 → 训练 → Sim2Sim → C++ 部署包

离线一键流水线（不连接真机）。`./partymimic.sh <Video2Robot 动作目录>` 自动识别原始 / 裁剪 / padded 数据，依次完成 导入+QA → 训练（默认 `robust_d_v1`、40000 轮、自适应闸门）→ 选模 → ONNX → Sim2Sim → 打包 → 独立验证；默认 tmux 后台运行、自动续训、全程无人工交互。

```bash
./partymimic.sh /home/unitree/motion_datasets/video/kun     # 启动（也可只写舞蹈名 kun；动作目录 = 含 partymimic/ 的项目目录或 partymimic/ 本身）
./partymimic.sh status kun                                  # 查看进度（摘要、训练轮次、评估、准入、包路径）
tmux attach -t pm1c-kun                                     # 进入后台会话（Ctrl-b d 退出，不影响运行）
./partymimic.sh logs kun -f                                 # 跟随流水线日志；--which train|train_csv|post|package 看训练/选模/打包日志
./partymimic.sh stop kun                                    # 暂停（保留 last.pt）
./partymimic.sh kun                                         # 恢复：重新执行同一条命令，自动从 last.pt 续训，已完成阶段不重做
./partymimic.sh kun --iters 60000                           # 指定训练轮数（≠40000 → 实验包，独立 run 名 exp_i60000）
./partymimic.sh validate kun                                # 单独跑详细评估（统一指标，独立工况，CPU，不影响准入）
./partymimic.sh postprocess kun --profile conservative      # 单独动作后处理（可选；只写新文件，默认训练不使用）
./partymimic.sh kun --postprocess conservative              # 用后处理参考训练（→ 实验 run，包为 EXPERIMENTAL）
./partymimic.sh repack kun                                  # 不重训不重评，重新打包最终模型
./partymimic.sh kun --from sim2sim                          # 分阶段（--from/--to/--only/--stages）：import train select export sim2sim package report
./partymimic.sh list                                        # 舞蹈库（训练通过准入后自动登记到 library/）
./partymimic.sh pack --dances shuo_ai_ni,diy,kun            # 多舞蹈部署包（1..16 支，自动分配组合键；不带参数 = 终端交互选择）
```
产物都在 `results/<舞蹈>/`（git 忽略）：部署包 `results/<舞蹈>/runs/<run>/deploy/*.zip`（正式包 / `_EXPERIMENTAL` 实验包，见下）、选模与 Sim2Sim 报告 `reports/SELECTION_REPORT.md`、独立验证 `reports/UNIFIED_EVAL.md`。训练约 1.5 小时（RTX 4090，36.9 s 舞蹈）。**离线结论不等于真机结论。**

## 日常使用：新舞蹈从 MP4 到部署包（V2.13 冻结版，`v2.13-frozen`）

下面每条命令都取自冻结版本的 `--help` 与实际运行，**全程离线**（不连真机），默认不开动作精修、不改算法。

### 1. 输入：先转成原生 NPZ

```bash
./video2robot.sh input.mp4        # Video2Robot 侧：MP4 -> <项目>/partymimic/<n>/<n>.npz（50 Hz）
```
流水线接受四种输入（`./partymimic.sh inspect <输入>` 可先看它会识别到什么）：

| 输入 | 说明 |
|---|---|
| `/home/unitree/motion_datasets/video/<舞蹈名>` | 数据集根（`PM_DATASETS` 可改），最常用 |
| `<项目目录>` | Video2Robot 项目目录（含 `partymimic/`） |
| `<...>/partymimic/<n>/` | 该舞蹈的 `partymimic/` 目录本身 |
| `xxx.npz` | 单个原生 NPZ |

- 目录布局：`partymimic/<n>/<n>.npz`（原始）、`<n>_crop/`（`./video2robot.sh crop` 裁剪版）、`<n>_padded/`（前后各 1 s 保持）。
- 有裁剪版会自动用裁剪版（`--use raw` 强制原始版）；**非 50 Hz 直接拒绝**，需回 Video2Robot 重导。

### 2. 一条命令：导入 → 训练 → 选模 → ONNX → Sim2Sim → 打包

```bash
./partymimic.sh run <舞蹈名>              # = ./partymimic.sh <舞蹈名>
```
- 默认配方：训练 `robust_d_v1`（40000 轮、自适应短程闸门）、部署 `cpp_g1_v4`、评估 `unified_v1`；tmux 后台。
- 阶段：`import → train → select → export → sim2sim → package → report`（`./partymimic.sh stages` 可列）。
- 产物：`results/<舞蹈>/runs/<run>/`（部署包在 `deploy/*.zip`），报告 `reports/SELECTION_REPORT.md`、`reports/UNIFIED_EVAL.md`。
- 参考耗时：约 1.5 h / 36.9 s 舞蹈（RTX 4090）。

### 3. 分阶段（只做其中一段）

```bash
./partymimic.sh <舞蹈> --from sim2sim                 # 只做 sim2sim 之后
./partymimic.sh <舞蹈> --only export                  # 只做 export
./partymimic.sh <舞蹈> --stages train,select,export   # 指定几段
./partymimic.sh <舞蹈> --smoke                        # 100 轮冒烟（只验流程）
```
| 阶段 | 内容 | 对应 `./pm` |
|---|---|---|
| import | NPZ 识别 + 运动学 QA（FAIL 阻断训练） | `pm prepare <舞蹈> --source <npz/项目>` |
| train | 训练 + 短程闸门 + 周期评估 | `pm train <舞蹈> [--iters N]` |
| select | 硬复评 + 平衡优先选模 | `pm eval <舞蹈> --select` |
| export | ONNX + PyTorch 一致性校验 + 部署资产 | `pm export <舞蹈>` |
| sim2sim | 15 工况 × 24 初态闭环 + 离线准入 | `pm sim2sim <舞蹈>` |
| package | C++ 部署包（准入 PASS 才出） | `pm package <舞蹈>` |
| report | 训练分析 + 质量/回放报告 | `pm analyze` / `pm quality` |

### 4. 独立验证（不影响准入）

```bash
./pm validate <舞蹈> --run-id <run> --it <迭代>                    # 全工况（15 条件 × 24 初态，CPU）
./pm validate <舞蹈> --run-id <run> --it <迭代> --conds nominal --n-ref 8 --n-real 8 --procs 8   # 快速子集
```
输出 `reports/UNIFIED_EVAL.md`：锚定 14-link MPJPE、全局误差、倾角、穿透、滑移、根漂移、力矩饱和 + V2.12 诊断（lead / 高频 / 足底平整 / 抬浮）。

### 5. 动作精修（可选，默认全关）

```bash
./partymimic.sh postprocess <舞蹈> --profile contactret     # 只生成新参考，不训练
./partymimic.sh <舞蹈> --postprocess contactret             # 用精修参考训练（→ 实验包）
```
| profile | 内容 |
|---|---|
| `conservative` | 速度限幅 + 踝 roll 软限位（唯一"非实验"档） |
| `ground` / `contact` / `full` | + 地面标定 / contact_refine / 全部步骤 |
| `feasible` / `feasible_safe` / `feasible_dyn` | + 自碰撞重建（30 mm / 45 mm）/ + 平衡 |
| `refined` / `refined_dyn` | + mapcheck 关节映射修复 / + dynfeas 腾空改写 |
| `dynfeas` / `dynfeas_jump` / `contactret` | 腾空改地面 / 低跳 / V2.12 接触一致重定向 |
常用覆盖：`--pp-smooth-waist <帧>`（腰部低通）、`--pp-cr-mode feet|reference`、`--pp-selfcol-clearance <mm>`、`--pp-dyn-mode ground|lowjump`、`--pp-root-mode xy|xyz|repair|pin-ik`。

### 6. 断点恢复

```bash
./partymimic.sh stop <舞蹈>          # 优雅停止，保留 last.pt
./partymimic.sh <舞蹈>               # 重跑同一命令 = 幂等恢复（已完成阶段不重做，训练从 last.pt 续）
./pm resume <舞蹈> --iters 60000     # 或调大总轮次续训
./partymimic.sh repack <舞蹈>        # 不重训不重评，只重新打包
```
`--iters`/`--num-envs` 偏离默认值、或用了 `--postprocess`/`--smoke`/`--no-gate` → 自动用独立 run 名 `exp_*`，**不会污染正式 run**。

### 7. 多舞蹈打包（新舞蹈 + 现有四支正式）

```bash
./partymimic.sh list                                   # 舞蹈库（准入后自动登记）
./partymimic.sh pack --dances shuo_ai_ni,diy,kun,ssb,<新舞蹈>          # 1..16 支，自动分配组合键
./partymimic.sh pack --dances a,b,c --chords a:L1+A,b:L1+B,c:L1+X      # 手工指定键位
./partymimic.sh pack-info results/_v211/deliver/<包>.zip               # 不解压查看等级/键位/哈希/体积
```
- 第一个舞蹈 = 默认（F1+F3 后直接触发）；其余各自一个组合键。
- **往已装好的包里加一支**（不重编译、不重发整包）：
  ```bash
  ./pm dance-entry <新舞蹈> --config <解压包>/partymimic_cpp/config.yaml          # 打印 YAML 块 + 拷贝命令
  ./pm dance-entry <新舞蹈> --apply <解压包>/partymimic_cpp                        # 直接改包目录
  ```
- 当前四支正式集 = `shuo_ai_ni` L1+A、`diy` L1+B、`kun` L1+X、`ssb` L1+Y。

### 8. 正式 vs 实验

包等级 = 成员里最差的那个。一支舞蹈被判 EXPERIMENTAL 的三个典型原因（`library/<名>/meta.json:grade_reasons`）：**训练轮数 ≠ 默认 40000**、**自适应短程闸门未通过**、**参考经过后处理**。`--experimental`/`--allow-unadmitted` 可显式放宽打包，但等级仍如实标注。

> **离线结论 ≠ 真机结论。** 包内 `start.sh --list` 给出键位；上机前按 `deploy/partymimic_cpp/README.md` 做 `check` 与 `selfcheck`。

## Results on held-out motions

Body position error (mm, lower is better), scored by the
[sim2real leaderboard](https://egalahad.github.io/sim2real/leaderboard/) sim2sim evaluator (MuJoCo, every clip from
its first frame to its end). The error is the local body position error over the tracked part of each clip, with the
reference turned by the relative pelvis heading of robot and reference (no absolute heading). Loco, Mani, Dance and
Ground are the MotionDecode splits; Extreme is the held-out 30% of KungfuAthlete (whole source videos held out). Mean
is the mean of the five. Extreme success is the share of Extreme clips played to the end with the pelvis orientation
error never above 57° for 0.2 s.

| G1 | Training | Loco | Mani | Dance | Ground | Extreme | Mean | Extreme success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SONIC (official) | 21,000 GPU-h | 28.7 | 45.5 | 48.6 | 65.7 | 87.0 | 55.1 | 74.7% |
| Mimic Lite v1.1 (official) | 50 GPU-h | **25.0** | 28.3 | 43.3 | 93.6 | 95.4 | 57.1 | 46.8% |
| SuperMimic | 99 min | 33.3 | 37.2 | 56.0 | 75.1 | 85.9 | 57.5 | 71.1% |
| NablaMimic | 120 min | 32.4 | 30.2 | 47.7 | 73.4 | 79.5 | 52.6 | 67.7% |
| BlinkMimic | 59 min | 32.4 | 30.6 | 54.6 | 66.4 | 83.3 | 53.5 | **74.8%** |
| XMimic | 50 min | 33.8 | 30.8 | 54.5 | 63.8 | 82.8 | 53.1 | 74.5% |
| **PartyMimic** (MLP) | **28 min** | 26.0 | **21.4** | 36.2 | 51.5 | 57.1 | 38.4 | 69.8% |
| **PartyMimic** (attention) | 43 min | 25.1 | 21.7 | **34.7** | **51.0** | **54.4** | **37.4** | 74.4% |

| RP1 | Training | Loco | Mani | Dance | Ground | Extreme | Mean | Extreme success |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SuperMimic | 99 min | 35.1 | 34.4 | 53.2 | 93.1 | 81.1 | 59.4 | 69.2% |
| BlinkMimic | 68 min | 32.1 | 28.0 | 49.8 | 80.9 | 77.4 | 53.6 | 75.2% |
| XMimic | 59 min | 31.2 | 28.1 | 49.3 | 81.3 | 78.1 | 53.6 | **76.5%** |
| **PartyMimic** (MLP) | **29 min** | 22.6 | **16.3** | 33.1 | **71.5** | 52.8 | 39.3 | 68.5% |
| **PartyMimic** (attention) | 43 min | **22.4** | 16.5 | **31.8** | 71.7 | **51.3** | **38.7** | 73.2% |
| PartyMimic (sparse5, MLP) | 31 min | 23.8 | 19.2 | 36.5 | 76.5 | 55.4 | 42.3 | 69.0% |
| PartyMimic (sparse5, attention) | 47 min | 23.3 | 18.5 | 35.5 | 74.0 | 55.1 | 41.3 | 73.1% |

<sub>SuperMimic (the authors' code on a rebuilt mjlab interface), NablaMimic (official config), BlinkMimic (main
preset), XMimic (BlinkMimic main in JAX) and PartyMimic were all trained by us on the same 10,745-clip library
([Data](#data); RP1: the same clips retargeted to RP1) for 12,000 iterations (NablaMimic: its 2-hour budget), each run
on one RTX 4090; 2-seed means. PartyMimic uses the [project-page recipe](#train). Time is training wall-clock. SONIC
and Mimic Lite are the official policies, evaluated as released (G1 only). Completion rates and the full protocol are
on the [project page](https://roboparty.github.io/PartyMimic/#results).</sub>

## Checkpoints

Two checkpoints of the [project-page recipe](#train) (MLP encoder, joint references), seed 0, 12,000 iterations,
trained with this code; scored as in the results above:

| File | Robot | Training | Loco | Mani | Dance | Ground | Extreme | Mean | Extreme success |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [`checkpoints/g1_mlp.pt`](checkpoints/g1_mlp.pt) | G1 (`--robot g1mj`) | 31 min | 26.4 | 23.2 | 36.8 | 50.9 | 57.7 | 39.0 | 67.9% |
| [`checkpoints/rp1_mlp.pt`](checkpoints/rp1_mlp.pt) | RP1 (`--robot rp1`) | 31 min | 22.7 | 17.3 | 33.0 | 71.7 | 53.4 | 39.6 | 66.6% |

<sub>Both trained at the same time on one machine (two RTX 4090s, shared CPU), hence the longer training time.</sub>

Each holds the policy, world model and critic (no optimizer state). Export for the sim2real controller (sim2sim
and real robot), score, or fine-tune. Fine-tuning needs the options that shape the networks and the reward of the
checkpoint's recipe (`--init` lists them when they are missing); the clip allocation is left out for a few clips:

```bash
mkdir -p deploy && uv run python tools/export_deploy_onnx.py checkpoints/g1_mlp.pt deploy/g1_mlp.onnx  # + .yaml
SIM2REAL=<patched sim2real checkout> bash scripts/eval.sh checkpoints/g1_mlp.pt eval/g1_mlp g1    # see Evaluate
F=(--std_scale 0.35 --obs_err kp --wrist_kernel 0.5 --wrist_payload 2
   --v_clip 10 --v_clip_raw --wm_guard 5 --v_guard 5 --action_noise 0)
bash scripts/train.sh logs/g1_ft --robot g1mj --motion_dir <a few clips> --init checkpoints/g1_mlp.pt "${F[@]}" --iterations 2000
```

The export checks the ONNX against the PyTorch policy on a few training clips (at least 4). Without the training
library it uses the LAFAN1 clips for G1; for RP1 point `MOTION_DIR` at a directory of RP1 motion npz clips.

## Setup

Linux x86_64, an NVIDIA GPU with a CUDA 12.8 driver, and [uv](https://docs.astral.sh/uv/).

```bash
git clone git@github.com:Roboparty/PartyMimic.git partymimic && cd partymimic
uv sync                    # mjlab, MuJoCo Warp, torch 2.9.0 (CUDA 12.8)
tools/download_data.sh     # G1 description + 40 LAFAN1 G1 clips, RP1 meshes + MJCF, G1 MJCF of the diversity analysis
```

`download_data.sh` gets the RP1 meshes from [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description)
(pinned commit) and copies the capsule-collision MJCF of [`assets/rp1_28dof_mjlab`](assets/rp1_28dof_mjlab) next to
them (`data/rp1_28dof_mjlab/`), which is the model PartyMimic and the evaluator simulate.

## Data

Every clip is public:

| Dataset | Used for | Source | License |
|---|---|---|---|
| LAFAN1, G1 retarget | training (40 clips) | [lvhaidong/LAFAN1_Retargeting_Dataset](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) ([LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)) | CC BY-NC-ND 4.0 |
| BONES-SEED, G1 retarget | training (10,000 clips) | [bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed) (gated) | [BONES-SEED license](https://bones.studio/info/seed-license) |
| KungfuAthlete, G1 | training (635 clips), Extreme test (308 clips) | [LuluCao/KungfuAthleteBot](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot), [NPCLEI/KungFuAthleteBot](https://github.com/NPCLEI/KungFuAthleteBot) | Apache-2.0 |
| Kneeling and crawling, G1 and RP1 | training (56 clips) | ours, in [`assets/motions/kneel_crawl`](assets/motions/kneel_crawl) | MIT (this repository) |
| XtremeMotion, G1 | training (14 clips) | the curated motion subset of [Perkins729/OmniXtreme](https://github.com/Perkins729/OmniXtreme) | Apache-2.0 (the repository's license) |
| MotionDecode | Loco / Mani / Dance / Ground tests (228 clips) | [CMRobot/MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode), as packaged by [sim2real](https://github.com/EGalahad/sim2real) | non-commercial access terms |

**G1 library.** `tools/data/build_library.sh g1` builds it from the sources (23.5 GB BONES-SEED download; accept
its terms on Hugging Face and log in with `hf auth login` or set `HF_TOKEN`):

1. LAFAN1: the 40 csv clips of `download_data.sh` to motion npz (`tools/data/prep_motions.py --format lafan`).
2. BONES-SEED: the 10,000 clips of [`manifests/bones_seed_div10k.txt`](manifests/bones_seed_div10k.txt), 120 Hz csv
   to 50 Hz npz. The list was selected by `tools/data/bones_subset.py` (below).
3. KungfuAthlete: `tools/data/kungfu.py qa` scores every smoothed G1 clip (floor offset, ground and self penetration,
   joint limits, speeds); `write` drops the failing clips, corrects the floor and writes the train split and the
   Extreme test set of [`manifests/kungfu_split.json`](manifests/kungfu_split.json) (a 30% test share per subset and
   style, drawn by whole source videos, so no test clip shares a video with a training clip).
4. XtremeMotion: the one 13 MB file of OmniXtreme's curated subset (SHA-256 checked), cut at its static standing
   frames into 14 clips (`tools/data/xtreme.py`), each once in the library (`xtreme_XX__c1`).
5. All clips, with the 56 kneeling and crawling clips of `assets/motions/kneel_crawl/g1`, are linked into
   `data/motions/g1_mix` (10,745 clips); the Extreme set is `data/testsets/extreme_g1`.

The selection of the BONES-SEED subset can be rerun (`feat` needs BONES-SEED's `metadata/seed_metadata_v004.parquet`,
`select` a GPU) and gives the same list:

```bash
uv run --with pyarrow python tools/data/bones_subset.py feat data/raw/bones data/raw/bones/feat.npz --meta <seed_metadata_v004.parquet>
uv run python tools/data/bones_subset.py select data/raw/bones/feat.npz div10k.txt --n 10000
```

It clusters 1-s windows of all non-mirror clips (without clips more than 3 cm below the floor or faster than
25 rad/s at a joint) and greedily picks clips that fill the clusters evenly, every content once before repeats.

**RP1 library.** The same clips, retargeted G1 → RP1 with the robot-to-robot IK of
[human-humanoid-tools](https://github.com/Roboparty/human-humanoid-tools) (commit `ed8b350`; `uv sync --extra all`
in its checkout):

```bash
HHT=<human-humanoid-tools checkout> P=8 GPUS="0 1" tools/data/build_library.sh rp1
```

It writes the G1 clips as csv (`tools/data/rp1_data.py g1csv`), retargets them (`tools/data/rp1_retarget.sh`: profile
`mimic`, Newton backend, 24 IK iterations, 50 Hz, the zero-pose calibration and the robot presets of
[`assets/hhtools_robots`](assets/hhtools_robots)), converts the RP1 csv to npz (`data/motions/rp1_mix`), puts in the RP1 copies of the kneeling and crawling clips
(`assets/motions/kneel_crawl/rp1`, the retargets of the page's library) and moves the
KungfuAthlete clips to the G1 floor height (`tools/data/rp1_floor.py`; R2R leaves some jump clips 2–5 cm above the
ground). The Extreme set is retargeted the same way (`data/testsets/extreme_rp1`). R2R takes about 8 s per clip per
process; `P` processes run in parallel over the GPUs in `GPUS`. The RP1 copy of the MotionDecode tests:
`HHT=... SIM2REAL=... tools/data/build_library.sh rp1_md` (into `$SIM2REAL/datasets/motiondecode_rp1`).

**Motion format.** `--motion_dir` takes a directory of `.npz` clips, each with `fps` (50), `joint_pos` `[T, J]` in
the robot's joint order (`src/partymimic/<robot>/`), and the pelvis pose as the first body of `body_pos_w`
`[T, B, 3]` and `body_quat_w` `[T, B, 4]` (wxyz). PartyMimic computes the other bodies by forward kinematics.

## Train

The defaults of `partymimic.train` are the PartyMimic recipe:

```bash
bash scripts/train.sh logs/g1_s0  --robot g1mj --motion_dir data/motions/g1_mix  --seed 0   # 12k iterations, ~26 min
bash scripts/train.sh logs/rp1_s0 --robot rp1  --motion_dir data/motions/rp1_mix --seed 0
# two GPUs: collection + world model on cuda:0, policy + critic on cuda:1, overlapped (1.6x the iterations per second)
bash scripts/train.sh logs/g1_p0  --robot g1mj --motion_dir data/motions/g1_mix --seed 0 --pipeline
```

The MLP recipe fits a standard 24 GB RTX 4090: with only 24.1 GB free, G1 and RP1 runs kept their speed and peaked
at 22.6 and 23.4 GB. Checkpoints are written every 2,000 iterations (`ckpt_002000.pt`, ...) and `last.pt`.

**Options.**

- Defaults include `--muon_wd 0.1` and `--std_scale 0.6` (see [The recipe](#the-recipe)). The shipped checkpoints
  were trained with the project-page recipe below (`std_scale 0.35`).
- `--ref_enc xattn`: the cross-attention reference encoder. Lower error on Dance, Ground and Extreme (tables above)
  for 1.6x the training time. It needs more than 24 GB; on a 24 GB card add `--pi_batch 1024` (G1: 29 min).
- `--interface sparse5`: the policy gets only the pelvis, head, wrist and ankle poses of the reference, no joint
  angles (one command format for a person, a VR tracker set or another robot). A keypoint-to-joint network is fit to
  the library before training and restores the reference-action skip (`--kp_skip`), with an auxiliary joint-angle
  loss (`--kp_aux 1.0`). Export with `tools/export_deploy_onnx.py` (input `ref_kp`).
- `--init <ckpt>`: fine-tune a trained policy on a few clips, e.g. one hard clip before it is deployed. Three
  held-out G1 ground transitions went from 120–415 mm to 24–36 mm in 2k iterations. It does not help on short,
  highly dynamic clips.

**The project-page recipe.** The PartyMimic rows of the [project page](docs/index.html#results) add three groups
of options to the defaults (all off by default), with `--std_scale 0.35`:

```bash
# per-clip motion features for the clip allocation, once per library (RP1 runs read the G1 library's file)
uv run python tools/motion_prior.py data/motions/g1_mix data/motions/g1_mix_prior.npz --robot g1mj
R=(--std_scale 0.35
   --reset_alloc lp --start_alloc lp --alloc_lambda 0.15 --alloc_last 1 --cover_win 100000000
   --motion_prior data/motions/g1_mix_prior.npz
   --v_clip 10 --v_clip_raw --wm_guard 5 --v_guard 5 --action_noise 0
   --wrist_kernel 0.5 --wrist_payload 2)
bash scripts/train.sh logs/g1_page  --robot g1mj --motion_dir data/motions/g1_mix  --seed 0 --obs_err kp "${R[@]}"
bash scripts/train.sh logs/rp1_page --robot rp1  --motion_dir data/motions/rp1_mix --seed 0 --obs_err kp "${R[@]}"
# attention encoder: add --ref_enc xattn; sparse5: --interface sparse5 instead of --obs_err kp
```

- Clip allocation (`--reset_alloc lp --start_alloc lp`, `spot.Cover`): 15% of the resets, and the imagination
  starts in the same proportion, go to the 8 motion clusters (of 128) with the largest training error relative to
  the library, weighted by a prior that favours feasible, fast-rotating motion (`tools/motion_prior.py`: clips held
  up by an object the simulator does not have are left out).
- Long-run guards: the critic's value is clipped to the largest return (`--v_clip 10`, with the targets computed
  from the unclipped value, `--v_clip_raw`), and a world-model or critic update whose loss is more than 5x its
  running mean is skipped (`--wm_guard 5 --v_guard 5`); they keep runs far beyond 12k iterations from degrading.
  `--action_noise 0` collects with the deterministic policy.
- End effectors: an extra wrist-position kernel in the reward (`--wrist_kernel 0.5`), a payload of up to 2 kg at
  each wrist that the policy does not observe (`--wrist_payload 2`, drawn once per env, none in 25% of them) and, on
  the joint interface, the wrist / ankle / head error block that sparse5 observes (`--obs_err kp`, computed inside
  the exported ONNX from the same inputs). Under a 2 kg payload they cut the wrist error by about two thirds.

`uv run python -m partymimic.train -h` lists the remaining options.

## Evaluate, export, visualize

```bash
# sim2real leaderboard protocol (ONNX + deploy YAML, MuJoCo CPU sim2sim on the four MotionDecode splits)
SIM2REAL=<checkout of github.com/EGalahad/sim2real> bash scripts/eval.sh logs/g1_s0/ckpt_012000.pt eval/g1_s0 g1
# the Extreme set (any any4hdmi dataset directory)
SET=data/testsets/extreme_g1 SIM2REAL=... bash scripts/eval.sh logs/g1_s0/ckpt_012000.pt eval/g1_s0 g1
# side-by-side videos of the median clip per split: robot solid, reference ghost, both at global poses
MUJOCO_GL=egl python tools/sim2sim_video.py eval/g1_s0 g1 <robot MJCF> videos --sim2real <sim2real checkout>
```

Apply [`tools/sim2real.patch`](tools/sim2real.patch) to the sim2real checkout first (`git apply`, tested on its
commits `287ac15` and `4a777c8`). It adds the observation terms the PartyMimic deploy YAML reads
(`supermimic.*`: proprioceptive history, reference joints and root, root orientation history) and, for RP1, the
robot config (limits, armatures, standing pose, joint friction) and RP1's tracked bodies in the metrics; G1 scoring
is unchanged. `scripts/eval.sh ... rp1` points it at `data/rp1_28dof_mjlab` and the RP1 test sets.

Also included: `tools/eval_batch.py` and `tools/eval_metrics.py` for fast in-simulator evaluation on the training
clips, and `tools/export_onnx.py` / `tools/play_onnx.py` for a single-motion ONNX in the BeyondMimic layout.

## Diversity analysis

`tools/diversity` measures how much of a library is distinct motion and how new each test set is
([page](docs/index.html#data)). Each 1-s window is described by heading-invariant root, joint and hand / foot
kinematics, z-scored and projected to 32 PCA dimensions, and the library is clustered into 2,000 motion clusters
(`datacard/`). Per source it reports clips, hours and the effective number of motion types (exponential of the
cluster entropy); for the cumulative mixes, the share of each test set's windows that lie within the median
cross-source distance of a training window.

```bash
uv run --with scikit-learn python tools/diversity/analyze.py work/div out/div \
  --source lafan:LAFAN1=data/motions/g1/lafan --source bones:BONES-SEED=data/motions/g1/bones \
  --source kungfu:KungfuAthlete=data/motions/g1/kungfu \
  --md <sim2real>/datasets/motiondecode --test Extreme=data/testsets/extreme_g1
uv run --with scikit-learn python tools/diversity/figure.py work/div out/div out/div/data.png
```

## Speed on LAFAN (XMimic's benchmark)

[XMimic](https://github.com/nico-bohlinger/xmimic)'s protocol on our RTX 4090s: all runs train on its 40 LAFAN1 clips
(SHA-256 checked) and are scored on the same clips, 4 replicas every 100 iterations, 3 seeds. Minutes to
BlinkMimic's target; compilation excluded by XMimic's rule, added back in the start-up column.

| Method | GPUs | it/s | Return ≥ 0.82 | + 0 failed, held ×3 | Held, with start-up | Return at 3,500 it |
|---|---:|---:|---:|---:|---:|---:|
| BlinkMimic (main) | 1 | 7.8 | 2.93 | 3.45 | 3.62 | 0.865 |
| XMimic | 1 | 9.3 | 2.32 | 3.71 | 3.96 | 0.860 |
| **PartyMimic** | 1 | 8.2 | 2.45 | 5.17 | 5.57 | **0.883** |
| XMimic (actor \| learner) | 2 | 13.2 | 1.71 | **2.89** | **3.17** | 0.863 |
| **PartyMimic** (`--pipeline`) | 2 | 12.7 | **1.66** | 3.41 | 3.82 | **0.883** |

PartyMimic reaches return 0.82 in the fewest iterations and ends highest. It is slower to zero failures: one or two
hard training clips keep failing for a while; BlinkMimic and XMimic search for those clips with evaluation probes,
which PartyMimic dropped because they did not improve held-out tracking.

## The recipe

What matters most, measured by the change in G1 held-out Loc/Man error when a factor is removed (ablations on an
earlier 9,173-clip library; the [page](docs/index.html#recipe) explains each factor):

| Factor | Setting | Effect when removed |
|---|---|---|
| Muon for policy and world model | `--pi_opt muon --wm_opt muon` | Adam instead: +10.7 mm |
| Muon weight decay | `--muon_wd 0.1` | five-set mean +2.4 mm |
| Tracking-reward kernels | `--std_scale 0.6` | 1.0: +5.5 mm; 0.35: more slip / jerk |
| 32-step imagination | `--horizon 32` | 16 steps: +5.9 mm |
| Reference-action skip | `--pi_ref_skip` | +5.6 mm |
| Policy EMA | `--pi_ema 0.995` | +3.4 mm |
| Evaluator's collision model | `--robot g1mj` | LAFAN falls 14/40 instead of 3/40 |
| Value-gradient consistency | `--v_gcons 0.5` | +1.0 mm |
| Diversity-balanced resets | `--div_k 24` | Ground +6–19 mm |
| Self-imitation | `--sil 1` | +0.5 mm early in training |

Of the official SuperMimic design choices ported onto this recipe, only `--muon_wd 0.1` clearly helps tracking.
Widening the kernels from 0.35 to 0.6 keeps the five-set mean within noise and reduces foot slip under soft contact
and other unseen perturbations ([page: Sim2real](docs/index.html#sim2real)). The shipped checkpoints use the
project-page recipe (`std_scale 0.35`); retrain for the new defaults.

## Pipeline V2.4：原生 NPZ → 训练 → Sim2Sim → C++ 部署包（`./partymimic.sh`）

在方法代码之上的工程流水线。**全程离线，不会连接真机**；控制律、保护机制、遥控器操作（F1+F3 / L1+A / 双击 START / L2+B）均未改。
代码在 `pipeline/pmpipe/`（`oneclick.py` = 一键入口，其余为 `./pm` 的各阶段实现），Sim2Sim 控制链在 `pipeline/sim2sim/`，C++ 部署框架在 `deploy/partymimic_cpp/`。

### 一键使用
```bash
./partymimic.sh kun                         # 正式流程：robust_d_v1、40000 轮；tmux 后台运行（tmux attach -t pm1c-kun）
./partymimic.sh status kun                  # 摘要 + 训练状态
./partymimic.sh inspect <输入>              # 只看会识别到哪些文件，不导入
./partymimic.sh <输入> --iters 6000         # 自定义轮数（→ 实验包，自动用独立 run 名 exp_i6000，不污染正式 run）
./partymimic.sh kun --from sim2sim          # 分阶段：--from/--to/--only/--stages a,b；阶段 = import train select export sim2sim package report
./partymimic.sh kun --init-from checkpoints/g1_mlp.pt   # 模型复用（热启动）：.pt 或 <舞蹈>/<run>@<迭代>（→ 实验包）
./partymimic.sh kun --smoke                 # 冒烟（100 轮，只验流程，实验包）
./partymimic.sh kun --no-validate           # report 阶段不跑统一独立验证；--quality 另出动作质量/四宫格回放报告（默认不做，与 validate 重叠）
./partymimic.sh kun --no-gate               # 跳过短程闸门（闸门失败时默认停训并提示此选项；→ 实验包）
```
输入 = 数据集根目录（`/home/unitree/motion_datasets/video`，`PM_DATASETS` 可改）下的舞蹈名 | Video2Robot 项目目录 | `partymimic/` 目录 | `.npz` 文件。
**断点续训/复用**：每个阶段都是幂等的——重复执行同一命令时，已完成的阶段（导入、训练、评估、硬复评、导出、Sim2Sim）直接复用结果，训练从 `last.pt` 续训；`--iters` 调大即延长训练；`./partymimic.sh stop <名>` 优雅停止。

### 原生 NPZ 输入（Video2Robot `./video2robot.sh <视频>` 的输出）
```
<项目>/partymimic/<n>/<n>.npz            原始 50 Hz 片段          <n>_crop/<n>_crop.npz           裁剪版（./video2robot.sh crop）
<项目>/partymimic/<n>_padded/<n>_padded.npz   前后各 1 s 保持的训练片段   <n>_crop_padded/…               裁剪版 padded
```
- 有裁剪版时自动用裁剪版（`--use raw` 强制原始版）。**不会重复裁剪、重采样、padding**：padded 与原始片段逐位一致（尺寸 T+100、保持帧=首/末帧、保持段速度为零、中段完全相同）才直接采用；缺失或不一致时用流水线自己的 padded 方案重生成；只有 padded 文件时按 1 s 切掉保持段；非 50 Hz 直接拒绝（需回到 Video2Robot 重新导出）。
- 导入 = 字节级复制到 `results/<名>/motions/` + 运动学 QA（`metrics/qa_kinematic.json`，FAIL 阻断训练）；输入未变（sha256）则不重复导入。原始文件不被修改。V2.3 起不再支持旧的 `robot_motion.pkl` 转换入口（它依赖仓库外的转换器）：请用 `./video2robot.sh <视频>` 产生原生 NPZ（50 Hz，已裁首帧毛刺、对齐地面、含 padded）。

### 阶段与对应命令
| 阶段 | 内容 | 对应 `./pm` |
|---|---|---|
| import | 原生 NPZ 识别 + QA | `prepare --source <npz/项目目录> [--use raw\|crop]` |
| train | 默认 `robust_d_v1`；自适应短程闸门（失败即停，见下）→ 全程训练 → 周期评估（tmux：train/eval/tensorboard） | `run --stop-after eval` |
| select | 硬复评（独立种子、超分布工况）+ 平衡优先选模 | `eval --select` |
| export | ONNX + 与 PyTorch 一致性校验 + 部署资产 | `export` |
| sim2sim | 部署链闭环（15 工况 × 24 初态）→ 离线准入 | `sim2sim` |
| package | C++ 部署包（准入 PASS 才出包） | `package` |
| report | 训练分析 + 动作质量/闭环回放报告 | `analyze`、`quality` |

### 统一独立验证（`./pm validate <舞蹈>`，V2.2）
`./pm validate kun`（或 `./partymimic.sh` 的 report 阶段，`--no-validate` 关闭）对最终模型跑一套**独立于准入 Sim2Sim** 的闭环验证（CPU，部署链，18 个条件 × 16 个初态，约 6 分钟），输出 `reports/UNIFIED_EVAL.md` 与 `reports/unified/{unified_eval.json,runs.csv}`：还原度（XY/yaw 锚定 14-link MPJPE 与**单独的**全局轨迹误差）、稳定性（存活/完整播放/倾角）、足底穿透（200 Hz 每子步，最大/p99 + 归因）、足滑（接触点速度）、根漂移、力矩饱和、护栏改写占比。条件/初态/种子与准入集不同（配置 `pipeline/configs/eval/unified_v1.yaml`，含准入没有的质量/力矩上限/地面高度/编码器与 IMU 噪声轴）。**仅报告：不改变 `admission.json`，不是打包闸门**（`--strict` 只改变本命令的返回码）。阈值逐项标注来源：`existing`（仓库已有门槛）/ `proposed`（取自评估器分数标度，不是门槛）/ `report`。

### 自适应短程闸门（V2.2）
在周期评估点（2000、4000…）判定，不再只看 2000 轮时“nominal 全程存活”这一个悬崖：评估器额外记录首次失败时间（`graded` 块，评分不变），闸门依次判：数值非有限或 sim_rew≥1.2 → FAIL；旧判据全部满足 → PASS（好舞蹈与 V2.1 完全一致）；存活比例比预训练基线低 >0.25（崩溃）→ FAIL；否则只要存活比例或存活段跟踪误差有进展（相对基线/上一点）就 CONTINUE 到下一个评估点，连续 2 点无进展或达到上限 `every×(1+⌈舞蹈秒数/20⌉)` 轮仍未过 → FAIL。长舞蹈因此获得更长观察窗（kun 36.9 s：2000 轮 CONTINUE → 4000 轮 PASS；V2.1 时在 2000 轮被误判）。依据：diy / shuo_ai_ni / lztq / ythn / kun 的历史 checkpoint 与 12 个构造的负例，轮流留一验证。`./pm validate <舞蹈>` 给出独立工况下的统一评估（还原度、稳定性、穿透、脚滑、根漂移、力矩饱和）；评估器另报 `foot_pen_env_median_mm` / `foot_pen_frac_gt5mm`。注意 5 mm 穿透门槛在软接触模型下对任何含跳跃的动作都会超标（kun 起跳受力约 2 kN），只宜作固定模型下的相对指标，不作绝对准入门槛。

### 正式包 vs 实验包
`pm package` 按事实判定（不看 run 名）。**正式包** = 同时满足：训练配置为未修改的 `robust_d_v1`、训练轮数 = 配置默认值（40000）、num_envs = 配置值（显存不足被自动降档则不算）、非 smoke、非复用/微调/片段模型、部署配置 `cpp_g1_v3_2`、离线准入 PASS。其余一律**实验包**：文件名带 `_EXPERIMENTAL`，包内含 `EXPERIMENTAL_NOT_A_RELEASE.txt`（列出偏离项，纳入包 ID 封装校验），`ADMISSION`/`PACKAGE_INFO` 记录 `package_grade`。准入未通过不出包（`--allow-unadmitted` 仅供离线检查：名带 `_UNADMITTED`，含 `UNADMITTED_DO_NOT_DEPLOY.txt`，同时为实验包）。**两种包都只是离线结论，上机前不存在“已验证”**。

验证记录（2026-11-30，kun，Video2Robot 原生 NPZ，36.9 s）：导入 → QA WARN（关节速度峰值 1.03× 硬件限速、时长 > 12 s）；默认流程在 2000 轮闸门处按设计停训（该长动作 nominal 尚未存活）；`--no-gate` 完整训练 40000 轮 → 选模 it38000 → Sim2Sim 15 工况 × 24 初态全部通过 → 离线准入 PASS → 实验包 `partymimic_cpp_kun_exp_nogate_it038000_cpp_g1_v3_2_EXPERIMENTAL.zip`（`max_run_s 36.9` 写入该包 `site.conf`，C++ selfcheck 通过）。已知：评估器足底穿透 30 mm 以上（>5 mm 门槛，历史既有问题）；未上机。

### 动作后处理（`--postprocess`，V2.4，可选，默认关闭）
独立模块 `pipeline/pmpipe/postprocess/`，**复用** `refprep`（踝软限位 / 限速 / 地面标定 / 根修正 / 末道抬升）与 `contact_refine`（接触识别、弹道腾空验证、脚滑求解器），唯一新算法是 `smooth`（只修上肢孤立尖峰帧）。只写新文件：`results/<舞蹈>/motions/<舞蹈>_pp<tag>{,_padded}/`（原生 NPZ 全部键 + `postprocess_info`）与 `results/<舞蹈>/postprocess/<tag>/{metrics.json, POSTPROCESS_<tag>.md, postprocess_<tag>.png[, *.mp4]}`；**源 npz 不会被改写**（sha256 前后校验）。

```bash
./pm postprocess kun                              # 默认 profile conservative（读 results/kun/motions/kun/kun.npz）
./pm postprocess /path/native.npz --name kun --profile contact --video    # 任意未 padding 的原生 50 Hz npz；--video 另出 原始|后处理 并排 mp4
./pm postprocess kun --pp-steps ankle,velocity,ground                     # 单独选步骤（固定执行顺序）
./pm run kun --postprocess [PROFILE] | --pp-steps a,b   # 同样给 ./partymimic.sh：先后处理，再在新参考上训练（run 名 exp_pp<tag>，不占正式 run 名）
```
步骤 `smooth,velocity,ankle,contact,slip,root,ground`：`contact`=接触相位识别（支撑/摆动/**腾空**，腾空须质心弹道一致；单独选只做分析 + 标签 sidecar，不动动作）；`slip`=contact_refine 阶段 1+2（脚钉住 + 根 XYZ + ≤6°/10° 腿 IK，须通过其冻结 QA 门才落盘）；`root`=根修正（`--pp-root-mode xy|xyz|repair|pin-ik`，`slip` 同选时被取代）；`ground`=地面标定（只改根 Z）。Profile：`conservative`=velocity+ankle（V1.9 B1 唯一有闭环正信号且无退化的组合，**仅此项标“已验证”**，且仅限参考数据层面）；`ground` / `contact` / `full` 及任何含 `smooth`/`slip`/`root`/`ground` 的 `--pp-steps` 均为 **EXPERIMENTAL**（日志、报告、npz、run 元数据都会标注）。依据（历史结论）：只改根的 xy/xyz 修正使参考自洽但**不能阻止漂移**（闭环漂移 0.37→1.14 m）；`pin-ik` 改腿；contact_refine QA 在 diy 通过、在 ythn/kun 盲测未通过。**用后处理动作训练的 run 一律按实验包分级**（`package.grade_package`），且不声称后处理能提升训练。

硬约束（每次运行都断言，任一失败则不落盘）：帧数 / 50 Hz / 时长 / 键与 dtype / 根朝向不变、关节限位不比源差、舞蹈节奏（关节速度谱互相关滞后 = 0）与接触时序不变（原支撑帧保留率 ≥ 95 %，成对触地/离地边 p95 ≤ 2 帧、最大 ≤ 6 帧）、受保护腾空窗口（弹道验证的 FLIGHT，以及类弹道但拟合残差 > 12 mm 的 *airborne*：不标 FLIGHT 但任何步骤不得改形，如 kun 的两次大跳）顶点/根形状改变 ≤ 20 mm。前后对比表（悬浮/穿透、脚滑、根-足一致性、关节速度峰值/硬件限速、踝余量、关节/根最大改动、接触相位一致率、腾空保留、节奏）见每次生成的 `POSTPROCESS_<tag>.md`。局限：只验证参考数据层面；接触识别是启发式；对比表在同一估计器下评估前后。

#### V2.10 物理可行重构：`rootdyn` / `selfcol` / `balance`（EXPERIMENTAL，默认关闭）
```bash
./pm postprocess diy_full --profile feasible        # rootdyn + velocity + ankle + selfcol(30 mm 自适应) + contact 识别
./pm postprocess diy_full --profile feasible_safe   # 同上，间距 45 mm（高安全候选）
./pm postprocess diy_full --profile feasible_dyn    # feasible + balance（实验）
./pm run diy_full --postprocess feasible            # 先重构再训练（实验 run：exp_ppfeasible，原始参考与正式 run 不受影响）
#   --pp-selfcol-clearance MM（基础间距）  --pp-selfcol-fixed（关闭按接近速度自适应）
```
- **selfcol**（`postprocess/selfcol.py` 检测 + `feasible.py` 重构）：训练/Sim2Sim 同一套 G1 碰撞胶囊，401 对、5 类（臂-臂、腿-腿、手-腿、臂-躯干、腿-躯干），精确有符号距离。在碰撞/近碰撞窗口内对连续帧联合求关节修正：全部监控对的距离铰链 + 关节先验（臂<腰<腿）+ 手/肘在机器人躯干系的位移 + 修正平滑（窗口边界为 0）+ 限位/0.9×限速（不比源差）+ 支撑脚固定 + 质心。根轨迹、帧数、节奏、腾空不变，窗口外逐位不变。
  - **间距**：默认 30 mm（所有类别），按接近速度局部上调至 45 mm；不可达处放宽，但不低于硬下限 10 mm。
  - **数值容差**：每个窗口用精确 FK 复核，目标视为满足的条件为 `间距 ≥ 目标 − 0.5 mm`；未满足则加大过冲重解（≤3 次），仍未满足的帧记为 relaxed 并报告。落盘文件（float32 重算状态）再测，硬不变量 `selfcol_clearance_floor`（≥ 10 mm − 0.5 mm）与 `self_collision_not_worse` 任一失败则不落盘。实测落盘最小间距 30.2–31.4 mm（目标 30 mm）、45.1–45.7 mm（目标 45 mm）。
- **rootdyn**（`postprocess/rootdyn.py`）：首/末帧及孤立姿态毛刺 → 保持/插值；短根部瞬移 → 插值；首尾跟踪失败段（密集瞬移/异常根高，且触及片段边界）→ **裁剪**（唯一改变帧数的操作，报告原始帧范围）。shuo_ai_ni_full：帧 0–2 初始化毛刺（初始倾角 0.77 rad），帧 ~7801 起跟踪丢失（根高至 6 m）→ 保留 [0, 7801)；diy_full：帧 0–1 关节跳变。其余舞蹈无动作。
- **balance**（实验，仅 `feasible_dyn`）：cart-table ZMP 落在支撑足凸包外的窗口，用根水平平移 + 腿 IK 拉回（忽略角动量，根高/朝向不变，腾空帧近刚性）。参考层 CoP 出支撑 >3 cm 帧比例：kun 0.64→0.51，TYT 0.87→0.65，WBST 0.63→0.38；代价为更大偏差（14-link 5.5–8.6 mm）。**无闭环与训练验证。**
- 离线证据（`research/v210/`，不入库）：参考层 5 支舞自碰撞帧 13.6–34.2 % → 0 %；**闭环第二轮（V2.11 收尾时补齐，5 支舞 × 3 profile × 专属 / 通才策略，14 工况 × 8 rep × 2 次）**：DIY 专属策略闭环自碰撞 0.184 → **0.027**（30 mm 自适应；对原始参考 MPJPE +0.9 mm）→ 0.015（45 mm），Sim2Sim diy_full 0.193 → 0.025，存活均 1.00；KUN / TYT 存活不变（0.597 / 0.529），自碰撞约减半；**WBST 上 30 mm 自适应使鲁棒存活 1.00 → 0.85、MPJPE +12 mm，45 mm（`feasible_safe`）使存活 1.00 → 0.125——快速摆臂的舞蹈不要用 `feasible_safe`**；`balance`（`feasible_dyn`）在所有舞蹈上无闭环收益（TYT 通才到达 0.503 → 0.432），不推荐。TYT 6000 轮训练对比（n=1）：存活无收益，自碰撞减半，足底穿透 +6 mm。V2.4 conservative 对自碰撞无作用。**训练收益未证实**，用其训练的 run 一律按实验包分级；未进入默认流水线。

#### V2.11 动力学可行动作重构：`dynfeas`（EXPERIMENTAL，默认关闭）
```bash
./pm postprocess tyt --profile dynfeas --pp-dyn-yaw 4 --pp-dyn-swing 0.3 --pp-dyn-tilt 25   # 腾空 / 大倾角窗口改为不腾空（见下）
./pm postprocess kun_v2 --profile dynfeas                                                   # 默认参数（ground，倾角 ≤30°，摆动腿 50 %，不限偏航）
./pm postprocess tyt --profile dynfeas_jump --pp-dyn-vz 1.0                                 # 弹道小跳 + 提前落地（lowjump）
./pm run kun_v2 --postprocess dynfeas                                                        # 先重构再训练（实验 run：exp_ppdynfeas）
```
- **问题定位**（V2.7–V2.10 继承，未重复实验）：KUN 第二跳 [972,1001) 与 TYT 旋风脚 [107,141) 的腾空都不是弹道（TYT 滞空 0.98 s 而 CoM 只升 0.3 m、骨盆倾角 89°；KUN 起跳 CoM 仅 1.4 m/s 却滞空 0.6 s），跟踪策略尽力起跳后提前落地，被训练的绝对根高终止（|z_ref−z|>0.25 m）在腾空中段切断（KUN 帧 979、TYT 帧 120，均 z_track）。V2.8 R 的"保持时长 / 升高"重构把起跳速度抬到 2.4–3.0 m/s，更难。
- **`dynfeas` 反向而为：有意牺牲还原度**，在腾空窗口（双脚离地 >3 cm 且骨盆升高 ≥5 cm）和大倾角窗口（> 上限）内重写参考，**帧数 / 50 Hz / 其它帧逐位不变**：
  - `ground`（默认）：不腾空——骨盆高度 ≤ 支撑线，起跳前支撑脚钉在起跳点随偏航原地碾转，摆动腿按 `--pp-dyn-swing` 向其支撑姿态收缩，落地后才释放支撑脚；倾角上限 `--pp-dyn-tilt`（根转向竖直，腿跟随）；可选 `--pp-dyn-yaw` 偏航角速度上限（整段后续轨迹绕窗口支点旋转，朝向自洽）。
  - `lowjump`：按 `--pp-dyn-vz`（CoM 起跳竖直速度上限）的弹道小跳，提前落到原触地高度，保持到原落地帧后接原落地缓冲。
  - 每窗口 L-BFGS（float64 可微 G1）：支撑脚钉住、摆动腿目标、骨盆高度 / 倾角目标、根 XY 先验、平滑、关节限位 / 0.9× 限速（不比源差）、足底不穿地、自碰撞（硬下限 10 mm；同选 `selfcol` 时用其 30 mm 自适应目标）；窗口边界修正为 0。硬不变量：`dynfeas_tilt_cap`、`dynfeas_no_jump_left`（ground：输出中不得残留 ≥12 帧的腾空段）；`root_orientation_unchanged` / `contact_timing_unchanged` / `flight_airborne_preserved` 对本步骤为信息项（不再阻断）。
- **闭环筛选（已有策略、失败片段、配对同种子；`research/v211/`，不入库）**：KUN 片段 [900,1100)——原参考下 6k 轮专属策略与通才策略存活 0.00（到达 0.395 = 帧 979）；ground 参考下专属策略 **1.00（鲁棒 0.96）**、通才 **1.00**；lowjump vz1.0 1.00 / 1.00，vz1.3 0.00 / 0.06。TYT 片段 [50,180)——原参考 0.00 / 0.00；ground（yaw 4、swing 0.3、tilt 25）通才 **0.94（鲁棒 0.60）**，但原参考训练的 6k 轮专属策略仍 0.06（它已学会"尽力跳"，不会改跟低跳参考）；lowjump 全部 0.00。据此启动配对对照训练（robust_d_v1、seed 0、6000 轮、`--no-gate`，tmux 队列，n=1）：**TYT 与 KUN 的 dynfeas 臂从第 1000 轮起 nominal / 鲁棒存活均为 1.00**，而所有原始参考对照臂到 6000 轮仍为 0.00（到达 0.529 / 0.597，即继承的失败帧）；对修改后参考的全段 MPJPE 40.8 mm（TYT，yaw 6）/ 45.2 mm（KUN），与原参考策略阵亡前的存活段误差（41.7 / 50.2 mm）相当；足底穿透高 3–5 mm，力矩饱和 0。**代价是明确的**：dynfeas 训练的策略不再能跟原始参考（TYT 到达 0.511）——舞蹈从此是"落地版"，原重定向的旋风脚 / 抱膝跳本身对 G1 仍不可达。用其训练的 run 一律按实验包分级；未进入默认流水线。

#### V2.11 关节映射异常检测与修复：`mapcheck`（EXPERIMENTAL，默认关闭）
```bash
./pm postprocess kun_v2 --profile refined            # feasible + mapcheck（自碰撞 30 mm 自适应 + 关节映射修复）
./pm postprocess kun_v2 --profile refined_dyn        # dynfeas（ground）+ mapcheck
./pm postprocess tyt --pp-steps mapcheck --pp-map-detect-only   # 只检测 / 报告，不改动作
./pm run kun_v2 --postprocess refined_dyn             # 先修映射与腾空再训练（实验 run）
```
- **检测（无人工标注）**。模型内检查（所有片段）：肘反折（G1 肘零位为前臂朝前，>95° 即前臂指向后下方）、手臂关节贴限位（≤2° 且 ≥3 帧）、单帧跳变（>45°）。源一致性检查（npz 的 `source` 同目录有 `smplx_track_1.npz` 且 `PM_SMPLX_MODELS` 下有 SMPL-X 身体模型时）：用 SMPL-X 前向运动学把真人关节放进机器人骨盆系（按肩宽缩放，时间偏移按起跳/下蹲的踝高相关自动对齐，只允许"裁掉开头"的偏移），与机器人 FK 比较——左右手跟随关系（左右映射错误）、肢体方向一致性（前后坐标失真 / 足尖朝后）、上臂/前臂方向余弦 <0.6 或手位超距 >25 cm 的窗口。
- **修复**：手臂窗口做两点 IK（肩 pitch/roll/yaw + 肘 + 腕，朝真人的缩放肘/腕位置，加上臂/前臂方向项；窗口边界修正为 0；限位 / 平滑 / 自碰撞下限保持）；肘反折平滑压缩到 ≤90°；左右互换为结构性修复（交换左右臂关节列）；前后失真只报告。窗口外逐位不变。**所有 profile 的报告新增"综合复检"表**：自碰撞、关节映射、关节限位、速度/加加速度、单帧跳变、脚滑、悬浮/穿透、重心失衡（ZMP）、根节点异常、非物理腾空、落地冲击（触地时 CoM 竖直速度）、奇异构型（支撑膝伸直）各类缺陷前 → 后。
- 实测（`research/v211/`，不入库）：KUN 第二版裁剪——重定向与真人整体一致（手腕位置相关 0.95–0.99，无左右/前后错误），肘反折 6 帧、右肩 roll 贴限位 62 帧、上臂方向不一致 51 帧 → 修复后反折 0、上臂不一致 9 帧、窗口 11 → 1；TYT / tym_1 干净（无需修复）；shuo_ai_ni_full 前 156 s 上臂方向不一致约 20 % 帧、肩贴限位 656 帧（该片段的重定向手臂质量最差）。**对闭环的作用未单独验证**（KUN/TYT 的存活收益来自 dynfeas）。

#### V2.11 无人值守阶梯训练与研究结论（`research/v211/`，不入库）
- **阶梯**：`robust_d_v1`、seed 0、`--no-gate`，2000→6000→20000→40000，按学习趋势自适应续训（到达 +0.02 / 存活段 MPJPE −3 % / 平衡 +2 / 鲁棒 +0.05 任一即继续；40000 或 ≥20000 连续两点无进展即停），tmux 队列、可断点恢复、每臂最多重试一次；通过后自动 选模→ONNX→Sim2Sim→登记→打包。n=1 种子/臂；用后处理参考的 run 一律 EXPERIMENTAL。
- **结果**（各臂在自己的训练参考上评估，14 工况 × 8 rep）：

| 舞蹈 | 参考 | 存活 nominal/robust（it1000 起） | 全段 MPJPE | 终止轮次 / 准入 | 库条目（舞蹈键） |
|---|---|---|---|---|---|
| TYT | dynfeas（yaw 6） | **1.00 / 1.00**（原参考两臂到 6000 仍 0.00，到达 0.529） | 40.8 → **36.2 mm** | 40000 收敛 / PASS | `tyt_exp_ppdynfeas-y6`（R1+X，it30000） |
| tym_1 | feasible | **1.00 / 1.00** | **20.5 mm** | 40000 收敛 / PASS | `tym_1_exp_ppfeasible`（R1+B，it30000） |
| KUN crop | dynfeas | **1.00 / 1.00**（原参考对照到 6000 仍 0.00，到达 0.597） | 45.2 → 44.5 mm | 20000 收敛 / PASS | `kun_v2_exp_ppdynfeas`（L2+A，it20000） |
| KUN crop | refined_dyn（+mapcheck） | **1.00 / 1.00** | 45.0 → 44.6 mm | 20000 收敛 / PASS | `kun_v2_exp_pprefined_dyn`（R1+Y，it20000） |
| shuo_ai_ni_full | feasible（rootdyn 裁到 156 s） | **1.00 / 1.00** | 55.4 → **50.2 mm** | 40000 收敛 / PASS（Sim2Sim 15 工况全部 1.00） | `shuo_ai_ni_full_exp_ppfeasible`（L2+X，it40000） |

- **最新 AV 部署包**：`results/_v211/deliver/partymimic_multi_v211_av.zip`（**10 支**：原 5 支 + tym_1 / TYT / KUN×2 / shuo_ai_ni_full；360.6 MB；EXPERIMENTAL；开发机 x86 check + selfcheck PASS（49/0/0），zip 校验 PASS；sha256 `b90923262f08c9926a5c9ed0f277e114fdbecb5ed673c1801532ee20688df507`，同名 `.sha256` / `.admission.json` / `.info.md` / `.size.md` 在旁），只允许进入有保护的真机试验，尚无真机结论。单舞蹈包在各自 `results/<舞蹈>/runs/<run>/deploy/`。五个新模型均已登记到舞蹈库（`./partymimic.sh list`，共 10 条）。
- **代价与边界**：dynfeas 包播放的是"落地版"舞蹈——TYT 包在自己的参考上 4 工况全部成功（CPU 部署链 MPJPE 38–39 mm、足底穿透 11–14 mm），在原始旋风脚参考上到达 0.553 即停；原重定向的旋风脚 / 抱膝跳对 G1 仍不可达。mapcheck 对 KUN 的存活与 MPJPE 无可测差异（参考层修复：反折 6→0、上臂不一致 51→9 帧）。
- **是否默认启用精修（结论）**：**不进入默认流水线**。理由：(1) 自碰撞重构有闭环正收益但仅限本来就能跳完的舞蹈（DIY），且 45 mm 变体在 WBST 上有害；(2) dynfeas 以牺牲还原度为代价换取完整执行，只在"稳定完整执行优先"的场景按舞蹈显式启用；(3) balance 无闭环收益，mapcheck 只有参考层证据。默认配方与部署模板保持不变，以上全部为 opt-in EXPERIMENTAL。

#### V2.12 接触一致性重定向与策略质量（2026-12-05 无人值守队列完成；`research/v212/REPORT.md`，不入库）
- **根因**：SMPL-X 世界根漂移（tym_1 `trans` 8.7 s 内移动 5.68 m）而人的踝关节始终在骨盆 ±0.13 m 包络内——人是**原地**跳舞，"平移"是根估计滑移；参考脚以骨盆速度滑步、鞋底离地 6 mm，真机因此原地跳且鞋底倾斜悬空。观测侧：actor 没有自身位置/速度，世界位置奖励不可实现；纯运动学里程计漂移 0.1–0.8 m/8 s（`research/v212/root_obs/`），不能作策略观测 → 先修数据，不改架构。
- **`contactret`（后处理步骤 / profile，`--pp-cr-mode feet|reference`）**：按视频 SMPL-X 轨迹自动识别每脚 FLAT / TOE / SWING / FLIGHT；支撑脚在触地目标处钉住（人踝按腿长比缩放，裁剪到 0.26 m 可达范围），FLAT 全鞋底贴地，TOE 以脚尖为轴（允许旋转），摆动脚跟随人脚路径并在最后 5 帧硬对准触地点；每个支撑相一个窗口做腿 12 关节 + 骨盆高度 + 倾角（≤5.7°）的 L-BFGS（限位、0.9× 速度、平滑、地面、12 mm 自碰撞），腾空窗口不动；骨盆取人脚质心（去掉滑移），偏航保留。效果（参考级）：支撑滑步 0.66→0.06（tym_1）、0.19→0.05（ssb）、0.49→0.15（kun_v2）、0.84→0.39 m/s（tyt 绕轴）；鞋底贴地 32→99 %、55→83 %、26→89 %、18→96 %；tyt 自碰撞 −31→+32 mm。旧策略零样本在新参考上 tym_1 / ssb 仍 1.00/1.00。
- **TYT**：contactret → 帧 60–150 ×1.5 局部拉伸 → dynfeas ground yaw 3 / swing 0.3 / tilt 20（输出复验）：ω_z 7.92→3.51 rad/s，|L_z| 15.8→7.0，dL_z/dt p95 137→32 N·m（−77 %），腿速 16.1→10.8 rad/s，双脚离地 8→0 帧，支撑外 CoP p50 0.50→0.26 m。
- **奖励消融（独立，robust_d_v1 对照逐位不变）**：`w_target_lead` / `w_target_lead_rate`、`w_action_rate` −0.3 / −1.0、`w_wrist_ori` + `w_wrist_joint`；配置 `v12_lead` / `v12_rate` / `v12_rate_hi` / `v12_wrist`。
- **V2.12 指标（仅诊断 / 选模，不新增安全门）**：`pmpipe.metrics12` 全局根路径比、鞋底贴地 / 悬空 / 支撑 P/R、摆动离地、支撑滑移、q_cmd 高频振荡、目标超前量；接入统一验证的 "V2.12 诊断" 段与 `python -m pmpipe.metrics12 --trace <真机 run>`。
- **筛选 → 40000 队列（无人值守、可断点续跑）**：`research/v212/train/`（tmux `pm_v212_gpuwait` 等待 GPU 恢复后自动运行）：8 个臂先各 2000 轮 + CPU 统一验证，按显式规则（nominal ≥ 0.90 且不低于对照 −0.10，robust 不低于对照 −0.05）决定是否进入 6000 / 20000 / 40000，收敛臂 select → export → Sim2Sim → register → 打包。**队列已于 2026-12-05 08:40 跑完**（`queue.log` 末尾 `ladder pass 1 rc=0` / `pack rc=0` / `V2.12 queue done`；服务随后 `inactive`，此后 GPU 空闲、无周末新训练）：13 个臂中 8 个 CONVERGED 且准入 PASS（TYT contactret 40000 / TYT C3 40000 + 两个种子 / TYT 拉伸 40000 / kun_v2 contactret 20000 / shuo sw4 40000 / diy_repair 40000），5 个 STOPPED（tym_1 contactret、ssb contactret、lead / rate / wrist 消融）；全部 Sim2Sim 24 初态 × 15 工况 mean/worst 1.00。

**V2.12 周末无人值守研究（2026-12-04 晚起；`research/v212/REPORT.md` §8、`STATE.md`）**
- **关节映射链全链审计：无映射错误**（URDF == mjlab MJCF == GMR xml 轴/零位；SDK 枚举 == npz == policy_params；C++ 直读 SDK 索引；真机腕通道与自身参考相关性最高）。修复两处后处理缺陷：mapcheck 手臂 IK 包络改为同时受**源模型（GMR）范围**约束（此前用 URDF 范围把 KUN 右肩 pitch 绕到 +152°，源最大 +66°）；肘反折修复阈值 88°→80°。`tools/check_joint_mapping.py` 的轴测试改为"子连杆旋转 + 杠杆臂位移"（原测试比较子连杆原点，恒为 0，是空测试）。
- **shuo_ai_ni_full 5 s 失稳根因**：参考腰部 roll 以 3–4 Hz / 6.7 rad/s 扭摆 + 右肩 23 rad/s 甩臂 → 腰跟踪滞后 → 倾斜 → 晃动（非手臂/映射）。新增 `--pp-smooth-waist SIGMA`（腰/肩参考低通，σ=4：6.7→3.2 rad/s，RMS 0.03 rad）。
- **diy_full 全片修复**：101 事件/1342 帧；mapcheck 新增 `wide_detect` 预设（逐手可达 0.15 m、胶囊 <10 mm）与**合法编舞交叉免碰撞**（人手也交叉的帧不分离），修复后 IK 再钳制；修复链（wide → contactret → 32 个快窗口 ×1.5 拉伸）作为独立舞蹈 `diy_repair`（QA FAIL，实验臂 `--allow-qa-fail`）。
- **TYT**：contactret 把跳变成单腿蹲；低跳候选落地倾斜 17°不可训；**C3**（contactret + 帧 60–150 ×1.5 + dynfeas ground yaw 2.5，无腾空，ω_z 3.04）作为独立舞蹈 `tyt_c3`，2000/6000 轮筛选通过（部署的 y6 策略在 C3 上摔倒而新臂存活）。
- **指标公平性**：对照策略零样本跑在新参考上再比较（`research/v212/metrics/control_on_ref.py`）；根路径改为 |log 比| + 净位移方向余弦（原路径长度比无法区分"过冲"与"跟随更短的原地参考"）。首轮"mpjpe 回退"为跨参考伪影。
- **筛选结论**：tym_1 / kun_v2 / TYT 接触重定向臂均 CONTINUE；40000 轮 + 多种子（`seed1`/`seed2` 配置）仅对 6000 轮确认的臂执行；部署的 kun_v2_exp_ppdynfeas 基线冻结（library `frozen`），始终在包内。
- **最终结果（报告 §9）**：C3 三个种子在 40000 轮全部 1.0/1.0，MPJPE 36.09 / 36.05 / 36.19 mm（跨种子极差 0.14 mm，属"同性能复现"，不是物理鲁棒性证据）；`diy_repair` 157 s 全片 1.0 存活、还原度 41.3 → 47.9；`shuo sw4` 把 5 s 扭摆显著削弱（腰部参考 6.7→3.2 rad/s，肩 23→9.8 rad/s）；`tyt_crs` / `tyt_c3` 还原度 66 % 对 y6 的 55.7 %。**MPJPE 各自在自己参考上计算（crs / c3 拉伸 ×1.5 到 5.4 s），跨参考不可排名**，比较用同参考对照（部署的 y6 在 C3 上 8/8 摔倒、在 crs 上 5/8）。
- **周一实机对比包 `partymimic_multi_v212b_av`（16 支）**：`results/_v211/deliver/partymimic_multi_v212b_av.zip`，568.57 MB，sha256 `1344f4fe89eb2b3df8af08633aae9b58bb8f500a59cc4813fdc3f2e7ec841f66`，EXPERIMENTAL，模板仍是 V2.11b（`da00ec9`），开发机 check 73/0/0 + selfcheck PASS、清单完整性 OK、ONNX 回环 ≤ 6.6e-3。10 支 V2.11b 成员按键不变，新增：`tyt_exp_ppcontactret`（R2+A）、`tyt_c3_exp_c3_y25`（R2+X）、`tyt_crs_exp_crstretch_y3`（**L1+UP**，新键位，先 `./start.sh --keytest`）、`kun_v2_exp_ppcontactret`（L2+Y）、`shuo_ai_ni_full_exp_ppcontactret-sw4`（R2+B）、`diy_repair_exp_repair`（R2+Y）。先前 13 支的 `partymimic_multi_v212_av` 因成员解析缺陷漏掉 5 个已准入臂（含 TYT contactret），已归档到 `results/_v211/deliver/archive/v212a_superseded/`，不要使用。多子种臂只作复现证据、不入包（`MAX_DANCES=16`）。

#### V2.11 实机问题闭环（2026-12-04 首次真机验证 9 组运行；`research/v211/real/`，不入库）
- **关节映射：无错误**。`tools/check_joint_mapping.py`（+ `pipeline/tests/test_joint_mapping.py`）逐通道核对：npz 关节顺序 == 训练 MJCF == URDF == `policy_params`；URDF FK 与 MJCF FK 在全部 29 通道上一致（零位 < 2 mm，+0.3 rad 位移差 < 2 mm）；限位 URDF == MJCF == 硬件 yaml == `policy_params`；`motion.bin` 的 jp / 根位置 / 根姿态 == padded npz（fp16）；观测布局 1442。真机 9 组运行的前导段中 29 个通道全部朝参考方向运动。"手臂 90° 弯曲"是重定向约定（G1 肘零位 = 前臂水平，人肘屈曲 70–75° 映射到肘 0.2–0.5 rad，肩 roll 外展 30–52°），KUN / KUN v2 / DIY 的手臂对参考误差仅 0.06 / 0.07 / 0.11 rad；TYT、shuo_ai_ni_full 的手腕偏 0.6–1.0 rad 是策略自身输出（训练奖励几乎不约束腕部姿态），不是控制映射错误。
- **真实部署缺陷（已修复）**：`pipeline/sim2sim/g1_robot.py` 的髋 Roll 为 88 N·m / 32 rad/s（髋 pitch 的值），而 URDF / 硬件 yaml / 训练常量为 **139 N·m / 20 rad/s**，腰 roll/pitch 没有速度限位——C++ 因此把髋 Roll 力矩压低 36 %（每次真机故障时髋 Roll 力矩比 0.88–1.01 已饱和），却允许 60 % 超额速度。已对齐 URDF；10 个库模型的 `policy_params.txt` 用 `tools/patch_params_limits.py` 重写（与重新导出的文件逐字节一致，ONNX / motion.bin 不变）；Sim2Sim 用新限位重新准入：`research/v211/real/readmit/SUMMARY.md`。
- **安全门**（`deploy/partymimic_cpp`，site.conf 键，默认即新行为，旧行为可选）：NO_RESPONSE 改为动态、参考感知——只有当 |q−q_cmd| 超阈值 **且** 关节未朝指令运动 **且** 指令本身不在快速过渡 **且** 参考不在快速过渡 **且** |q−ref| 也超阈值（0.6 rad）时才计数；保留 |q−q_cmd| > 2.5 rad / 8 tick 的绝对保护；新增参考误差回退 TRACKING_LOST（腿/腰单关节 |q−ref| > 1.2 rad 或 29 关节 RMS > 0.6 rad 持续 8 tick）。原因：旧规则 1.5 rad 落在策略的正常"超前目标"带内（ssb 完整运行中 |q−q_cmd| 达 1.80 rad；TYT 两次运行在 2.2 rad 处的关节离参考只有 0.05–0.19 rad）。UNSTABLE 的 ABS_RATE 改为相对参考倾斜速率（参考自身旋转时不触发；绝对倾斜 > 0.4 rad 且速率 > 3 rad/s 的保护保留）；腰 roll/pitch 的硬限位过冲容差 0.12 rad（硬件限位本身不变）。离线回放 7 个真机故障：KUN 提前 0.8 s 以 TRACKING_LOST 退出（膝离开舞蹈），TYT ×2 以 TRACKING_LOST 退出（RMS 0.72），kun_v2 / diy_full 的 NO_RESPONSE 在新规则下不触发（关节离参考 ≤ 0.51 / 0.38），diy_full 的 ABS_RATE 仍触发（机器人自身快速躯干运动、参考静止）。
- **TYT 动力学**：机器人**达到了**旋转（gyro_z 8.4–9.2 rad/s，参考 7.9），失效在跟踪——策略在支撑腿上发出超前目标（左髋 pitch 0.18 s 内 −0.95 → +2.06 rad），支撑脚枢转丢失；dynfeas 的 yaw 上限此前并未约束输出（cap 6 → 7.9 rad/s，已修复为输出复验），只有**时间拉伸**（帧 60–150 × 1.5）能降低需求（dL_z/dt −27 %）；下一步需要在该参考上训练新臂（未启动）。
- **根部运动**：根 X/Y/yaw 从数据集 npz 到 `motion.bin` 逐位保留；`ref_root` 在观测中，但导出的策略只用未来根位移（p[1:]−p[0]），actor 没有自身位置 → **全局平移不可观测、不可控**（偏航可观测、弱奖励）。实测 tym_1 偏航 −60°（参考 −50°，转得更多）但 XY 路径 0.107 m vs 5.14 m，ssb 0.151 vs 1.55 m："转身不足"实为平移缺失。根因在数据：参考根部轨迹与自身腿不一致（tym_1 脚"着地"仅 8–9 % 帧、脚速 = 骨盆速 0.65 m/s = 滑步，鞋底从不触地 +6 mm），真实摩擦下脚一着地就不平移；统一验证早已报告（tym_1 全局 1251 mm / 末端漂移 2.95 m）但准入不看它。正确修复 = 接触一致的重定向（支撑期锁脚、脚跟着人脚缩放轨迹、鞋底贴地）+ 重训，部署端无法单独修复。
- **package_id 不一致**：`package_id = sha256(exe : config.yaml)`；service.log 显示 09:43 以 f4c438… 启动、09:46 "config.yaml changed on disk"、09:59 F1+F3 被拒（VERSION MISMATCH）、10:01 重启后为 19a80a…（同一可执行文件）→ 机器人在 build 之后编辑过 config.yaml（zip 内的 config 与两者都不同），保护按设计生效；9 组运行来自一个 config 与 zip 不同的安装。
- **build.sh / start.sh 精简**：成功时只显示 工具链 / 编译 / 库摘要 / 自检汇总（每条 WARN/FAIL/CRITICAL 永远显示），完整输出 `--verbose` 或 `PM_BUILD_VERBOSE=1`；start.sh 只显示服务启动、PID、固定按键，舞蹈表用 `./start.sh --list`。自检逻辑与退出码不变。
- **新部署包**：`results/_v211/deliver/partymimic_multi_v211b_av.zip`（10 支，360.66 MB，EXPERIMENTAL，sha256 `d9943759bcf05b071975d2eb52e5c9fab20aab8bf83f56a32989e80eb8f988ec`；模板 = da00ec9：新安全门 + 精简脚本；`policy_params` 为 URDF 对齐后的限位；开发机 check + selfcheck 49/0/0 PASS；Sim2Sim 用新限位 10/10 重新准入）。安装到全新目录后 `./build.sh`，**启动服务后不要再编辑 config.yaml**（package_id 随之改变 → VERSION MISMATCH 拒绝直到重启）。待实机验证项见 `research/v211/real/REPORT.md` §8。

## Pipeline 细节（`./pm`，V2.0 起）

### 命令
| 阶段 | 命令 |
|---|---|
| 数据 | `prepare <舞蹈> --source <Video2Robot 项目目录 \| .npz>`（原生 NPZ 导入 + QA；**V2.3 起不再支持 robot_motion.pkl**）、`preview`、`scan`（多舞蹈难度/缺陷扫描）、`refprep`（踝 roll 软限位 / 限速 / 地面标定 / 根-足一致，只写新文件）、`contact-refine` / `contact-qa`（接触修正与数据 QA 门）、`postprocess`（V2.4 可选动作后处理，默认关闭，见下） |
| 训练 | `train` / `resume` / `stop` / `status`（tmux + 自动续训监督器 + 评估守护 + TensorBoard）、`finetune` / `ftstatus`（基于已训练 run 的 resume 式微调） |
| 评估/导出 | `eval [--select]`、`export`、`sim2sim`（失败则不准入）、`quality` / `replay`（动作质量、闭环回放、四宫格视频）、`snapshot`（复现快照，`--verify` 校验） |
| 部署 | `register`（已准入模型 → 舞蹈库）、`pack`（舞蹈库 → 多舞蹈部署包，`bundle` 为别名）、`package`（= register + 单舞蹈 bundle；准入 PASS 才出包；部署配置 `cpp_g1_v4`）、`analyze --logs <真机日志>` |
| A 线（片段包） | `python -m pmpipe.clippack --dance D --parent <run> --tag T --start S --end E`：从已准入模型 + 舞蹈参考生成连续片段部署包；`python -m pmpipe.clip` 单独构造片段；`pmpipe/clipsim.py` 做带完整指标的 Sim2Sim；V2.14：同时裁出该片段的**音频**（`--audio-src` 可指定来源，`--no-audio` 关闭），随包进 `audio/` |

同一舞蹈可有多个 run：加 `--run-id <名>`。产物按舞蹈隔离在 `results/<舞蹈>/`（可用环境变量 `PM_RESULTS` 指向别处，例如仓库外的归档目录）。

### 配置（版本化，训练/部署/评估解耦）
`pipeline/configs/train/`（`robust_d_v1` 默认；`robust_d_v19` 为逐字副本）、`deploy/`（`cpp_g1_v4` = V2.3 固定模板，唯一）、`eval/`（`balance_first_v1`）、`hardware/`（G1 29-DoF Rev 1.0 关节限位）。优化时**复制成新文件**，不要原地修改；每个 run 冻结配置副本与 sha256。训练起点为官方预训练 `checkpoints/g1_mlp.pt` 经 `tools/p4_ckpt_surgery.py` 加宽后微调。`src/partymimic/v19.py` 的 `--v19_*` 训练约束默认全部关闭（=V1.8 逐位不变）。

### 评估筛选与准入
训练中评估守护按固定工况网格评估；训练后对候选做硬复评（不同种子、24 次重复、超分布工况）。规则：nominal 100% 存活且鲁棒存活 ≥ 0.90 才合格；平衡分在最优 2 分内视为同档，同档取还原度最高（`pmpipe/selection.py`，评估守护、硬复评、报告共用）。
Sim2Sim（主 .venv，仓库自带 `assets/g1/g1_mode_13_15.xml` 与 `pipeline/sim2sim/g1_robot.py`）= C++ guard 等价控制链 + 200 Hz PD + MuJoCo，每工况 24 个初态（10 个真机 WalkRun 站姿 `pipeline/ref_data/walkrun_real_runs` + 14 个插值采样，CLI `--n` 为采样数），15 种工况（延迟/摩擦/KP/推力/噪声）。`pm/admission.json` 中 `real_robot_admission` 仅当 评估合格 ∧ ONNX 一致 ∧ Sim2Sim 通过 才为 `PASS`；**PASS 只表示离线门槛通过，不是真机结论。** 仅供离线检查可用 `--allow-unadmitted`（包名带 `_UNADMITTED`）。

### 舞蹈库与打包（V2.6）
- **舞蹈库** `library/`（git 忽略，`PM_LIBRARY` 可改位置）：训练通过离线准入后，`./partymimic.sh <输入>` 在 Sim2Sim 之后自动登记最终模型（`policy.onnx / policy_params.txt / motion.bin / meta.json`，自包含，带 sha256），训练与打包解耦；清理 `results/` 不影响已登记的资产。`./partymimic.sh list [--json]` 列出名称、来源 run、迭代、时长、等级（FORMAL / EXPERIMENTAL）、准入与 Sim2Sim 结果、体积。
- **打包**：`./partymimic.sh pack`（终端里选编号）或 `./partymimic.sh pack --dances a,b,c [--chords a:L1+B,b:R1+X] [--disable x,y] [--music a=song.pcm --music-offset a=0.2 --music-volume a=80] [--out DIR] [--pkg-name N]`，1..16 支。组合键按给定顺序自动分配：`L1+A, L1+B, L1+X, L1+Y, R1+A, R1+B, R1+X, R1+Y, L2+A, L2+X, L2+Y, R2+A/B/X/Y`，之后是 `L1/R1/L2/R2 + 上/下/左/右`；**永不分配 `L2+B`**（紧急阻尼）。生成 `config.yaml`（以 `deploy/partymimic_cpp/config.yaml` 为唯一模板，只替换 framework / package / dances）、写内部模型清单 `assets/manifest.sha256`、校验机器人级参数一致性、跑开发机检查，输出 zip + sha256 + 体积表；准入记录和等级说明另存为 zip 旁边的 `<包>.admission.json` / `<包>.info.md`（包内不放）。所有舞蹈默认 `enabled: true`（实验模型也一样，仅作标记）；`--disable` 或改 `config.yaml` 的 `enabled:` 一行即可关掉某支舞。包等级：只要有一个**已启用**成员是实验模型，整包就是 EXPERIMENTAL；具体成员和原因写入 zip 旁的 `<包>.admission.json`，包内各舞蹈保留 `experimental: true` 标记。`bundle` 是 `pack --dances` 的别名。
- **固定 C++ 模板** `deploy/partymimic_cpp`：所有包的源码/脚本相同；**一个配置** `config.yaml`（框架里也只有这一个，打包时只替换 `framework / package / dances`）管 `keys.prepare`、顶层 `audio`（灯光）、各舞蹈（`name / trigger / run_s / audio`，需要时 `enabled: false` / `experimental: true`）、测试模式和运行参数（含日志轮转 `log_keep_runs` 默认 20 / `log_max_mb` 默认 2048）。模型三件套默认在 `assets/<名>/`，完整性由程序内部清单 `assets/manifest.sha256` 校验（打包时生成，用户不用维护；清单里没有的新舞蹈第一次启动时自动登记，已登记文件被改动则拒绝启动）。新增舞蹈 = 拷贝 `assets/<名>/`（+ `audio/<名>.pcm`）+ 加一段 YAML，**不重新编译**；C++ 里没有任何舞蹈与按键的对应关系。长舞蹈按动作窗口自动写 `runtime.max_run_s`；V2.9 不再有固定 60 s 截断，C++ 在接管前校验有限、正数且整数可表示的动作/控制时间轴，runner 与音频超时均随所选动作配置缩放。
- **包里只有运行必需文件**：源码 + `CMakeLists.txt` + `build.sh`（机载编译）、**唯一运维入口 `start.sh`**、`config.yaml`、`assets/`（含 `manifest.sha256`）、`audio/`、ONNX Runtime（含许可证）。没有教程、测试代码、研究报告、准入记录和其它脚本；操作说明只在本 README。

### 真机验证（ARM64）
PC 为 x86，**没有 aarch64 交叉编译器**：部署包由机载电脑原生编译（`./build.sh`，离线）；PC 上只做过 x86 回环（loopback）验证。
```bash
# ---- PC：看包 → 拷贝（IP / 用户名按实际）
./partymimic.sh pack-info <包>.zip            # 等级、舞蹈、组合键、sha256 一致性、体积表
scp <包>.zip <包>.zip.sha256 unitree@192.168.123.164:~/
# ---- 机载：校验 → 全新目录解压 → 编译（g++>=7, cmake>=3.16, Eigen3, Unitree SDK2 + CycloneDDS 在 /usr/local；ONNX Runtime 优先系统自带，否则用包内 aarch64 版）
ssh unitree@192.168.123.164
sha256sum -c <包>.zip.sha256 && rm -rf ~/pm_new && mkdir ~/pm_new && unzip -q <包>.zip -d ~/pm_new && cd ~/pm_new/partymimic_cpp
./build.sh --jobs 4          # 含 check + selfcheck，必须全 PASS，失败就不要上机
./start.sh                   # 启动服务（只监听，机器人不动；旧残留进程自动谨慎清理）；结果行：listening / monitor_only / failed + 原因
./start.sh --list            # 组合键 ↔ 舞蹈对照表
./start.sh --status          # 服务 / 状态 / 急停锁存 / 自启动 / 最近一次运行摘要
./start.sh --stop            # 停止（运行中立即交还 WalkRun）并清理残留旧进程；--restart 重启（改 config.yaml 后用）
./start.sh --estop           # 置位急停锁存并停服务；--clear-estop 清除
./start.sh --export-logs     # 打包日志 → export/partymimic_logs_*.tar.gz（+ .sha256）
./start.sh --autostart       # 开机自启动（用户级 systemd 服务 partymimic，无需 sudo）；--autostart off 移除，--autostart status 查看
./start.sh --help
```
**首次上机**：机器人先用原厂遥控器站稳在 WalkRun，吊带 / 急停在手，先 `./start.sh --mode hold`（接管后保持第 0 帧 3 s 再交还，真机有证据）→ `--mode exit`（运动中双击 START 验证退出）→ 再默认模式跑舞蹈；每种模式前 `./start.sh --stop`。

**现场操作**：`./start.sh` → **F1+F3 进入舞蹈待选** → **按该舞蹈自己的组合键直接开始**。没有独立执行键，没有二次确认。

| 操作 | 作用 | 语音（全部 6 句，不报舞蹈名） |
|---|---|---|
| `./start.sh` | 服务开始监听 | “程序启动成功” |
| `F1+F3` | 进入待选（只做通信 / 姿态 / 独占控制检查，不加载、不武装；无超时） | “检查中” → “舞蹈准备就绪” |
| 舞蹈键（见 `config.yaml`；默认 shuo_ai_ni `L1+A`、diy `L1+B`、kun `L1+X`，其余槽位留空） | 仅待选时有效：加载该舞蹈 + 实时准入（完整 sha256）→ 松键 → 播报 → 接管并播放；一次待选只接受一次选择，加载或运行中不排队、不切舞，长按不重复 | “开始舞蹈，请保持安全距离” |
| 双击 `START` | 任何阶段中断，请求并确认 WalkRun | “急停” |
| `L2+B`（≥ 0.1 s） | 运行期紧急阻尼（PASSIVE，独立通道） | “阻尼模式” |
| 结束 / 异常恢复 | 自动交还 WalkRun，回到监听；**再按 F1+F3 即可，不用重启程序** | 无（原因写日志） |

- 两组组合键之间必须全松手；待选之外按舞蹈键什么都不做（`L1+A` 同时是原厂组合键）。准入失败（姿态 / 资源 / 版本 / 残留进程）回到监听，原因只写日志（`logs/service.log`）。
- 组合键要求 ≥ 2 键、不含 START、不含 L2+B、互不包含；`config.yaml` 违反即拒绝启动并给出原因。
- **组合键与原厂遥控器的冲突未在真机上验证**：仅 `L1+A` 已知原厂也能看到；其余组合在原厂 WalkRun 下是否会触发原厂动作，只能上机确认。不确定时可先用 `./start.sh --keytest`（可选调试：只监听并记录识别到的组合，永不武装）逐个试。
- 语音时长：开始舞蹈的播报按每字 0.30 s 估算（约 3.9 s），播完再等 `announce_wait_s`（默认 0.5 s）才接管；真机上的实际时长未验证，嫌慢可缩短提示语。
- 音乐与灯光（V2.6.1）：**音频与动作同一条时间轴，正式流水线默认带**（V2.14，见下文「V2.14 — 动作裁剪/变速后的音频同步」）：裁剪 / 局部变速 / 多级叠加过的动作，包里带的是裁好、变速好、逐帧对齐的音乐（精修类不改时间轴时逐位复制原音轨），不是整首歌；历史模型重打包会自动补音乐，不需要重训。每个舞蹈 `config.yaml` 的 `audio:`（`music / pcm / offset_s / volume，默认 60`）+ 包内 `audio/` 目录；跳舞期间灯带粉红 RGB(255,105,180)，任何结束方式都停音乐并恢复待机色；音频或灯光故障只写日志，不影响舞蹈。`pack --music 舞蹈=文件.pcm`（或把 `music.pcm` 放进 `library/<舞蹈>/`；都没有时自动取 `~/motion_datasets/audio/<舞蹈名>.pcm|wav`，环境变量 `PM_AUDIO_DIR` 可改目录）自动带入并写 `music: true`。细节见 `deploy/partymimic_cpp/README.md`。
- **开机自启动**：`./start.sh --autostart`（可同时带 `--iface eth0`、`--no-audio` 等启动选项，原样写进服务）安装并启用用户级 systemd 服务 `partymimic`（`~/.config/systemd/user/partymimic.service`，并自动 `enable-linger`，开机无需登录即启动；服务只监听，遥控器按键后才动，网络/lowstate 没就绪时每 5 s 自动重试）。`--stop` / `--restart` / `--estop` 对自启动服务同样有效（`--stop` 只停当前这次，下次开机仍启动）；`./start.sh --autostart off` 停止并移除；`--autostart status` 或 `--status` 查看。服务指向安装时所在的目录，换目录后重新执行一次即可。日志：`journalctl --user -u partymimic` 或 `logs/service.log`。
- 日志：精简（默认 `log_mode: compact`）：`logs/service.log` + 轮转，`logs/runs/<时间>/` 里只有 `run_report.json`（含准入明细）、`field_summary.txt` 一页摘要、`manifest.json`、`events.jsonl`（状态切换与异常，运行期服务事件合并其中，音乐/灯光事件 `audio_*` 也在这里）、`trace_compact.csv`（10 Hz 轨迹，故障/限位裁剪等关键 tick 总是记录）、`safety_clips.csv`、`console.log`、`dance_t0.json`（音乐同步时刻）、故障时的 `fault_snapshot.json`；`log_mode: full` 才保留 50 Hz `trace.csv` / `obs.bin` / `state_stream.bin`（回放/Sim2Sim 初态用）。`./start.sh --export-logs` 打包；回传 tar.gz + 现象备注（按了什么键 / 语音 / 机器人表现）；PC 上 `./pm analyze <舞蹈> --run-id <run> --logs <tar.gz>`。
- **机载加舞蹈（不重新编译）**：`./partymimic.sh dance-entry <库名> [--load L1+Y] [--config <机载 config.yaml 的拷贝>]` 打印 YAML 块（模型默认路径、不含 sha256；库里有 `music.pcm|wav` 或 `~/motion_datasets/audio/<库名>` 时一并带入），并检查组合键冲突和 `max_run_s`；`--apply <解压的包目录>` 直接写入（同时更新 `assets/manifest.sha256`、拷贝音乐）；机载 `./build/partymimic check && ./start.sh --restart`（运行中改 `config.yaml` 会被拒绝加载，需重启服务）。
- 体积：每个舞蹈约 37.5 MB（fp32 权重，不改数值无法再小），固定部分约 19 MB；3 舞蹈包 zip 约 110 MB。

### 测试
```bash
./pm-test                                   # Python 回归（流水线、模板打包 / 注册表 / 规则、contact_refine、refprep、clip、V1.9 默认关闭逐位等价）
deploy/partymimic_cpp/dev/exit_paths.sh <build_dir> [scenario…]        # C++ 回环场景（loopback，不连真机）：clean abort_ready abort_run guardian estop l2b … residue config
# 开发机构建模板： cmake -S deploy/partymimic_cpp -B build_dir -DPM_ORT_ROOT=<onnxruntime root> && cmake --build build_dir -j8 --target partymimic sim_robot
python deploy/partymimic_cpp/analysis/test_pm_analyze.py <run_dir>     # 日志分析自检（需一个 --sim 回环 run 目录）
```

### 目录、归档与 Git 约定
```
pm / pm-test            入口 / 测试            pipeline/sim2sim/   Sim2Sim 控制链 + 仓库自带 G1 模型（主 .venv：mujoco + onnxruntime，不依赖任何外部 checkout）
assets/g1/              Sim2Sim 用的仅碰撞 G1 MJCF（16 KB）            
pipeline/ref_data/      真机站姿与难度缓存       assets/oem_poses.json  训练复位用原厂站姿
.cache/                 torch.compile 缓存、模板 dev 构建缓存 devbuild（git 忽略，可重建）
```
- **默认不追踪**运行产物、日志、模型权重、实验报告：`results/`、`logs/`、`deploy/dist*`、`*.pt`、`*.onnx`（仅 `checkpoints/*.pt` 与部署框架自带 `deploy/partymimic_cpp/assets/` 例外）、`*.npz`、`*.mp4`、`*.zip` 见 `.gitignore`。
- 历史训练结果与旧部署包已由使用者主动清理，不再保留；旧的研究代码可从 Git 历史找回（提交 `64b13fd`、标签 `v2.4-frozen`），不重写历史。
- 已删除的阶段性工具（A/B 对照、V1.6 ftcompare/v16-export、V1.7 标签消融、硬件审计、限幅对比、V1.9 B1/B2 研究脚本与消融配置等）保留在 Git 历史中（提交 `64b13fd`），不重写历史。


## V2.14 — 动作裁剪/变速后的音频同步（2026-12-10）

问题：音乐的 0 秒对齐的是**舞蹈参考的 0 帧**。一旦对动作做裁剪（`pmpipe.clip` / `clippack`：保留 [a,b) 帧 + 前后 min-jerk 混合帧）或局部时间变速（`research/v211/real/tyt/stretch.py`：窗口 [a,b) × s），原来那整首歌就与画面错位；精修类后处理（`--postprocess`、`motionproc refine`）不改时间轴，音频本不该变。

做法：每个动作文件带一张**时间轴计划**（`output frame -> source frame` 的分段线性映射，`null` = 静音，JSON，落在动作旁边的 `<名>.audio.json`，并随 `library/<名>/meta.json` 进包）：

| 情形 | 计划 | 音频结果 |
|---|---|---|
| 裁剪 | `[0, blend_in)` 静音 → `[blend_in, +clip)` 复制源 `[a,b)` → 尾部静音 | 只含该时间段的音乐，前后补帧静音，与动作逐帧对齐 |
| 局部加速/减速/拉伸 | 窗口内 `源帧 = a + (x-a)/s`，其余不变 | 同步变速，**WSOLA 保持原音调**（不是重采样，频谱不变） |
| 精修 / 后处理（时间轴不变） | 恒等 | **逐位复制原音频**，一个采样都不改（源文件比动作长也不截断） |
| padded 训练片段 | 前后保持帧 = 静音 | 保持段没有音乐 |

- 来源（`pmpipe.audio.find_sources`）：`--audio-src 文件` > `$PM_AUDIO_DIR/<舞蹈>.pcm|wav` > `library/<舞蹈>/music.pcm|wav` > `<数据集>/<舞蹈>/original.mp4`（ffmpeg 解码 44.1/48 kHz 立体声 → 16 kHz 单声道 s16le）。**静音音轨会被跳过**（有的 mp4 音频流是空的），全都没有时只告警，不影响动作本身。
- 输出格式即模板要求的 `16 kHz 单声道 16-bit PCM`；`<名>.audio.json` 记录来源、计划、sha256、覆盖性检查（`covers_motion` / `delta_samples` / 峰值 dBFS / 静音段实测峰值）。
- **多级时间轴叠加**：计划是**按层级**表达再复合的（`plan_compose`）——`裁剪∘裁剪`、`变速∘裁剪`、`裁剪∘变速`、`变速∘变速` 会自动串起来，`kind` 形如 `clip>clip`、`stretch>clip`；每一层的源由 `<名>.clip.json` 的 `src` 或 `postprocess_info.timestretch.source` 记录，循环链直接报错（`PlanCycle`）而不是死循环。计划格式版本 `PLAN_VERSION=2`：静音↔有声的边界用同帧 step 显式编码，**旧版本的缓存计划会被忽略并重算**。
- **重复处理幂等**：同一动作重复 build / `ensure` 不会二次裁剪、不会移帧、不会重编码（`<名>.audio.json` 里的计划被优先复用，sha256 逐位相同）；`ensure_for_npz` 只在文件缺失或计划指纹变化时动手。
- **集成（无额外人工操作）**：`clippack` / `clip build` 生成动作时顺手生成音频 → `register` 把音频复制成 `library/<名>/music.pcm`（`meta.json.audio` 记录计划）→ 打包器写 `config.yaml` 的 `audio:` 与 `audio/<名>.pcm`，并把时长/覆盖性/播放时刻写进 `<包>.admission.json`。**音频同步已在正式流水线里**：`./partymimic.sh <视频目录>` 的 `package` 阶段、`./pm package <舞蹈>`、`pack --dances a,b` 三条路径都会带音乐（V2.14 之前只有 `pack` 带，单支 `./pm package` 静默丢音乐——已修）。`pack-info` 增加「音乐比动作短」检查；自家渲染的音频（裁剪/变速）不覆盖动作直接拒绝打包，手工给的音轨只告警。`./pm audio <舞蹈>` 只查看（`--build` 重算，`--src` 换来源）；**修音频不需要重新训练**，控制策略、ONNX、动作数据都不动。
- **历史模型重打包**：V2.14 之前登记的库条目没有 `music.pcm`。`register` / `package` / `pack` 会自动补齐（`registry.backfill_audio`）：有 run 的动作按它的时间轴渲染，run 已删的全舞/精修模型按 `meta.json.frames` 走恒等计划（与原来完全一致），**裁剪模型缺片段 npz 时不臆造整首歌**（留空 + 告警）。实测 `./pm package tym_1 --run-id exp_ppcontactret`：只补音频、不动模型，`partymimic check` 输出 `music ... 8.7 s offset +0.000 s volume 60% OK`。
- **播放启停同步**：包记录 `audio.<名>.playback` 给出 `lead_silence_s`（前导静音）/`start_at_s`（第一声相对舞蹈 0 帧的时刻，模板在 `t_dance0 + offset_s` 起播）/`stop_at_s`（音轨用尽的时刻，必须 ≥ 舞蹈长度）。C++ 侧 `deploy/partymimic_cpp/dev/audio_test` 覆盖起播时刻、`PlayStop` 竞态、TTS 顺序、重复/被抢占的 run、硬超时：**55/55 PASS**（`cmake --build build --target audio_test`）。
- **离线回归**：`pipeline/tests/test_audio.py`（40 项：计划几何与 step、裁剪逐位对齐、变速时长/音调/包络、padded 静音、mp4 解码与裁剪、静音源跳过、身份复制逐位一致、**多级叠加 6 项**、**重复处理幂等 4 项**、**历史补音频 2 项**、单支打包带音乐、旧版本计划重算、注册→打包→zip→`pack-info` 完整性、C++ `check` 音乐行）；整套 `./pm-test` 全绿。

### V2.14 验收（离线，2026-12-10）
- 生成测试部署包（**不重训、不改控制策略**）：`kun` 参考裁 8–16 s → 用已冻结的 `kun_v2 it020000` policy 重新生成 `motion.bin` → 与**未带音乐的历史条目** `shuo_ai_ni` 一起打成一个双舞蹈包：`dev check` PASS（C++ selfcheck 0 warn 0 fail，Python 复刻最大差 0.0024 / 0.0049），zip 内 `audio/kun_clip_gen.pcm`（10.02 s，前导 51 帧静音）+ `audio/shuo_ai_ni.pcm`（18.23 s，补音频），`pack-info` 无问题。
- 多级：`kun_clip_gen` 再裁 2–8 s（`clip>clip`），正体与**原始歌曲帧 [449,749)** 逐采样相同、前导/尾部静音、总长等于动作帧数；重复 build 逐字节相同。
- 变速叠加：对 `kun_clip_gen` 窗口 `[100,200)×1.5`（`stretch>clip`）——窗口前后逐位不变，窗口内 1.5×、包络相关 0.905、频谱峰值 216.797 Hz 不变（若按重采样会变 325 Hz）。
- 历史重打包：`./pm package tym_1 --run-id exp_ppcontactret`（库条目登记于 V2.14 之前）自动补 `music.pcm`（恒等，8.68 s ≥ 舞蹈 8.64 s），C++ `check` 通过。

## V2.13 — 全身动力学与 Sim2Real 稳定性（2026-12-07，最终封存）

V2.13 只做**诊断 + 控制/日志一致性**，不改奖励、不重训（除一次 2000 轮对照实验）、不连真机。

### 部署侧（`partymimic_multi_v213a_av` → `partymimic_multi_v213_final`）
- **E1**：`GuardConfig::target_speed_frac` 1.00 → **0.80**。1.00 时守卫可以把关节按硬件限速（膝 20 rad/s）发令，而 JOINT_SPEED 在 18 rad/s 就退出——守卫能命令自己的故障。闭环实测：DIY 膝峰速 18.4 → **16.1 rad/s**，越过 0.9×限速的样本 3 → 0。
- **E5**：TRACKING_LOST 的 RMS 从全 29 关节改为 **15 个腿+腰关节**（与单关节规则同一集合）；全 29 的 RMS 仍记录为诊断；腕部超过 2.5 rad 连续 25 tick 只发 WARN。实机日志回放：3 次腕部触发的退出不再触发，A 类（JOINT_SPEED / JOINT_LIMIT）不受影响；故障注入回归 17/17。
- **日志**：compact 模式**默认保留 50 Hz `trace.csv`**（以前 `finalize` 会删掉它，导致整段逐帧分析做不了）；`PM_DROP_TRACE50=1` 恢复旧行为。
- 无插值、无新增运行时门、接管/退出/握手流程未改。

### 训练/Sim2Sim 一致性
- `pipeline/sim2sim`：hip_pitch / wrist armature 修正为训练值、参数表默认指向 shipped 表、authority ramp 默认 0.3 s；每个评估产物新增 `effective` 块记录实际生效参数。
- `src/partymimic/deploy_guard.py`：部署守卫（POS→SLEW→TORQUE→POS2）的训练侧复刻，**2642 条实机命令逐行对拍，最大误差 1.9e-8 rad**。默认关闭（`DomainRandCfg.deploy_slew = None`），实验变体 `g1mj_ythn_slew` 才打开。
- `pipeline/sim2sim/sim2sim_deploy.py`：条件（摩擦/质量/惯量）不再泄漏到后续 run。

### 结论（详见 `research/v213/REPORT.md`）
- 9 次实机运行里，**只有 2 次是全身动力学失稳**（DIY 左膝 18.36 rad/s、TYT 接管右踝越限），另外 3 次是**腕部还原误差**触发了 TRACKING_LOST（腕部占平方跟踪误差 59–81%）。
- 训练侧同样是 50 Hz 目标 + 20 ms 保持，**"命令阶梯"不是 Sim2Real 缺口**；插值是行为变更，需重训。
- 2000 轮 slew 开关对照：还原度 +0.08 mm、滑移/穿透/漂移小幅改善、τ 峰比略差，均在单 seed 噪声内 → **不进入阶梯训练**。

---
## Attribution and license

PartyMimic is derived from [BlinkMimic](https://github.com/fuyichen0725/blinkmimic), which builds on
[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) and
[InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack). All three are MIT-licensed; their notices are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Methods: SuperMimic (Liao et al., arXiv:2610.28480, 2026), SHAC (Xu et al., 2022), BeyondMimic (Liao et al., 2025)
and Muon (Jordan et al., 2024).
Simulation: [mjlab](https://github.com/mujocolab/mjlab) and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp).
Retargeting: [human-humanoid-tools](https://github.com/Roboparty/human-humanoid-tools) (Apache-2.0).
Robots: Unitree G1 ([unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco), BSD-3-Clause) and RoboParty RP1
([rp1_description](https://github.com/Roboparty/rp1_description)).

Code: MIT ([LICENSE](LICENSE)). The checkpoints, videos and built motion libraries are derived from the motion
datasets above and follow their licenses (LAFAN1: CC BY-NC-ND 4.0; BONES-SEED: its own license; KungfuAthlete and
XtremeMotion: Apache-2.0; MotionDecode: non-commercial terms); they are not covered by the MIT License. The kneeling
and crawling clips in `assets/motions/kneel_crawl` are ours, under the MIT License. Dataset sources and terms:
[Data](#data) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

<div align="right">

[English](README.md) | **中文**

</div>

# PartyMimic

**把一段舞蹈视频变成人形机器人策略和可部署的 C++ 包 —— Video → Sim → Real 全流程打通。**

本仓库是 [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic) 的**工程化二次开发**：上游提供动作跟踪算法与训练配方，本仓库在其之上补齐"从视频到真机"的完整流水线（Video2Robot 接入 → 一键训练与选模 → Sim2Sim 验证 → C++ 真机部署 → 多舞蹈与音频同步）。**本仓库不提出新的训练算法**，训练配方沿用上游；新增的是工程链路、离线验证与真机部署能力。差异明细见 [§1.2 与上游的区别](#12-与上游的区别)，来源与许可见 [第六章 鸣谢](#6-鸣谢) 与 [第七章 许可证](#7-许可证)。

```
MP4 ── Video2Robot ──▶ NPZ（50 Hz）── 训练 ──▶ Sim2Sim ──▶ C++ 部署包 ──▶ 真机
```

## 演示

上游演示（**不是本仓库的验证成果**）：[G1 全身舞蹈](docs/static/videos/g1_dance.mp4) · [G1 行走](docs/static/videos/g1_locomotion.mp4) · [G1 坐起（真机）](docs/static/videos/real_g1_sit_stand.mp4) · [RP1 后空翻（真机）](docs/static/videos/real_rp1_backflip.mp4)。上游方法与消融实验见 [项目主页](https://roboparty.github.io/PartyMimic/)。本仓库自己的运行结果、报告与部署包都在 `results/`（git-ignored）。

---

## 1. 项目介绍

### 1.1 项目定位

- **目标**：一段单目舞蹈视频一路走到真机，中间每一步都有离线门槛与可追溯产物。
- **不做的事**：不改动上游的训练算法与配方；不把离线准入当作真机结论。
- **全流程离线**：从视频到部署包都不连接机器人；只有包内的 `./start.sh` 在机器人上等待遥控器按键。

### 1.2 与上游的区别

| 能力 | 上游 Roboparty/PartyMimic | 本仓库 |
|---|---|---|
| 动作跟踪算法与训练配方 | 原创（mjlab + MuJoCo Warp，41 h 动作库通用策略，G1 / RP1） | 沿用，不改算法 |
| 单动作 ONNX 导出 | `tools/export_deploy_onnx.py` | 接入流水线（`pm export`），增加 PyTorch / ONNX 一致性校验 |
| Sim2Real 评估 | 需要外部 `sim2real` 仓库 + `tools/sim2real.patch` | 自带部署链 Sim2Sim 闭环（15 工况 × 24 初态）与独立 `pm validate` |
| Video2Robot 接入 | 无 | **新增**：50 Hz 原生 NPZ 输入、数据根约定、运动学 QA |
| 一键训练与选模 | 无（`scripts/train.sh` 手动） | **新增**：`./partymimic.sh run`（import → … → report）、短程闸门、平衡优先选模 |
| 动作精修 | 无 | **新增**：`postprocess` 步骤与 profile（源文件只读 + 硬不变量断言） |
| 动力学可行性处理 | 无 | **新增**：`dynfeas` 系列（改写不可达的腾空窗口） |
| C++ 真机部署 | 无 | **新增**：`deploy/partymimic_cpp` 固定模板 + `config.yaml`，遥控器组合键、guardian、退出策略 |
| 多舞蹈管理 | 无 | **新增**：模型库 + `pack`（≤ 16 支/包，加舞不重编译；打包时自动登记已准入模型） |
| 音频同步 | 无 | **新增**：时间轴计划 + 保音高变速 + `dance_t0` 对齐 |
| 训练侧工程化修正 | 已有扭转摩擦 DR、地形课程等能力 | 在其基础上修正 / 新增（`ground_weld`、扭转摩擦 condim 修正、地形推断只读化等，按配置启用） |

### 1.3 流水线做什么

| 阶段 | 内容 | 入口 |
|---|---|---|
| 视频 → 动作 | 单目 MP4 → 机器人 50 Hz 原生 NPZ | [video2robot](https://github.com/27daiwu/video2robot)（独立仓库，§2.1） |
| 导入 + QA | 运动学质量门槛；源文件永不修改 | `./partymimic.sh run <舞蹈名>` |
| 训练 | 全身跟踪策略，默认 40000 轮，从随仓库分发的 G1 权重热启动 | 同上 |
| 选模 | 独立种子集硬复评 + 平衡优先筛选 | 同上 |
| Sim2Sim | 部署链闭环（C++ 守卫等价 + 200 Hz PD + MuJoCo），15 工况 × 24 初态 | 同上 |
| 打包 | 固定 C++ 模板 + `config.yaml` + 模型三件套 + 音乐 → zip | 同上 |
| 真机 | 机载编译一次，遥控器按键武装 | `./build.sh`、`./start.sh` |

除最后一行外全部离线。离线准入**不等于**真机结论，见 [§3.5 遥控器操作](#35-遥控器操作) 与 [§4.8 首次真机分阶段验证](#48-首次真机分阶段验证)。

### 1.4 机型支持与实验环境

| 范围 | 机型 |
|---|---|
| 本仓库完整流水线（Video → Sim → Real，含 C++ 部署包） | **仅 Unitree G1**（29 DoF，Unitree SDK2 + CycloneDDS，机载 aarch64）做过实际验证 |
| 训练 / Sim2Sim / 评估（沿用上游能力） | Unitree G1（29 DoF）、RoboParty RP1（28 DoF） |

RP1 的真机演示与上游支持的其他机型属于上游成果，**不计为本仓库的真机验证**。视频侧支持的机型更多，见 [video2robot 的支持机型说明](https://github.com/27daiwu/video2robot)。

**实验环境**（本仓库的实测环境，不是通用性能承诺）：CPU Intel Core i9-14900KF；GPU NVIDIA GeForce RTX 4090（24 GB）。在该环境下，一支约 37 s 的舞蹈按默认配方训练约 1.5 小时；换机器、换动作长度或换配方都会改变这个数字。

---

## 2. 环境部署

### 2.1 Video2Robot（视频 → 动作）

安装与配置（两个 conda 环境、模型下载、PromptHMR / GMR 配置）见 [27daiwu/video2robot](https://github.com/27daiwu/video2robot) 的 README。PartyMimic 只消费它的输出目录：

```
<数据根>/<舞蹈名>/partymimic/<舞蹈名>/<舞蹈名>.npz                  原始片段，50 Hz
<数据根>/<舞蹈名>/partymimic/<舞蹈名>_padded/<舞蹈名>_padded.npz    1 s 保持 + 片段 + 1 s 保持
<数据根>/<舞蹈名>/partymimic/<舞蹈名>_crop/<舞蹈名>_crop.npz        可选裁剪版
```

### 2.2 PartyMimic（训练与打包）

**要求**

- 训练 / Sim2Sim / 打包：Linux x86_64
- NVIDIA GPU + CUDA 12.8 驱动（默认装 torch 2.9.0 + warp-lang 1.16.0）
- [uv](https://docs.astral.sh/uv/)（Python 3.10–3.13 由 uv 管理）
- 只有训练需要 GPU

```bash
git clone https://github.com/27daiwu/PartyMimic.git partymimic && cd partymimic
uv sync                    # mjlab、MuJoCo Warp、torch（CUDA 12.8）、onnxruntime ...
tools/download_data.sh     # 预训练权重 + G1 描述 + LAFAN1 片段 + RP1 网格与 MJCF（一次性，需要网络）
./pm doctor                # 自检：venv、Sim2Sim 栈、C++ 模板、GPU、数据根
```

`tools/download_data.sh` 按 commit 固定来源并校验权重校验和，只拉取公开产物，可重复执行；权重与数据集不入库。

### 2.3 动作数据放哪里

| 变量 | 默认 | 内容 |
|---|---|---|
| `PM_DATASETS` | `~/motion_datasets/video` | `<舞蹈名>/partymimic/...`，一支舞蹈一个目录 |
| `PM_AUDIO_DIR` | `~/motion_datasets/audio` | `<舞蹈名>.pcm` 或 `.wav`，16 kHz 单声道 16-bit（可选） |
| `PM_RESULTS` | `results/` | 运行产物、报告、部署包 |
| `PM_LIBRARY` | `library/` | 已准入模型（与 `results/` 解耦） |

Video2Robot 的数据根默认也是 `~/motion_datasets/video`，因此默认配置下它的输出可直接按舞蹈名寻址。两边根目录不同时，用软链接把项目目录挂进数据根（目录名 = 舞蹈名）：

```bash
mkdir -p ~/motion_datasets/video
ln -s ~/video2robot/mydance ~/motion_datasets/video/mydance
```

输入接受四种形式：舞蹈名、Video2Robot 项目目录、`partymimic/` 目录、单个 `.npz`。流水线**不重采样、不重裁剪、不重补帧**：必须是 50 Hz 原生 NPZ，非 50 Hz 会被拒绝并提示回 Video2Robot 重新导出。

### 2.4 机载电脑（部署运行时）

拿到部署包之后才需要：aarch64、`g++` ≥ 7、`cmake` ≥ 3.16、Eigen3、Unitree SDK2 + CycloneDDS（装在 `/usr/local`）；ONNX Runtime 用系统的或包内自带的 aarch64 版本；不需要 root，运行期不需要网络。

---

## 3. 快速开始（Video → Sim → Real）

除特别说明外，命令都在 PartyMimic 仓库根目录执行。示例舞蹈名统一为 `mydance`。

### 3.1 视频转动作

在 **Video2Robot 仓库**里执行（该脚本不在本仓库）：

```bash
./video2robot.sh mydance.mp4      # -> <数据根>/mydance/partymimic/mydance/mydance.npz（50 Hz）
```

### 3.2 一键训练、Sim2Sim、打包

```bash
./partymimic.sh run mydance       # 等价：./partymimic.sh mydance
```

阶段：`import → train → select → export → sim2sim → package → report`，在 tmux 后台运行；重复执行同一命令会从 `last.pt` 续跑并跳过已完成阶段。`sim2sim` 阶段得到离线准入 PASS 后，最终模型自动登记到模型库（`library/<舞蹈名>/`），无需再手动 `register`。

产物：

| 内容 | 路径 |
|---|---|
| 运行目录（git-ignored） | `results/mydance/` |
| 部署包 | `results/mydance/runs/<run>/deploy/partymimic_cpp_*.zip`（最新一个记在同目录 `latest.json`） |
| 选模 / 闸门 / 独立验证报告 | `results/mydance/runs/<run>/reports/` |
| 准入记录 | `results/mydance/runs/<run>/pm/admission.json` |

训练状态、日志、断点续训等运维命令见 [第四章](#4-运维调试与故障排查)。

### 3.3 多舞蹈打包

```bash
./partymimic.sh pack mydance             # 打包一支舞
./partymimic.sh pack mydance mydance2    # 或一次多支
./partymimic.sh pack --dances mydance,mydance2
./partymimic.sh pack                     # 终端交互选择 1..16 支舞（模型库）
```

未登记的舞蹈名会自动在该舞蹈的 run 中查找：取**离线准入通过**（`pm/admission.json`：Sim2Sim + ONNX 一致性 + 评估门槛全部 PASS）的最优 run，先登记再打包；没有已准入 run、或库内条目不满足准入时拒绝打包（`--allow-unadmitted` 仍只是显式选项，产物带 UNADMITTED 标记）。模型库（`library/`，`PM_LIBRARY`）中每个条目都自包含（策略三件套 + 记录 sha256 与准入信息的 `meta.json`），删掉 `results/` 仍可使用。

产物：`dist/partymimic_cpp_pack_<舞蹈名…>_cpp_g1_v4.zip` + `.zip.sha256` + `.admission.json` + `.info.md`（等级为实验时文件名带 `_EXPERIMENTAL`）。每支舞自动分配一个遥控器组合键，永不分配 `L2+B`（紧急阻尼）。不解压检查包内容：`./partymimic.sh pack-info dist/<包名>.zip`。按键、加舞、等级等细节见 [§5.5 多舞蹈包细节](#55-多舞蹈包细节)。

### 3.4 真机部署

```bash
# PC 上：检查后拷贝（IP / 用户名按现场）
./partymimic.sh pack-info dist/<包名>.zip
scp dist/<包名>.zip dist/<包名>.zip.sha256 unitree@<机器人IP>:~/

# 机载电脑：校验 → 解压 → 编译 → 启动
ssh unitree@<机器人IP>
sha256sum -c <包名>.zip.sha256 && rm -rf ~/pm_new && mkdir ~/pm_new \
  && unzip -q <包名>.zip -d ~/pm_new && cd ~/pm_new/partymimic_cpp
./build.sh --jobs 4      # 编译 + check + 离线自检，必须全 PASS
./start.sh               # 启动服务：只监听遥控器，机器人不动
```

`./build.sh` 与 `./start.sh` 是包内仅有的两个脚本，其余运维全部是 `start.sh` 的参数，见 [§4.6 服务管理](#46-服务管理)。

### 3.5 遥控器操作

机器人先用原厂遥控器站稳在 WalkRun。

| 按键 | 作用 |
|---|---|
| `F1+F3` | 进入舞蹈选择并做实时准入检查（只读，机器人不动）；播报"检查中"→"舞蹈准备就绪" |
| 该舞蹈自己的组合键 | 加载该舞蹈 → 播报"开始舞蹈，请保持安全距离" → 从 WalkRun 接管并播放（组合键就是启动键，没有第二次确认） |
| 双击 `START` | 任何阶段中断，立即交还 WalkRun |
| `L2+B`（≥ 0.1 s） | 运行期紧急阻尼（PASSIVE），独立通道 |

一次运行结束后服务自动回到监听状态，再按 `F1+F3` 即可，不需要重启；空闲状态下按舞蹈组合键不做任何事。

**安全**：包不会替你切换机器人状态机；通过 Sim2Sim、ONNX 一致性与评估器**不等于**动作在真机上安全。首次上机按 [§4.8](#48-首次真机分阶段验证) 分阶段验证，并保持安全距离。

---

## 4. 运维、调试与故障排查

### 4.1 训练状态与断点续训

```bash
./partymimic.sh status mydance               # 轮次、评估分、准入状态、部署包路径
./pm status mydance --watch                  # 持续刷新
./partymimic.sh stop mydance                 # 停训并保留 last.pt
./partymimic.sh run mydance                  # 重新执行 = 幂等续跑
./partymimic.sh run mydance --iters 60000    # 追加预算后继续
./pm resume mydance --iters 60000            # 只续训练
./partymimic.sh run mydance --from sim2sim   # 只跑 export 之后的阶段
./partymimic.sh run mydance --only export
./partymimic.sh run mydance --stages train,select,export
./partymimic.sh stages                       # 列出阶段名
./partymimic.sh repack mydance               # 重新打包最终模型（不重训、不重评）
```

阶段与 `./pm` 的对应：`import` = `pm prepare`、`train` = `pm train`、`select` = `pm eval --select`、`export` = `pm export`、`sim2sim` = `pm sim2sim`、`package` = `pm package`、`report` = `pm analyze` + `pm quality`。

### 4.2 日志查看

```bash
./partymimic.sh logs mydance -f      # 跟随流水线日志
tmux attach -t pm1c-mydance          # 进入会话（Ctrl-b d 退出）；run 名不同时会话名为 pm1c-mydance-<run>
```

训练曲线在 `results/mydance/runs/<run>/tb/`；报告在同目录的 `reports/`（`SELECTION_REPORT.md`、`SHORT_RUN_GATE.md`、`UNIFIED_EVAL.md`）与 `analysis/TRAINING_ANALYSIS.md`。

### 4.3 动作预览与裁剪

```bash
./pm prepare mydance                 # 只做导入 + 运动学 QA
./pm preview mydance --video         # -> results/mydance/reports/mydance_preview.mp4
```

裁剪在 Video2Robot 侧做（写 `<舞蹈名>_crop/`，不覆盖原件），流水线存在裁剪版时自动优先使用：

```bash
./video2robot.sh crop mydance --start 100 --end 600          # 无界面，按帧
./video2robot.sh crop mydance --start-time 8 --end-time 12   # 无界面，按秒
./partymimic.sh run mydance --use crop --name mydance_intro  # 用独立名字训练裁剪版
```

`--use raw` 强制使用未裁剪原件。

### 4.4 仿真验证

**准入用的 Sim2Sim**（流水线 `sim2sim` 阶段）：部署链闭环，15 工况 × 24 初态。只有评估合格 + ONNX 一致 + Sim2Sim 全过，`pm/admission.json` 才会写 `real_robot_admission: PASS`，否则不打包。

**独立验证**（只出报告，不改准入）：

```bash
./pm validate mydance --run-id <run> --it <迭代>       # 18 条件 × 16 初态，CPU，约 6 分钟
./pm validate mydance --run-id <run> --it <迭代> --conds envelope --n-ref 8 --n-real 8 --procs 8
```

报告：`results/mydance/runs/<run>/reports/UNIFIED_EVAL.md`。它把 **XY/yaw 锚定 14-link MPJPE**（平移与朝向对齐、保留 root 高度）与**全局轨迹误差**分开报告——前者不能替代后者——并给出倾角、足部穿透（门槛 5 mm）、滑移、根漂移、力矩饱和与分工况诊断。GPU 物理不是逐位可复现的，重复运行的差异属于数值重复性差异。

### 4.5 部署包检查

```bash
./partymimic.sh pack-info dist/<包名>.zip   # 等级 / 舞蹈 / 按键 / sha256 / 体积，不解压
./partymimic.sh list                        # 舞蹈库：来源、轮数、时长、等级、准入
./start.sh --list                           # 机载：组合键 ↔ 舞蹈
./start.sh --keytest                        # 机载：只监听并记录组合键，永不武装
```

### 4.6 服务管理

```bash
./start.sh --status                       # 服务 / 状态 / 急停闩锁 / 自启动 / 上次运行摘要
./start.sh --stop                         # 停服务（运行中立即交还 WalkRun，并清理残留旧进程）
./start.sh --restart
./start.sh --estop                        # 置位操作员急停闩锁并停服务
./start.sh --clear-estop                  # 清除闩锁
./start.sh --autostart [on|off|status]    # 用户级 systemd 服务，不需要 sudo
./start.sh --mode check|hold|exit|clip2|clip4|dance
```

### 4.7 日志导出与分析

```bash
./start.sh --export-logs        # 机载：-> export/partymimic_logs_<主机>_<时间>.tar.gz
./pm analyze mydance --run-id <run> --logs partymimic_logs_<主机>_<时间>.tar.gz
./pm analyze mydance            # 训练 / 评估分析
./pm quality mydance            # 动作质量 + 闭环回放四宫格
./pm replay mydance --run-id <run>   # 只要回放视频
```

一次运行的目录里有 `run_report.json`（结果与退出原因）、`field_summary.txt`（一页摘要）、`manifest.json`（版本与模型哈希）、`events.jsonl`（状态迁移、故障、音频 / 灯光事件）、`trace_compact.csv`（10 Hz，关键帧必留）、`safety_clips.csv`、`dance_t0.json`，故障时还有 `fault_snapshot.json`；`log_mode: full` 额外保留 50 Hz 的 `trace.csv`、`obs.bin`、`state_stream.bin`。

### 4.8 首次真机分阶段验证

机器人先用原厂遥控器站稳在 WalkRun，保护绳与急停按钮在手边。模式互相独立、任何顺序都可以，建议由轻到重：

```bash
./start.sh --mode check     # 只读检查，永不武装
./start.sh --stop
./start.sh --mode hold      # 接管后保持首帧再交还 WalkRun
./start.sh --stop
./start.sh --mode exit      # 验证运动中退出
./start.sh --stop
./start.sh --mode clip2     # 只播前 2 秒
./start.sh --stop
./start.sh                  # 默认 dance：完整舞蹈
```

### 4.9 常见故障排查

| 现象 | 原因与处理 |
|---|---|
| 训练启动即退出，QA FAIL | 运动学硬门槛未过。`--allow-qa-fail` 只放行"其它硬 QA 全过、仅时长 > 60 s"的实验训练，包等级仍为 EXPERIMENTAL |
| 提示非 50 Hz / 找不到动作 | 流水线不重采样：回 Video2Robot 重新导出；确认 `PM_DATASETS` 根目录与"目录名 = 舞蹈名"，`./pm doctor` 可自检数据根 |
| 拒绝复用旧 checkpoint（退出码 6） | 参考动作已变更（哈希或导入时间不一致）。用新的 `--name` 重新训练，不要复用旧评估 |
| 训练没有启动 / GPU 被占用 | 同配方的已有任务会被接管而不是重复启动；确需并发用 `--allow-concurrent` |
| 短程闸门 FAIL，训练不再继续 | 看 `reports/SHORT_RUN_GATE.md`；`--no-gate` 可跳过，但包等级变为 EXPERIMENTAL |
| 包等级 EXPERIMENTAL | `pack-info` 会列出原因（轮次偏离默认配方、闸门未过、使用精修参考动作等）；包等级取所有启用成员的最低等级 |
| `pack <舞蹈名>` 提示库里没有、也没有已准入 run | 该舞蹈尚无离线准入 PASS 的 run（评估 + ONNX 一致性 + Sim2Sim），先运行 `./partymimic.sh run <舞蹈名>`；未验证模型不会打包，`./pm register` 也不能绕过 |
| 服务拒绝启动 | `config.yaml` 严格校验：未知键、模型文件被改动、缺文件、按键冲突、YAML 错误；同一包内所有舞蹈必须共用机器人级参数（kp / kd / 关节限位 / 力矩与速度上限） |
| 按键没反应 | `F1+F3` 只在空闲时生效，舞蹈组合键只在舞蹈选择阶段生效；用 `./start.sh --keytest` 确认按键被识别 |
| 新包启动失败 / 残留进程 | 先 `./start.sh --stop` 再解压新包；服务会自动谨慎清理本框架的旧进程（控制锁被占用时绝不动） |
| 音乐无声或不同步 | `audio/` 内必须是 16 kHz 单声道 16-bit 的 `.pcm` / `.wav`；真机音频缓冲延迟用 `offset_s` 标定；音乐 / 灯光失败只记日志，不影响舞蹈 |
| 评估很慢 | `pm validate` 是 CPU 独立评估，用 `--procs` 调并发；`pm quality` / `pm replay` 只在需要视频时跑 |

---

## 5. 高级用法

标注：**默认** = 一键流水线的一部分；**可选** = 不主动开启；**实验** = 可用，但包等级为 `_EXPERIMENTAL`，不声称改善跟踪。

### 5.1 动作精修

**可选 / 实验**

```bash
./partymimic.sh postprocess mydance --profile conservative    # 只写新参考文件，不训练
./partymimic.sh run mydance --postprocess conservative        # 用精修参考训练
./pm postprocess mydance --pp-steps ankle,velocity,ground     # 只挑部分步骤
```

步骤（固定执行顺序）：`rootdyn, smooth, mapcheck, velocity, ankle, selfcol, balance, dynfeas, contactret, contact, slip, root, ground`，`--pp-steps` 可只挑其中几步。profile：`conservative`（速度 0.9× 硬件上限 + 踝关节软限位，**唯一被标记为已验证的 profile**）、`ground`、`contact`、`full`、`feasible`（+ 30 mm 自碰撞重建）、`feasible_safe`（45 mm）、`feasible_dyn`（+ `balance`）、`refined` / `refined_dyn`（+ 关节映射修复 `mapcheck`）、`dynfeas` / `dynfeas_jump`、`contactret`（接触一致的重定向）——除 `conservative` 外全部为实验等级。

源文件永不改写：新参考写到 `results/mydance/motions/mydance_pp<tag>/`（与 `_padded/`），每次运行断言硬不变量（50 Hz、接触、节奏、关节限位、受保护腾空窗口），不满足则拒绝写入；只有 `rootdyn` 会在首尾跟踪失败段裁剪并改变帧数，且必在报告中列出。前后对比见 `results/mydance/postprocess/<tag>/POSTPROCESS_<tag>.md`（同目录还有 `metrics.json` 与对比图）。用精修参考训练的 run 一律为实验等级，run 名默认 `exp_pp<tag>`，不会覆盖正式 run。

### 5.2 动力学可行性处理

**实验**

参考动作里的跳跃若不物理（腾空时间远超骨盆高度所能支撑），策略会起跳、提前落地并被中途截断。`dynfeas` 改写这些窗口，而不是假装它们可达：

```bash
./pm postprocess mydance --profile dynfeas --pp-dyn-yaw 4 --pp-dyn-swing 0.3 --pp-dyn-tilt 25
./pm postprocess mydance --profile dynfeas_jump --pp-dyn-vz 1.0     # 改为弹道式低跳
```

`dynfeas` 步骤本身保持帧数、50 Hz 与窗口外的帧逐位不变（profile 里同时运行的 `rootdyn` 仍可能裁掉首尾跟踪失败段，见 §5.1）。代价是明确的：策略跟的是"落地版"舞蹈，不是原始重定向。自碰撞（`selfcol`）与平衡（`balance`，仅 `feasible_dyn`）属于同一 opt-in 家族。

### 5.3 自定义训练参数

**可选**

默认值来自 `pipeline/configs/train/robust_d_v1.yaml`；要改就复制一份，不要原地编辑——每次运行都会冻结一份拷贝并记录 sha256。

```bash
./partymimic.sh run mydance --iters 60000        # 偏离默认配方 -> exp_* run 名
./partymimic.sh run mydance --num-envs 2048      # 降低显存占用
./partymimic.sh run mydance --gpu 1
./partymimic.sh run mydance --eval-cfg staged_40k_v1
./partymimic.sh run mydance --no-gate            # 跳过短程闸门（-> 实验）
./partymimic.sh run mydance --smoke              # 100 轮，只验证流程
./partymimic.sh run mydance --init-from checkpoints/g1_mlp.pt
./pm finetune mydance --from-ckpt 40000 --iters 20000   # 在已有 run 的完整状态上微调
```

任何偏离正式配方的运行都会自动拿到独立的 `exp_*` run 名，不会污染正式 run。研究型训练（`scripts/train.sh`、`--ref_enc xattn`、`--interface sparse5`）见 [§5.7](#57-在完整动作库上训练)。

### 5.4 音乐同步与灯光

**可选**

把音频放在 `~/motion_datasets/audio/mydance.pcm|wav`（16 kHz 单声道 16-bit；`ffmpeg -i song.mp3 -ar 16000 -ac 1 -f s16le song.pcm`），或打包时显式指定：`./partymimic.sh pack --dances mydance --music mydance=song.pcm`。

每个动作带一份时间轴计划（输出帧 → 源帧，`null` = 静音），存在 `mydance.audio.json` 与包内元数据：

| 情况 | 音频结果 |
|---|---|
| 裁剪片段 | 只保留该段音乐，两端补静音，逐帧对齐 |
| 局部变速 / 拉伸 | 保音高变速（WSOLA），不是重采样 |
| 不改时间轴的精修 | 原音频逐位复制 |
| 补帧后的训练片段 | 保持段静音 |

查看或重算（不重训）：`./pm audio mydance`（`--build` 重算，`--src` 换源）。音乐与灯光失败只记日志，不影响舞蹈。

### 5.5 多舞蹈包细节

**默认**

```bash
./partymimic.sh pack --dances mydance,mydance2,mydance3                              # 1..16，组合键自动分配
./partymimic.sh pack --dances mydance,mydance2,mydance3 --chords mydance:L1+A,mydance2:L1+B,mydance3:L1+X
./partymimic.sh pack --dances mydance,mydance2 --disable mydance2                    # 打进包但 enabled: false
./pm dance-entry <库名> --config <解压包>/partymimic_cpp/config.yaml                  # 打印 YAML 块与拷贝命令
./pm dance-entry <库名> --apply  <解压包>/partymimic_cpp                             # 直接改包目录
```

第一支启用的舞蹈是默认舞蹈（服务启动即预热），其余各占一个组合键；组合键写在 `config.yaml` 里，C++ 代码不含舞蹈 ↔ 按键映射。给已安装的包加舞蹈 = 拷贝 `assets/<名>/`（+ 音乐）+ 一段 YAML + `./start.sh --restart`，不需要重新编译。包等级取所有启用成员的最低等级：轮次偏离默认、闸门未过或使用精修参考都会让成员变成 EXPERIMENTAL，包文件名带 `_EXPERIMENTAL`。

### 5.6 可复现与测试

**可选**

```bash
./pm snapshot mydance [--verify]      # git HEAD + 完整补丁 + 未跟踪文件 + 环境 + 输入哈希 + REPRODUCE.md；--verify 在临时目录重建校验
./pm-test                             # Python 回归测试（流水线、打包、精修、音频 ...）
deploy/partymimic_cpp/dev/exit_paths.sh <build_dir> [场景...]   # C++ 回环退出路径，不接真机
```

### 5.7 在完整动作库上训练

**上游配方**

除单支舞蹈外，仓库还保留了上游在多数据集动作库（LAFAN1、按多样性筛选的 BONES-SEED 子集、KungfuAthlete、XtremeMotion，以及自带的跪姿 / 爬行片段 —— 41 小时、10745 段）上训练通用策略的方法与数据配方：

```bash
tools/data/build_library.sh g1
bash scripts/train.sh logs/g1_s0 --robot g1mj --motion_dir data/motions/g1_mix --seed 0
uv run python -m partymimic.train -h
```

留出集基准、配方消融与评估协议在上游 [项目主页](https://roboparty.github.io/PartyMimic/)。

---

## 6. 鸣谢

**首先感谢上游开源项目 [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic) 及其贡献者。** 本仓库是在上游成果（动作跟踪算法、训练配方、仿真与数据工具链）基础上做的工程化二次开发：上游负责"怎么把动作学出来"，本仓库补齐"怎么从视频一路把它送到真机"。上游的演示、机型支持与基准结果属于上游，本仓库不将其计为自身的验证成果。

**代码派生**

- [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)（Fuyi Chen，MIT）—— 直接上游，`src/partymimic/` 与 `tools/` 的部分代码来自它。
- [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)（Chong Zhang, ETH Zurich）与 [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)（Huy-Quang-Dao）—— BlinkMimic 派生自它们；MIT 声明全文见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 与 [`LICENSE`](LICENSE)。

**参考方法**

- **SuperMimic**（Liao et al.）—— 本配方所属的 model-based learner 家族。
- **SHAC**（Xu et al., 2022）—— 短时域 actor-critic + 学习到的世界模型。
- **BeyondMimic**（Liao et al., 2025）—— 单动作导出器使用的 ONNX / 部署布局。
- **Muon**（Jordan et al., 2024）—— 策略与世界模型使用的优化器。

**库与仿真器**

- [mjlab](https://github.com/mujocolab/mjlab) 与 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) —— 训练与 Sim2Sim 仿真。
- MuJoCo、NVIDIA Warp、PyTorch、ONNX Runtime、Eigen、CycloneDDS —— 各自许可证。
- Unitree SDK2 —— G1 机载接口。

**动作数据与重定向**

- [human-humanoid-tools](https://github.com/Roboparty/human-humanoid-tools)（Roboparty，Apache-2.0）—— G1 → RP1 重定向用的 HHT 机器人间 IK。
- [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)（Ubisoft La Forge）、[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed)、[KungfuAthlete](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot)、[XtremeMotion](https://github.com/Perkins729/OmniXtreme)、[MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode) —— 许可见下表。
- [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) 与 [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) —— 机器人描述。

**视频侧**

- [video2robot](https://github.com/27daiwu/video2robot)（姊妹仓库）—— 本身基于 [PromptHMR](https://github.com/yufu-wang/PromptHMR)（Meshcapade）与 [GMR](https://github.com/YanjieZe/GMR)，鸣谢与许可在该仓库内。

---

## 7. 许可证

本仓库代码 MIT，见 [`LICENSE`](LICENSE)；第三方组件的声明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。`assets/motions/kneel_crawl` 下的跪姿 / 爬行片段为 MIT。Python 依赖不随仓库分发，各自适用其许可证。G1 机器人模型为 BSD-3-Clause（Unitree）；RP1 模型适用 [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) 的许可；包内自带的 ONNX Runtime 为 MIT。

动作数据集：

| 数据集 | 用途 | 许可 |
|---|---|---|
| LAFAN1（[lvhaidong 重定向版](https://huggingface.co/datasets/lvhaidong/LAFAN1-G1)） | 训练 | CC BY-NC-ND 4.0（Ubisoft La Forge） |
| BONES-SEED（需申请，[数据集页](https://huggingface.co/datasets/bones-studio/seed)） | 训练（10000 段） | [BONES-SEED 许可](https://bones.studio/info/seed-license) |
| KungfuAthlete | 训练 + 极限测试 | Apache-2.0 |
| XtremeMotion（[OmniXtreme](https://github.com/Perkins729/OmniXtreme) 筛选子集） | 训练（14 段） | Apache-2.0（该仓库的许可） |
| MotionDecode | 行走 / 操作 / 舞蹈 / 地面测试 | 非商用访问条款 |

**训练权重。** `tools/download_data.sh` 拉取的预训练权重（不入库）以及你产出的任何权重或动作库都派生自上述数据集，**不受本仓库 MIT 许可覆盖**，适用其训练数据的条款（LAFAN1 的 CC BY-NC-ND 4.0 尤其排除商用）。`docs/static/videos/` 下的视频同理。若计划商用，请逐个数据集核对条款并取得必要授权。

<div align="right">

[English](README.md) | **中文**

</div>

# PartyMimic

**把一段舞蹈视频变成人形机器人策略，再打成一个能直接上机运行的 C++ 部署包 —— 从视频到仿真再到真机。**

输入一段真人跳舞的单目 MP4。PartyMimic 把动作重定向到机器人，训练一个全身跟踪策略，在仿真里验证整条部署链，最后打包成一个 C++ 程序：在机器人上编译一次，用原厂遥控器按键触发。离线流水线全程不连接机器人。

```
MP4 ── Video2Robot ──▶ NPZ（50 Hz）── 训练 ──▶ Sim2Sim ──▶ C++ 部署包 ──▶ 真机
```

PartyMimic 是**在优秀开源项目之上搭建的工程化流水线**，不是从零发明的方法。训练配方属于 SuperMimic 家族；代码派生自 [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)（其又基于 [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) 与 [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)）；仿真基于 [mjlab](https://github.com/mujocolab/mjlab) 与 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)；视频转动作来自我们的 [video2robot](https://github.com/27daiwu/video2robot)，它封装了 [PromptHMR](https://github.com/yufu-wang/PromptHMR) 与 [GMR](https://github.com/YanjieZe/GMR)。详见[致谢](#5-致谢)。请尊重原作者及其许可证。

## 演示

| | |
|---|---|
| [▶ G1 · 全身舞蹈](docs/static/videos/g1_dance.mp4) | [▶ G1 · 运动/行走](docs/static/videos/g1_locomotion.mp4) |
| [▶ G1 · 起立坐下（真机）](docs/static/videos/real_g1_sit_stand.mp4) | [▶ RP1 · 后空翻（真机）](docs/static/videos/real_rp1_backflip.mp4) |

更多视频、数据多样性分析、配方消融与留出集评测：[项目主页](https://roboparty.github.io/PartyMimic/)（`docs/index.html`）。

---

## 1. 项目介绍

### 流水线做什么

| 环节 | 内容 | 入口 |
|---|---|---|
| 视频转动作 | 单目 MP4 → 机器人 50 Hz 原生 NPZ | [video2robot](https://github.com/27daiwu/video2robot)（独立仓库，见 §2.1） |
| 导入 + QA | 运动学质量闸门；源文件不被修改 | `./partymimic.sh run <舞蹈>` |
| 训练 | 全身跟踪策略，默认 40000 轮，从仓库自带 G1 权重热启动 | 同上 |
| 选模 | 独立种子集复评，取平衡优先的最优候选 | 同上 |
| Sim2Sim | 在 MuJoCo 中跑部署链闭环：15 种工况 × 24 个初态 | 同上 |
| 打包 | 固定 C++ 模板 + `config.yaml` + 模型三件套 + 音乐 → zip | 同上 |
| 真机 | 机载编译一次，遥控器组合键武装 | `./build.sh`、`./start.sh` |

除最后一行外全部离线完成。**离线准入不等于真机结论** —— 见 [§3.5 遥控器操作](#35-遥控器操作) 中的上机安全说明。

### 核心功能

- **一条命令走完全程。** `./partymimic.sh run <舞蹈>` 依次执行导入 → 训练 → 选模 → 导出 → Sim2Sim → 打包 → 报告，在 tmux 中后台运行，可断点续训、幂等重跑。
- **单卡、分钟到小时级。** 36.9 s 的舞蹈在单张 RTX 4090 上约 1.5 小时训练完成；默认配方从 `tools/download_data.sh` 获取的预训练权重热启动。
- **是闸门，不是演示。** 只有 Sim2Sim 在 C++ 等价控制链（200 Hz PD + MuJoCo）上通过才出包；失败会阻断打包，而不是静默下发。
- **多舞蹈包。** 一个包最多 16 支舞，每支一个独立组合键；往已装好的包里加舞蹈不需要重新编译。
- **音乐始终与动作同步。** 音乐按动作的时间轴切片、保持音调地变速、逐帧对齐；不改变时间轴的精修则逐位保留原音轨。
- **可复现。** 每次运行冻结配置、记录输入哈希，并可用 `./pm snapshot` 生成可重建的复现快照。

### 支持机型

| 环节 | 支持的机器人 |
|---|---|
| 部署包（真机运行） | **Unitree G1** —— 29 自由度，Unitree SDK2 + CycloneDDS，机载 aarch64 电脑 |
| 训练 / Sim2Sim / 评估 | **Unitree G1**（29 自由度）、**RoboParty RP1**（28 自由度） |

视频侧支持更多机型，见 [video2robot 支持机型](https://github.com/27daiwu/video2robot/blob/main/README_CN.md#6-支持机型与输出格式)。

---

## 2. 环境部署

### 2.1 Video2Robot（视频转动作）

直接使用 [27daiwu/video2robot](https://github.com/27daiwu/video2robot)，按**它的** README 安装与配置 —— 两个 conda 环境、模型下载、PromptHMR / GMR 的配置都在那边，这里不重复。

```bash
git clone https://github.com/27daiwu/video2robot.git
cd video2robot            # 安装方式见该仓库 README
```

PartyMimic 只消费它的输出目录：

```
<数据根>/<舞蹈名>/partymimic/<舞蹈名>/<舞蹈名>.npz                    原始片段，50 Hz
<数据根>/<舞蹈名>/partymimic/<舞蹈名>_padded/<舞蹈名>_padded.npz      前后各 1 s 保持的训练片段
<数据根>/<舞蹈名>/partymimic/<舞蹈名>_crop/<舞蹈名>_crop.npz          可选的裁剪版
```

### 2.2 PartyMimic（训练与打包）

**环境要求**

- Linux x86_64（训练、Sim2Sim、打包都在 PC 上完成）
- NVIDIA GPU + CUDA 12.8 驱动（默认安装 torch 2.9.0 + warp-lang 1.16.0）
- [uv](https://docs.astral.sh/uv/)；Python 3.10–3.13 由 uv 自动准备
- 只有训练需要 GPU

```bash
git clone https://github.com/27daiwu/PartyMimic.git partymimic && cd partymimic
uv sync                    # mjlab、MuJoCo Warp、torch(CUDA 12.8)、onnxruntime 等
tools/download_data.sh     # 预训练权重 + G1 模型描述 + LAFAN1 动作 + RP1 网格与 MJCF（一次性，需联网）
./pm doctor                # 自检：venv、Sim2Sim 栈、C++ 模板、GPU、数据根目录
```

`tools/download_data.sh` 按 commit 固定来源、校验权重哈希，只下载公开产物，可重复执行。模型权重与数据集刻意不纳入本仓库 Git。

### 2.3 动作数据放哪里

Video2Robot 的产物按**舞蹈名**放在数据根目录下：

| 环境变量 | 默认值 | 内容 |
|---|---|---|
| `PM_DATASETS` | `~/motion_datasets/video` | `<舞蹈名>/partymimic/...`，一支舞一个目录 |
| `PM_AUDIO_DIR` | `~/motion_datasets/audio` | `<舞蹈名>.pcm` 或 `<舞蹈名>.wav`，16 kHz 单声道 16-bit（可选） |
| `PM_RESULTS` | `results/` | 运行产物、报告、部署包 |
| `PM_LIBRARY` | `library/` | 已准入模型，与 `results/` 解耦 |

Video2Robot 自己的数据根默认也是 `~/motion_datasets/video`，所以两者都用默认值时，`./video2robot.sh input.mp4` 的产物可以直接当舞蹈名 `input` 使用。若两个根目录不同，把项目目录链接进数据根即可：

```bash
mkdir -p ~/motion_datasets/video
ln -s ~/video2robot/mydance ~/motion_datasets/video/mydance    # 目录名 = 舞蹈名
```

PartyMimic 接受四种输入：舞蹈名、Video2Robot 项目目录、`partymimic/` 目录、单个 `.npz` 文件。它**不会**对已有片段重新重采样、裁剪或 padding：只接受 50 Hz 原生 NPZ，非 50 Hz 文件会被拒绝并提示回 Video2Robot 重新导出。

### 2.4 机载电脑（部署包运行环境）

只在机器人上需要，且需要先有部署包：

- aarch64、`g++` ≥ 7、`cmake` ≥ 3.16、Eigen3、Unitree SDK2 + CycloneDDS（安装在 `/usr/local`）
- ONNX Runtime：系统已安装则用系统的，否则用包里自带的 aarch64 版
- 不需要 root，运行时不需要联网

---

## 3. 快速开始

以下命令都在 PartyMimic 仓库根目录执行。示例舞蹈名：`mydance`。

### 3.1 视频转动作

在 Video2Robot 仓库里：

```bash
./video2robot.sh input.mp4     # -> <数据根>/input/partymimic/input/input.npz（50 Hz）
```

### 3.2 一键训练 + Sim2Sim + 打包

```bash
./partymimic.sh run mydance    # 等价写法：./partymimic.sh mydance
```

阶段：`import → train → select → export → sim2sim → package → report`。在 tmux 中后台运行；重跑同一条命令会从 `last.pt` 续训，已完成的阶段直接复用。

```bash
./partymimic.sh status mydance     # 轮次、评估分数、准入结果、包路径
./partymimic.sh logs mydance -f    # 跟随流水线日志
tmux attach -t pm1c-mydance        # 进入后台会话（Ctrl-b d 退出，不影响运行）
./partymimic.sh stop mydance       # 暂停（保留 last.pt）
```

产物在 `results/mydance/`（已被 git 忽略），部署包在 `results/mydance/runs/<run>/deploy/*.zip`。

### 3.3 多舞蹈打包

```bash
./partymimic.sh pack                 # 终端交互选择 1..16 支舞
./partymimic.sh pack mydance kun     # 或者直接点名
./partymimic.sh pack-info dist/<包名>.zip   # 不解压查看等级 / 按键 / 校验 / 体积
```

组合键自动分配（**永不使用 `L2+B`**，它是紧急阻尼）。输出 `dist/<包名>.zip` + `.sha256` + 准入记录，一个包最多 16 支舞。

### 3.4 机载编译与启动

```bash
# PC 上：看包，然后拷贝（IP / 用户名按实际）
./partymimic.sh pack-info dist/<包名>.zip
scp dist/<包名>.zip dist/<包名>.zip.sha256 unitree@<机器人IP>:~/

# 机载电脑上：校验 -> 解压 -> 编译 -> 启动
ssh unitree@<机器人IP>
sha256sum -c <包名>.zip.sha256 && rm -rf ~/pm_new && mkdir ~/pm_new \
  && unzip -q <包名>.zip -d ~/pm_new && cd ~/pm_new/partymimic_cpp
./build.sh --jobs 4        # 编译 + check + selfcheck，必须全 PASS
./start.sh                 # 启动服务：只监听，机器人不动
```

包里只有两个脚本，运维全部是 `start.sh` 的参数：

```
./start.sh --list          # 组合键 ↔ 舞蹈对照表
./start.sh --status        # 服务 / 状态 / 急停锁存 / 自启动 / 最近一次运行摘要
./start.sh --stop | --restart | --estop | --clear-estop
./start.sh --autostart [on|off|status]     # 用户级 systemd 服务，无需 sudo
./start.sh --export-logs   # -> export/partymimic_logs_<主机>_<时间>.tar.gz
./start.sh --mode check|hold|exit|clip2|clip4|dance
./start.sh --keytest       # 只监听并记录识别到的组合，永不武装
```

### 3.5 遥控器操作

```bash
./start.sh                 # 服务开始监听："程序启动成功"
# F1+F3        -> 进入舞蹈待选（只做准入检查，机器人不动）
# <该舞蹈组合键> -> 加载、播报、接管并播放
# 双击 START    -> 任何阶段中断，交还 WalkRun
# L2+B（≥0.1 s）-> 紧急阻尼（PASSIVE），独立通道
```

没有独立的执行键，也没有二次确认：`F1+F3` 之后按该舞蹈自己的组合键即开始。所有结束路径都会自动交还 WalkRun 并回到监听 —— 再按 `F1+F3` 即可，不用重启程序。

**首次上机：** 机器人先用原厂遥控器站稳在 WalkRun，吊带与急停在手。先 `./start.sh --mode hold`（接管后保持首帧再交还），再 `--mode exit`（验证运动中退出），最后跑完整舞蹈；模式之间先 `./start.sh --stop`。

安全第一：程序不会替你切换机器人的 FSM；且通过 Sim2Sim、ONNX 一致性与评估器**并不等于**动作在真机上安全。上机时保持安全距离。

---

## 4. 高级用法

标签说明：**默认** = 一键流水线的一部分；**可选** = 不传参不启用；**实验** = 可用，但会产出 `_EXPERIMENTAL` 等级的包，且不声称能提升跟踪效果。

### 4.1 动作预览与裁剪 —— 可选

```bash
./pm prepare mydance            # 只做导入 + 运动学 QA（一键流水线会自动做）
./pm preview mydance --video    # 预览视频 -> results/mydance/reports/mydance_preview.mp4
```

只想要其中几秒，就在 Video2Robot 侧裁剪 —— 存在裁剪版时 PartyMimic 会自动优先使用它：

```bash
./video2robot.sh crop mydance                              # GUI：I/O 设起止帧，S 保存
./video2robot.sh crop mydance --start 100 --end 600        # 无界面，按帧
./video2robot.sh crop mydance --start-time 8 --end-time 12 # 无界面，按秒
```

裁剪结果写到原动作旁边的 `<舞蹈名>_crop/`，不覆盖原件；对应的音乐在打包时按同一帧网格切出。然后用独立名字训练：

```bash
./partymimic.sh run mydance --use crop --name mydance_intro
```

（`--use raw` 强制使用未裁剪的原始版；`--name` 让裁剪模型单独成一个 run。）

### 4.2 动作精修 —— 可选 / 实验

```bash
./partymimic.sh postprocess mydance --profile conservative   # 只生成新的参考文件，不训练
./partymimic.sh run mydance --postprocess conservative       # 用精修后的参考训练
./pm postprocess mydance --pp-steps ankle,velocity,ground    # 单独选步骤
```

步骤（执行顺序固定）：`smooth, velocity, ankle, selfcol, contact, slip, root, ground`。Profile 包括 `conservative`（速度限幅 + 踝 roll 软限位，唯一有闭环正信号的组合）、`ground`、`contact`、`full`、`feasible*`（自碰撞重构，30 mm / 45 mm）、`refined*`（+ 关节映射修复）、`dynfeas*`、`contactret`（接触一致重定向）。源文件永不被改写；每次运行都断言硬不变量（帧数、50 Hz、接触时序、舞蹈节奏、关节限位、受保护的腾空窗口），任一失败则不落盘。前后对比见 `results/<舞蹈>/postprocess/<tag>/POSTPROCESS_<tag>.md`。

用精修参考训练的 run 一律按**实验**等级出包。

### 4.3 动力学可行性处理 —— 实验

参考动作里的跳跃如果不是物理可行的（人腾空的时间远长于骨盆升高所对应的时长），策略会尽力起跳、提前落地，然后在中途被终止。`dynfeas` 不去假装这些动作可达，而是重写这些窗口：

```bash
./pm postprocess mydance --profile dynfeas --pp-dyn-yaw 4 --pp-dyn-swing 0.3 --pp-dyn-tilt 25
./pm postprocess mydance --profile dynfeas_jump --pp-dyn-vz 1.0    # 改为弹道小跳
```

帧数、50 Hz、以及窗口外的所有帧逐位不变。代价是明确的：策略此后跟的是「落地版」动作，而不是原始重定向结果。自碰撞（`selfcol`）与平衡（`balance`，仅在 `feasible_dyn` 中）属于同一类可选步骤。

### 4.4 训练参数

默认值来自 `pipeline/configs/train/robust_d_v1.yaml`。需要改动时请复制成新文件，不要原地修改 —— 每次运行都会冻结一份配置副本与它的 sha256。

```bash
./partymimic.sh run mydance --iters 60000     # 偏离正式配方 -> 自动使用实验 run 名
./partymimic.sh run mydance --num-envs 2048   # 降低显存占用
./partymimic.sh run mydance --gpu 1
./partymimic.sh run mydance --eval-cfg staged_40k_v1   # 长程评估阶梯，随 run 记录
./partymimic.sh run mydance --no-gate         # 跳过短程闸门（-> 实验）
./partymimic.sh run mydance --smoke           # 100 轮，只验流程
./partymimic.sh run mydance --init-from checkpoints/g1_mlp.pt   # 热启动（或 <舞蹈>/<run>@<迭代>）
```

任何偏离正式配方的做法都会自动获得独立的 `exp_*` run 名，不会污染正式 run。研究工作流（`scripts/train.sh`、`--ref_enc xattn`、`--interface sparse5`、项目主页配方）见[在完整动作库上训练](#在完整动作库上训练)。

### 4.5 断点恢复与分阶段执行 —— 默认

```bash
./partymimic.sh stop mydance                  # 优雅停止，保留 last.pt
./partymimic.sh run mydance                   # 重跑同一条命令 = 幂等恢复
./partymimic.sh run mydance --iters 60000     # 或调大总轮次继续训练
./pm resume mydance --iters 60000
./partymimic.sh run mydance --from sim2sim    # 只做 export 之后的阶段
./partymimic.sh run mydance --only export
./partymimic.sh run mydance --stages train,select,export
./partymimic.sh stages                        # 列出阶段名
./partymimic.sh repack mydance                # 重新打包最终模型：不重训、不重评
```

| 阶段 | 内容 | 对应 `./pm` |
|---|---|---|
| `import` | NPZ 识别 + 运动学 QA（FAIL 阻断训练） | `pm prepare` |
| `train` | 训练 + 短程闸门 + 周期评估 | `pm train` |
| `select` | 硬复评 + 平衡优先选模 | `pm eval --select` |
| `export` | ONNX + PyTorch 一致性校验 + 部署资产 | `pm export` |
| `sim2sim` | 15 种工况 × 24 个初态闭环 | `pm sim2sim` |
| `package` | C++ 部署包（准入 PASS 才出包） | `pm package` |
| `report` | 训练分析 + 质量/回放报告 | `pm analyze`、`pm quality` |

### 4.6 Sim2Sim 与独立验证 —— 默认

Sim2Sim 跑的就是部署链本身（C++ 守卫等价实现 + 200 Hz PD + MuJoCo），是出包闸门：只有评估合格、ONNX 一致、Sim2Sim 通过三者同时满足，`pm/admission.json` 里的 `real_robot_admission` 才是 `PASS`。

`./pm validate` 是**独立的、仅报告**的闭环评估（18 种条件 × 16 个初态，CPU，约 6 分钟），不改变准入：

```bash
./pm validate mydance --run-id <run> --it <迭代>
./pm validate mydance --run-id <run> --it <迭代> --conds nominal --n-ref 8 --n-real 8 --procs 8
```

报告：`reports/UNIFIED_EVAL.md`。它把 **XY/yaw 锚定 14-link MPJPE**（平移与朝向对齐、保留 root 高度）与**全局轨迹误差**分开报告 —— 前者不能替代后者 —— 另外还有倾角、足底穿透、足滑、根漂移、力矩饱和及各工况的诊断。

### 4.7 音乐同步 —— 默认

把音频放到 `~/motion_datasets/audio/<舞蹈名>.pcm|wav`（16 kHz 单声道 16-bit；`ffmpeg -i song.mp3 -ar 16000 -ac 1 -f s16le song.pcm`）。或在打包时显式指定：`./partymimic.sh pack --dances mydance --music mydance=song.pcm`。

每个动作带一张时间轴计划（输出帧 → 源帧，`null` = 静音），记录在 `<名>.audio.json` 并随包元数据一起下发：

| 情形 | 音频结果 |
|---|---|
| 裁剪片段 | 只含该时间段的音乐，两端补静音，与动作逐帧对齐 |
| 局部变速 / 拉伸 | 保持音调地变速（WSOLA），不是重采样 |
| 不改变时间轴的精修 | 原音频逐位复制 |
| padded 训练片段 | 首尾保持段为静音 |

查看或重建不需要重新训练：`./pm audio mydance`（`--build` 重算，`--src` 更换来源）。音乐或灯光故障只写日志，不影响舞蹈本身。

### 4.8 打包细节 —— 默认

```bash
./partymimic.sh list                                   # 舞蹈库：来源、轮数、时长、等级、准入
./partymimic.sh pack --dances a,b,c                    # 1..16 支，自动分配组合键
./partymimic.sh pack --dances a,b,c --chords a:L1+A,b:L1+B,c:L1+X
./partymimic.sh pack --dances a,b,c --disable b        # 打进包里但默认关闭
./pm dance-entry <库名> --config <解压包>/partymimic_cpp/config.yaml   # 打印 YAML 块
./pm dance-entry <库名> --apply  <解压包>/partymimic_cpp               # 直接改包目录
```

第一支舞是 `F1+F3` 之后的默认舞蹈，其余各占一个组合键。往已装好的包里加舞蹈 = 拷贝 `assets/<名>/`（+ 音乐）+ 一段 YAML，然后 `./start.sh --restart`，**不需要重新编译**；C++ 代码里没有任何舞蹈与按键的对应关系。包等级取所有已启用成员里最差的一个：训练轮数不等于配方默认值、短程闸门未通过、或参考经过后处理，都会让成员变成 `EXPERIMENTAL`，整包随之继承（文件名后缀 `_EXPERIMENTAL`）。

### 4.9 日志分析 —— 默认

```bash
./start.sh --export-logs                                    # 在机器人上
./pm analyze mydance --run-id <run> --logs partymimic_logs_<主机>_<时间>.tar.gz
./pm analyze mydance                                        # 训练/评估分析
./pm quality mydance                                        # 动作质量 + 闭环回放四宫格视频
./pm replay mydance --run-id <run>                          # 只生成四宫格回放视频
```

运行目录里有 `run_report.json`（结果、退出原因、准入明细）、`field_summary.txt`（一页摘要）、`manifest.json`（版本与模型哈希）、`events.jsonl`（状态切换、故障、音乐与灯光事件）、`trace_compact.csv`（10 Hz，故障等关键 tick 总是保留）、`safety_clips.csv`、`dance_t0.json`，故障时还有 `fault_snapshot.json`。`log_mode: full` 额外保留 50 Hz 的 `trace.csv`、`obs.bin`、`state_stream.bin`（用于回放与 Sim2Sim 初态）。

### 4.10 可复现与测试 —— 可选

```bash
./pm snapshot mydance                          # git HEAD + 完整补丁 + 未跟踪文件 + 环境 + 输入哈希 + REPRODUCE.md
./pm snapshot mydance --verify                 # 在临时目录重建并校验
./pm-test                                      # Python 回归测试（流水线、打包、精修、音频等）
deploy/partymimic_cpp/dev/exit_paths.sh <build_dir> [场景...]   # C++ 退出路径回环，不连真机
```

### 在完整动作库上训练

除单支舞蹈之外，仓库里也包含在多个公开数据集上训练通用策略的方法与数据配方（LAFAN1、多样性筛选的 BONES-SEED 子集、KungfuAthlete、XtremeMotion，加上我们自己的跪爬动作 —— 41 小时、10745 段）。

```bash
tools/data/build_library.sh g1                 # 从公开来源构建 data/motions/g1_mix
bash scripts/train.sh logs/g1_s0 --robot g1mj --motion_dir data/motions/g1_mix --seed 0
uv run python -m partymimic.train -h           # 全部参数
```

留出集评测表、配方消融、数据多样性分析与评测协议见[项目主页](https://roboparty.github.io/PartyMimic/)。

---

## 5. 致谢

PartyMimic 建立在其他人的工作之上。下面把「代码继承」与「方法参考」分开列出：

**本项目代码派生自**

- [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)（Fuyi Chen）—— 直接上游。`src/partymimic/` 与 `tools/` 的部分代码来自它，MIT 许可。
- [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)（Chong Zhang，ETH Zurich）与 [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)（Huy-Quang-Dao）—— BlinkMimic 派生自这两个项目；它们的 MIT 声明已完整转载于 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 与 [`LICENSE`](LICENSE)。

**参考的方法**

- **SuperMimic**（Liao et al.）—— 本配方所属的 model-based learner 家族。
- **SHAC**（Xu et al., 2022）—— 带学习世界模型的短程 actor-critic。
- **BeyondMimic**（Liao et al., 2025）—— 单动作导出器使用的 ONNX/部署布局。
- **Muon**（Jordan et al., 2024）—— 策略与世界模型使用的优化器。

**库与仿真器**

- [mjlab](https://github.com/mujocolab/mjlab) 与 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp) —— 训练与 Sim2Sim 仿真。
- MuJoCo、NVIDIA Warp、PyTorch、ONNX Runtime、Eigen、CycloneDDS —— 均遵循各自的许可证。
- Unitree SDK2 —— G1 机载接口。

**动作数据与重定向**

- [human-humanoid-tools](https://github.com/Roboparty/human-humanoid-tools)（Apache-2.0）—— 用于 G1 → RP1 的 HHT 机器人间 IK。
- [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset)（Ubisoft La Forge）、[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed)、[KungfuAthlete](https://huggingface.co/datasets/LuluCao/KungfuAthleteBot)、[XtremeMotion](https://github.com/Perkins729/OmniXtreme)、[MotionDecode](https://huggingface.co/datasets/CMRobot/MotionDecode) —— 许可证见下表。
- [unitree_mujoco](https://github.com/unitreerobotics/unitree_mujoco) 与 [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) —— 机器人模型描述。

**视频侧**

- [video2robot](https://github.com/27daiwu/video2robot)（本项目的姊妹仓库）—— 其本身建立在 [PromptHMR](https://github.com/yufu-wang/PromptHMR)（Meshcapade）与 [GMR](https://github.com/YanjieZe/GMR) 之上，二者的致谢与许可证在该仓库中说明。

---

## 6. 许可证

| 范围 | 条款 |
|---|---|
| **本仓库代码**（`pipeline/`、`src/`、`tools/`、`deploy/partymimic_cpp/`、脚本） | MIT —— 见 [`LICENSE`](LICENSE)。派生部分保留其原有 MIT 声明。 |
| **第三方声明** | 逐字转载于 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。 |
| **`assets/motions/kneel_crawl` 中的跪爬动作** | 我们自己的，MIT。 |
| **Python 依赖** | 不在本仓库再分发；从各自的发行版按其许可证安装（Apache-2.0、BSD-3-Clause 等）。 |
| **Unitree G1 模型描述**（由 `tools/download_data.sh` 下载） | BSD-3-Clause。 |
| **RP1 模型**（`assets/rp1_28dof_mjlab`，网格由 `download_data.sh` 获取） | [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description) 的条款。 |
| **随包分发的 ONNX Runtime** | MIT，许可证文件在包内。 |

**动作数据集不受本仓库 MIT 许可证覆盖。** 它们由 `tools/download_data.sh` / `tools/data/build_library.sh` 下载，遵循各自条款：

| 数据集 | 用途 | 许可证 |
|---|---|---|
| LAFAN1（G1 重定向版由 [lvhaidong](https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset) 提供） | 训练（40 段） | CC BY-NC-ND 4.0 |
| BONES-SEED（[bones-studio/seed](https://huggingface.co/datasets/bones-studio/seed)，需申请） | 训练（10000 段） | [BONES-SEED license](https://bones.studio/info/seed-license) |
| KungfuAthlete | 训练 + Extreme 测试集 | Apache-2.0 |
| XtremeMotion（[OmniXtreme](https://github.com/Perkins729/OmniXtreme) 精选子集） | 训练（14 段） | Apache-2.0（该仓库的许可证） |
| MotionDecode | Loco / Mani / Dance / Ground 测试集 | 非商业访问条款 |

**训练权重。** 预训练权重（由 `tools/download_data.sh` 获取，不纳入 Git）以及你自己产生的 checkpoint 与构建出的动作库，都派生自上述数据集。它们**不**受本仓库 MIT 许可证覆盖，而遵循其训练数据的条款（尤其是 LAFAN1 的 CC BY-NC-ND 4.0，排除了派生制品的商业使用）。`docs/static/videos/` 中的视频同理。若计划商业使用，请逐一核对各数据集条款并在需要时取得授权。

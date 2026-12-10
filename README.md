# PartyMimic

把一段舞蹈（或任意全身动作）视频，变成人形机器人能跟着做的动作策略，并打成一个可以直接上机运行的 C++ 部署包。

完整流水线（前 6 步全部离线，不连接真机）：

```
MP4 → Video2Robot → NPZ → 策略训练 → Sim2Sim → C++ 部署包 → 真机运行
```

## 1. 项目介绍

**做什么。** 输入一段人类动作视频，流水线自动完成：视频转成机器人的参考动作（50 Hz 原生 NPZ）→ 训练一个全身跟踪策略 → 在仿真里验证整条部署链 → 导出 ONNX 与动作 → 打成部署包。真机上的动作由操作者用遥控器按键触发，流水线本身从不连接机器人。

**支持机型。**

| 环节 | 支持的机器人 |
|---|---|
| 部署包（真机运行） | Unitree G1（29 自由度，Unitree SDK2 + CycloneDDS，机载 aarch64 电脑） |
| 训练 / Sim2Sim / 评估 | Unitree G1、RoboParty RP1（28 自由度） |

**各步骤的作用。**

| 步骤 | 做什么 | 命令入口 |
|---|---|---|
| Video2Robot | 单目视频 → 机器人参考动作（NPZ，50 Hz） | 独立仓库，见第 2 节 |
| 策略训练 | 训练全身跟踪策略（默认 40000 轮，自适应短程闸门 + 自动续训） | `./partymimic.sh run` |
| Sim2Sim | 用部署链在仿真里跑 15 种工况 × 24 个初态，通过才允许打包 | 一键流水线内自动执行 |
| C++ 部署包 | 固定 C++ 模板 + `config.yaml` + 模型三件套 + 音乐 → zip | `./partymimic.sh pack` |
| 真机运行 | 机载编译一次，遥控器组合键启动舞蹈 | `./build.sh` / `./start.sh` |

产物都在 `results/<舞蹈名>/`（已被 git 忽略）；部署包在 `results/<舞蹈名>/runs/<run>/deploy/*.zip`，多舞蹈包在 `dist/`。

## 2. 环境部署

### 2.1 Video2Robot（视频转动作）

直接使用 [27daiwu/video2robot](https://github.com/27daiwu/video2robot)，按该仓库 README 安装和使用即可：

```bash
git clone https://github.com/27daiwu/video2robot.git
cd video2robot
# 依赖安装、模型下载、运行方式：见该仓库 README
```

PartyMimic 只消费它的输出目录：`<视频名>/partymimic/<视频名>/<视频名>.npz`。

### 2.2 PartyMimic（训练与打包）

**环境要求**

- Linux x86_64（训练 / Sim2Sim / 打包在 PC 上完成）
- NVIDIA GPU + CUDA 12.8 驱动（默认安装 torch 2.9.0 + warp-lang 1.16.0）
- [uv](https://docs.astral.sh/uv/)；Python 3.10–3.13（由 uv 自动安装）
- 在 RTX 4090 上，36.9 s 的舞蹈约 1.5 小时训练完（只有训练需要 GPU）

**安装**

```bash
git clone https://github.com/27daiwu/PartyMimic.git partymimic && cd partymimic
uv sync                    # mjlab、MuJoCo Warp、torch(CUDA 12.8)、onnxruntime 等
tools/download_data.sh     # G1 模型描述 + 40 段 LAFAN1 G1 动作 + RP1 网格与 MJCF（一次性，需联网）
./pm doctor                # 自检：venv、Sim2Sim 栈、C++ 模板、GPU、数据集根目录
```

**动作数据放哪里**

视频转换结果按「舞蹈名」放进数据集根目录（默认 `/home/unitree/motion_datasets/video`，可用 `PM_DATASETS` 改）：

```bash
mkdir -p ~/motion_datasets/video
ln -s ~/video2robot/<视频名> ~/motion_datasets/video/mydance     # 目录名 = 舞蹈名
```

**音乐（可选）**

想让机器人边跳边放音乐，把音频放到 `~/motion_datasets/audio/<舞蹈名>.pcm|wav`（16 kHz 单声道 16-bit）；不放就不带音乐，其它流程不变。裁剪 / 变速过的动作会自动裁出对应时间段的音乐。

### 2.3 机载电脑（部署包运行环境）

- aarch64、g++ ≥ 7、cmake ≥ 3.16、Eigen3、Unitree SDK2 + CycloneDDS（安装在 `/usr/local`）
- ONNX Runtime：系统已安装则用系统的，否则用包里自带的 aarch64 版
- 不需要 root，也不需要联网

## 3. 流水线使用方法

以一个新舞蹈视频 `input.mp4` 为例，从零到真机只需下面几步。命令都在仓库根目录执行，除非注明。

### 3.1 视频转换

在 Video2Robot 仓库里：

```bash
./video2robot.sh input.mp4        # 产出 input/partymimic/input/input.npz（50 Hz 原生 NPZ）
```

把它链接成数据集里的一支舞蹈：

```bash
ln -s ~/video2robot/input ~/motion_datasets/video/mydance
```

> 只接受 50 Hz 原生 NPZ；流水线不会替你重采样或重复裁剪。

### 3.2 动作预览与裁剪（可选）

```bash
./pm prepare mydance              # 导入 + 质量检查（一键流水线会自动做，这里只是单独看）
./pm preview mydance --video      # 预览视频：results/mydance/reports/mydance_preview.mp4
```

只想要其中一段（例如第 8–12 秒）：

```bash
PYTHONPATH=pipeline:src .venv/bin/python -m pmpipe.clip build \
  --src results/mydance/motions/mydance/mydance.npz \
  --out-dir results/mydance/motions --name mydance_clip --start 8 --end 12
```

片段会连同**同一时间段的音乐**一起生成（`mydance_clip.pcm`，前后补帧为静音），打包时自动带入。用这个片段训练：

```bash
./partymimic.sh run results/mydance/motions/mydance_clip/mydance_clip.npz --name mydance_clip
```

### 3.3 一键训练

```bash
./partymimic.sh run mydance       # 等价写法：./partymimic.sh mydance
```

自动依次完成：导入 → 训练 → 选模 → 导出 ONNX → Sim2Sim → 打包 → 报告。默认在 tmux 后台运行，断了重跑同一条命令会从 `last.pt` 续训，已完成的阶段不重做。

### 3.4 查看训练进度

```bash
./partymimic.sh status mydance     # 轮次、评估分数、准入结果、包路径
./partymimic.sh logs mydance -f    # 跟随日志
tmux attach -t pm1c-mydance        # 进入后台会话（Ctrl-b d 退出，不影响运行）
./partymimic.sh stop mydance       # 暂停（保留 last.pt）
```

训练完成后，部署包在 `results/mydance/runs/robust_d_v1/deploy/*.zip`。

### 3.5 多舞蹈打包

```bash
./partymimic.sh pack               # 终端里按编号选择 1..16 支舞
./partymimic.sh pack mydance kun   # 或者直接点名
./partymimic.sh pack-info dist/<包名>.zip    # 不解压看等级 / 按键 / 校验 / 体积
```

打包会自动分配舞蹈组合键（**永不使用 `L2+B`**，它是紧急阻尼）、生成 `config.yaml`、校验模型与音乐、跑开发机自检，输出 `dist/<包名>.zip` + `.sha256` + 准入记录。一个包里最多 16 支舞。

### 3.6 真机部署与真机验证（ARM64）

```bash
# PC 上：看包，然后拷贝（IP / 用户名按实际）
./partymimic.sh pack-info dist/<包名>.zip
scp dist/<包名>.zip dist/<包名>.zip.sha256 unitree@192.168.123.164:~/

# 机载电脑上：校验 → 解压 → 编译 → 启动
ssh unitree@192.168.123.164
sha256sum -c <包名>.zip.sha256 && rm -rf ~/pm_new && mkdir ~/pm_new \
  && unzip -q <包名>.zip -d ~/pm_new && cd ~/pm_new/partymimic_cpp
./build.sh --jobs 4                # 编译 + 校验 + 自检，必须全 PASS
./start.sh                         # 启动服务：只监听，机器人不动
```

`./start.sh` 的常用选项：`--list`（组合键 ↔ 舞蹈对照表）、`--status`、`--stop` / `--restart`、`--estop`、`--autostart`（开机自启动）、`--export-logs`。

### 3.7 遥控器操作与日志导出

```bash
./start.sh                         # 服务监听，"程序启动成功"
# 遥控器：F1+F3 进入舞蹈待选 → 按该舞蹈自己的组合键开始
# 运动中：双击 START 中断并交还 WalkRun；L2+B 紧急阻尼（PASSIVE）
./start.sh --list                  # 忘了某个舞蹈是哪个组合键
./start.sh --export-logs           # 导出日志 → export/partymimic_logs_<主机>_<时间>.tar.gz
```

把导出的 tar.gz 拿回 PC 分析：

```bash
./pm analyze mydance --logs partymimic_logs_<主机>_<时间>.tar.gz
```

**首次上机建议**：机器人先用原厂遥控器站稳在 WalkRun，吊带与急停在手；先 `./start.sh --mode hold`（接管后保持首帧再交还），再 `--mode exit`（验证运动中退出），最后跑完整舞蹈。

> 离线通过（Sim2Sim / ONNX 一致性 / 评估）**不等于**真机结论。第一次上机请保持安全距离。

---

更多技术资料（方法细节、指标口径、版本历史、消融实验、动作后处理与诊断工具、真机日志规范等）已归档到 [`docs/archive/README_v2.14.md`](docs/archive/README_v2.14.md)；项目主页见 [`docs/index.html`](docs/index.html)。

## 署名与许可

PartyMimic 派生自 [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)（其又基于 [supermimic_vibed](https://github.com/zita-ch/supermimic_vibed) 与 [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack)，均为 MIT），方法来自 SuperMimic、SHAC、BeyondMimic、Muon；仿真基于 [mjlab](https://github.com/mujocolab/mjlab) 与 [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp)；重定向使用 [human-humanoid-tools](https://github.com/Roboparty/human-humanoid-tools)（Apache-2.0）；机器人模型来自 Unitree G1（BSD-3-Clause）与 [Roboparty/rp1_description](https://github.com/Roboparty/rp1_description)。第三方声明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

代码采用 MIT 许可（[LICENSE](LICENSE)）；checkpoint、视频与动作库派生自上述数据集，遵循各自许可（LAFAN1：CC BY-NC-ND 4.0；BONES-SEED：其自有许可；KungfuAthlete / XtremeMotion：Apache-2.0；MotionDecode：非商业条款），不在 MIT 覆盖范围内。

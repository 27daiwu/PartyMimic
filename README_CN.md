<div align="right">

[English](README.md) | **中文**

</div>

# PartyMimic

**Video → Sim → Real：把一段舞蹈视频变成人形机器人策略和可部署的 C++ 程序包。**

本仓库是 [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic) 的工程扩展。
上游提供动作跟踪算法与训练配方；本仓库在其上补全从单目视频到真机的完整链路：
Video2Robot 导入、一键训练与选模、闭环仿真验证、C++ 真机部署、多舞蹈打包与音频同步。

```
MP4 ── Video2Robot ──▶ NPZ (50 Hz) ── 训练 ──▶ Sim2Sim ──▶ C++ 部署包 ──▶ 真机
```

## 效果展示

上游演示（非本仓库验证结果）：[G1 舞蹈](docs/static/videos/g1_dance.mp4) ·
[G1 行走](docs/static/videos/g1_locomotion.mp4) · [G1 起坐，真机](docs/static/videos/real_g1_sit_stand.mp4) ·
[RP1 后空翻，真机](docs/static/videos/real_rp1_backflip.mp4)。上游项目主页：[roboparty.github.io/PartyMimic](https://roboparty.github.io/PartyMimic/)。

## 1. 项目介绍

### 1.1 相对上游新增的能力

| 能力 | 上游 | 本仓库 |
|---|---|---|
| 跟踪算法与训练配方 | 原始实现（mjlab + MuJoCo Warp） | 原样使用，算法未改 |
| Video2Robot 导入 | 无 | 原生 50 Hz NPZ 输入 + 运动学 QA（[video2robot](https://github.com/27daiwu/video2robot)） |
| 一键训练与选模 | 手动运行训练入口 | `./partymimic.sh run`：导入 → 训练 → 选模 → 导出 → Sim2Sim → 打包 |
| Sim2Sim 验证 | 需要外部 `sim2real` 仓库 | 内置部署链闭环 Sim2Sim |
| C++ 真机部署 | 无 | 固定 `deploy/partymimic_cpp` 模板、`config.yaml`、遥控器组合键、guardian、退出策略 |
| 多舞蹈打包 | 无 | 模型库、`pack`（最多 16 支舞蹈，加舞蹈无需重新编译） |
| 动作精修与诊断 | 无 | 可选参考动作后处理、独立 `pm validate` 报告 |
| 音频同步 | 无 | 时间轴感知的音频（裁剪、变速、补齐），支持无音乐运行 |

### 1.2 流水线

| 阶段 | 内容 |
|---|---|
| 视频 → 动作 | 单目 MP4 → 原生 50 Hz NPZ（外部 Video2Robot 仓库） |
| 导入 + QA | 运动学质量门；源文件永不修改 |
| 训练 | 全身跟踪策略，默认配方 `robust_d_v1`，40,000 轮，从官方 G1 预训练模型热启动 |
| 选模 | 独立种子集上的硬复评，平衡优先选模 |
| Sim2Sim | 部署链闭环（等价 C++ 护栏、200 Hz PD、MuJoCo） |
| 打包 | 固定 C++ 模板 + `config.yaml` + 模型文件 + 可选音乐 → zip |
| 真机 | 机载电脑编译一次，遥控器组合键启动 |

最后一行之前全部离线执行。**离线准入不等于真机验证结论。**

### 1.3 硬件需求与实测环境

- **端到端流水线（Video → Sim → Real）已在 Unitree G1（29 DoF）上跑通；这不代表每个交付策略都通过了真机验证。**
- 训练 / Sim2Sim / 评估：Unitree G1，以及上游支持的 RP1。
- **实测环境：NVIDIA RTX 4090（24 GB）、x86_64 Linux、Intel Core i9-14900KF。** 对其他显卡和机型
  不作未经验证的兼容性承诺；不同显卡、动作长度或配方会改变实际数值。
- 上游支持的其他机器人属于上游结果，不算作本仓库的验证结论。

## 2. 环境安装

### 2.1 依赖

- 训练 / Sim2Sim / 打包：Linux x86_64
- NVIDIA GPU、CUDA 12.8 驱动（默认安装 torch 2.9.0 + warp-lang 1.16.0）
- [uv](https://docs.astral.sh/uv/)（管理 Python 3.10–3.13）
- 只有训练需要 GPU；Sim2Sim、打包与 C++ 编译可以在 CPU 上完成
- 机载电脑（部署）：aarch64、g++ ≥ 7、cmake ≥ 3.16、Eigen3、`/usr/local` 下的 Unitree SDK2 + CycloneDDS，
  ONNX Runtime（系统自带或随包提供的 aarch64 版本）；运行期无需 root、无需联网

### 2.2 克隆与安装

推荐浅克隆（使用项目不需要完整历史）：

```bash
git clone --depth 1 https://github.com/27daiwu/PartyMimic.git partymimic
cd partymimic
uv sync                        # mjlab、MuJoCo Warp、torch（CUDA 12.8）、onnxruntime 等
tools/download_data.sh         # 预训练权重 + G1 描述 + LAFAN1 片段 + RP1 网格（首次运行，需要网络）
./pm doctor                    # 自检：venv、Sim2Sim 环境、C++ 模板、GPU、数据目录
```

`tools/download_data.sh` 固定上游 commit 与 LAFAN1 数据集 revision、校验权重哈希，只下载公开文件，可重复执行。
权重与数据集不存放在本仓库中。可选的训练库由 `tools/data/build_library.sh` 构建，使用该脚本中固定的第三方
数据集 revision（2026-12-21 冻结）。原始训练运行未记录所有可选数据集的 revision，因此这些固定值使从该日期起的
下载可复现，不一定等同于原始训练时的快照。

### 2.3 Video2Robot（视频 → 动作）

安装与配置见 [27daiwu/video2robot](https://github.com/27daiwu/video2robot)。PartyMimic 只读取它的输出目录：

```
<数据根>/<舞蹈>/partymimic/<舞蹈>/<舞蹈>.npz                    原始片段，50 Hz
<数据根>/<舞蹈>/partymimic/<舞蹈>_padded/<舞蹈>_padded.npz      1 s 保持 + 片段 + 1 s 保持
<数据根>/<舞蹈>/partymimic/<舞蹈>_crop/<舞蹈>_crop.npz          可选的裁剪版本
```

### 2.4 数据目录

| 变量 | 默认值 | 内容 |
|---|---|---|
| `PM_DATASETS` | `~/motion_datasets/video` | `<舞蹈>/partymimic/...`，每支舞蹈一个目录 |
| `PM_AUDIO_DIR` | `~/motion_datasets/audio` | `<舞蹈>.pcm` 或 `.wav`，16 kHz 单声道 16-bit（可选） |
| `PM_RESULTS` | `results/` | 运行、报告、部署包 |
| `PM_LIBRARY` | `library/` | 已准入模型（独立于 `results/`） |

输入可以是舞蹈名、Video2Robot 项目目录、`partymimic/` 目录或单个 `.npz` 文件。流水线不会重采样或重新补齐：
输入必须是原生 50 Hz NPZ。

## 3. 使用流程

### 3.1 视频转动作

在 Video2Robot 仓库内执行：

```bash
./video2robot.sh mydance.mp4      # -> <数据根>/mydance/partymimic/mydance/mydance.npz（50 Hz）
```

### 3.2 一键训练、验证与打包

```bash
./partymimic.sh run mydance
```

阶段：`import → train → select → export → sim2sim → package → report`，在 tmux 后台运行。再次执行同一命令会在
`last.pt` 续训并跳过已完成阶段。Sim2Sim 准入通过后，最终模型自动登记到模型库。

产物：

| 内容 | 路径 |
|---|---|
| 运行目录（已忽略） | `results/mydance/` |
| 部署包 | `results/mydance/runs/<run>/deploy/*.zip` |
| 报告 | `results/mydance/runs/<run>/reports/` |
| 准入记录 | `results/mydance/runs/<run>/pm/admission.json` |

### 3.3 自动异常数据处理

训练由 `./pm` 自动监管：

- 自适应短程闸门：明显失败的训练在长程训练前停止；
- 数值异常（NaN / 坍塌 / 无改善）从训练日志检测，由监督器处理（从最近 checkpoint 重启、保留备份）；
- 周期评估与训练并行，选模使用独立种子集上的硬复评；
- Sim2Sim 或评估闸门未通过则拒绝打包。

### 3.4 选模、仿真验证与打包

```bash
./pm eval mydance --select          # 硬复评 + 平衡优先选模
./pm export mydance                 # ONNX + 一致性校验 + 部署资产
./pm sim2sim mydance                # 闭环 Sim2Sim + 准入记录
./partymimic.sh pack mydance        # 生成 C++ 部署包（需要准入通过）
./pm validate mydance               # 独立报告（不改变准入结果）
```

也可以一次打包多支舞蹈：

```bash
./partymimic.sh pack --dances mydance,mydance2
```

部署包由固定模板 `deploy/partymimic_cpp` 生成。未通过准入的舞蹈会被拒绝（`--allow-unadmitted` 只生成带
UNADMITTED 标记、仅供离线检查的包）。`pack` 还支持 `--root-name <dir>` 指定 zip 内唯一顶层目录；未指定时为
`partymimic_cpp/`，示例包使用 `partymimic_example/`。

### 3.5 真机部署

```bash
# PC 上：检查后拷贝（IP / 用户名按现场替换）
./partymimic.sh pack-info dist/<package>.zip
scp dist/<package>.zip dist/<package>.zip.sha256 unitree@<robot-ip>:~/

# 机载电脑：校验 → 解压 → 编译 → 启动
ssh unitree@<robot-ip>
sha256sum -c <package>.zip.sha256 && rm -rf ~/pm_new && mkdir ~/pm_new \
  && unzip -q <package>.zip -d ~/pm_new && cd ~/pm_new/<package-root>
./build.sh --jobs 4      # 编译 + check + 离线自检
./start.sh               # 启动服务：只监听遥控器，机器人不会移动
```

zip 内只有一个顶层目录；进入该目录（默认 `partymimic_cpp/`，示例包为 `partymimic_example/`）。
包内只有 `build.sh` 和 `start.sh` 两个脚本，其余操作都是 `start.sh` 的参数。
`./start.sh --uninstall` 会停止服务、移除用户级开机自启动服务并删除当前部署目录；不修改原厂服务。

### 3.6 遥控器

先用原厂遥控器让机器人站到 WalkRun 状态。

| 按键 | 作用 |
|---|---|
| `F1+F3` | 进入舞蹈选择并做实时准入检查（只读） |
| 该舞蹈自己的组合键 | 加载并播放舞蹈（组合键即启动键） |
| 双击 `START` | 任意时刻中断，立即交还 WalkRun |
| `L2+B`（≥ 0.1 s） | 运行中紧急阻尼（PASSIVE） |

原有安全保护全部保留，未新增额外的授权或确认流程。

## 4. 示例部署包

短版示例以 **GitHub Release** 资产的形式发布，不放在源码仓库中：

- `partymimic_example.zip` — 一个包，含两个短片段：`kun`（`L1+A`）与 `shuo_ai_ni`（`L1+B`）。解压到
  `partymimic_example/`；先按 `F1+F3`，再按对应舞蹈键。两个舞蹈共用一套 C++ 框架、一份 `config.yaml`、
  一份 `build.sh` 与一份 `start.sh`。

该示例使用最新正式 C++ 部署模板，支持一键编译、启动、遥控器选择及异常恢复。
该示例包**不附带版权音乐**；如需声音，自行添加本地音频文件并在 `config.yaml` 设置时间轴。
两个舞蹈均标记为 **EXPERIMENTAL**，且两个短片段均未上真机。

> 下载地址：https://github.com/27daiwu/PartyMimic/releases
>
> 仓库不包含第三方训练数据集、完整舞蹈、原始源视频、原始音乐或 SMPL-X 数据；仅包含 `THIRD_PARTY_NOTICES.md`
> 所述的自有小型动作集与合成测试 fixture。

**示例的验证状态**

| 示例 | 仿真 | 真机 |
|---|---|---|
| `kun` | 该短片段 Sim2Sim 通过 | 该短片段尚未上机；同一策略的较早全长运行出现过退出，**不是稳定可用策略** |
| `shuo_ai_ni` | 该短片段 Sim2Sim 通过 | 该短片段尚未上机；同一策略的较早全长运行完成过 |

两个短片段都在同一个包 `partymimic_example.zip` 中；状态会在该包的 Release 说明中写明。
未通过真机验证的策略不会被描述为稳定可用。短时长不自动获得再分发授权；授权存疑的素材暂不发布。
原有真机安全保护保持不变。

## 5. 常见问题、已知限制与安全说明

- **只在 RTX 4090 + Unitree G1 上完成相应实测。** 其他显卡与机型不作兼容性承诺。
- **离线准入不等于真机安全保证。** Sim2Sim、ONNX 一致性和评估器都可能通过而真机仍失败；
  请保持安全距离并遵循首次上机流程。
- **动作质量取决于源视频与重定向。** 策略无法完整观测全局平移；大幅根运动或高速旋转可能较难。
- **示例包不含音乐。** 音频可选，自行放入 16 kHz 单声道 16-bit 的 `.pcm` / `.wav` 文件。
- **首次上机**：先在 WalkRun 站立，准备安全绳与急停；依次执行 `./start.sh --mode check`、`hold`、`exit`、
  `clip2`、`clip4`，最后再跑完整舞蹈。

## 6. 致谢

感谢上游 [Roboparty/PartyMimic](https://github.com/Roboparty/PartyMimic) 及其贡献者，以及它所基于的项目：

- [BlinkMimic](https://github.com/fuyichen0725/blinkmimic)（Fuyi Chen，MIT）、[supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)、
  [InstantTrack](https://github.com/Huy-Quang-Dao/instantTrack) — 代码来源；许可声明见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
- [mjlab](https://github.com/mujocolab/mjlab)、MuJoCo、MuJoCo Warp、NVIDIA Warp、PyTorch、ONNX Runtime、Eigen、CycloneDDS、Unitree SDK2。
- [video2robot](https://github.com/27daiwu/video2robot)，基于 PromptHMR 与 GMR。
- 动作数据来源与许可：见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

## 7. 许可证

代码为 MIT — 见 [`LICENSE`](LICENSE) 与 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
预训练权重与生成的动作库派生自第三方数据集（LAFAN1 为 CC BY-NC-ND 4.0 等），不在本仓库 MIT 许可范围内。
`docs/static` 下的视频遵循其源数据条款。商业使用前请逐一核对各数据集条款。

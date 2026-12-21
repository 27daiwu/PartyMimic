# PartyMimic G1 真机部署模板 V2.5.0（纯 C++17，固定模板 + config.yaml，多舞蹈）

**本包不会自动连接或控制真机**：`./start.sh` 只监听遥控器，机器人要等你按键。离线结论（Sim2Sim / selfcheck）不是真机结论，等级与准入见包内 `PACKAGE_INFO.md`。

## 1. 结构：一个固定模板，一个 config.yaml

```
config.yaml            舞蹈 / 按键 / 音乐灯光 / 运行参数 / 测试模式（唯一的配置文件，也是打包模板）
assets/<舞蹈>/         policy.onnx  policy_params.txt  motion.bin（运行期加载；sha256 在内部清单 assets/manifest.sha256，自动维护）
audio/<舞蹈>.pcm       舞蹈音乐（16 kHz 单声道 16-bit；可选）
src/ include/ CMakeLists.txt third_party/onnxruntime/      固定 C++ 框架（所有包完全相同，只编译一次：./build.sh）
build.sh start.sh   （仅这两个脚本；运维全部是 start.sh 的参数）
```
单一可执行文件 `build/partymimic`：`service` / `runner` / `guardian` / `release` / `selfcheck` / `check` / `cfg` / `logtool`。

### config.yaml（严格解析：未知键、模型文件被改动、缺文件、按键冲突、YAML 错误都会让服务**拒绝启动**并写明原因；`audio:` 写错只给警告，舞蹈照跑）
```yaml
framework: V2.6.2              # 必须等于可执行文件版本
package: my_package
keys:
  prepare: F1+F3               # 进入舞蹈选择；再按某个舞蹈自己的组合键
audio:                         # 灯光：跳舞期间粉红 RGB(255,105,180)，整个舞蹈期间持续刷新；结束/异常退出后恢复 idle_color
  light: true
  idle_color: [0, 0, 255]
  light_refresh_s: 1.0
dances:                        # 第一项 = 默认舞蹈（服务启动即预热其 runner）；模型默认在 assets/<name>/，哈希在 assets/manifest.sha256
  - name: shuo_ai_ni
    trigger: L1+A              # 该舞蹈的启动键（先 F1+F3）
    run_s: 18.2                # 舞蹈窗口（动作时长向上取 0.1 s；有限正数且 <= runtime.max_run_s；V2.9 无固定 60 s 截断）
    audio:                     # 每个舞蹈独立；没有这块 = 不放音乐
      music: true              # 音乐开关
      pcm: shuo_ai_ni.pcm      # audio/ 内的文件名（16 kHz 单声道 16-bit 小端 .pcm，或同格式 .wav）
      offset_s: 0.0            # 同步偏移：音乐在舞蹈开始 + offset_s 时开始（负数提前，只能在前导 1 s 内）
      volume: 60               # 0~100，对音乐采样做软件增益，不改机器人系统音量（默认 60）
  - name: kun
    trigger: L1+X
    experimental: true         # 仅作标注
    run_s: 36.9
modes: [...]                   # check | hold | exit | clip2 | clip4 | dance（run_s: dance = 该舞蹈自己的窗口）
runtime: {...}                 # 运行参数（只保留生效的键，范围检查照旧）
```
- **加舞蹈 = 放模型三件套（+ 音乐）+ 改 YAML，不用重新编译**：`./start.sh --restart`。包由 `./pm package` / `./partymimic.sh pack` 生成时已自动写好；`assets/manifest.sha256` 不用手改（清单里没有的新舞蹈首次启动自动登记）。
- 可用键：`R1 L1 START SELECT R2 L2 F1 F3 A B X Y UP RIGHT DOWN LEFT`；加载键 ≥ 2 个键，彼此及与 `go` 不得相同或互相包含，不得含 START，不得同时含 L2 与 B。
- **固定、不可配置的保护**：双击 START = 交还 WalkRun；L2+B = 紧急 PASSIVE；e-stop 文件；guard / guardian / 失稳退出 / 88 N·m 限幅 / 前导冻结与末帧保持计时。
- 同一 config.yaml 的所有舞蹈必须共用机器人级参数（kp / kd / 关节限位 / 力矩与速度上限）：guardian 用同一份参数托住机器人，不一致则拒绝启动。
- 完整性：每个舞蹈三个文件的 sha256 在服务启动、runner 启动、**每次加载**时校验；进程间用「可执行文件 + config.yaml」哈希互认，服务启动后改动 config.yaml 或替换可执行文件 → 拒绝加载（只写日志，无语音）（改配置后需重启服务）。

## 2. 安装与现场操作（机器人先用原厂遥控器站稳在 WalkRun，FSM 802）
```bash
unzip partymimic_cpp_*.zip && cd partymimic_cpp      # 解压到全新目录（旧版本先 ./start.sh --stop）
./build.sh        # 一次性编译 + check + 离线自检（必须全 PASS，否则不要上机）；不需要网络，不连接机器人
./start.sh        # 默认完整舞蹈（dance 模式），直接武装，无菜单、无授权、无确认；其它：--mode check|hold|exit|clip2|clip4，./start.sh --list 列出舞蹈与模式
```
| 操作 | 作用 | 语音（**全部语音只有这 6 句**） |
|---|---|---|
| 启动 | 服务监听，预热全部舞蹈的 runner（默认舞蹈先，其余依次，`runtime.standby_max` 个） | “程序启动成功” |
| **加载键**（默认舞蹈 F1+F3；其它舞蹈各有自己的加载键） | 加载该舞蹈 + 实时准入检查（机器人不动）；通过后持续 READY。已预热的舞蹈约 0.3 s 到 READY（回环实测；机器人上更慢），未预热的冷启动慢约 +1.5–3 s | “检查中” → “舞蹈准备就绪”（检查失败**不说话**，原因在日志） |
| **L1+A** | 仅 READY 时：松开所有键 → 播报“开始舞蹈，请保持安全距离” → 播报完成（估计 12 字×0.30 s+0.3 s≈3.9 s，上限 `announce_max_s` 6 s）+ `announce_wait_s`（1.0 s）→ 接管并播放已加载的舞蹈 | “开始舞蹈，请保持安全距离” |
| **双击 START** | 任何阶段中断；接管前什么都不发，接管后立即请求 WalkRun 并确认（行为不变） | “急停” |
| **L2+B**（≥0.1 s） | 仅运行期：紧急 PASSIVE / 阻尼（独立通道，行为不变） | “阻尼模式” |
| 故障 / 失稳 / 正常结束 / 恢复失败 / 版本不一致 / 残留进程 | 自动请求 WalkRun，FSM 确认后报告，服务经 SETTLE 自动回 IDLE（可重复执行） | **不说话**：结果、原因、恢复状态见 `service.log`、`run_report.json`、`field_summary.txt` |
| `./start.sh --status / --stop / --restart / --estop / --clear-estop / --export-logs / --autostart [on\|off\|status]` | 状态 / 停服务（运行中立即交还 WalkRun，并清理残留旧进程）/ 重启 / 置位急停闩锁并停服务 / 清除闩锁 / 打包日志 / 开机自启动（仅启动待机服务，不自动接管或播放；用户级 systemd 服务 `partymimic`） | |
| `./start.sh --uninstall` | 停止服务（运行中先交还 WalkRun）、移除指向本目录的用户级开机自启动服务，然后删除当前部署目录（含 logs）；不修改原厂服务 | |

`--uninstall` 只面向解压后的部署目录。目录缺少包模板、是开发仓库/模板（含 `.git` / `dev/` / `analysis/`）、自启动单元指向其它目录或无法确认归属、服务未能安全停止/清理时，都会拒绝且保留部署目录。卸载会删除日志，需要时先 `./start.sh --export-logs`；若当前 shell 位于该目录，卸载后请 `cd ~` 或重开终端。

模式互相独立（任何顺序）：`check` 只读检查永不武装；`hold`/`exit` 冻结舞蹈第 0 帧；`clip2/clip4` 播前 2/4 s；`dance` 整段（前面补 1 s 冻结首帧，后面补 0.5 s 末帧保持，均不计入 `run_s`）。多个服务/残留进程：`./start.sh` 自动谨慎清理本框架的旧进程（控制锁被占用时绝不动，清不掉则拒绝启动）。

**语音规则**（`include/pm/tts.hpp`）：只播上面 6 句，白名单之外的一律不播（只写日志）；语音只在独立的 TTS 线程里发，永不阻塞控制 / DDS / guardian；队列最长 2 条，3 s 内相同的句子不重复播，“急停”“阻尼模式”插到最前并清掉排队的普通语句；没有 `voice` 配置项、不报舞蹈名（现场靠不同加载键区分，日志与 manifest 记录舞蹈）。

**音乐与灯光（V2.6.1，`include/pm/audio.hpp`，Unitree SDK2 `g1::AudioClient`：`PlayStream / PlayStop / LedControl`）**：全部由 `config.yaml` 管理，包内 `audio/` 放 PCM 文件。
- 每个舞蹈独立：`audio: {music: true|false, pcm: <audio/ 内文件名，默认 <舞蹈>.pcm>, offset_s: 同步偏移, volume: 0..100（默认 60）}`；顶层 `audio: {light: true|false, idle_color: [R,G,B], light_refresh_s: 1.0}`。格式 16 kHz 单声道 16-bit 小端 `.pcm`（或同格式 `.wav`）：`ffmpeg -i song.mp3 -ar 16000 -ac 1 -f s16le audio/song.pcm`。`volume` 对 PCM 采样做软件增益，不改机器人系统音量（语音播报不受影响）。
- 同步：runner 在接管后、控制循环前写一次 `<run>/dance_t0.json`（舞蹈第 0 帧的预测 `CLOCK_MONOTONIC` 时刻 = 接管 + lead_in）；服务进程（唯一持有音频客户端的进程）在 `t_dance0 + offset_s` 发出第一个 `PlayStream`（`offset_s < 0` 提前，仅限前导冻结段内；`> 0` 延后）。开发机回环实测：首包到达时刻相对 runner 实际执行的舞蹈第 0 帧 18.5 ms（偏移 ±0.5 s 时 519.3 / −479.7 ms），dance_t0 预测误差 18 ms（< 1 个 20 ms 控制节拍）；真机的音频服务内部缓冲延迟未测，需用 `offset_s` 标定。
- 独立线程：音频只在服务进程的两个工作线程里工作（一条只发 `PlayStream` 分块，一条发 `PlayStop / LedControl` 和读 PCM），公共接口只是加锁置标志（微秒级）；runner / guardian 控制环完全不碰音频。PCM 在服务启动时读入、校验、缩放并缓存在内存，按 0.5 s 分块、最多领先实时 2 s 推送（服务被杀时最多再响 2 s）。
- 灯光：接管时灯带粉红 RGB(255,105,180)，并且在整个舞蹈期间每 `light_refresh_s`（默认 1 s）重发一次，不会中途熄灭（刷新只计数，不逐条写日志）；任何结束路径（正常结束、START×2、L2+B、故障、runner 崩溃、服务停止、runner 失效保护 + 3 s 的硬超时）都先 `PlayStop` 再恢复 `idle_color`（默认蓝）；服务被 `kill -9` 时留下 `logs/audio_light.active`，下次服务启动恢复灯色。`hold / exit` 等冻结参考的模式不是舞蹈：不放音乐、不亮粉灯。
- 与语音：紧急语句（急停 / 阻尼模式）进入音频服务之前先停音乐（有界等待 0.5 s）；开始舞蹈的播报在接管前读完，音乐在接管后才开始（日志 `audio_music_start.tts_overlap` 记录是否仍有重叠）。同一次运行（以运行目录为键）只启动一次音乐，重复的 begin 被忽略；新运行开始时仍在放的上一次会先停掉。
- 故障：文件缺失 / 格式错 / `PlayStream` 连续 3 次失败 / `LedControl` 失败 / 音频服务不可达，只写日志（`service.log`、该次运行的 `events.jsonl` 中的 `audio_*` 事件（运行外的音频事件在 `logs/service_events.jsonl`）），舞蹈、遥控逻辑、语音、WalkRun 恢复完全不受影响；`config.yaml` 的 audio 写错只产生 WARN，不会让服务拒绝启动；`./build/partymimic check` 与 `selfcheck` 列出每个舞蹈的音乐文件状态。`./start.sh --no-audio` 关闭整个模块。

## 3. 准入、停止条件、日志
- 准入（加载时，FAIL 阻断 / WARN 只记日志）：lowstate 中断 · 状态越限 · 入场倾角 · 入场 FSM 不在 WalkRun 族 · 竞争控制器 · guardian 不在线 · 模型文件 sha256 ≠ config.yaml · 身份不一致 · 磁盘空间不足 …（详见 `EXIT_POLICY.md`）。**本程序不会替你切 FSM。**
- 立刻停止整个测试并 `./start.sh --export-logs`：任一次结果不是预期（`WALKRUN_RECOVERY_FAILED`、`FALLEN_PASSIVE`、`EMERGENCY_PASSIVE`、`HANDBACK_UNCONFIRMED` …）、`anomaly_summary.txt` 为 FAIL、现场异响抖动过热 → **L2+B**，再 `./stop.sh --estop`；机器人未回到 WalkRun 时不要靠近，用遥控器阻尼/断电。
- 每次运行 `logs/runs/<时间>/`（`logs/latest`）精简记录：`run_report.json`（结果、退出原因、准入明细、关键运控指标）、`field_summary.txt`（一页摘要）、`manifest.json`（版本 / 模型哈希 / config 哈希 / 运行参数）、`events.jsonl`（状态切换、异常原因、语音、音乐灯光；运行期服务事件并入）、`trace_compact.csv`（10 Hz 轨迹，故障 / 限位裁剪 / 新极值 tick 总是记录）、`safety_clips.csv`、`console.log`、`dance_t0.json`，故障时加 `fault_snapshot.json`（故障前 2 s 的 50 Hz）。`log_mode: full` 才保留 50 Hz `trace.csv` / `obs.bin` / `state_stream.bin`（逐 tick 回放 / Sim2Sim 初态）。服务级日志 `logs/service.log`、`service_events.jsonl`、`keys.log` 超过 4 MB 轮转；运行目录按 `log_keep_runs` / `log_max_mb` 轮转。
```bash
./start.sh --export-logs [目录]        # 一键打包全部日志 + config.yaml
build/partymimic logtool check logs/latest      # 完整性检查
build/partymimic logtool replay logs/latest     # 逐 tick 回放 Policy（按 manifest 里的舞蹈选模型）
build/partymimic check                          # config.yaml + 模型清单 assets/manifest.sha256 + 音乐文件 + 无旧包残留文件
```

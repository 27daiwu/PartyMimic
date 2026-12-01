# PartyMimic G1 真机部署模板 V2.5.0（纯 C++17，固定模板 + config.yaml，多舞蹈）

**本包不会自动连接或控制真机**：`./start.sh` 只监听遥控器，机器人要等你按键。离线结论（Sim2Sim / selfcheck）不是真机结论，等级与准入见包内 `PACKAGE_INFO.md`。

## 1. 结构：一个固定模板，一个 config.yaml

```
config.yaml            舞蹈 / 按键 / 模型路径 / 运行参数 / 测试模式（唯一的配置文件）
assets/<舞蹈>/         policy.onnx  policy_params.txt  motion.bin（运行期加载，sha256 记录在 config.yaml）
src/ include/ CMakeLists.txt third_party/onnxruntime/      固定 C++ 框架（所有包完全相同，只编译一次：./build.sh）
build.sh start.sh stop.sh ack.sh status.sh export_logs.sh   README.md EXIT_POLICY.md LOGGING.md SAFETY_AUDIT.md
```
单一可执行文件 `build/partymimic`：`service` / `runner` / `guardian` / `release` / `selfcheck` / `check` / `cfg` / `logtool`。

### config.yaml（严格解析：未知键、sha256 不符、缺文件、按键冲突、YAML 错误都会让服务**拒绝启动**并写明原因）
```yaml
framework: V2.3.0              # 必须等于可执行文件版本
package: my_package
keys:
  go: L1+A                     # 执行当前已加载的舞蹈（所有舞蹈相同）
dances:                        # 第一项 = 默认舞蹈（服务启动即预热其 runner）
  - name: shuo_ai_ni
    load: F1+F3                # 加载 + 实时检查该舞蹈的按键；之后持续 READY（无超时）直到 go
    run_s: 7.1                 # 舞蹈窗口（动作时长向上取 0.1 s；<= runtime.max_run_s <= 60）
    onnx: assets/shuo_ai_ni/policy.onnx
    params: assets/shuo_ai_ni/policy_params.txt
    motion: assets/shuo_ai_ni/motion.bin
    sha256: {…}                # 块映射：onnx / params / motion，各 64 位小写十六进制
  - name: kun
    load: F1+X                 # 第二个舞蹈：自己的加载键；执行键仍是 L1+A
    …
modes: [...]                   # check | hold | exit | clip2 | clip4 | dance（run_s: dance = 该舞蹈自己的窗口）
runtime: {...}                 # 原 site.conf 的全部键（同名、同范围检查、同默认值）
```
- **加舞蹈 = 放模型三件套 + 改 YAML，不用重新编译**：`./stop.sh && ./start.sh`。包由 `./pm package` / `./partymimic.sh bundle` 生成时已自动写好。
- 可用键：`R1 L1 START SELECT R2 L2 F1 F3 A B X Y UP RIGHT DOWN LEFT`；加载键 ≥ 2 个键，彼此及与 `go` 不得相同或互相包含，不得含 START，不得同时含 L2 与 B。
- **固定、不可配置的保护**：双击 START = 交还 WalkRun；L2+B = 紧急 PASSIVE；e-stop 文件；guard / guardian / 失稳退出 / 88 N·m 限幅 / 前导冻结与末帧保持计时。
- 同一 config.yaml 的所有舞蹈必须共用机器人级参数（kp / kd / 关节限位 / 力矩与速度上限）：guardian 用同一份参数托住机器人，不一致则拒绝启动。
- 完整性：每个舞蹈三个文件的 sha256 在服务启动、runner 启动、**每次加载**时校验；进程间用「可执行文件 + config.yaml」哈希互认，服务启动后改动 config.yaml 或替换可执行文件 → 拒绝加载并语音“版本不一致”（改配置后需重启服务）。

## 2. 安装与现场操作（机器人先用原厂遥控器站稳在 WalkRun，FSM 802）
```bash
unzip partymimic_cpp_*.zip && cd partymimic_cpp      # 解压到全新目录（旧版本先 ./stop.sh --stale）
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
| `./stop.sh [--estop|--stale]` / `./status.sh` / `./ack.sh` | 停服务（运行中立即交还 WalkRun）/ 状态 / 仅清除操作员 `--estop` 闩锁 | |

模式互相独立（任何顺序）：`check` 只读检查永不武装；`hold`/`exit` 冻结舞蹈第 0 帧；`clip2/clip4` 播前 2/4 s；`dance` 整段（前面补 1 s 冻结首帧，后面补 0.5 s 末帧保持，均不计入 `run_s`）。多个服务/残留进程：`./start.sh` 自动谨慎清理本框架的旧进程（控制锁被占用时绝不动，清不掉则拒绝启动）。

**语音规则**（`include/pm/tts.hpp`）：只播上面 6 句，白名单之外的一律不播（只写日志）；语音只在独立的 TTS 线程里发，永不阻塞控制 / DDS / guardian；队列最长 2 条，3 s 内相同的句子不重复播，“急停”“阻尼模式”插到最前并清掉排队的普通语句；没有 `voice` 配置项、不报舞蹈名（现场靠不同加载键区分，日志与 manifest 记录舞蹈）。

## 3. 准入、停止条件、日志
- 准入（加载时，FAIL 阻断 / WARN 只记日志）：lowstate 中断 · 状态越限 · 入场倾角 · 入场 FSM 不在 WalkRun 族 · 竞争控制器 · guardian 不在线 · 模型文件 sha256 ≠ config.yaml · 身份不一致 · 磁盘空间不足 …（详见 `EXIT_POLICY.md`、`SAFETY_AUDIT.md`）。**本程序不会替你切 FSM。**
- 立刻停止整个测试并 `./export_logs.sh`：任一次结果不是预期（`WALKRUN_RECOVERY_FAILED`、`FALLEN_PASSIVE`、`EMERGENCY_PASSIVE`、`HANDBACK_UNCONFIRMED` …）、`anomaly_summary.txt` 为 FAIL、现场异响抖动过热 → **L2+B**，再 `./stop.sh --estop`；机器人未回到 WalkRun 时不要靠近，用遥控器阻尼/断电。
- 每次运行 `logs/runs/<时间>/`（`logs/latest`）：`run_report.json`、`anomaly_summary.txt`、`trace.csv`、`obs.bin`、`state_stream.bin`、`manifest.json`（含该舞蹈的 sha256 与 config 期望值）…，详见 `LOGGING.md`。
```bash
./export_logs.sh [目录] [--light]        # 一键打包全部日志 + config.yaml
build/partymimic logtool check logs/latest      # 完整性检查
build/partymimic logtool replay logs/latest     # 逐 tick 回放 Policy（按 manifest 里的舞蹈选模型）
build/partymimic check                          # config.yaml + 每个舞蹈的 sha256 + 无旧包残留文件
```

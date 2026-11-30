# PartyMimic G1 真机部署包 V1.8.0（纯 C++17，完整部署 + 真机数据采集）

> **V1.8.0（B 线部署修复；只改部署端，不训练，模型/数据/控制律不变；依据 V1.6.1 实机 logs.zip：板上同时运行着旧 V1.6 的 service/guardian/standby-runner 与新 V1.6.1 的同名进程，共用 `runner_status.json`/`TRIGGER`/`GO`/`guardian.alive`/控制锁，造成“未授权”“检查失败”“准备就绪”交错播报、哈希失败的 runner 与 READY 的 runner 状态混在一起）**
> 1. **版本一致性**：打包时生成唯一**包 ID**（`sha256(框架 + 资产 + 部署配置 + 生成的配置)[:16]`）编译进可执行文件（`version.hpp`），同时写入 `PACKAGE_ID.json`、`config/site.conf`（`package_id` 行）、`PACKAGE.SHA256`（整包文件清单，不含 site.conf）。`service / runner / guardian / release` 启动时互相校验（可执行文件 ↔ PACKAGE_ID.json ↔ PACKAGE.SHA256（脚本 / 资产 / modes.conf / version.hpp）↔ site.conf ↔ 启动我的进程 `--expect-id`），**不一致或目录里混有旧包遗留文件（如 `authorize.sh`、`src/authz.cpp`、`config/authz.conf`）一律拒绝**：日志 `VERSION MISMATCH …`，退出码 2，语音“**版本不一致**”。`build.sh` 先用 `PACKAGE.SHA256` 校验整个目录；`./start.sh` 先跑 `partymimic seal`。未封装的开发机构建（包 ID `dev-unsealed`）只允许 `--sim`，真机一律拒绝。`partymimic version|seal|procs` 三个只读子命令可随时查询。
> 2. **准入失败 ≠ READY**：runner 只在**全部准入项 PASS（n_fail=0）**时写 `ready_ok`；service 只采信**本 runner（pid + 包 ID）**的状态与 `run_report.json`（外来状态记 `CRITICAL … IGNORED`），本次加载一旦出现 `BLOCKED/REFUSED/REPORTED`，之后的任何 `READY` 都被忽略；`package_identity` 作为准入项记入 `admission.json`/`ready.json`；standby runner 启动时就校验冻结哈希，不符立即 REFUSED（service 记录并拒绝 F1+F3，语音“版本不一致”，不再无谓重启）；`TRIGGER`/`GO` 文件带 `runner_pid`，不是给我的就不用也不删。
> 3. **旧进程残留**：`/tmp` 级单实例锁（service 与 guardian 各一把，不再依赖会被替换的 `logs/`）；service 启动时扫描 `/proc`，**只处理本框架**（可执行文件名 `partymimic` 且子命令 ∈ service|runner|guardian|release、同一用户；真机目标=所有非 sim 实例，`--sim`=同一 logs 目录）；`./start.sh`（`partymimic procs --cleanup`）与 `./stop.sh --stale` 做**谨慎清理**：控制锁被占用时**什么都不动**；先停 service（SIGTERM，永不 SIGKILL）、runner、guardian，guardian/runner 在 SIGTERM 无效且控制锁空闲时才 SIGKILL，**每一步都用 /proc 复核**；清不掉则拒绝启动。运行中每 3 s 复扫：发现残留/外来进程或自己的可执行文件/`PACKAGE_ID.json` 被替换 → 拒绝 F1+F3/L1+A、取消 READY 的 runner（未下发任何指令），语音“**存在残留进程**”/“版本不一致”。`guardian_ok()` 只认自己启动的 guardian（pid + 包 ID），runner 只认同一 service 的 guardian；guardian 退出时不再删除别人的心跳文件；同一秒起的两个 guardian 日志不再同名。
> 4. **语音与状态一致**：READY 语音只来自带 ready_ok 的本 runner 状态；BLOCKED 里哈希/版本类失败播“版本不一致”，其它“检查失败”；`run result=` 摘要每个 run 只记一次；“未授权”短语不存在（selfcheck 7m 检查）。
> 5. **DDS 生命周期（§16 规则全覆盖）**：`Tts` 的 AudioClient 初始化失败时不再 `reset()`（泄漏到进程结束）；`Link` 对第二个不同 domain/iface 的构造直接抛错（SDK 单例会静默沿用第一个网络）；S36 增加静态规则、guardian/runner 写者周期压力、整进程 4 轮启停。
> 6. **保留不变**：guardian、运行时失稳退出（参考感知 + 硬上限）、双击 START、L2+B、e-stop 文件、88 N·m 限幅、F1+F3 / L1+A 操作、无任何人工授权/口令（V1.6.1 原则）。**请解压到全新目录**（或先 `./stop.sh --stale`）；`build.sh` 会拒绝混装目录。
> 7. 验证（全部 loopback/`--sim`，未连真机）：`partymimic selfcheck`（7m 包身份 / 残留 / 语音）；`dev/exit_paths.sh <build> identity admission_fail residue dds …`（S46–S48 + S36 加固）；`./pm-test`。


> **V1.6.1（部署热修复，只改部署端；不训练，模型/数据/控制律不变；依据 V1.6 实机三次加载检查 PASS 但被人工授权阻断、READY 提前退出）**
> 1. **取消人工授权门及其全部依赖**：删除 `authorize.sh`、`config/authz.conf`、`src/authz.cpp`、`partymimic authz/envelope` 子命令、口令 `I-ACCEPT-UNVALIDATED`、`--confirm-protection` / `--i-confirm-protection` / `--accept-unvalidated` / `--yes`、授权有效期与模型/动作哈希登记、“验证包络”判定、语音“未授权”。**没有新增任何人工确认/审批/授权机制**（`ack.sh` 也不再提问）。
> 2. **`./start.sh` 直接启动完整舞蹈服务**（mode `dance`，已武装），不读 stdin、无任何额外操作；除只读的 `--mode check` 外所有模式都直接武装。旧参数 `--yes / --accept-unvalidated / --skip-order / --no-remember` 被忽略并提示。
> 3. **READY 无超时**：F1+F3 加载并检查策略（实时准入）成功后一直保持 READY，直到 L1+A（执行）或双击 START（取消）；删除 runner 的 120 s `READY_TIMEOUT` 与服务侧 READY 期限。（V1.6 实机“READY 提前退出”的两个原因：未授权时服务只起只读 check runner，约 1.5 s 后退出；以及 120 s 超时。）
> 4. **L1+A**：播报“开始执行”，播报完成后再延迟 `announce_wait_s`（0.5 s）→ 重新确认前提 → 接管并执行完整舞蹈（同 V1.6）。
> 5. **结束后一律回到 IDLE，可重复执行**：正常结束、双击 START、可恢复故障、以及不可恢复结束（倒地 / L2+B 急停 / 状态不可信 / WalkRun 恢复失败 / 升级）都进入 `SETTLE` 后**自动**回 `IDLE`（无 `HOLD`，无需 `ack.sh`）。可恢复结束需 WalkRun 确认 + 姿态安静 + 锁释放 + guardian 就绪；不可恢复结束只等 runner 退出 + 锁释放 + guardian 就绪（超时 `settle_timeout_s` 也回 IDLE）。机器人是否可以再次运行由**下一次 F1+F3 的实时准入**（FSM 在 WalkRun 族、姿态、e-stop 文件、锁、guardian…）自动判定，不安全则“检查失败”。服务自己因升级写下的 e-stop 闩锁在 settle 后由服务自己清除；操作员用 `./stop.sh --estop` 建的闩锁仍由 `./ack.sh`（无提问）清除。
> 6. **保留**：运行时失稳保护（参考感知 + 硬上限）、Guardian、双击 START 交还 WalkRun、L2+B 急停、e-stop 文件、88 N·m 限幅、`site.conf max_run_s / max_authority` 数值上限、入场 FSM/姿态准入。
> 7. 验证：x86 dev 构建 `selfcheck`（7i 无授权标志 / 7l 无授权设计）；`dev/exit_paths.sh v161`（普通 `./start.sh --sim`、READY 保持 135 s、L1+A 整段舞蹈、重复运行、START×2、runner 被杀后回 IDLE 再运行）以及原有 S1–S44 场景；全程只用 `--sim` 回环，**未连接真机**。

> **V1.6（A 线 2/2：依据 logs(7) 真机三次完整舞蹈日志）**
> 1. **“开始执行”播报完成后再等 0.5 s 才接管**（`site.conf announce_wait_s`，默认 0.5，范围 0–5 s）。流程：F1+F3 检查 → L1+A（松键）→ 服务播报“开始执行”→ **播报完成** → 等 `announce_wait_s` → **重新确认接管前提** → 接管并起舞。语音服务没有“播放完成”回调（`TtsMaker` 在请求被接受后即返回，SDK 例程也是返回后 `Sleep`）：完成时刻 = `TtsMaker` 返回 + 估算语音时长（`announce_s_per_char` 0.30 s/字 + 0.3 s，“开始执行”约 1.5 s），**上限 `announce_max_s` = 4 s（从播报开始算，绝不无限等待）**；语音不可用/被拒 → 视为已完成。**等待期间机器人没有被接管（runner 处于 `GO_WAIT`：只监控，没有锁、没有 writer、不发任何 RPC）**；双击 START、L2+B、e-stop 文件（急停：此时尚未接管，所以表现为**取消且不下发任何指令**，e-stop 闩锁保持到 `./ack.sh`，下一次 F1+F3 会被 `estop_file_absent` 拦住）、服务 SIGTERM、guardian 失联、lowstate 超时(>0.25 s)、倾角/不静止、FSM 离开 WalkRun 集合、出现竞争写者、控制锁被占 → **取消**（run_report `CANCELLED_BEFORE_TAKEOVER`，rc 7，服务回 IDLE，语音“已退出”或“检查失败”）。事件日志 `events.jsonl`：`announce_begin / announce_done / wait_begin / wait_end / cancel(reason)`。
> 2. （**V1.6.1 已删除**）**现场授权独立配置 `config/authz.conf`**（与模型/动作资产、`site.conf` 分离）。新包随附**空文件 = 未授权**：服务 **NOT ARMED**（F1+F3 仍完整只读检查；L1+A 不动作并语音“**未授权**”）。由人在现场显式登记：`./authorize.sh --phrase I-ACCEPT-UNVALIDATED --confirm-protection [--mode dance] [--hours 24]`（等价 `./start.sh --authorize …`；全部是命令行参数，**没有任何交互提问**）。登记行绑定 `policy.onnx` sha256、`motion.bin` sha256、模式、参考模式、最大窗口、最大 authority、主机、有效期（默认 24 h，最长 168 h）、口令摘要和包构建（可执行文件/配置哈希）：换模型/换动作/重编译/改配置/换模式/换机器/过期 都会失效。`./start.sh --revoke [--mode M]` 撤销，`--authz-show` 查看；服务启动时还会**自行复核**该文件（手敲命令行 + `--accept-unvalidated` 也绕不过）。`--sim` 开发回环里 `--yes --accept-unvalidated` 仍可武装（仅供开发测试）。
> 3. **start.sh 无任何交互输入**（不读 stdin，`< /dev/null` 不阻塞）；默认完整舞蹈；`--revoke / --dry-run / --list / --sim` 保留。
> 4. **日志计数修复**：真机第一次运行 `dropped_states:48784` → `LOG_DROPPED` FAIL 是**误报**：pre-roll 环形缓冲在 READY 等待期间按设计滚动覆盖最旧样本，旧代码把每次覆盖都记成 `dropped_states`。V1.6 把“环淘汰”（`state_ring_evicted`，设计内）与“流式阶段真实溢出”（`dropped_states`）分开计数，并修了 writer 每轮上限的“先取后判”丢 1 条、begin_stream 时环已满导致接管后头几个样本丢失；`lowstate_lost_est` 口径改为按 1 kHz/ms tick 解释并给出控制窗口内最大到达间隔。详见 `LOGGING.md` §8。
> 5. **跟踪/倾角统计去遗留语义**：trace 新增 `dance_frame`（= `ssb_frame − lead_in_frames`，前导为负）、`dance_t`、`seg`（0 前导/1 舞蹈/2 末帧保持/3 暂停参考）；`run_report.tracking_segments` 分别给出 前导 / 舞蹈 / 末帧保持 / 接管首 tick 统计；`TILT` 判定改为**参考感知**：报告 实测倾角、参考倾角、重力方向偏差，仅当偏离参考或超绝对硬上限才 FAIL（阈值取自运行时判据 `tilt_judge_config`）。**真机三次日志中“最大倾角 0.42 rad > 0.40 FAIL”是舞蹈本身的前倾（参考倾角 0.40），偏差仅 0.02 rad。**


> **V1.5.1（部署热修复，依据首次真机 CHECKING 阶段崩溃日志 `logs.zip`）**
> 1. **DDS 崩溃根因与修复**：日志 `EntityDelegate::prevent_callbacks(): Assertion 'false' failed`（SIGABRT/134，F1+F3 之后 1.3 s，CHECKING 阶段）。CycloneDDS-C++ 0.10.2 在**销毁一个带 data_available 监听器的 DataReader 时恰好有回调在途**会断言（回调线程持有最后一个引用，自己跑析构）。旧代码每次 F1+F3 / L1+A 都**新建并销毁** 3 个临时 reader（`rt/lowcmd` 厂家服务 ~500 Hz，必然有回调在途）。现在：**进程内任何 DDS 实体都不再被销毁**（常驻监视 reader + 10 s 滚动历史做流量判别，回调只持有共享的 Core，`Link` 析构只“停用回调并把实体寄存到进程生命周期的墓地”）；`dev/dds_stress` 复现了同一断言并验证修复（600 次扫描 + 60 次 Link 创建/销毁循环无崩溃）。
> 2. **预热 runner**：服务启动时（以及每次运行结束回到 IDLE 后）就启动一个 STANDBY runner：硬性拒绝检查、参数/动作加载、DDS 连接与监视、ONNX 加载、推理预热都已完成，**不持有锁、无命令 writer、不发任何 RPC**。F1+F3 只写触发文件，runner 随即做实时检查（最近 1 s 滚动历史、GetFsmId、guardian、冻结哈希**并行全量复算**）→ 准备就绪；L1+A 之后的 GO 复核 / ARM 预检（前向 0.3 s 窗口）/ 接管 / 退出流程**不变**。每次运行仍是全新进程（Policy 历史、上一动作、参考索引重建）。预热 runner 异常退出 → 自动重启（退避，3 次快速失败后停用并回退到冷启动）；F1+F3 时没有预热 runner 则走原冷启动流程。`--no-standby` 可关闭。
> 3. **start.sh**：默认加载**完整舞蹈**（`dance`），没有交互式测试类型菜单（`--mode`/`--list` 保留）。未验证包络采用**一次性现场授权**：第一次键入 `I-ACCEPT-UNVALIDATED`，二进制写入绑定“本包构建（含可执行文件哈希）+ 模式 + 窗口 + 主机”的记录（`auth/`，默认 24 h，最长 168 h）；之后启动不再询问。换包/重新编译/改 site.conf、modes.conf/换模式 → 重新询问；`./start.sh --revoke` 撤销；`--no-remember` 恢复每次询问。site.conf 不能授予授权；无有效授权时仍是 NOT ARMED（F1+F3 做完整只读检查，L1+A 无效）。
> 4. **解压即可执行**：zip 里所有脚本 0755（含文件类型位和目录条目）；脚本启动时给同目录脚本补 +x，丢权限位的解压工具也能 `bash start.sh`。
> 5. **计时**：`plan_timeline()` 单一函数规划 前导冻结 + 整段动作 + 末帧保持，runner、selfcheck 7k 与打包器共用；日志里打印 `timeline:` 一行，manifest.json 记录 `planned_total_s / failsafe_s / covers_whole_dance`。
> 6. 策略、冻结哈希、控制律、安全阈值、88 N·m 限幅、guardian、双击 START、L2+B、WalkRun 优先恢复、SETTLE/HOLD 状态机均**未改**。
>
> **P5.3**（依据 P5.2 完整舞蹈三次实机日志）：① **可恢复退出自动回 IDLE，无需 `ack.sh`**；② 修复 guardian 正常退出被误判 CRITICAL（误杀 runner 的 post-exit 记录）；③ 排查“>95% 指令裁剪”：**主因是 Policy 本身输出越限的踝目标，部署端安全门把目标裁到限位内使踝力矩少于训练**（详见 `P5_3_ANALYSIS.md`，在 `results/p5/`）；④ `running` 模式默认补 1 s 前导冻结（复现训练片段）；⑤ 实验选项 `--torque-ff`（默认关）；⑥ 日志统计分开 Policy 原始输出 / 裁剪后指令 / 实际位置 / 参考，并修正“触发帧未计入最大倾角”。Policy、控制律、安全阈值、急停、WalkRun 优先恢复、遥控器操作与语音均不变（仅新增 1 句“可再次开始”）。
>
> **服务状态机（新）**：正常完成 / 手动退出 / **可恢复**异常退出（WalkRun 已确认，原因不是 ESTOP·L2+B·倒地·状态不可信·FSM 被改）→ `SETTLE`：等 **WalkRun(500/801/802) 确认 + 姿态安静（倾角<0.15 rad、|gyro_xy|<1.5 rad/s 持续 1 s）+ 控制锁释放 + guardian 就绪**，满足后自动回 `IDLE`，语音“可再次开始”，**可直接再次 F1+F3 / L1+A，不需要 `ack.sh`**；20 s 内不满足 → `HOLD`（原因写明缺哪一项）。**不可恢复**（紧急被动、倒地、WalkRun 恢复失败、退出未确认、runner 崩溃由 guardian 接管、通信/状态异常等）仍进入 `HOLD`，必须检查后 `./ack.sh`。**任何情况下都不会自动接管**：回到 IDLE 后仍要重新 F1+F3 → READY → L1+A。每次运行都是新的 runner 进程（Policy 历史、上一动作、参考帧索引全部重建，日志 `policy_state_reset` 记录并校验“clean”）。

> **P5.2 紧急修复**（现场 `logs(3).zip`）：`check` 模式在没有运动授权时，runner 仍套用运动准入门，3 次 F1+F3 全被 `REFUSED`（rc=2），又被误记成 `CRASH_NO_REPORT`。修复：① `check` 是纯只读模式（runner 以 `--check-only` 启动，永不接管、不加运动授权门）；② 删除模式间顺序依赖，历史 PASS/FAIL 仅供参考；③ 授权只问一次（hold=YES，未验证=I-ACCEPT-UNVALIDATED）；④ 拒绝写 `REFUSED` 报告和真实原因；⑤ 回归覆盖所有模式的真实 `start.sh` 入口。Policy、控制律、安全阈值、急停、WalkRun 恢复、日志均未改。

**冻结**：Policy = `robust_d it12000`（sha256 `06f02449…3b01`），参考动作 `motion.bin`、`policy_params.txt`、控制律、安全阈值、WalkRun 退出策略均不变；本阶段不训练、不搜参。
本阶段新增：① 统一的**测试模式表**（`config/modes.conf`）和一步启动；② **完整日志系统**（见 `LOGGING.md`）；③ `status.sh` / `export_logs.sh`。
**本包不会自动连接或控制真机**：`./start.sh` 只监听遥控器，机器人要等你按键。

当前真机证据（用户提供）：稳定接管 3/3 PASS、WalkRun 正常恢复 3/3 PASS；**主动退出与动态舞蹈尚未验证**；足底穿透（原生 MuJoCo 17.4 mm，门槛 5 mm）仍超标——舞蹈类模式必须吊带保护。

## 1. 安装（机载电脑 aarch64，约 1–3 分钟，不连接机器人）
```bash
unzip partymimic_cpp_p5.zip && cd partymimic_cpp
./build.sh        # 编译 + 离线自检（selfcheck 必须全 PASS，否则不要上机）
```

## 2. 现场操作（机器人先用原厂遥控器站稳在 WalkRun，FSM 802）
```bash
./start.sh                      # V1.5.1：默认完整舞蹈（dance），无菜单；其它模式：./start.sh --mode hold|exit|clip2|clip4|check ；./start.sh --list
```
**各模式互相独立：任何模式、任何顺序都可以直接启动，没有前置条件，不需要 `--skip-order`。** `logs/mode_pass.jsonl` 的历史 PASS/FAIL 只用于记录和菜单提示，**绝不作为启动条件**。

**没有授权 / 确认步骤（V1.6.1）：** `./start.sh` 直接武装（`check` 除外）。保护全部是自动的：F1+F3 实时准入、guardian、运行时失稳退出、双击 START、L2+B、e-stop 文件。
| 模式 | 说明 |
|---|---|
| `check`（只读检查） | 永不武装；F1+F3 只做检查，**绝不下发电机指令**，L1+A 无效 |
| `hold` `exit` `clip2` `clip4` `dance`（默认） | 直接武装，无任何额外操作；舞蹈类模式仍建议吊带/急停在手（现场安全做法，程序不再询问） |
`--dry-run` 只打印将要启动的参数。

| 操作 | 作用 | 语音 |
|---|---|---|
| 启动 | 服务监听 | “服务已启动” + 模式名（仅检查/保持测试/退出测试/舞蹈二秒/舞蹈四秒/完整舞蹈） |
| **F1+F3** | 加载 Policy + 实时准入检查（机器人不动）；通过后**持续保持 READY，无超时** | “正在加载” → “准备就绪” 或 “检查失败” |
| **L1+A** | 仅 READY 时：松开所有键 → 播报“开始执行” → **播报完成 + 0.5 s（announce_wait_s）→ 重新确认前提 → 接管** → 执行 → 自动交还 WalkRun；等待期间的任何取消/急停/故障都不接管 | “开始执行” → “执行完成” |
| **双击 START** | 任何阶段中断；接管前什么都不发，接管后**立即**请求 WalkRun 并确认 | “已退出” |
| **L2+B**（≥0.1 s） | 仅运行期：紧急 PASSIVE（独立通道，不经 WalkRun） | “紧急被动” |
| 故障 / 失稳 | 自动立即请求 WalkRun，FSM 确认后报告，服务自动回 IDLE（无 HOLD） | “异常已交还” / “恢复失败” |
| `./stop.sh [--estop]` / `./status.sh` / `./ack.sh` | 停服务（运行中立即交还 WalkRun）/ 状态 / 仅清除操作员 `--estop` 闩锁（无提问） | |

舞蹈类模式（`clip2/clip4/dance`）默认在舞蹈前冻结首帧 1 s（`site.conf lead_in_s`，复现训练片段；`run_s` 仍是舞蹈秒数）。实验选项 `./start.sh --mode clip2 --torque-ff`：目标仍裁在限位内，把训练等效力矩作为前馈发出（默认关，**未在真机验证**，需要未验证授权）。

## 3. 测试模式（`./start.sh --list`；建议顺序仅供参考，不强制）
| 模式 | 内容 | 期望结果 |
|---|---|---|
| `check` | 只读 F1+F3 检查 | READY，结果 `CHECK_PASSED`，admission 无 FAIL |
| `hold` | 接管后保持 SSB 第 0 帧 3 s（真机 3/3） | `COMPLETED`，WalkRun 确认 |
| `exit` | 保持第 0 帧最长 8 s，**运动中双击 START** 验证主动退出 | `EXITED_WALKRUN`（REMOTE_STOP），WalkRun 确认 |
| `clip2` / `clip4` / `dance` | 舞蹈前 2 s / 前 4 s / 整段 7.1 s（+0.5 s 冻结） | `COMPLETED`，WalkRun 确认 |
拒绝启动也是一条**结果**：runner 因参数/授权拒绝时写 `run_report.json`（`result=REFUSED`，`exit_reason` 为真实原因），不会再被记成 `CRASH_NO_REPORT`。

## 4. 准入条件（F1+F3 与 L1+A 复核；FAIL 阻断，WARN 只记日志）
**FAIL（阻断）**：lowstate 中断（无数据/<15 Hz/tick 不走）· 状态越过限位或护栏 · 入场倾角 ≥0.40 rad · 入场 FSM 不在 {500,505,801,802}（0/1 恒拒绝）或 GetFsmId 失败 · mode_machine 不符 · **有源竞争控制器**（`rt/user_lowcmd`/`rt/arm_sdk` 实际有流量）· 控制权锁/急停锁占用 · guardian 不在线 · policy/params/motion 的 sha256 不等于冻结值 · L1+A 时 FSM 与 READY 时不同 · **日志目录剩余空间 <100 MB 或日志无法打开（新增：记录不了的运行不开始）**。
**WARN**：lowstate 15–30 Hz、机器人未完全静止、推理 >15 ms、`rt/lowcmd` 无基线/无流量。
本程序**不会**替你切 FSM：先用原厂遥控进入 WalkRun。

## 5. 停止条件
**立刻停止整个测试、`./export_logs.sh`、回到离线分析（不要再试下一步）：**
- 任一次结果不是该模式的预期结果：`WALKRUN_RECOVERY_FAILED`、`FALLEN_PASSIVE`、`EMERGENCY_PASSIVE`、`HANDBACK_UNCONFIRMED`、`ARM_FAILED`、`CRASH_NO_REPORT`，或服务进入 HOLD；
- `anomaly_summary.txt` 为 FAIL（含 `LOG_DROPPED`/`PROCESS_CRASH`），或 WARN 中出现倾角 >0.25 rad、关节速度/力矩触顶、`CMD_NOT_FOLLOWED`（先看日志再决定是否重做同一模式）；
- 现场异常：异响、抖动、过热、支撑带受力异常、非预期姿态 → 立即 **L2+B**，再 `./stop.sh --estop`；
- 机器人未回到 WalkRun（语音“恢复失败”/“检查失败”）→ 不要靠近，用遥控器阻尼/断电，`./ack.sh` 之前先看 `logs/latest/`。

系统自动退出（无需人工）：推理/NaN/超时/看门狗/关节超速/力矩持续超载/通信中断/失稳（倾角>0.40，或>0.30 且角速度>8 rad/s 或倾角变化率>3 rad/s）→ 立即请求 WalkRun；倾角>1.0 rad（已倒地）→ PASSIVE。退出策略详见 `EXIT_POLICY.md`，安全门审计见 `SAFETY_AUDIT.md`。

## 6. 日志与导出
每次运行自动生成 `logs/runs/<时间>/`（`logs/latest` 指向最近一次）：`run_report.json`、`anomaly_summary.txt`（异常摘要）、`trace.csv`（逐 tick 完整记录）、`obs.bin`、`state_stream.bin`（接管前 5 s + 退出后 2 s 全速率 lowstate）、`events.jsonl`、`safety_clips.csv`、`exit_frames.csv`、`manifest.json`（程序/配置/policy/动作文件哈希）。格式与用法见 `LOGGING.md`。
```bash
./export_logs.sh                  # 一键打包全部日志 -> export/partymimic_logs_<主机>_<时间>.tar.gz (+ .sha256)；崩溃的运行会先自动补写报告
./export_logs.sh /media/usb       # 指定输出目录；--light 不含 obs.bin/state_stream.bin（只能快速浏览，不能回放）
build/partymimic logtool check logs/latest      # 完整性检查（机载，不连接机器人）
build/partymimic logtool replay logs/latest     # 逐 tick 回放 Policy（同机逐位一致；跨 aarch64/x86 ≤1e-5）
```
开发机分析（`partymimic_p5_analysis.zip`，numpy + onnxruntime）：`python3 analysis/pm_analyze.py <解压后的 run_dir> all`。

## 7. 常用参数与配置
`config/site.conf`：入场 FSM、语音、`max_run_s`/`max_authority`、退出与安全门阈值、`log_*`。**`max_run_s` 默认 12 s，不得超过编译期上限 `ABS_MAX_RUN_S`（60 s）；动作窗口 `run_s` 必须 ≤ `max_run_s` ≤ 60。比 12 s 更长的舞蹈：在 `site.conf` 显式写 `max_run_s <整段秒数>`（`./pm package` 会自动这样做并记入 `ADMISSION.json`），真机仍需 `--accept-unvalidated`；`lead_in_s` 的 1 s 冻结首帧在 `run_s` 之外。**`config/modes.conf`：测试模式表（唯一定义处）。
`./start.sh --help`；`--iface IFACE --entry-fsm N --foreground --no-tts --dry-run --sim`（`--sim` 仅开发机 loopback 机器人）；旧的 `--yes / --accept-unvalidated` 被忽略。
V1.6.1：任何结束（含不可恢复故障）后服务都自动回到 IDLE，不再有 HOLD / 确认；倒地后请先用原厂遥控器扶起并回到 WalkRun，下一次 F1+F3 的实时准入通过才会 READY。

## 8. 包内容（严格白名单，无 Python / 模型 XML）
```
build.sh start.sh stop.sh ack.sh status.sh export_logs.sh CMakeLists.txt
README.md LOGGING.md EXIT_POLICY.md SAFETY_AUDIT.md
config/site.conf config/modes.conf
src/*.cpp include/pm/*.hpp include/gamepad.hpp
assets/policy.onnx policy_params.txt motion.bin fk_chain.txt SHA256SUMS
third_party/onnxruntime/        ONNX Runtime 1.22.0 aarch64
```
单一可执行文件 `build/partymimic`：`service` / `runner` / `guardian` / `release` / `selfcheck` / `logtool`。

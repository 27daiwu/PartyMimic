#!/usr/bin/env bash
# PartyMimic 唯一运维入口（另一个脚本是 build.sh）。机器人先用原厂遥控器站稳在 WalkRun；服务只监听，遥控器按键后才会动：
#   F1+F3 进入舞蹈选择 → 该舞蹈自己的组合键（config.yaml 的 trigger）→ 准入、播报、接管、舞蹈、交还 WalkRun。双击 START = 交还 WalkRun，L2+B = 紧急阻尼。
# 用法: ./start.sh [选项]
#   （无参数）        启动服务，只打印一行结果：listening | monitor only | failed + 原因
#   --help            本说明
#   --status          服务 / 状态 / 守护进程 / 急停锁存 / 最近一次运行摘要
#   --stop            停止服务（舞蹈中则立即交还 WalkRun）并清理残留的旧进程
#   --restart         --stop 后重新启动（改 config.yaml 后用这个）
#   --estop           置位软件急停锁存（紧急阻尼通道）并停止服务；--clear-estop 之前不能再启动舞蹈
#   --clear-estop     清除急停锁存
#   --export-logs [目录]  打包日志（默认 ./export）→ partymimic_logs_<主机>_<时间>.tar.gz（+ .sha256）
#   --autostart [on|off|status]  开机自启动（用户级 systemd 服务名 partymimic，无需 sudo）：on（默认）= 安装并启用（可同时写入本次给的 --iface/--no-audio/--no-tts/--entry-fsm 等启动选项），
#                     off = 停止并移除，status = 查看。启用后开机即在后台监听（同样只监听，遥控器按键后才动）；--stop / --restart / --estop 对自启动服务同样有效
#   --uninstall       停止服务、移除指向本目录的开机自启动，并删除本部署目录（含 logs；只清理本程序；不影响原厂服务）
# 其它选项（测试/调试）: --list 键位与测试模式表  --mode M (check|hold|exit|clip2|clip4|dance)  --iface IFACE  --entry-fsm N  --foreground
#   --no-tts 不播语音  --no-audio 不放音乐/不亮灯  --no-standby 不预热  --keytest 只记录按键  --dry-run  --sim (开发机回环机器人)  --torque-ff/--no-torque-ff
#   专家: --run-s S  --ref running|paused  --authority A  --ramp-s S  --end-hold-s S
# 没有任何确认或授权步骤（从不读 stdin）。日志在 ./logs/。
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
chmod +x start.sh build.sh 2>/dev/null || true   # 解压工具丢失权限位时 `bash start.sh` 仍可用
BIN="${PM_BIN:-$HERE/build/partymimic}"; LOGS="${PM_LOGS:-logs}"; ESTOP=/tmp/partymimic_cpp_ESTOP
[ -f build/env.sh ] && . build/env.sh
IFACE=""; ENTRY=""; RUN_S=""; REF=""; AUTH=""; RAMP=""; ENDH=""; FG=0; NOTTS=""; NOAUD=0; SIM=0; MODE=""; LIST=0; EXPLICIT=0; DRY=0; FF=0; NOFF=0; NOSB=0; KT=0
ACTION=start; OUT="export"; AS_CMD=on; PASS=()
UNIT="${PM_AUTOSTART_UNIT:-partymimic}"; UDIR="$HOME/.config/systemd/user"
ORIG=("$@")
while [ $# -gt 0 ]; do case "$1" in
  --help|-h) sed -n 2,19p "$HERE/start.sh"; exit 0;;
  --status) ACTION=status;; --stop) ACTION=stop;; --restart) ACTION=restart;; --estop) ACTION=estop;; --clear-estop) ACTION=clear;;
  --uninstall) ACTION=uninstall;;
  --autostart) ACTION=autostart; if [ $# -gt 1 ] && [ "${2#--}" = "$2" ]; then AS_CMD="$2"; shift; fi;;
  --export-logs) ACTION=export; if [ $# -gt 1 ] && [ "${2#--}" = "$2" ]; then OUT="$2"; shift; fi;;
  --mode) MODE="$2"; shift;; --list) LIST=1;; --dry-run) DRY=1;; --keytest) KT=1;;
  --iface) IFACE="$2"; shift;; --entry-fsm) ENTRY="$2"; shift;; --run-s) RUN_S="$2"; EXPLICIT=1; shift;; --ref) REF="$2"; EXPLICIT=1; shift;;
  --authority) AUTH="$2"; EXPLICIT=1; shift;; --ramp-s) RAMP="$2"; shift;; --end-hold-s) ENDH="$2"; shift;;
  --torque-ff) FF=1;; --no-torque-ff) NOFF=1;; --no-standby) NOSB=1;;
  --sim) SIM=1;; --foreground) FG=1;; --no-tts) NOTTS="--no-tts";; --no-audio) NOAUD=1;;
  *) echo "未知参数 $1（./start.sh --help）"; exit 2;; esac; shift; done

svc_pid() { local p; p="$(cat "$LOGS/service.pid" 2>/dev/null || true)"; [ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo "$p" || true; }

# ---- 开机自启动：用户级 systemd 服务 $UNIT（~/.config/systemd/user/$UNIT.service）+ linger（开机无需登录即启动）。服务本身只监听，遥控器按键后才会动。
unit_state() { local x; x="$(systemctl --user is-active "$UNIT" 2>/dev/null)" || true; echo "${x:-unknown}"; }   # active | activating (waiting for the robot network, retrying) | inactive | failed
unit_active() { case "$(unit_state)" in active|activating|reloading) return 0;; *) return 1;; esac; }
unit_installed() { [ -f "$UDIR/$UNIT.service" ]; }
autostart_status() {
  if unit_installed; then
    echo "自启动  : 已安装（$UDIR/$UNIT.service），开机自启 $(systemctl --user is-enabled "$UNIT" 2>/dev/null || echo 否)，当前 $(unit_state)（activating = 正在等机器人网络/lowstate，5 s 重试），linger $(loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo '?')"
    local d; d="$(sed -n 's/^WorkingDirectory=//p' "$UDIR/$UNIT.service")"; [ "$d" = "$HERE" ] || echo "  注意：该服务指向 $d，不是当前目录 $HERE（在新目录重新执行 ./start.sh --autostart 即可改指向）"
  else echo "自启动  : 未安装（./start.sh --autostart）"; fi
}
do_autostart() {
  command -v systemctl >/dev/null 2>&1 || { echo "没有 systemctl：此系统不支持 systemd 自启动"; return 1; }
  case "$AS_CMD" in
    status) autostart_status; return 0;;
    off|remove|disable)
      if unit_installed || systemctl --user cat "$UNIT" >/dev/null 2>&1; then
        systemctl --user disable --now "$UNIT" >/dev/null 2>&1 || true   # 服务被停止时由 partymimic 自己交还 WalkRun（舞蹈中则立即交还）
        rm -f "$UDIR/$UNIT.service"; systemctl --user daemon-reload; systemctl --user reset-failed "$UNIT" >/dev/null 2>&1 || true
        echo "已移除开机自启动服务 $UNIT"
      else echo "自启动服务 $UNIT 未安装"; fi
      if [ -f "$HOME/.config/partymimic/linger_set_by_partymimic" ]; then loginctl disable-linger "$USER" 2>/dev/null && rm -f "$HOME/.config/partymimic/linger_set_by_partymimic" && echo "已恢复 linger 设置（本脚本启用的）"; fi
      return 0;;
    on|enable|"") ;;
    *) echo "用法: ./start.sh --autostart [on|off|status]"; return 2;;
  esac
  [ -x "$BIN" ] || { echo "尚未编译：先运行 ./build.sh"; return 1; }
  systemctl --user show-environment >/dev/null 2>&1 || { echo "用户级 systemd 不可用（需要登录会话或 loginctl enable-linger）"; return 1; }
  # 启动选项：本次命令行里除 --autostart 外的选项原样写进服务（例如 --iface eth0 --no-audio）；不写 --foreground（服务单元自己加）
  local args=() a prev=""
  for a in "${ORIG[@]}"; do
    if [ "$prev" = "--autostart" ]; then prev=""; case "$a" in on|off|status|enable|disable|remove) continue;; esac; fi
    prev="$a"
    case "$a" in --autostart|--foreground) continue;; esac
    args+=("$a")
  done
  mkdir -p "$UDIR" "$HOME/.config/partymimic"
  { echo "[Unit]"; echo "Description=PartyMimic dance service (remote-controller listener; moves the robot only after the remote chords)"
    echo "StartLimitIntervalSec=0"
    echo "[Service]"; echo "Type=simple"; echo "WorkingDirectory=$HERE"
    echo "ExecStart=/bin/bash $HERE/start.sh --foreground ${args[*]:-}"
    echo "Restart=on-failure"; echo "RestartSec=5          # 机器人网络 / lowstate 还没就绪时服务会自己退出，5 s 后重试，直到就绪"
    echo "KillMode=mixed"; echo "TimeoutStopSec=70     # 停止时 partymimic 会先交还 WalkRun（最长 25 s 等 runner）"
    echo "SyslogIdentifier=$UNIT"
    echo "[Install]"; echo "WantedBy=default.target"; } > "$UDIR/$UNIT.service"
  sed -i 's/ *#.*$//' "$UDIR/$UNIT.service"
  systemctl --user daemon-reload && systemctl --user enable "$UNIT" >/dev/null 2>&1 || { echo "启用失败：systemctl --user enable $UNIT"; return 1; }
  if [ "$(loginctl show-user "$USER" -p Linger --value 2>/dev/null)" != "yes" ]; then
    if loginctl enable-linger "$USER" 2>/dev/null; then touch "$HOME/.config/partymimic/linger_set_by_partymimic"; echo "已启用 linger（开机无需登录即启动用户服务）"
    else echo "警告：无法启用 linger：开机后要先登录一次才会启动；可执行 sudo loginctl enable-linger $USER"; fi
  fi
  echo "已安装并启用开机自启动服务 $UNIT（$UDIR/$UNIT.service）"; echo "  启动命令: ${ORIG[*]:-}（服务里 = start.sh --foreground ${args[*]:-}）"
  if [ -z "$(svc_pid)" ]; then systemctl --user start "$UNIT" 2>/dev/null && echo "已立即启动（日志 ./logs/service.log，journalctl --user -u $UNIT）"; else echo "当前已有手动启动的服务在运行（pid $(svc_pid)）：下次开机起生效；现在要切换到自启动服务请先 ./start.sh --stop 再 ./start.sh --restart"; fi
}

do_status() {
  local P L D; P="$(svc_pid)"
  if [ -n "$P" ]; then echo "服务    : 运行中 pid $P"; else echo "服务    : 未运行（./start.sh）"; fi
  command -v systemctl >/dev/null 2>&1 && autostart_status
  if [ -n "$P" ] && [ -f "$LOGS/state.json" ]; then
    if command -v jq >/dev/null 2>&1; then jq -r '"状态    : \(.state)  模式 \(.mode)  guardian \(.guardian_alive)  lowstate_age \(.lowstate_age_s)s  预热 \(.standby)\(if (.blocked // "") != "" then "  BLOCKED: " + .blocked else "" end)"' "$LOGS/state.json" 2>/dev/null || cat "$LOGS/state.json"
    else cat "$LOGS/state.json"; echo; fi
  fi
  [ -e "$ESTOP" ] && echo "急停锁存: 已置位（$(cat "$ESTOP" 2>/dev/null | cut -c1-40)）—— ./start.sh --clear-estop 清除" || echo "急停锁存: 无"
  D="$(grep '"dance_selected"' "$LOGS/service_events.jsonl" 2>/dev/null | tail -1 | sed -n 's/.*"dance":"\([^"]*\)".*/\1/p')"; echo "舞蹈    : ${D:-<尚未选择>}（最近一次舞蹈键）"
  L="$(readlink -f "$LOGS/latest" 2>/dev/null || true)"
  if [ -d "$L" ]; then echo "最近运行: $L"; [ -f "$L/field_summary.txt" ] && sed -n 1,12p "$L/field_summary.txt" | sed 's/^/  /'; fi
  tail -n 4 "$LOGS/service.log" 2>/dev/null | cut -c1-200 | sed 's/^/  | /' || true
}

do_stop() {   # 停服务（舞蹈中 = 立即交还 WalkRun，由 FSM 确认），再谨慎清理残留的旧 partymimic 进程（持有控制锁时什么都不动）
  local P rc=0 stopped=0; P="$(svc_pid)"
  if command -v systemctl >/dev/null 2>&1 && unit_installed && unit_active; then   # 自启动服务在跑：经 systemd 停止（SIGTERM → partymimic 交还 WalkRun），否则 systemd 不知道它被停了
    grep -q '"state":"RUNNING"' "$LOGS/state.json" 2>/dev/null && echo "注意：舞蹈进行中，现在停止并立即交还 WalkRun（请手持遥控器急停）。"
    systemctl --user stop "$UNIT" && echo "自启动服务 $UNIT 已停止（下次开机仍会自启动；永久取消用 ./start.sh --autostart off）" || rc=1
    P=""
  fi
  if [ -n "$P" ]; then
    grep -q '"state":"RUNNING"' "$LOGS/state.json" 2>/dev/null && echo "注意：舞蹈进行中，现在停止并立即交还 WalkRun（请手持遥控器急停）。"
    kill -TERM "$P"
    for _ in $(seq 1 60); do kill -0 "$P" 2>/dev/null || { echo "服务已停止"; stopped=1; break; }; sleep 1; done
    [ $stopped -eq 1 ] || { echo "60 s 内服务未退出（pid $P），详见 $LOGS/service.log。不强杀：runner 可能仍在交还控制。"; rc=1; }
  else echo "服务未运行"; fi
  if [ -x "$BIN" ]; then "$BIN" procs $([ $SIM -eq 1 ] && echo --sim) --cleanup || rc=1; fi
  return $rc
}

do_uninstall() {   # 只删除当前这个解压后的部署包及其用户级自启动服务；不碰原厂服务，也不碰开发仓库
  local D UD; D="$(cd "$HERE" && pwd -P)"
  [ -f "$D/CMakeLists.txt" ] && [ -f "$D/config.yaml" ] && [ -f "$D/src/service.cpp" ] && [ -d "$D/include/pm" ] || { echo "拒绝卸载：$D 不是 PartyMimic 部署目录（缺少模板文件）"; return 1; }
  if [ -e "$D/.git" ]; then echo "拒绝卸载：$D 是开发仓库，不是解压后的部署包"; return 1; fi
  if [ -d "$D/dev" ] || [ -d "$D/analysis" ]; then echo "拒绝卸载：$D 是开发模板（含 dev/ 或 analysis/），不是解压后的部署包"; return 1; fi
  case "$D" in /|"$HOME"|/home|/opt|/usr|/usr/local|/tmp) echo "拒绝卸载：目标目录不安全：$D"; return 1;; esac
  if unit_installed; then   # 同名 unit 若指向别的目录（或无法确认归属），删除它会误伤另一份安装
    UD="$(sed -n 's/^WorkingDirectory=//p' "$UDIR/$UNIT.service")"
    if [ -z "$UD" ] || [ "$(readlink -f "$UD")" != "$D" ]; then
      echo "拒绝卸载：自启动服务 $UNIT 指向 ${UD:-<无法确认>}，不是本部署目录 $D"; return 1
    fi
  fi
  echo "卸载：停止服务、移除开机自启动，并删除 $D"
  do_stop || { echo "卸载中止：服务未能安全停止/清理，未删除任何文件"; return 1; }
  AS_CMD=off
  if command -v systemctl >/dev/null 2>&1; then
    do_autostart || { echo "卸载中止：未能移除开机自启动服务，未删除任何文件"; return 1; }
  else
    rm -f "$UDIR/$UNIT.service"
    if [ -f "$HOME/.config/partymimic/linger_set_by_partymimic" ]; then loginctl disable-linger "$USER" 2>/dev/null && rm -f "$HOME/.config/partymimic/linger_set_by_partymimic"; fi
  fi
  rmdir "$HOME/.config/partymimic" 2>/dev/null || true
  cd /
  rm -rf -- "$D" || { echo "删除 $D 失败"; return 1; }
  echo "已卸载：服务与启动项已移除，$D 已删除。原厂服务未改动。"
  echo "如果当前 shell 位于该目录，请执行 cd ~ 或重新打开终端。"
}

do_export() {
  [ -d "$LOGS" ] || { echo "没有 $LOGS 目录：无可导出内容"; exit 1; }
  mkdir -p "$OUT"; local TS NAME ST D r n; TS="$(date +%Y%m%d_%H%M%S)"; NAME="partymimic_logs_$(hostname)_$TS"; ST="$(mktemp -d)"; D="$ST/$NAME"; mkdir -p "$D/logs"
  if [ -x "$BIN" ]; then   # 崩溃的运行也补出报告（离线，不连 DDS）
    for r in "$LOGS"/runs/*/; do [ -d "$r" ] || continue; grep -q '"timing"' "$r/run_report.json" 2>/dev/null || "$BIN" logtool finalize "$r" >/dev/null 2>&1 || true; done
  fi
  { printf "%-17s %-8s %-24s %-8s\n" 运行 模式 结果 异常等级
    for r in "$LOGS"/runs/*/; do [ -d "$r" ] || continue; n="$(basename "$r")"
      if command -v jq >/dev/null 2>&1 && [ -f "$r/run_report.json" ]; then printf "%-17s %-8s %-24s %-8s\n" "$n" "$(jq -r '.mode // "-"' "$r/run_report.json")" "$(jq -r '.result // "-"' "$r/run_report.json")" "$(jq -r '.anomaly.level // "-"' "$r/run_report.json")"
      else printf "%-17s %-8s %-24s %-8s\n" "$n" "-" "(无 run_report.json)" "-"; fi
    done; } > "$D/INDEX.txt"
  ( cd "$LOGS" && tar --exclude='latest' --exclude='*.pid' --exclude='*.lock' -cf - . ) | ( cd "$D/logs" && tar -xf - )
  cp -p config.yaml "$D/" 2>/dev/null || true
  { echo "导出 $(date -Is) $(whoami)@$(hostname)"; uname -a; df -h . | tail -1; [ -x "$BIN" ] && "$BIN" version; sha256sum config.yaml assets/manifest.sha256 2>/dev/null; } > "$D/INFO.txt"
  tar -C "$ST" -czf "$OUT/$NAME.tar.gz" "$NAME" && ( cd "$OUT" && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256" )
  rm -rf "$ST"
  echo "已导出: $OUT/$NAME.tar.gz（$(du -h "$OUT/$NAME.tar.gz" | cut -f1)，$(ls "$LOGS/runs" 2>/dev/null | wc -l) 次运行）"; cat "$OUT/$NAME.tar.gz.sha256"
}

case "$ACTION" in
  status) do_status; exit 0;;
  stop) do_stop; exit $?;;
  clear) rm -f "$ESTOP"; echo "急停锁存已清除（服务本身无需任何确认）。"; exit 0;;
  estop) echo "estop $(date +%s)" > "$ESTOP"; echo "急停锁存已置位"; do_stop; exit $?;;
  export) do_export; exit 0;;
  autostart) do_autostart; exit $?;;
  uninstall) do_uninstall; exit $?;;
  restart) do_stop || true; sleep 1
           if unit_installed && [ "$SIM" -eq 0 ] && [ $# -eq 0 ] && [ ${#ORIG[@]} -eq 1 ]; then   # 已安装自启动：重启 = 重启该服务（同一份启动选项）
             systemctl --user restart "$UNIT" && echo "已重启自启动服务 $UNIT（日志 ./logs/service.log）"; exit $?; fi;;
esac

[ -x "$BIN" ] || { echo "尚未编译：先运行 ./build.sh"; exit 1; }
chord_table() {   # 一次调用：prepare 键 + 每个舞蹈的触发键
  echo "  prepare   $("$BIN" cfg prepare)   -> 进入舞蹈选择（此时什么都不会加载或接管）"
  "$BIN" cfg dances | awk '{ if ($4==1) printf "  %-12s %-8s 窗口 %5ss%s\n", $1, $2, $3, ($5==1?"  [实验]":""); else printf "  %-12s 已停用 (enabled: false)\n", $1 }'
  echo "  START x2  -> 交还 WalkRun        L2+B  -> 紧急阻尼"
}
key_hints() {   # default start output: the fixed remote keys only (no dance table); the service logs the full table to $LOGS/service.log, ./start.sh --list prints it
  echo "  prepare   $("$BIN" cfg prepare)   -> 进入舞蹈选择（此时什么都不会加载或接管），再按该舞蹈自己的组合键"
  echo "  START x2  -> 交还 WalkRun        L2+B  -> 紧急阻尼"
  echo "  舞蹈 / 键位表: ./start.sh --list   （服务日志: $LOGS/service.log）"
}
if [ $LIST -eq 1 ]; then
  echo "遥控器顺序: F1+F3，松开，再按舞蹈键（每次 F1+F3 只选一个舞蹈）:"; chord_table; echo
  echo "测试模式 (./start.sh --mode M):"
  "$BIN" cfg modes | awk '{d=""; for(i=6;i<=NF;i++) d=d" "$i; printf "  %-6s %-8s %5ss %s\n",$1,$2,$3,d}'
  echo; echo "注意: 只有 L1+A 与原厂遥控器的关系在真机上验证过，其它组合键请先 ./start.sh --keytest 测试"; exit 0
fi
if [ -z "$MODE" ] && [ $EXPLICIT -eq 0 ]; then MODE=dance; fi
M_REF=""
if [ -n "$MODE" ]; then
  M_REF="$("$BIN" cfg modes | awk -v m="$MODE" '$1==m {print $2; exit}')"
  [ -n "$M_REF" ] || { echo "未知模式 '$MODE'（./start.sh --list）"; exit 2; }
fi
[ $SIM -eq 1 ] && IFACE=lo
ARGS=(); [ -n "$IFACE" ] && ARGS+=(--iface "$IFACE")   # 不给 --iface：服务自己找 192.168.123.x 网卡
[ -n "$MODE" ] && ARGS+=(--mode "$MODE"); [ -n "$ENTRY" ] && ARGS+=(--entry-fsm "$ENTRY"); [ -n "$RUN_S" ] && ARGS+=(--run-s "$RUN_S"); [ -n "$REF" ] && ARGS+=(--ref-mode "$REF"); [ -n "$AUTH" ] && ARGS+=(--authority-max "$AUTH")
[ -n "$RAMP" ] && ARGS+=(--ramp-s "$RAMP"); [ -n "$ENDH" ] && ARGS+=(--end-hold-s "$ENDH")
[ $SIM -eq 1 ] && ARGS+=(--sim); [ -n "$NOTTS" ] && ARGS+=("$NOTTS"); [ $NOAUD -eq 1 ] && ARGS+=(--no-audio); [ $FF -eq 1 ] && ARGS+=(--torque-ff); [ $NOFF -eq 1 ] && ARGS+=(--no-torque-ff); [ $NOSB -eq 1 ] && ARGS+=(--no-standby); [ $KT -eq 1 ] && ARGS+=(--keytest)
ARGS+=(--cleanup-stale)   # 服务谨慎清理本用户更旧的框架进程（SIGTERM + 校验；持有控制锁时绝不动），无法清理则拒绝启动
if [ $DRY -eq 1 ]; then echo "DRY-RUN: mode=${MODE:-custom} armed=$([ "$M_REF" = check ] && echo 0 || echo 1) service-args: ${ARGS[*]}"; exit 0; fi
mkdir -p "$LOGS"
if [ -n "$(svc_pid)" ]; then echo "服务已在运行（pid $(svc_pid)）：./start.sh --restart 或 --stop"; exit 1; fi
[ -e "$ESTOP" ] && echo "注意：急停锁存 $ESTOP 存在：F1+F3 被拒绝，直到 ./start.sh --clear-estop。"
for f in "$LOGS"/start_*.json; do [ -e "$f" ] || continue; p="${f##*/start_}"; p="${p%.json}"; kill -0 "$p" 2>/dev/null || rm -f "$f"; done
if [ $FG -eq 1 ]; then exec "$BIN" service "${ARGS[@]}"; fi
nohup "$BIN" service "${ARGS[@]}" > "$LOGS/service.out" 2>&1 &
PID=$!
# 本次启动的唯一结果（以 pid 为键）：服务自己做完全部检查（config.yaml、模型完整性、参数一致、身份、残留进程、guardian、lowstate）后写 logs/start_<pid>.json
RES=""
for _ in $(seq 1 50); do
  [ -f "$LOGS/start_$PID.json" ] && { RES="$(cat "$LOGS/start_$PID.json")"; break; }
  kill -0 "$PID" 2>/dev/null || break
  sleep 0.5
done
field() { echo "$RES" | sed -n "s/.*\"$1\":\"\([^\"]*\)\".*/\1/p"; }
if [ -z "$RES" ]; then
  if kill -0 "$PID" 2>/dev/null; then echo "FAILED: 25 s 内没有启动结果（pid $PID 仍在运行）: ./start.sh --status，tail $LOGS/service.log"; else echo "FAILED: 服务在报告结果前退出:"; tail -n 8 "$LOGS/service.out" | sed 's/^/  /'; fi
  exit 1
fi
case "$(field result)" in
  listening)    echo "OK: listening (pid $PID) - $(field reason)"; key_hints;;
  monitor_only) echo "OK: monitor only (pid $PID) - $(field reason)"; if [ $KT -eq 1 ]; then echo "  依次按每个组合键，然后: grep KEYTEST $LOGS/service.log"; fi;;
  *)            echo "FAILED: $(field reason)"; echo "  （详情: $LOGS/service.log）"; exit 1;;
esac
exit 0

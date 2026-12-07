#!/usr/bin/env bash
# DEV ONLY (never shipped): key control/exit paths of the C++ deployment on a LOOPBACK test robot (iface lo, domain 77). Never touches a real robot.
#   usage: dev/exit_paths.sh <build_dir> [scenario ...]      (build_dir contains partymimic and dev/sim_robot)
#   needs jq. Exit policy under test: EXIT_POLICY.md (WALKRUN at once / PASSIVE for fallen / emergency; confirmation by GetFsmId + stable window).
set -u
# P4 hardening: (1) only ONE instance may run (the scenarios share /tmp paths and DDS domain 77); (2) NO `pkill -f` on command-line patterns (it also killed the invoking
# shell whenever its command line contained "partymimic service ..."): test processes are found by exact process name AND resolved executable path of THIS build dir.
exec 9>/tmp/pm_exit_paths.lock; flock -n 9 || { echo "another dev/exit_paths.sh is already running (lock /tmp/pm_exit_paths.lock): refusing to run concurrently"; exit 3; }
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; B="${1:?build dir}"; shift || true
export PM_ROOT="${PM_ROOT_OVERRIDE:-$HERE}"; EXE="$B/partymimic"; SIM="$B/dev/sim_robot"   # PM_ROOT_OVERRIDE: run the scenarios on another package dir (assets/config), e.g. the DIY package
KEY_PREP=0xC0; KEY_GO=0x102;   # V2.6: F1+F3 = prepare (dance selection), L1+A = trigger of the first dance (config.yaml dances[].trigger)
KEY_START=0x4; KEY_NONE=0x0
PASS=0; FAILN=0
ok() { echo "  [PASS] $1"; PASS=$((PASS+1)); }
bad() { echo "  [FAIL] $1"; FAILN=$((FAILN+1)); }
check() { if ( eval "$2" ); then ok "$1"; else bad "$1  ($2)"; fi; }
SD=""; LG=""; SIMPID=""; SVCPID=""
setkeys() { echo "$1" > "$SD/keys"; }
press() { setkeys "$1"; sleep "${2:-0.5}"; setkeys $KEY_NONE; sleep 0.4; }
trig() { press $KEY_PREP ${1:-0.5}; press $KEY_GO ${1:-0.5}; }   # V2.6: F1+F3, release, the first dance's trigger chord (L1+A)
dclick() { setkeys $KEY_START; sleep 0.06; setkeys $KEY_NONE; sleep 0.08; setkeys $KEY_START; sleep 0.06; setkeys $KEY_NONE; }
waitfor() { local f="$1" pat="$2" t="${3:-20}"; for _ in $(seq 1 $((t*10))); do grep -q -- "$pat" "$f" 2>/dev/null && return 0; sleep 0.1; done; return 1; }
kill_test_procs() {   # kill only processes whose executable is exactly $EXE or $SIM of this run (never matches the caller's shell / unrelated commands)
  local sig="${1:--9}" p exe
  for p in $(pgrep -x partymimic; pgrep -x sim_robot); do exe=$(readlink -f /proc/$p/exe 2>/dev/null); { [ "$exe" = "$(readlink -f "$EXE")" ] || [ "$exe" = "$(readlink -f "$SIM")" ]; } && kill "$sig" "$p" 2>/dev/null; done; return 0; }
cleanup_procs() { kill_test_procs -9; sleep 0.5; }
start_env() {   # name, sim args..., (service args after --)
  kill_test_procs -9; sleep 0.5
  cleanup_procs
  local name="$1"; shift; SD="/tmp/pm_sim_$name"; LG="/tmp/pm_logs_$name"
  rm -rf "$SD" "$LG" /tmp/partymimic_cpp_ESTOP /tmp/partymimic_cpp_control.lock /tmp/partymimic_cpp_guardian.alive; mkdir -p "$SD" "$LG"; echo 0 > "$SD/keys"
  local simargs=() svcargs=() sw=0
  for a in "$@"; do if [ "$a" = "--" ]; then sw=1; elif [ $sw -eq 0 ]; then simargs+=("$a"); else svcargs+=("$a"); fi; done
  "$SIM" --dir "$SD" "${simargs[@]}" > "$SD/sim.out" 2>&1 & SIMPID=$!
  sleep 1.0
  # V1.6.1: no authorisation gate: the sim service is armed by default
  PM_LOGS="$LG" "$EXE" service --sim "${svcargs[@]}" > "$LG/service.out" 2>&1 & SVCPID=$!
  waitfor "$LG/service.log" "guardian started" 10 && waitfor "$LG/service.log" "service starting" 10
  sleep 3.0   # guardian reads its entry fsm (1 s) and the heartbeat must be fresh
}
stop_env() {
  kill -TERM "$SVCPID" 2>/dev/null; for _ in $(seq 1 100); do kill -0 "$SVCPID" 2>/dev/null || break; sleep 0.1; done
  kill -9 "$SVCPID" 2>/dev/null; kill_test_procs -TERM
  kill -TERM "$SIMPID" 2>/dev/null; sleep 0.5; kill -9 "$SIMPID" 2>/dev/null; wait 2>/dev/null; rm -f /tmp/partymimic_cpp_guardian.alive
}
waitn() { local f="$1" pat="$2" n="$3" t="${4:-20}"; for _ in $(seq 1 $((t*10))); do [ "$(grep -c -- "$pat" "$f" 2>/dev/null)" -ge "$n" ] && return 0; sleep 0.1; done; return 1; }
sim_has() { grep -q -- "$1" "$SD/sim_events.log"; }
log_has() { grep -q -- "$1" "$LG/service.log"; }
latest_report() { ls -d "$LG"/runs/*/ 2>/dev/null | tail -1; }
rj() { jq -r "$1" "$(latest_report)/run_report.json" 2>/dev/null; }          # rj '.summary.result'
lt() { awk -v a="$1" -v b="$2" 'BEGIN{exit !(a+0 < b+0 && a+0 >= 0)}'; }      # lt value limit  (value must be >= 0)
sim_delta() { awk -v a="$1" -v b="$2" '$0 ~ a && !ta {ta=$1} $0 ~ b && ta && !tb {tb=$1} END{ if (ta && tb) printf "%.1f", (tb-ta)*1000; else print -1 }' "$SD/sim_events.log"; }   # ms between the first lines matching a and b
sim_count() { grep -c -- "$1" "$SD/sim_events.log" 2>/dev/null; }
guardian_log() { ls -t "$LG"/guardian/*.log 2>/dev/null | head -1; }
# common prologue: start env, load, GO, wait until the policy is driving the robot. args: sim args... -- service args...
go_run() { local name="$1"; shift; start_env "$name" "$@"; trig; waitfor "$LG/service.log" "READY: model loaded" 30; waitfor "$SD/sim_events.log" "first stiff user_lowcmd frame" 20; sleep 0.7; }
lat() { echo "  [info] detect->rpc_sent = $(rj '.exit_detail.detect_to_rpc_sent_ms') ms, state-event->rpc_sent = $(rj '.exit_detail.event_to_rpc_sent_ms') ms, rpc latency = $(rj '.exit_detail.rpc_latency_ms') ms"; }


scn_clean() {
  echo "== S1 clean run: F1+F3 -> READY -> L1+A -> motion window -> immediate WALKRUN (no damping first) -> confirmed -> COMPLETED"
  start_env clean -- --run-s 1.0
  trig 0.5
  check "admission passed (trigger-time READY, no hold)" 'waitfor "$LG/service.log" "READY: model loaded" 30'
  check "run finished, service back to IDLE" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 30'
  sleep 1
  R=$(latest_report)
  check "SwitchToUserCtrl accepted (fsm 1000)" 'sim_has "SwitchToUserCtrl OK"'
  check "stiff policy frames reached the robot, CRC/mode valid" 'sim_has "first stiff user_lowcmd frame" && ! sim_has "BAD"'
  check "hand-back = SwitchToInternalCtrl(WALKRUN) -> fsm 802" 'sim_has "SwitchToInternalCtrl mode=2(WALKRUN) -> fsm 802"'
  check "no damping frame at all on the WALKRUN path (HOLD frames only)" '! sim_has "first damping user_lowcmd frame"'
  check "run_report: COMPLETED, requested/final WALKRUN, final_fsm 802, recovery_ok" '[ "$(rj .summary.result)" = COMPLETED ] && [ "$(rj .summary.requested_mode)" = WALKRUN ] && [ "$(rj .summary.final_mode)" = WALKRUN ] && [ "$(rj .summary.final_fsm)" = 802 ] && [ "$(rj .summary.recovery_ok)" = true ] && [ "$(rj .summary.restored_to_entry_fsm)" = true ]'
  check "timing: detect->rpc_sent < 20 ms; stable window observed (>= 0.8 s)" 'lt "$(rj .exit_detail.detect_to_rpc_sent_ms)" 20 && awk -v t="$(rj .exit_detail.timing_ms_from_detect.t_stable_confirmed)" "BEGIN{exit !(t>=800)}"'
  lat
  check "motion window = 50 control ticks @50 Hz (run_report control_ticks; compact mode keeps no 50 Hz trace.csv)" 'n=$(rj .control_ticks); [ "$n" -ge 45 ] && [ "$n" -le 55 ]'
  check "P5.3 race fix: the guardian ending by itself after the hand-back is NOT a CRITICAL (no SIGTERM to the runner)" '! log_has "CRITICAL" && ! log_has "guardian dead"'
  check "voice: exactly the announcements 程序启动成功 / 检查中 / 舞蹈准备就绪 / 开始舞蹈，请保持安全距离 (the result 执行完成 is NOT spoken)" 'for t in 程序启动成功 检查中 舞蹈准备就绪 "开始舞蹈，请保持安全距离"; do sim_has "TTS.\"text\":\"$t\"" || exit 1; done; ! sim_has "TTS.*执行完成" && ! sim_has "TTS.*服务已启动"'
  stop_env
  check "no voice at service stop (log only)" '! sim_has "TTS.*已退出"'
}
scn_abort_ready() {
  echo "== S2 START x2 in SELECT_WAIT (after F1+F3, before any dance chord): selection cancelled, nothing loaded, nothing ever sent; then F1+F3 + trigger works again"
  start_env abortready -- --run-s 1.0
  press $KEY_PREP 0.5
  check "F1+F3 -> SELECT_WAIT (precheck passed, nothing loaded)" 'waitfor "$LG/service.log" "F1+F3 accepted: precheck passed" 10 && ! log_has "READY: model loaded"'
  sleep 1.0
  check "still SELECT_WAIT after 1 s: no runner was triggered, nothing sent" '! log_has "runner_spawn" && [ "$(jq -r .state "$LG/state.json")" = SELECT_WAIT ]'
  dclick
  check "START x2 cancels the selection, back to IDLE, voice 急停" 'waitfor "$LG/service.log" "START x2 in SELECT_WAIT: selection cancelled" 10 && sim_has "TTS.*急停"'
  sleep 1
  check "robot never switched to user control, no user_lowcmd frame" '! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff" && ! sim_has "first damping"'
  press $KEY_GO 0.5
  check "a dance chord in IDLE (after the cancel) does nothing" 'log_has "ignored in state IDLE: press F1+F3 first" && ! sim_has "SwitchToUserCtrl"'
  trig 0.5
  check "F1+F3 again + the dance chord: the dance runs and COMPLETES" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40'
  stop_env
}

scn_abort_run() {
  echo "== S3 START x2 during RUN: immediate WALKRUN (HOLD frames, no damping) -> EXITED_WALKRUN"
  go_run abortrun -- --run-s 8.0 --ref-mode paused
  sleep 0.5; dclick
  check "service saw START double-click in RUN" 'waitfor "$LG/service.log" "START double-click detected" 10'
  check "run ended by operator, service IDLE" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 30'
  sleep 1
  check "NO damping frames (kp=0) on the WALKRUN path; WalkRun restored (fsm 802) and confirmed" '! sim_has "first damping user_lowcmd frame" && sim_has "SwitchToInternalCtrl mode=2(WALKRUN) -> fsm 802"'
  check "report: EXITED_WALKRUN, reason REMOTE_STOP, recovery_ok, final fsm 802" '[ "$(rj .summary.result)" = EXITED_WALKRUN ] && rj .summary.exit_reason | grep -q "^REMOTE_STOP" && [ "$(rj .summary.recovery_ok)" = true ] && [ "$(rj .summary.final_fsm)" = 802 ]'
  lat; check "timing: detect->rpc_sent < 20 ms" 'lt "$(rj .exit_detail.detect_to_rpc_sent_ms)" 20'
  check "voice: 急停 (START x2 detected), the result itself is log only" 'sim_has "TTS.*急停" && ! sim_has "TTS.*已退出"'
  stop_env
}
scn_guardian() {
  echo "== S4 runner killed (kill -9) while in control: guardian = same ExitPolicy (SIGKILL writer, immediate WALKRUN, HOLD frames)"
  go_run guardian -- --run-s 8.0 --ref-mode paused
  RP=$(pgrep -f "partymimic runner --iface lo" | head -1); echo "  killing runner pid $RP"
  kill -9 "$RP"
  check "guardian took over" 'waitfor "$(guardian_log)" "TAKE-OVER" 15'
  sleep 5
  G=$(ls -t $LG/guardian/*.json | head -1)
  check "guardian: WALKRUN at once, no damping frames, fsm 802, result EXITED_WALKRUN" '! sim_has "first damping user_lowcmd frame" && sim_has "SwitchToInternalCtrl mode=2(WALKRUN) -> fsm 802" && [ "$(jq -r .result "$G")" = EXITED_WALKRUN ] && [ "$(jq -r .recovery_ok "$G")" = true ]'
  echo "  [info] guardian detect->rpc_sent = $(jq -r .exit_detail.detect_to_rpc_sent_ms "$G") ms (includes SIGKILL+reap $(jq -r .kill_ms "$G") ms)"
  check "V1.6.1: abnormal end logged with the REAL result (not spoken), NO HOLD, and the service settles back to IDLE by itself (no ack)" 'log_has "ABNORMAL end" && ! log_has "HOLD:" && log_has "guardian take-over result=EXITED_WALKRUN" && ! sim_has "TTS.*异常已交还" && waitfor "$LG/state.json" "\"state\":\"IDLE\"" 40'
  stop_env
}
scn_fault() {
  echo "== S5 robot already DOWN in RUN (roll 1.3 rad): FALLEN -> PASSIVE (damping frames + SwitchToInternalCtrl(PASSIVE)), never WALKRUN"
  go_run fault --flip-after-user-s 0.4 -- --run-s 8.0 --ref-mode paused
  check "fall ends the run with the PASSIVE class (rc=13) and HOLD" 'waitfor "$LG/service.log" "RUN FINISHED rc=13" 40'
  sleep 1
  check "report: FALLEN_PASSIVE, fault TILT, requested/final PASSIVE, final fsm 1, no WalkRun request" '[ "$(rj .summary.result)" = FALLEN_PASSIVE ] && [ "$(rj .summary.fault)" = TILT ] && [ "$(rj .summary.requested_mode)" = PASSIVE ] && [ "$(rj .summary.final_fsm)" = 1 ] && ! sim_has "REQUEST mode=2" && sim_has "(PASSIVE) -> fsm 1" && sim_has "first damping user_lowcmd frame"'
  check "service state.json: last_result FALLEN_PASSIVE, last_final_fsm 1, last_recovery_ok ..." '[ "$(jq -r .last_result "$LG/state.json")" = FALLEN_PASSIVE ] && [ "$(jq -r .last_final_fsm "$LG/state.json")" = 1 ]'
  check "result FALLEN_PASSIVE is logged, not spoken" 'log_has "run result=FALLEN_PASSIVE" && ! sim_has "TTS.*恢复失败"'
  lat
  stop_env
}
scn_blocked() {
  echo "== S6 admission BLOCKED (robot not in WalkRun, fsm 1): nothing is ever sent"
  start_env blocked --fsm 1 -- --run-s 1.0
  trig 0.5
  check "BLOCKED reported (rc=6), service IDLE" 'waitfor "$LG/service.log" "rc=6" 40'
  press $KEY_GO 0.5
  sleep 1
  check "no RPC switch, no user_lowcmd frame" '! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff" && ! sim_has "first damping"'
  check "BLOCKED result logged, not spoken" 'log_has "run result=BLOCKED" && ! sim_has "TTS.*检查失败"'
  stop_env
}
scn_term() {
  echo "== S7 service SIGTERM while RUN (./start.sh --stop path): damp -> hand-back"
  start_env term -- --run-s 8.0 --ref-mode paused
  trig 0.5
  waitfor "$SD/sim_events.log" "first stiff user_lowcmd frame" 20
  sleep 1.0
  kill -TERM "$SVCPID"
  check "robot handed back to WalkRun" 'waitfor "$SD/sim_events.log" "SwitchToInternalCtrl mode=2(WALKRUN) -> fsm 802" 30'
  check "service exited" 'for _ in $(seq 1 300); do kill -0 "$SVCPID" 2>/dev/null || exit 0; sleep 0.1; done; exit 1'
  stop_env
}

scn_rival() {
  echo "== S8 competing controller ACTIVELY writing rt/user_lowcmd (idle factory writers present) / rt/arm_sdk: blocked, nothing is sent"
  for topic in user_lowcmd arm_sdk; do
    start_env rival_$topic --rival $topic -- --run-s 1.0
    trig 0.5
    check "[$topic] BLOCKED by the active writer (rc=6)" 'waitfor "$LG/service.log" "rc=6" 40'
    check "[$topic] reason names the competing controller" 'grep -rq "COMPETING CONTROLLER\|no_active_writer_on_user_lowcmd" "$LG"/runs/*/console.log'
    check "[$topic] robot never switched" '! sim_has "SwitchToUserCtrl"'
    stop_env
  done
}
scn_fsm_change() {
  echo "== S9 (V2.6) factory fsm leaves the walking family between F1+F3 and the dance chord (operator / factory remote reacted): the trigger-time admission refuses, nothing is sent, back to IDLE, F1+F3 again works"
  start_env fsmchange -- --run-s 1.0
  press $KEY_PREP 0.5
  waitfor "$LG/service.log" "F1+F3 accepted: precheck passed" 10
  echo 1 > "$SD/fsm"; sleep 0.5
  press $KEY_GO 0.5
  check "trigger-time admission REFUSED (fsm 1 is never allowed): reported in the log, back to IDLE" 'waitfor "$LG/service.log" "rc=6\\|BLOCKED\\|REFUSED" 30 && waitfor "$LG/state.json" "\"state\":\"IDLE\"" 10'
  check "robot never switched" '! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff"'
  echo 802 > "$SD/fsm"; sleep 0.5
  press $KEY_PREP 0.5
  check "after the fsm is back to WalkRun, F1+F3 enters selection again (no restart needed)" 'waitn "$LG/service.log" "F1+F3 accepted: precheck passed" 2 15'
  stop_env
}


scn_unstable() {
  echo "== S10 instability (roll steps to 0.42 rad with gyro 3 rad/s (> unstable_tilt_rad 0.40), still recoverable): immediate WALKRUN, measure detect->RPC latency"
  go_run unstable -- --run-s 8.0 --ref-mode paused
  echo "0.42 3.0" > "$SD/tilt"     # roll steps to 0.42 rad (> 0.40, < OEM fall tilt 0.45), gyro 3 rad/s: unstable but still recoverable
  check "run ended with the fault exit (rc=10); recoverable (WalkRun confirmed) -> SETTLE, no HOLD" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 40 && ! log_has "HOLD:"'
  rm -f "$SD/tilt"; sleep 1
  check "report: UNSTABLE -> EXITED_WALKRUN, WalkRun confirmed (fsm 802), recovery_ok" '[ "$(rj .summary.fault)" = UNSTABLE ] && [ "$(rj .summary.result)" = EXITED_WALKRUN ] && [ "$(rj .summary.final_fsm)" = 802 ] && [ "$(rj .summary.recovery_ok)" = true ]'
  check "WALKRUN requested at once: no damping frames, HOLD frames only" '! sim_has "first damping user_lowcmd frame" && sim_has "REQUEST mode=2" && ! sim_has "REQUEST mode=1"'
  sleep 3.5
  check "P5.3 stats: the trigger sample counts - attitude_extremes overall >= 0.41 rad (injected 0.42), guard_stats.max_tilt includes it, anomaly summary reports it" 'R=$(latest_report); awk -v a="$(jq -r .attitude_extremes.max_tilt_rad_overall "${R}run_report.json")" -v g="$(jq -r .guard_stats.max_tilt "${R}run_report.json")" "BEGIN{exit !(a>=0.41 && g>=0.41)}" && grep -q "TILT" "${R}anomaly_summary.txt"'
  lat
  check "timing: detect->rpc_sent < 10 ms" 'lt "$(rj .exit_detail.detect_to_rpc_sent_ms)" 10'
  check "timing: lowstate-sample -> rpc_sent < 20 ms (one control period)" 'lt "$(rj .exit_detail.event_to_rpc_sent_ms)" 20'
  D=$(sim_delta "tilt hook published" "REQUEST mode=2"); echo "  [info] END-TO-END (sim publishes the tilted sample -> sim receives SwitchToInternalCtrl) = $D ms"
  check "end-to-end tilt onset -> RPC arrival at the robot < 20 ms" 'lt "$D" 20'
  check "result EXITED_WALKRUN logged (not spoken)" 'log_has "run result=EXITED_WALKRUN" && ! sim_has "TTS.*异常已交还"'
  stop_env
}
scn_oem_fall() {
  echo "== S11 field falls reproduced: tilt keeps growing during a slow RPC, OEM cannot recover tilt > 0.45 -> falls into fsm 1: WALKRUN_RECOVERY_FAILED (never COMPLETED)"
  go_run oemfall --tilt-ramp 0.3,0.9,0.8 --internal-delay 0.35 -- --run-s 8.0 --ref-mode paused
  check "run ends, rc=11 HOLD" 'waitfor "$LG/service.log" "RUN FINISHED rc=11" 40'
  sleep 1
  check "sim: WALKRUN request returned 0 but the OEM landed in fsm 1" 'sim_has "REQUEST mode=2" && sim_has "mode=2(WALKRUN) -> fsm 1 .OEM cannot recover"'
  check "HOLD frames (no damping) were streamed during the slow RPC" 'sim_has "mode=2(WALKRUN).*frames during the rpc: stiff +[1-9][0-9]* damp +0"'
  check "report: WALKRUN_RECOVERY_FAILED, rpc_code 0, final_fsm 1, final_mode PASSIVE, recovery_ok=false" '[ "$(rj .summary.result)" = WALKRUN_RECOVERY_FAILED ] && [ "$(rj .exit_detail.rpc_code)" = 0 ] && [ "$(rj .summary.final_fsm)" = 1 ] && [ "$(rj .summary.final_mode)" = PASSIVE ] && [ "$(rj .summary.recovery_ok)" = false ] && [ "$(rj .summary.restored_to_entry_fsm)" = false ]'
  check "no extra RPC needed when fsm is already 1 (final PASSIVE)" '[ "$(sim_count "REQUEST mode=")" = 1 ]'
  check "service: HOLD + state.json shows the failed recovery" '[ "$(jq -r .last_recovery_ok "$LG/state.json")" = false ] && [ "$(jq -r .last_final_fsm "$LG/state.json")" = 1 ] && log_has "RECOVERY NOT CONFIRMED"'
  check "recovery failure logged, never 执行完成 spoken" 'log_has "RECOVERY NOT CONFIRMED" && ! sim_has "TTS.*执行完成"'
  lat
  stop_env
}
scn_recovery_fail() {
  echo "== S12 WalkRun recovery failure variants: RPC ok but fsm mismatch / unchanged / drops later / nothing works"
  echo "  -- (a) the field-log bug: normal end, rpc 0, OEM lands in fsm 1 -> must NOT be COMPLETED"
  start_env rf_a --walkrun-fsm1 -- --run-s 1.0
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "(a) HOLD rc=11" 'waitfor "$LG/service.log" "RUN FINISHED rc=11" 40'
  sleep 1
  check "(a) result WALKRUN_RECOVERY_FAILED, rpc 0, final fsm 1, mode_matched/recovery false, not COMPLETED" '[ "$(rj .summary.result)" = WALKRUN_RECOVERY_FAILED ] && [ "$(rj .exit_detail.rpc_code)" = 0 ] && [ "$(rj .summary.final_fsm)" = 1 ] && [ "$(rj .summary.recovery_ok)" = false ] && [ "$(rj .summary.exit_confirmed)" = false ] && ! grep -q "\"result\":\"COMPLETED\"" "$(latest_report)/run_report.json"'
  check "(a) recovery failure logged, never 执行完成 spoken" 'log_has "RECOVERY NOT CONFIRMED" && ! sim_has "TTS.*执行完成"'
  stop_env
  echo "  -- (b) WALKRUN request ignored (rpc 0, fsm stays 1000): PASSIVE request follows with damping frames"
  start_env rf_b --ignore-walkrun -- --run-s 1.0
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "(b) HOLD rc=11" 'waitfor "$LG/service.log" "RUN FINISHED rc=11" 60'
  sleep 1
  check "(b) rpc modes WALKRUN then PASSIVE, final PASSIVE fsm 1, damping frames after the fallback" '[ "$(rj ".exit_detail.rpc_modes|join(\",\")")" = "WALKRUN,PASSIVE" ] && [ "$(rj .summary.final_fsm)" = 1 ] && [ "$(rj .summary.result)" = WALKRUN_RECOVERY_FAILED ] && sim_has "first damping user_lowcmd frame"'
  stop_env
  echo "  -- (c) WalkRun reached, OEM drops into fsm 1 0.5 s later: the stable window must catch it"
  start_env rf_c --walkrun-drop-s 0.5 -- --run-s 1.0
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "(c) HOLD rc=11" 'waitfor "$LG/service.log" "RUN FINISHED rc=11" 40'
  sleep 1
  check "(c) WALKRUN_RECOVERY_FAILED, final fsm 1" '[ "$(rj .summary.result)" = WALKRUN_RECOVERY_FAILED ] && [ "$(rj .summary.final_fsm)" = 1 ] && sim_has "OEM drops into fsm 1"'
  stop_env
  echo "  -- (d) every exit RPC ignored: HANDBACK_UNCONFIRMED, exit code 5"
  start_env rf_d --ignore-internal -- --run-s 1.0 --unconfirmed-hold-s 2
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "(d) HOLD rc=5" 'waitfor "$LG/service.log" "RUN FINISHED rc=5" 60'
  sleep 1
  check "(d) HANDBACK_UNCONFIRMED, logged only" '[ "$(rj .summary.result)" = HANDBACK_UNCONFIRMED ] && [ "$(rj .summary.recovery_ok)" = false ] && log_has "run result=HANDBACK_UNCONFIRMED" && ! sim_has "TTS.*检查失败"'
  stop_env
}
scn_estop() {
  echo "== S14 emergency PASSIVE by the ESTOP file (start.sh --estop): damping frame + SwitchToInternalCtrl(PASSIVE), never WALKRUN"
  go_run estop -- --run-s 8.0 --ref-mode paused
  echo "estop" > /tmp/partymimic_cpp_ESTOP
  check "run ends, rc=12 HOLD" 'waitfor "$LG/service.log" "RUN FINISHED rc=12" 40'
  sleep 1
  check "report: EMERGENCY_PASSIVE, fault ESTOP, final fsm 1" '[ "$(rj .summary.result)" = EMERGENCY_PASSIVE ] && [ "$(rj .summary.fault)" = ESTOP ] && [ "$(rj .summary.final_fsm)" = 1 ] && [ "$(rj .summary.requested_mode)" = PASSIVE ]'
  check "sim: PASSIVE request only (no WALKRUN), damping frames" 'sim_has "REQUEST mode=1" && ! sim_has "REQUEST mode=2" && sim_has "first damping user_lowcmd frame"'
  lat; check "timing: detect->rpc_sent < 10 ms" 'lt "$(rj .exit_detail.detect_to_rpc_sent_ms)" 10'
  check "e-stop result logged (e-stop file: no phrase)" 'log_has "run result=EMERGENCY_PASSIVE" && ! sim_has "TTS.*紧急被动"'
  rm -f /tmp/partymimic_cpp_ESTOP
  stop_env
}
scn_l2b() {
  echo "== S15 remote L2+B (0x220): ignored before control; during the run = emergency PASSIVE (debounced, not triggered by START/F1+F3/L1+A)"
  start_env l2b -- --run-s 8.0 --ref-mode paused
  press $KEY_PREP 0.5
  waitfor "$LG/service.log" "F1+F3 accepted: precheck passed" 10
  press 0x220 0.6
  sleep 0.5
  check "L2+B in SELECT_WAIT cancels the selection (nothing loaded, nothing sent)" 'log_has "dance selection cancelled (L2+B)" && ! sim_has "SwitchToUserCtrl" && ! sim_has "REQUEST"'
  trig 0.5
  waitfor "$SD/sim_events.log" "first stiff user_lowcmd frame" 20
  sleep 0.7
  setkeys 0x20; sleep 0.3; setkeys 0x0; sleep 0.4     # L2 alone (half chord): nothing
  check "L2 alone / short glitch does not exit" '! sim_has "REQUEST"'
  setkeys 0x220; sleep 0.04; setkeys 0x0; sleep 0.4   # 40 ms: below the 100 ms debounce
  check "L2+B shorter than the debounce does not exit" '! sim_has "REQUEST"'
  setkeys 0x220
  check "L2+B held -> run ends, rc=12 HOLD" 'waitfor "$LG/service.log" "RUN FINISHED rc=12" 40'
  setkeys 0x0; sleep 1
  check "report: EMERGENCY_PASSIVE, fault REMOTE_DAMP, final fsm 1, PASSIVE only" '[ "$(rj .summary.result)" = EMERGENCY_PASSIVE ] && [ "$(rj .summary.fault)" = REMOTE_DAMP ] && [ "$(rj .summary.final_fsm)" = 1 ] && sim_has "REQUEST mode=1" && ! sim_has "REQUEST mode=2" && sim_has "first damping user_lowcmd frame"'
  lat; check "timing: detect->rpc_sent < 10 ms" 'lt "$(rj .exit_detail.detect_to_rpc_sent_ms)" 10'
  check "voice: 阻尼模式 (L2+B)" 'sim_has "TTS.*阻尼模式" && log_has "run result=EMERGENCY_PASSIVE"'
  stop_env
}
scn_race() {
  echo "== S16 runner and guardian trigger together: ONE exit owner (runner), exactly one SwitchToInternalCtrl, no guardian take-over"
  echo "  -- (a) ESTOP file while the exit RPC is slow (0.8 s): runner-owned emergency exit"
  go_run race_a --internal-delay 0.8 -- --run-s 8.0 --ref-mode paused
  echo "estop" > /tmp/partymimic_cpp_ESTOP
  check "(a) HOLD rc=12" 'waitfor "$LG/service.log" "RUN FINISHED rc=12" 40'
  sleep 1.5
  check "(a) exactly one exit RPC (PASSIVE), guardian did not take over" '[ "$(sim_count "REQUEST mode=")" = 1 ] && sim_has "REQUEST mode=1" && ! grep -q "TAKE-OVER" "$(guardian_log)"'
  rm -f /tmp/partymimic_cpp_ESTOP
  stop_env
  echo "  -- (b) START x2 with a 1.0 s RPC: HOLD frames during the RPC, runner silent while confirming (guardian must stay out)"
  go_run race_b --internal-delay 1.0 -- --run-s 8.0 --ref-mode paused
  dclick
  check "(b) run finished rc=10" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 40'
  sleep 1.5
  check "(b) exactly one exit RPC (WALKRUN), result EXITED_WALKRUN, guardian did not take over" '[ "$(sim_count "REQUEST mode=")" = 1 ] && [ "$(rj .summary.result)" = EXITED_WALKRUN ] && ! grep -q "TAKE-OVER" "$(guardian_log)"'
  stop_env
  echo "  -- (c) runner hung (SIGSTOP): guardian owns the exit, still exactly one RPC"
  go_run race_c -- --run-s 8.0 --ref-mode paused
  RP=$(pgrep -f "partymimic runner --iface lo" | head -1); kill -STOP "$RP"
  check "(c) guardian took over the hung runner" 'waitfor "$(guardian_log)" "TAKE-OVER" 15'
  sleep 4
  check "(c) exactly one exit RPC, WALKRUN, no damping frames" '[ "$(sim_count "REQUEST mode=")" = 1 ] && sim_has "REQUEST mode=2" && ! sim_has "first damping user_lowcmd frame"'
  kill -9 "$RP" 2>/dev/null
  stop_env
}
scn_rpc_delay() {
  echo "== S17 slow RPC (0.4 s) on a normal end: HOLD frames keep streaming (stiff, q snapshot), no damping, still COMPLETED"
  start_env rpcdelay --internal-delay 0.4 -- --run-s 1.0
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "run finished rc=0" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40'
  sleep 1
  check "frames during the RPC: stiff >= 20 (100 Hz), damp 0" 'sim_has "mode=2(WALKRUN).*frames during the rpc: stiff +[2-9][0-9]* damp +0"'
  check "report: COMPLETED, rpc latency >= 400 ms measured" '[ "$(rj .summary.result)" = COMPLETED ] && awk -v t="$(rj .exit_detail.rpc_latency_ms)" "BEGIN{exit !(t>=390)}"'
  lat; check "detect->rpc_sent unaffected by the slow RPC (< 20 ms)" 'lt "$(rj .exit_detail.detect_to_rpc_sent_ms)" 20'
  stop_env
}
scn_inject() {
  echo "== S18 policy-side faults (injected in the --sim runner only): inference exception / NaN output / loop overrun / hang(watchdog) -> immediate WALKRUN, EXITED_WALKRUN"
  for spec in inference:INFERENCE nan:CMD_INVALID overrun:LOOP_OVERRUN hang:WATCHDOG; do
    kind=${spec%%:*}; fault=${spec##*:}
    export PM_SIM_INJECT="$kind:15"
    go_run inj_$kind -- --run-s 8.0 --ref-mode paused
    unset PM_SIM_INJECT
    check "[$kind] ends with rc=10 (recoverable: SETTLE, no HOLD)" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 40 && ! log_has "HOLD:"'
    sleep 1
    check "[$kind] fault $fault -> EXITED_WALKRUN, WalkRun confirmed, no damping frames" '[ "$(rj .summary.fault)" = '$fault' ] && [ "$(rj .summary.result)" = EXITED_WALKRUN ] && [ "$(rj .summary.final_fsm)" = 802 ] && ! sim_has "first damping user_lowcmd frame"'
    echo "  [info] [$kind] detect->rpc_sent = $(rj .exit_detail.detect_to_rpc_sent_ms) ms"
    check "[$kind] result EXITED_WALKRUN logged" 'log_has "run result=EXITED_WALKRUN" && ! sim_has "TTS.*异常已交还"'
    stop_env
  done
}
scn_release() {
  echo "== S19 operator release (partymimic release): same ExitPolicy, robot left in user control (fsm 1000) -> WALKRUN confirmed"
  start_env release -- --run-s 1.0
  echo 1000 > "$SD/fsm"; sleep 0.5
  out=$("$EXE" release --iface lo --domain 77 2>&1); echo "$out" | tail -2 | cut -c1-200
  check "release: WALKRUN requested, fsm 802, result EXITED_WALKRUN" 'echo "$out" | grep -q "\"result\":\"EXITED_WALKRUN\"" && sim_has "SwitchToInternalCtrl mode=2(WALKRUN) -> fsm 802"'
  stop_env
}
scn_arm_fail() {
  echo "== S21 ARM fails (SwitchToUserCtrl rejected): the exit must not blindly send a WALKRUN RPC while the OEM never left WalkRun"
  start_env armfail --user-reject -- --run-s 1.0
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "ARM_FAILED (rc=4) HOLD" 'waitfor "$LG/service.log" "RUN FINISHED rc=4" 40'
  sleep 1.5
  check "report ARM_FAILED, no exit RPC (fsm already the entry WalkRun fsm 802), logged only" '[ "$(rj .summary.result)" = ARM_FAILED ] && [ "$(rj .summary.final_fsm)" = 802 ] && [ "$(rj .exit_detail.skipped_rpc)" = true ] && ! sim_has "REQUEST" && log_has "run result=ARM_FAILED" && ! sim_has "TTS.*检查失败"'
  stop_env
}
scn_caps() {
  echo "== S20 config-driven duration caps (max_run_s), authority, partial-authority refusal, ramp/end-hold plumbing, finite/int-safe timeline guards"
  start_env caps -- --run-s 2.0 --authority-max 1.0 --ref-mode paused
  trig 0.5
  check "READY with run_s 2.0 / authority 1.0 (sim)" 'waitfor "$LG/service.log" "READY: model loaded" 30'
  R=$(latest_report)
  check "WARNING in the service/runner log and manifest.json exceeds_legacy_caps=true (run_s 2 > legacy 1.0 s)" 'log_has "EXCEED the legacy real-robot caps" && grep -q "EXCEEDS THE LEGACY CAPS" "$R/console.log" && [ "$(jq -r .exceeds_legacy_caps "$R/manifest.json")" = true ]'
  stop_env
  # real-mode refusals happen before any DDS object exists; a non-existent interface name makes a real connection impossible even if the check were broken
  export PM_LOGS=/tmp/pm_logs_caps_refuse; rm -rf $PM_LOGS; mkdir -p $PM_LOGS
  out=$("$EXE" runner --iface nonexistent_pm0 --run-s 13 --authority-max 1.0 2>&1); rc=$?
  check "real run_s 13 > cap 12 refused (rc 2, before any DDS)" '[ $rc -eq 2 ] && echo "$out" | grep -q "run_s .* not in (0, max_run_s=12"'
  out=$("$EXE" runner --iface nonexistent_pm0 --run-s 1.0 --authority-max 1.5 2>&1); rc=$?
  check "real authority 1.5 > cap 1.0 refused" '[ $rc -eq 2 ] && echo "$out" | grep -q "authority .* not in (0, max_authority=1"'
  out=$("$EXE" runner --iface nonexistent_pm0 --run-s 1.0 --authority-max 0.3 --ref-mode paused 2>&1); rc=$?
  check "sustained partial authority 0.3 REFUSED (unstable regime) unless --allow-partial-authority" '[ $rc -eq 2 ] && echo "$out" | grep -q "partial-authority regime"'
  out=$("$EXE" runner --iface nonexistent_pm0 --run-s 1.0 --authority-max 1.0 --ramp-s 3 2>&1); rc=$?
  check "ramp_s 3 > 2 s refused" '[ $rc -eq 2 ] && echo "$out" | grep -q "ramp-s"'
  out=$("$EXE" runner --iface lo --sim --run-s nan --authority-max 1.0 2>&1); rc=$?
  check "NaN duration refused before control (finite duration required)" '[ $rc -eq 2 ] && echo "$out" | grep -q "run_s must be finite"'
  out=$("$EXE" runner --iface lo --sim --run-s 1e300 --authority-max 1.0 2>&1); rc=$?
  check "huge finite duration refused by frame/tick representability guard (no int overflow)" '[ $rc -eq 2 ] && echo "$out" | grep -q "out-of-range frame/tick"'
  out=$("$EXE" runner --iface nonexistent_pm0 --run-s 61 --authority-max 1.0 2>&1); rc=$?
  check "real run_s 61 > configured cap 12 is still refused (no implicit long timeout)" '[ $rc -eq 2 ] && echo "$out" | grep -q "not in (0, max_run_s=12"'
  out=$("$EXE" runner --iface nonexistent_pm0 --run-s 20 --authority-max 1.0 --ref-mode running 2>&1); rc=$?
  check "real run_s 20 > configured cap 12 refused: duration must be configured explicitly" '[ $rc -eq 2 ] && echo "$out" | grep -q "not in (0, max_run_s=12"'
  unset PM_LOGS
}

scn_commloss() {
  echo "== S22 communication loss during RUN: rt/lowstate silent -> COMM_TIMEOUT -> WALKRUN requested at once (OEM has its own estimator), FSM-verified; PASSIVE only if it fails"
  go_run commloss -- --run-s 8.0 --ref-mode paused
  touch "$SD/mute"
  check "run ended with the fault exit and HOLD" 'waitfor "$LG/service.log" "RUN FINISHED rc=" 40'
  rm -f "$SD/mute"; sleep 1
  check "fault COMM_TIMEOUT detected, WALKRUN requested (never PASSIVE first), no damping frames" '[ "$(rj .summary.fault)" = COMM_TIMEOUT ] && sim_has "REQUEST mode=2" && ! sim_has "REQUEST mode=1" && ! sim_has "first damping user_lowcmd frame"'
  check "result EXITED_WALKRUN with FSM-verified WalkRun (final_fsm 802), not COMPLETED" '[ "$(rj .summary.result)" = EXITED_WALKRUN ] && [ "$(rj .summary.final_fsm)" = 802 ] && [ "$(rj .summary.recovery_ok)" = true ]'
  lat
  check "detect->rpc_sent < 20 ms" 'lt "$(rj .exit_detail.detect_to_rpc_sent_ms)" 20'
  stop_env
}
# ---- P4.1: the REAL start entry (start.sh -> service -> guardian/runner command lines). Field bug: start.sh -> guardian "missing value for", 178 restarts.
start_sim_only() { kill_test_procs -9; sleep 0.5; SD="/tmp/pm_sim_$1"; LG="/tmp/pm_logs_$1"; rm -rf "$SD" "$LG" /tmp/partymimic_cpp_ESTOP /tmp/partymimic_cpp_control.lock /tmp/partymimic_cpp_guardian.alive; mkdir -p "$SD" "$LG"; echo 0 > "$SD/keys"
  "$SIM" --dir "$SD" > "$SD/sim.out" 2>&1 & SIMPID=$!; sleep 1.0; }
run_start_sh() { PM_BIN="$EXE" PM_LOGS="$LG" PM_ROOT="$HERE" bash "$HERE/start.sh" --sim "$@" > "$LG/start.out" 2>&1 < /dev/null; }
stop_sh() { PM_BIN="$EXE" PM_LOGS="$LG" PM_ROOT="$HERE" bash "$HERE/start.sh" --sim --stop > "$LG/stop.out" 2>&1; kill_test_procs -TERM; kill -TERM "$SIMPID" 2>/dev/null; sleep 0.5; kill -9 "$SIMPID" 2>/dev/null; wait 2>/dev/null; rm -f /tmp/partymimic_cpp_guardian.alive; }
alive_age() { echo $(( $(date +%s) - $(stat -c %Y /tmp/partymimic_cpp_guardian.alive 2>/dev/null || echo 0) )); }
scn_start_sh() {
  echo "== S24 (V2.6) real start entry: ./start.sh prints ONE result for this start (keyed by its pid), guardian starts ONCE and stays alive, F1+F3 -> selection, START x2 cancels, start.sh --stop"
  start_sim_only startsh
  run_start_sh --mode hold; rc=$?
  check "start.sh returned 0 with the single result line 'OK: listening' + the chord table" '[ $rc -eq 0 ] && grep -q "^OK: listening" "$LG/start.out" && grep -q "prepare" "$LG/start.out"'
  ok=1; for i in 1 2 3 4 5 6 7 8; do [ "$(alive_age)" -le 2 ] || ok=0; sleep 1; done
  check "guardian heartbeat fresh for 8 consecutive seconds after start" '[ $ok -eq 1 ]'
  check "guardian started exactly once, never ended, no 'missing value'" '[ "$(grep -c "guardian started" "$LG/service.log")" -eq 1 ] && ! grep -q "guardian ended" "$LG/service.log" && ! grep -rq "missing value" "$LG/guardian/" "$LG/service.log" "$LG/service.out"'
  check "state.json: guardian_alive true, guardian_fatal false" 'jq -e ".guardian_alive == true and .guardian_fatal == false" "$LG/state.json" >/dev/null'
  press $KEY_PREP 0.5
  check "F1+F3 -> selection (not refused)" 'waitfor "$LG/service.log" "F1+F3 accepted: precheck passed" 15 && ! grep -q "F1+F3 ignored" "$LG/service.log"'
  dclick
  check "START x2 in selection cancels before control; service back to IDLE" 'waitfor "$LG/service.log" "back to IDLE" 15 && ! sim_has "first stiff user_lowcmd frame"'
  check "after the run the guardian is STILL alive and was never restarted" '[ "$(grep -c "guardian started" "$LG/service.log")" -eq 1 ] && [ "$(alive_age)" -le 2 ]'
  stop_sh
  check "start.sh --stop stopped the service" 'grep -q "服务已停止" "$LG/stop.out"'
  echo "  -- variant (V1.6.1): the FULL dance is armed by plain ./start.sh (no flag, no authorisation, stdin closed)"
  start_sim_only startsh2
  run_start_sh --mode dance; rc=$?
  check "dance: armed at once, nothing asked, service started" '[ $rc -eq 0 ] && grep -q "^OK: listening" "$LG/start.out" && grep -q "armed=1" "$LG/service.log" && ! grep -q "NOT ARMED\|CHECK MODE" "$LG/service.log"'
  stop_sh
}
scn_guardian_fatal() {
  echo "== S25 guardian start-up failure (rc 2 = bad arguments): restart loop STOPPED after the first failure, exact reason in service.log / state.json / F1+F3 refusal / start.sh output"
  start_sim_only gfatal
  export PM_TEST_GUARDIAN_ARGS="--bogus-opt"
  run_start_sh --mode hold; rc=$?
  check "start.sh exits 1 and prints the reason (no silent loop)" '[ $rc -eq 1 ] && grep -q "^FAILED" "$LG/start.out" && grep -q "bogus-opt" "$LG/start.out"'
  sleep 6
  check "guardian started exactly once (no restart loop) in 6+ s" '[ "$(grep -c "guardian started" "$LG/service.log")" -eq 1 ]'
  check "service.log: ERROR guardian cannot start + restart loop STOPPED + exact cause" 'grep -q "ERROR: guardian cannot start" "$LG/service.log" && grep -q "restart loop is STOPPED" "$LG/service.log" && grep -q "missing value for --bogus-opt" "$LG/service.log"'
  check "state.json: guardian_fatal true with the reason" 'jq -e ".guardian_fatal == true and (.guardian_why | contains(\"bogus-opt\"))" "$LG/state.json" >/dev/null'
  trig 0.5; sleep 1
  check "F1+F3 refused WITH the reason (not the generic text), no runner spawned" 'grep -q "F1+F3 precheck FAILED" "$LG/service.log" && grep -q "bogus-opt" "$LG/service.log" && ! grep -q "runner started" "$LG/service.log"'
  check "fatal + refusal logged (not spoken), robot never touched" 'log_has "guardian cannot start" && ! sim_has "TTS.*检查失败" && ! sim_has "first stiff user_lowcmd frame"'
  unset PM_TEST_GUARDIAN_ARGS
  stop_sh
}


# ---- P5.1: logging / test modes / real start entry (see LOGGING.md). Helpers
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:/usr/local/lib"
ltool() { "$EXE" logtool "$@"; }
ev_count() { jq -s "[.[] | select(.kind==\"$2\")] | length" "$1/events.jsonl" 2>/dev/null; }
rrj() { jq -r "$1" "$R/run_report.json" 2>/dev/null; }
scn_log_complete() {
  echo "== S26 logging completeness (clean run): every file, every column group, hashes, timing, bit-exact policy replay, pre-take-over + post-exit state"
  start_env logc -- --run-s 2.0
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "run finished" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40'
  sleep 3.5   # runner keeps recording the post-exit window (log_post_exit_s 2.0) before it writes the final report
  R=$(latest_report); R=${R%/}
  check "all files exist: trace obs state_stream events exit_frames safety_clips manifest run_report anomaly_summary.{json,txt}" 'for f in trace.csv obs.bin state_stream.bin events.jsonl exit_frames.csv safety_clips.csv manifest.json run_report.json anomaly_summary.json anomaly_summary.txt console.log; do [ -s "$R/$f" ] || { echo "missing $f"; exit 1; }; done'
  check "trace.csv columns: observation-side state, raw action, history action, reference, PD target, final cmd, actual q/dq/tau, IMU, timing" 'h=$(head -1 "$R/trace.csv"); for c in "q:left_hip_pitch_joint" "dq:left_hip_pitch_joint" "tau_est:left_hip_pitch_joint" "action:left_hip_pitch_joint" "action_prev:left_hip_pitch_joint" "q_policy:left_hip_pitch_joint" "q_pd:left_hip_pitch_joint" "q_cmd:left_hip_pitch_joint" "tau_pd:left_hip_pitch_joint" "kp:left_hip_pitch_joint" "ref_jp:left_hip_pitch_joint" "ref_jv:left_hip_pitch_joint" quat_w gyro_x roll pitch yaw rpy_roll dt_ms infer_ms step_ms sync_wait_ms send_us dds_loop_ms state_age_ms state_age_send_ms seq_delta tick_delta ls_lost ls_gap_ms flags clip_n ref_frame ref_rq_w ref_rp_x; do echo ",$h," | grep -q ",$c," || { echo "missing column $c"; exit 1; }; done'
  check "logtool check: files well-formed, rows consistent, time order, frozen hashes" 'ltool check "$R" >"$LG/check.out" 2>&1; grep -q "LOGCHECK PASS" "$LG/check.out"'
  check "bit-exact policy replay: obs.bin through the ONNX model reproduces every logged action (tolerance 1e-6)" 'ltool replay "$R" > "$LG/replay.out" 2>&1; grep -q "REPLAY PASS" "$LG/replay.out"'
  echo "  [info] $(cat "$LG/replay.out" | cut -c1-200)"
  check "manifest hashes == sha256sum of the real files (policy, params, motion, executable, config.yaml) and frozen flags" '[ "$(jq -r .sha256.policy_onnx "$R/manifest.json")" = "$(sha256sum "$HERE/assets/ssb/policy.onnx" | cut -d" " -f1)" ] && [ "$(jq -r .sha256.motion_bin "$R/manifest.json")" = "$(sha256sum "$HERE/assets/ssb/motion.bin" | cut -d" " -f1)" ] && [ "$(jq -r .sha256.policy_params "$R/manifest.json")" = "$(sha256sum "$HERE/assets/ssb/policy_params.txt" | cut -d" " -f1)" ] && [ "$(jq -r .sha256.executable "$R/manifest.json")" = "$(sha256sum "$EXE" | cut -d" " -f1)" ] && [ "$(jq -r .sha256.config_yaml "$R/manifest.json")" = "$(sha256sum "$HERE/config.yaml" | cut -d" " -f1)" ] && [ "$(jq -r ".policy_frozen_ok and .params_frozen_ok and .motion_frozen_ok" "$R/manifest.json")" = true ] && [ "$(jq -r .program_version "$R/manifest.json")" = V2.5.0 ] && [ "$(jq -r .policy_name "$R/run_report.json")" = ssb ]'
  check "run_report carries the same hashes + version + mode, handover states (pre take-over / take-over)" '[ "$(rrj .sha256.policy_onnx)" = "$(jq -r .sha256.policy_onnx "$R/manifest.json")" ] && [ "$(rrj .program_version)" = V2.5.0 ] && [ "$(rrj .handover.pre_takeover_state.tilt_rad)" != null ] && [ "$(rrj .handover.take_over_state.tilt_rad)" != null ]'
  check "run_report timing (dt / inference / state age / send / DDS loopback), lowstate loss, log stats present; no dropped log records" '[ "$(rrj .timing.dt_ms.p99)" != null ] && [ "$(rrj .timing.infer_ms.max)" != null ] && [ "$(rrj .timing.state_age_ms.max)" != null ] && [ "$(rrj .timing.dds_loopback_ms.max)" != null ] && [ "$(rrj .timing.lowstate_lost_est)" != null ] && [ "$(rrj .logging.dropped.ticks)" = 0 ] && [ "$(rrj .logging.dropped.states)" = 0 ] && [ "$(rrj .logging.complete)" = true ]'
  check "pre-take-over state >= 3.5 s before the first tick, post-exit state >= 1.0 s after the last tick (state_stream.bin)" 'awk -v a="$(rrj .logging.state_preroll_s)" -v b="$(rrj .logging.state_post_exit_s)" "BEGIN{exit !(a>=3.5 && b>=1.0)}"'
  check "state_stream has the full lowstate rate (> 200 samples / s over the recorded span)" 'n=$(rrj .logging.rows.state_stream); span=$(awk -v a="$(rrj .logging.state_stream_t_first)" -v b="$(rrj .logging.state_stream_t_last)" "BEGIN{print b-a}"); awk -v n=$n -v s=$span "BEGIN{exit !(s>4 && n/s>200)}"'
  check "obs.bin rows == trace rows == control ticks; 1442 inputs per tick" '[ "$(rrj .logging.rows.obs)" = "$(rrj .logging.rows.trace)" ] && [ "$(rrj .logging.rows.trace)" = "$(rrj .control_ticks)" ] && [ "$(jq -r .obs_dim "$R/manifest.json")" = 1442 ]'
  check "events.jsonl: manifest, policy_reset (initial state for Sim2Sim), pre_takeover_state, RPCs, FSM changes, exit steps, post_exit_end, log_stats" 'for k in manifest policy_reset pre_takeover_state rpc fsm_change SwitchToUserCtrl user_control_confirmed EXIT_TRIGGER exit_submit exit_rpc_attempt exit_rpc_result exit_fsm_matched exit_frames_stopped exit_stable_confirmed exit_result released post_exit_end log_stats state_stream_begin state_stream_end; do [ "$(ev_count "$R" $k)" -ge 1 ] || { echo "no event $k"; exit 1; }; done'
  check "every RPC has request AND response: api / rc / fsm / t_req / t_resp / latency (SwitchToUserCtrl, GetFsmId, SwitchToInternalCtrl)" 'jq -s -e "[.[] | select(.kind==\"rpc\")] | (length>5) and all(.t_req and .t_resp and (.latency_ms!=null) and (.rc!=null)) and (map(.api)|unique|contains([\"GetFsmId\",\"SwitchToInternalCtrl\",\"SwitchToUserCtrl\"]))" "$R/events.jsonl" >/dev/null'
  check "policy_reset event holds q / dq / quat / gyro / yaw offset / q_hold (Sim2Sim initial state)" 'jq -s -e "[.[] | select(.kind==\"policy_reset\")][0] | (.q|length)==29 and (.dq|length)==29 and (.quat_wxyz|length)==4 and (.yaw_offset_wxyz|length)==4 and (.q_hold|length)==29" "$R/events.jsonl" >/dev/null'
  check "exit_frames.csv has HOLD frames of the exit (and ACQUIRE frames), with the measured q next to the commanded q" 'grep -q ",HOLD," "$R/exit_frames.csv" && grep -q ",ACQUIRE," "$R/exit_frames.csv" && ! grep -q ",DAMP," "$R/exit_frames.csv"'
  check "exit timeline in exit_detail: attitude at decision / rpc / confirmation, frames stopped, fsm trace" '[ "$(rrj .exit_detail.attitude_at_decision.tilt_rad)" != null ] && [ "$(rrj .exit_detail.attitude_at_rpc_sent.tilt_rad)" != null ] && [ "$(rrj .exit_detail.attitude_at_fsm_confirmed.tilt_rad)" != null ] && [ "$(rrj ".exit_detail.t_frames_stopped")" != null ] && [ "$(rrj ".exit_detail.fsm_trace|length")" -ge 1 ]'
  check "P5.3 stats keep policy / command / actual / reference apart + clip decomposition + torque vs training" '[ "$(rrj .tracking.policy_vs_reference.rms_rad)" != null ] && [ "$(rrj .tracking.command_vs_reference.rms_rad)" != null ] && [ "$(rrj .tracking.actual_vs_reference.rms_rad)" != null ] && [ "$(rrj .tracking.actual_vs_command.rms_rad)" != null ] && [ "$(rrj .tracking.clip.raw_target_outside_fraction)" != null ] && [ "$(rrj ".tracking.torque_vs_training|length")" -ge 1 ] && [ "$(rrj .attitude_extremes.max_tilt_rad_overall)" != null ]'
  check "anomaly summary: JSON level field, text in Chinese, result line" 'jq -e ".level" "$R/anomaly_summary.json" >/dev/null && grep -q "运行异常摘要" "$R/anomaly_summary.txt" && grep -q "COMPLETED" "$R/anomaly_summary.txt"'
  stop_env
}
scn_log_clips() {
  echo "== S27 safety-clip log: injected out-of-limit target for 10 ticks (after the 0.3 s authority ramp) -> joint, reason, raw, clipped, duration in safety_clips.csv / report / anomaly summary"
  export PM_SIM_INJECT="clip:25"; export PM_SIM_INJECT_JOINT=4
  go_run logclip -- --run-s 2.0 --ref-mode paused
  unset PM_SIM_INJECT PM_SIM_INJECT_JOINT
  check "run finished" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40'
  sleep 3.5; R=$(latest_report); R=${R%/}
  J=$(jq -r '.joint_names[4]' "$R/manifest.json"); HI=$(jq -r '.pos_hi[4]' "$R/manifest.json")
  check "safety_clips.csv: >= 10 rows for joint 4 ($J) with reason POS_LIMIT, raw = hi + 1.0, final inside the limit" 'n=$(awk -F, -v j="$J" "NR>1 && \$6==j && \$7 ~ /POS_LIMIT/ && \$3>=25 && \$3<35" "$R/safety_clips.csv" | wc -l); [ "$n" -ge 10 ] && awk -F, -v j="$J" -v hi="$HI" "NR>1 && \$6==j && \$3==30 {r=\$8; f=\$12; exit !(r>hi+0.99 && r<hi+1.01 && f<hi)}" "$R/safety_clips.csv"'
  check "report.safety_clips: episode on $J POS_LIMIT with >= 10 ticks and duration >= 0.2 s (0.02 s/tick), raw_at_max/clipped_at_max recorded" 'jq -e --arg j "$J" "[.safety_clips.episodes[] | select(.joint==\$j and (.reason|test(\"POS_LIMIT\")) and .n_ticks>=10 and .duration_s>=0.199 and .max_excess>0.9 and .raw_at_max!=null and .clipped_at_max!=null)] | length>=1" "$R/run_report.json" >/dev/null'
  check "trace flag: clip_n >= 1 on those ticks (flags & 8), report.timing.ticks_with_clip >= 10" 'awk -F, "NR==1{for(i=1;i<=NF;i++) if(\$i==\"clip_n\") c=i; next} \$c>=1 {k++} END{exit !(k>=10)}" "$R/trace.csv" && [ "$(rrj .timing.ticks_with_clip)" -ge 10 ]'
  check "anomaly summary names the clip (SAFETY_CLIP) with the joint" 'grep -q "SAFETY_CLIP" "$R/anomaly_summary.txt" && grep -q "$J" "$R/anomaly_summary.txt"'
  stop_env
}
scn_log_events() {
  echo "== S28 remote-controller events, FSM changes, exit steps and operator stop are on the record (START x2 during RUN)"
  go_run logev -- --run-s 8.0 --ref-mode paused
  sleep 0.5; dclick
  check "run ended by the operator" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 30'
  sleep 3.5; R=$(latest_report); R=${R%/}
  check "remote_keys events with the key text (START) + remote_start_double_click during control" '[ "$(ev_count "$R" remote_keys)" -ge 4 ] && [ "$(ev_count "$R" remote_start_double_click)" -ge 1 ] && jq -s -e "[.[] | select(.kind==\"remote_keys\" and (.text|test(\"START\")))] | length>=2" "$R/events.jsonl" >/dev/null'
  check "the F1+F3 / L1+A chords before the run are in the same log (keys with control_active false)" 'jq -s -e "[.[] | select(.kind==\"remote_keys\" and .control_active==false)] | length>=2" "$R/events.jsonl" >/dev/null'
  check "exit steps in time order (t_mono): exit_submit -> exit_rpc_attempt -> exit_rpc_result -> exit_fsm_matched -> exit_stable_confirmed -> exit_result; EXIT_TRIGGER names REMOTE_STOP" 'jq -s -r "[.[] | select(.kind|test(\"^(exit_submit|exit_rpc_attempt|exit_rpc_result|exit_fsm_matched|exit_stable_confirmed|exit_result)$\"))] | sort_by(.t_mono) | map(.kind) | join(\" \")" "$R/events.jsonl" | grep -q "^exit_submit exit_rpc_attempt exit_rpc_result exit_fsm_matched exit_stable_confirmed exit_result$" && jq -s -e "[.[]|select(.kind==\"EXIT_TRIGGER\" and .fault==\"REMOTE_STOP\")]|length==1" "$R/events.jsonl" >/dev/null'
  check "FSM changes recorded: 802 -> 1000 (user) -> 802 (WalkRun)" 'jq -s -r "[.[] | select(.kind==\"fsm_change\") | .to] | join(\",\")" "$R/events.jsonl" | grep -q "802,1000,802"'
  check "report: exit reason REMOTE_STOP, WalkRun recovery recorded, the service timeline has the START x2 and the voice" '[ "$(rrj .summary.result)" = EXITED_WALKRUN ] && jq -s -e "[.[]|select(.kind==\"voice\")]|length>=3" "$R/events.jsonl" >/dev/null && jq -s -e "[.[]|select(.kind==\"keys\" and (.text|test(\"START\")))]|length>=2" "$R/service_events.jsonl" >/dev/null'
  stop_env
}
scn_log_async() {
  echo "== S29 asynchronous logging: the log writer stalls for 1.5 s (disk stall) in the middle of a run -> control loop unaffected, nothing lost"
  export PM_SIM_LOG_STALL=1.5
  start_env logasync -- --run-s 4.0 --ref-mode paused
  unset PM_SIM_LOG_STALL
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "run finished" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40'
  sleep 3.5; R=$(latest_report); R=${R%/}
  check "writer stall happened (log line) while control continued" 'grep -q "writer stalled for 1.5 s" "$R/runner.out" "$R/console.log" 2>/dev/null'
  check "control period unaffected: dt p99 < 22 ms, max < 30 ms, no LATE ticks, no WATCHDOG/LOOP_OVERRUN" 'awk -v p="$(rrj .timing.dt_ms.p99)" -v m="$(rrj .timing.dt_ms.max)" "BEGIN{exit !(p<22 && m<30)}" && [ "$(rrj .timing.late_ticks)" = 0 ] && [ "$(rrj .summary.result)" = COMPLETED ]'
  check "nothing lost: 0 dropped ticks, trace rows == obs rows == ticks" '[ "$(rrj .logging.dropped.ticks)" = 0 ] && [ "$(rrj .logging.rows.trace)" = "$(rrj .control_ticks)" ] && [ "$(rrj .logging.rows.obs)" = "$(rrj .control_ticks)" ]'
  check "the writer lag of the stall is visible in the report (writer_max_lag_ms > 1000)" 'awk -v l="$(rrj .logging.writer_max_lag_ms)" "BEGIN{exit !(l>1000)}"'
  stop_env
}
scn_log_crash() {
  echo "== S30 abnormal exit: runner SIGSEGV / kill -9 in control -> log files preserved + complete, run_report salvaged, CRASH marker, guardian take-over has its own log"
  export PM_SIM_INJECT="segv:30"
  go_run logsegv -- --run-s 8.0 --ref-mode paused
  unset PM_SIM_INJECT
  check "guardian took over the crashed runner" 'waitfor "$(guardian_log)" "TAKE-OVER" 20'
  check "service salvaged the run report" 'waitfor "$LG/service.log" "salvaged run_report.json" 30'
  sleep 5; R=$(latest_report); R=${R%/}
  check "CRASH marker (SIGSEGV) in events.jsonl; ~30 ticks recorded in trace/obs/state_stream up to the crash" '[ "$(ev_count "$R" CRASH)" -ge 1 ] && grep -q SIGSEGV "$R/events.jsonl" && n=$(( $(wc -l < "$R/trace.csv") - 1 )) && [ "$n" -ge 28 ] && [ "$n" -le 31 ] && [ "$(jq -r .logging.rows.obs "$R/run_report.json")" = "$n" ]'
  check "run_report.json: CRASH_NO_REPORT, reconstructed_from_logs, mode/run_s from the manifest, anomaly FAIL (PROCESS_CRASH)" '[ "$(jq -r .result "$R/run_report.json")" = CRASH_NO_REPORT ] && [ "$(jq -r .reconstructed_from_logs "$R/run_report.json")" = true ] && [ "$(jq -r .run_s "$R/run_report.json")" = 8 ] && grep -q PROCESS_CRASH "$R/anomaly_summary.txt"'
  check "logtool check: the surviving files are well-formed (rows equal in trace/obs)" 'ltool check "$R" > "$LG/check.out" 2>&1; ! grep -q "FAIL.*obs_rows_match_trace\|FAIL.*trace" "$LG/check.out"'
  check "replay of the crashed run's ticks is still bit-exact" 'ltool replay "$R" | grep -q "REPLAY PASS"'
  check "guardian take-over log directory with events (take_over, rpc, exit steps), HOLD frames, lowstate stream, report; linked from the crashed run" 'G=$(ls -d "$LG"/guardian/takeover_*/ | tail -1); [ "$(ev_count "${G%/}" take_over)" = 1 ] && [ "$(ev_count "${G%/}" exit_result)" = 1 ] && grep -q ",HOLD," "${G%/}/exit_frames.csv" && [ -s "${G%/}/state_stream.bin" ] && [ -s "${G%/}/run_report.json" ] && [ -e "$R/guardian_takeover" ] && [ -s "$R/guardian_report.json" ]'
  check "WalkRun recovery by the guardian confirmed (fsm 802) and logged" 'sim_has "SwitchToInternalCtrl mode=2(WALKRUN) -> fsm 802" && log_has "guardian take-over result=EXITED_WALKRUN" && ! sim_has "TTS.*异常已交还"'
  stop_env
  echo "  -- kill -9 variant (no handler can run): files up to the last 10 ms survive"
  go_run logkill -- --run-s 8.0 --ref-mode paused
  sleep 0.6
  RP=$(pgrep -f "partymimic runner --iface lo" | head -1); kill -9 "$RP"
  check "salvaged after kill -9" 'waitfor "$LG/service.log" "salvaged run_report.json" 40'
  sleep 4; R=$(latest_report); R=${R%/}
  check "trace/obs/events survived kill -9, rows equal, report salvaged" 'n=$(( $(wc -l < "$R/trace.csv") - 1 )) && [ "$n" -ge 20 ] && [ "$(jq -r .logging.rows.obs "$R/run_report.json")" = "$n" ] && [ "$(jq -r .result "$R/run_report.json")" = CRASH_NO_REPORT ] && ltool replay "$R" | grep -q "REPLAY PASS"'
  stop_env
}
scn_modes() {
  echo "== S31 test modes through the REAL entry ./start.sh --mode: modes are INDEPENDENT (no order), check-only is never armed, voice of the mode, history is record only, status.sh, export_logs.sh"
  start_sim_only modes
  run_start_sh --mode check; rc=$?; sleep 2   # the start phrase is spoken ~1.2 s after the service starts (start.sh returns on the start result); keep rc
  check "mode check: started WITHOUT any authorisation flag, 'never armed', mode named in service.log, voice 程序启动成功 (mode names are not spoken)" '[ $rc -eq 0 ] && grep -q "^OK: monitor only" "$LG/start.out" && grep -q "test mode: check" "$LG/service.log" && sim_has "TTS.*程序启动成功" && ! sim_has "TTS.*仅检查"'
  trig 0.5; waitfor "$LG/service.log" "READY: model loaded" 30
  check "F1+F3 in check mode: READY reached, runner finished CHECK_PASSED (read-only), voice 舞蹈准备就绪" 'waitfor "$LG/service.log" "RUN FINISHED\|runner ended before taking control" 20 && sim_has "TTS.*准备就绪"'
  sleep 1; R=$(latest_report)
  check "check report: CHECK_PASSED, took_control false, no CRASH_NO_REPORT, anomaly not FAIL" '[ "$(jq -r .result "${R}run_report.json")" = CHECK_PASSED ] && [ "$(jq -r .summary.took_control "${R}run_report.json")" = false ] && ! grep -q CRASH_NO_REPORT "${R}run_report.json" && [ "$(jq -r .anomaly.level "${R}run_report.json")" != FAIL ]'
  press $KEY_GO 0.5; sleep 1.0
  check "check mode: L1+A does nothing and the robot is NEVER commanded (no SwitchToUserCtrl, no user_lowcmd frame, no exit RPC)" 'log_has "CHECK MODE (not armed)" && ! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff" && ! sim_has "first damping" && ! sim_has "REQUEST"'
  stop_sh
  echo "  -- independence: dance first, on an EMPTY history, no --skip-order, no predecessor"
  start_sim_only modes2
  run_start_sh --mode dance; rc=$?
  check "mode dance starts at once (rc 0), no 'requires' / order refusal anywhere, the mode name is not spoken" '[ $rc -eq 0 ] && ! grep -qi "requires mode\|skip-order\|PASS record" "$LG/start.out" "$LG/service.log" && ! sim_has "TTS.*完整舞蹈"'
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "dance run (7.1 s window) completed through the real entry" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 60'
  sleep 3.5
  check "history record written (pass true) but nothing consumed it" 'jq -s -e "map(select(.mode==\"dance\" and .pass==true)) | length==1" "$LG/mode_pass.jsonl" >/dev/null'
  stop_sh
  echo "  -- history FAIL does not block: a FAIL record for hold, then hold starts"
  start_sim_only modes3
  echo '{"wall":1,"mode":"hold","result":"WALKRUN_RECOVERY_FAILED","pass":false}' > "$LG/mode_pass.jsonl"
  out=$(PM_BIN="$EXE" PM_LOGS="$LG" PM_ROOT="$HERE" bash "$HERE/start.sh" --list < /dev/null 2>&1)
  check "--list prints all 6 modes and the chord table" '[ "$(echo "$out" | grep -cE "^  (check|hold|exit|clip2|clip4|dance) ")" = 6 ]'
  run_start_sh --mode hold; rc=$?
  check "hold starts (no history gate, no confirmation) and is armed" '[ $rc -eq 0 ] && grep -q "^OK: listening" "$LG/start.out" && grep -q "armed=1" "$LG/service.log"'
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "hold run finished COMPLETED (3 s window)" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40'
  sleep 3.5
  check "the result is not spoken (no 执行完成), run_report names the mode" 'R=$(latest_report); [ "$(jq -r .mode "${R}run_report.json")" = hold ] && jq -s -e "[.[]|select(.kind==\"voice\" and .text==\"执行完成\")]|length==0" "$LG/service_events.jsonl" >/dev/null'
  out=$(PM_BIN="$EXE" PM_LOGS="$LG" PM_ROOT="$HERE" PM_AUTOSTART_UNIT=pm_none_test bash "$HERE/start.sh" --status 2>&1)
  check "start.sh --status: service running, mode, last result, autostart line" 'echo "$out" | grep -q "服务    : 运行中" && echo "$out" | grep -q "模式 hold" && echo "$out" | grep -q "自启动"'
  stop_sh
  echo "  -- export (all logs of the run in one archive)"
  out=$(PM_BIN="$EXE" PM_LOGS="$LG" PM_ROOT="$HERE" bash "$HERE/start.sh" --export-logs "$LG/export" 2>&1); rc=$?
  A=$(ls "$LG"/export/*.tar.gz 2>/dev/null | head -1); tar -tzf "$A" > "$LG/export.list" 2>/dev/null
  check "start.sh --export-logs: one archive + sha256, INDEX.txt, runs (compact set), service log, config.yaml" '[ $rc -eq 0 ] && [ -n "$A" ] && ( cd "$LG/export" && sha256sum -c --quiet *.tar.gz.sha256 ) && grep -q "INDEX.txt" "$LG/export.list" && grep -q "logs/runs/.*/run_report.json" "$LG/export.list" && grep -q "logs/runs/.*/trace_compact.csv" "$LG/export.list" && grep -q "config.yaml" "$LG/export.list" && ! grep -q "service.pid" "$LG/export.list"'
}

dry() { PM_BIN="$EXE" PM_LOGS=/tmp/pm_logs_dry PM_ROOT="$HERE" bash "$HERE/start.sh" --dry-run --iface eth0 "$@" < /dev/null 2>&1 | grep "^DRY-RUN"; }
scn_settle() {
  echo "== S33 (P5.3) service state machine: recoverable exits (clean end, operator START x2, recoverable fault) settle to IDLE WITHOUT any acknowledgement, a second F1+F3 / L1+A run works; unrecoverable exits stay in HOLD; no automatic take-over"
  echo "  -- (a) clean end -> SETTLE -> IDLE, then a SECOND run in the same service"
  start_env settle_a -- --run-s 1.0
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "run 1 finished (rc=0), service settles (no ack needed) (the recoverable end is logged, not spoken)" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40 && waitfor "$LG/service.log" "SETTLED: WalkRun confirmed" 30'
  check "no HOLD, no CRITICAL, no ack file needed; state.json IDLE" '! log_has "HOLD:" && ! log_has "CRITICAL" && [ ! -e "$LG/ACK" ] && waitfor "$LG/state.json" "\"state\":\"IDLE\"" 5'
  check "guardian of run 1 ended normally, a new guardian is ready before IDLE (heartbeat fresh)" 'jq -e ".guardian_alive == true" "$LG/state.json" >/dev/null'
  sleep 3.5
  R1=$(latest_report); R1=${R1%/}
  check "run 1 report is complete although the guardian ended early (post-exit recording finished: log_stats, post-exit state >= 1.5 s)" '[ "$(ev_count "$R1" log_stats)" = 1 ] && awk -v b="$(jq -r .logging.state_post_exit_s "$R1/run_report.json")" "BEGIN{exit !(b>=1.5)}" && [ "$(jq -r .summary.result "$R1/run_report.json")" = COMPLETED ]'
  trig 0.5
  check "second F1+F3 + dance chord accepted straight away (admission passed again), no ack" 'waitn "$LG/service.log" "READY: model loaded" 2 30'
  check "second run takes control only after the second F1+F3 + dance chord and COMPLETES" 'waitn "$LG/service.log" "RUN FINISHED rc=0" 2 40 && [ "$(grep -c "keys released, announcing" "$LG/service.log")" = 2 ]'
  sleep 3.5
  R2=$(latest_report); R2=${R2%/}
  check "run 2 started CLEAN: policy_state_reset clean (reference index 0, previous action 0, history identical), tick 0 identical to run 1 (frame, action_prev = 0)" '[ "$R1" != "$R2" ] && jq -s -e "[.[]|select(.kind==\"policy_state_reset\")][0] | .clean==true and .motion_t==0 and .prev_action_abs_max==0" "$R2/events.jsonl" >/dev/null && [ "$(awk -F, "NR==1{for(i=1;i<=NF;i++){if(\$i==\"ssb_frame\")f=i}} NR==2{print \$f}" "$R1/trace.csv")" = "$(awk -F, "NR==1{for(i=1;i<=NF;i++){if(\$i==\"ssb_frame\")f=i}} NR==2{print \$f}" "$R2/trace.csv")" ] && awk -F, "NR==1{for(i=1;i<=NF;i++) if(\$i ~ /^action_prev:/) c[++n]=i} NR==2{for(k=1;k<=n;k++) if(\$c[k]!=0) bad=1; exit bad}" "$R2/trace.csv"'
  check "run 2 bit-exact replay (no state leaked into the policy)" 'ltool replay "$R2" | grep -q "REPLAY PASS"'
  stop_env
  echo "  -- (b) operator START x2 during the run -> SETTLE -> IDLE, then F1+F3 again"
  go_run settle_b -- --run-s 8.0 --ref-mode paused
  sleep 0.5; dclick
  check "operator exit (rc=10) -> settled without ack" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 30 && waitfor "$LG/service.log" "SETTLED" 30 && ! log_has "HOLD:" && ! log_has "CRITICAL"'
  trig 0.5
  check "F1+F3 after the operator exit loads (READY)" 'waitn "$LG/service.log" "READY: model loaded" 2 30'
  stop_env
  echo "  -- (c) recoverable fault (injected inference exception) -> WalkRun confirmed -> SETTLE -> IDLE (no HOLD)"
  export PM_SIM_INJECT="inference:15"
  go_run settle_c -- --run-s 8.0 --ref-mode paused
  unset PM_SIM_INJECT
  check "fault exit rc=10, recoverable: settled, no HOLD, nothing of it spoken" 'waitfor "$LG/service.log" "recoverable fault, WalkRun recovery confirmed" 30 && waitfor "$LG/service.log" "SETTLED" 30 && ! log_has "HOLD:" && ! sim_has "TTS.*异常已交还" && ! sim_has "TTS.*可再次开始"'
  trig 0.5
  check "F1+F3 loads again after the fault exit (no acknowledgement)" 'waitn "$LG/service.log" "READY: model loaded" 2 30'
  stop_env
  echo "  -- (d) the attitude gate: after the run the robot is NOT quiet (tilt 0.3 rad) -> stays in SETTLE (F1+F3 ignored with the reason) until it is quiet"
  go_run settle_d -- --run-s 2.0 --ref-mode paused
  echo "0.20 0.0" > "$SD/tilt"     # 0.20 rad: not unstable (< 0.30) but not quiet (>= 0.15)
  waitfor "$LG/service.log" "RUN FINISHED rc=0" 40; sleep 2.5
  trig 0.4
  check "while tilted: stays in SETTLE (no SETTLED), F1+F3 ignored naming the missing condition (attitude quiet)" '! log_has "SETTLED" && log_has "F1+F3 ignored: the last run just ended, waiting until" && grep -q "attitude is quiet" "$LG/service.log" && ! log_has "HOLD:"'
  rm -f "$SD/tilt"
  check "attitude quiet again -> SETTLED -> IDLE (still no HOLD)" 'waitfor "$LG/service.log" "SETTLED" 20 && ! log_has "HOLD:"'
  stop_env
  echo "  -- (e) V1.6.1 UNRECOVERABLE end (fallen robot): no HOLD, no ack: the service settles to IDLE by itself; the next F1+F3 admission decides"
  go_run settle_e --flip-after-user-s 0.4 -- --run-s 8.0 --ref-mode paused
  check "fallen -> rc=13 ABNORMAL end, no HOLD, settled to IDLE by itself" 'waitfor "$LG/service.log" "RUN FINISHED rc=13" 40 && log_has "ABNORMAL end" && waitfor "$LG/service.log" "SETTLED (abnormal end" 40 && ! log_has "HOLD:" && waitfor "$LG/state.json" "\"state\":\"IDLE\"" 5'
  trig 0.4
  check "F1+F3 is accepted again in IDLE (no ack); the fallen robot is then judged by the admission" 'waitn "$LG/service.log" "chord F1+F3 detected" 1 10 && ! log_has "F1+F3 ignored in state"'
  stop_env
}
scn_leadin() {
  echo "== S34 (P5.3) running modes replay the clip robust_d was trained on (1 s frozen first frame + SSB): lead-in in memory, motion.bin untouched; --torque-ff option logged and CRC-valid"
  start_env leadin -- --run-s 1.0 --ref-mode running
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "run finished" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 60'
  sleep 3.5; R=$(latest_report); R=${R%/}
  check "manifest: lead_in_frames 50, motion_frames 354 (file untouched, frozen hash ok), report policy_state_reset clip_frames 404" '[ "$(jq -r .lead_in_frames "$R/manifest.json")" = 50 ] && [ "$(jq -r .motion_frames "$R/manifest.json")" = 354 ] && [ "$(jq -r .motion_frozen_ok "$R/manifest.json")" = true ] && jq -s -e "[.[]|select(.kind==\"policy_state_reset\")][0].clip_frames==404" "$R/events.jsonl" >/dev/null'
  check "reference: frozen first frame during the lead-in (ref_jp identical for ticks 0..40), the dance moves afterwards; window = lead-in 1 s + 1.0 s dance + 0.5 s hold (~125 ticks)" 'awk -F, "NR==1{for(i=1;i<=NF;i++) if(\$i==\"ref_jp:left_knee_joint\") c=i; next} {v[NR-1]=\$c} END{ok=1; for(k=2;k<=41;k++) if(v[k]!=v[1]) ok=0; if(v[90]==v[1]) ok=0; exit !ok}" "$R/trace.csv" && n=$(( $(wc -l < "$R/trace.csv") - 1 )) && [ "$n" -ge 118 ] && [ "$n" -le 132 ]'
  check "bit-exact replay with the lead-in clip" 'ltool replay "$R" | grep -q "REPLAY PASS"'
  stop_env
  echo "  -- torque feed-forward option: --torque-ff (default OFF)"
  start_env ff -- --run-s 1.0 --ref-mode paused --torque-ff
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "run finished with --torque-ff, robot-side CRC/mode valid" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 60 && ! sim_has "BAD"'
  sleep 3.5; R=$(latest_report); R=${R%/}
  check "manifest guard_torque_ff true; trace tau_ff non-zero where the target was clipped; tau_train logged; q_cmd still inside the joint range" '[ "$(jq -r .guard_torque_ff "$R/manifest.json")" = true ] && awk -F, "NR==1{for(i=1;i<=NF;i++){if(\$i ~ /^tau_ff:/) f[++n]=i; if(\$i==\"clip_n\") cn=i}} NR>1{if(\$cn>0) for(k=1;k<=n;k++) if(\$f[k]!=0) nz=1} END{exit !nz}" "$R/trace.csv" && grep -q "tau_train:left_ankle_pitch_joint" "$R/trace.csv" && ltool replay "$R" | grep -q "REPLAY PASS"'
  stop_env
  start_env noff -- --run-s 1.0 --ref-mode paused
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  waitfor "$LG/service.log" "RUN FINISHED rc=0" 60; sleep 3.5; R=$(latest_report); R=${R%/}
  check "default: guard_torque_ff false and tau_ff all zero" '[ "$(jq -r .guard_torque_ff "$R/manifest.json")" = false ] && awk -F, "NR==1{for(i=1;i<=NF;i++) if(\$i ~ /^tau_ff:/) f[++n]=i} NR>1{for(k=1;k<=n;k++) if(\$f[k]!=0) nz=1} END{exit nz}" "$R/trace.csv"'
  stop_env
}

# ============================================================================================================================ V1.5.1
ev_ms() {   # ms between the first service event matching $1 (state_note msg regex) and the first runner_phase event $2, in service_events.jsonl
  jq -s -r --arg a "$1" --arg b "$2" '([.[]|select(.kind=="state_note" and (.msg|test($a)))]|last|.t_mono) as $x | ([.[]|select(.kind=="runner_phase" and .phase==$b)]|last|.t_mono) as $y | (($y-$x)*1000|floor)' "$LG/service_events.jsonl" 2>/dev/null; }
sb_pid() { grep -o "standby runner started pid [0-9]*" "$LG/service.log" | tail -1 | awk '{print $5}'; }
scn_standby() {
  echo "== S35 (V1.5.1/V2.6) pre-warmed runner: model + warm-up + DDS monitors at service start-up; F1+F3 only enters selection, the dance chord triggers the real-time checks (trigger -> READY < 1 s instead of ~3 s); every run is still a fresh process"
  start_env standby -- --run-s 1.0 --ref-mode paused
  check "standby runner started at service start-up and reached phase STANDBY BEFORE any key (model loaded, warm-up done)" 'waitfor "$LG/service.log" "standby runner started" 5 && waitfor "$LG/standby.out" "=== phase STANDBY$" 20 && grep -q "warm-up: 8 read-only" "$LG/standby.out"'
  check "standby: no lock, no command writer, no RPC (nothing reached the robot), state.json standby=ready" '! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff" && ! sim_has "first damping" && jq -e ".standby==\"ready\"" "$LG/state.json" >/dev/null'
  P1=$(sb_pid)
  press $KEY_PREP 0.5; waitfor "$LG/service.log" "F1+F3 accepted: precheck passed" 10
  check "F1+F3 alone does NOT consume the standby (same runner pid still alive, nothing triggered)" 'kill -0 $P1 && ! log_has "pre-warmed runner pid $P1 triggered"'
  press $KEY_GO 0.5; waitfor "$LG/service.log" "READY: model loaded" 30
  L1=$(ev_ms "trigger chord L1\\+A detected" READY); echo "  [info] dance chord -> admission passed (READY) = ${L1} ms (pre-warmed)"
  check "trigger -> READY in < 1000 ms; the pre-warmed runner (same pid) was triggered, not a new process" '[ "$L1" -ge 0 ] && [ "$L1" -lt 1000 ] && log_has "pre-warmed runner pid $P1 triggered"'
  waitfor "$LG/service.log" "RUN FINISHED rc=0" 60; sleep 3.5
  R=$(latest_report); R=${R%/}
  check "run through the pre-warmed runner: COMPLETED, manifest standby_runner true, the artifacts re-verified at the trigger (artifact_rehash_at_trigger PASS)" '[ "$(jq -r .result "$R/run_report.json")" = COMPLETED ] && [ "$(jq -r .standby_runner "$R/manifest.json")" = true ] && jq -e "select(.name==\"artifact_rehash_at_trigger\")|.pass" "$R"/run_report.json >/dev/null 2>&1 || grep -q "artifact_rehash_at_trigger" "$R/run_report.json"'
  check "after the run: SETTLED -> IDLE, a NEW standby runner (different pid) is pre-warmed again" 'waitfor "$LG/service.log" "SETTLED" 20 && waitfor "$LG/service.log" "standby runner started pid" 10 && [ "$(grep -c "standby runner started pid" "$LG/service.log")" -ge 2 ] && [ "$(sb_pid)" != "$P1" ]'
  waitfor "$LG/standby.out" "=== phase STANDBY$" 20; sleep 0.5
  echo "  -- START x2 in SELECT_WAIT cancels; the standby is kept (nothing was triggered)"
  P2=$(sb_pid); press $KEY_PREP 0.5; waitfor "$LG/service.log" "F1+F3 accepted" 10; dclick; sleep 0.5
  check "START x2 in SELECT_WAIT: selection cancelled, the standby runner is still alive and unused" 'log_has "START x2 in SELECT_WAIT" && kill -0 $P2'
  echo "  -- standby crash: kill -9 while IDLE -> logged, restarted; F1+F3 + the dance chord right after the kill use the COLD path and still work"
  K=$(sb_pid); kill -9 "$K" 2>/dev/null; sleep 0.3
  trig 0.5
  check "standby killed: service logs it (control never touched), trigger -> cold runner -> READY" 'waitfor "$LG/service.log" "standby runner ended after" 5 && waitfor "$LG/service.log" "runner started (cold" 5 && waitfor "$LG/service.log" "READY: model loaded" 30'
  waitfor "$LG/service.log" "RUN FINISHED" 60; sleep 3.5; waitfor "$LG/service.log" "standby runner started pid" 15; waitfor "$LG/standby.out" "=== phase STANDBY$" 25; sleep 0.5
  echo "  -- the triggered runner is killed before control (abnormal exit): service continues, IDLE, F1+F3 allowed again"
  press $KEY_PREP 0.5; NE=$(grep -c "runner ended before taking control" "$LG/service.log"); press $KEY_GO 0.3
  K=$(sb_pid); sleep 0.6; kill -9 $(pgrep -f "partymimic runner --iface lo" | head -1) 2>/dev/null
  check "runner killed after the trigger (before ARM): service back to IDLE (not HOLD), nothing was sent, a new pre-warmed runner follows" 'waitfor "$LG/service.log" "runner ended before taking control\|RUN FINISHED" 20 && ! log_has "HOLD:" && waitfor "$LG/service.log" "standby runner started pid" 20'
  waitfor "$LG/standby.out" "=== phase STANDBY$" 25; sleep 0.5
  trig 0.5
  check "after the crash F1+F3 + dance chord work again (new pre-warmed runner -> READY)" 'waitfor "$LG/service.log" "READY: model loaded" 30'
  stop_env
  echo "  -- A/B: --no-standby (cold start at the trigger: model load + warm-up + 1 s traffic windows)"
  start_env standby_cold -- --run-s 1.0 --ref-mode paused --no-standby
  press $KEY_PREP 0.5; press $KEY_GO 0.5; waitfor "$LG/service.log" "READY: model loaded" 30
  L2=$(ev_ms "trigger chord L1\\+A detected" READY); echo "  [info] dance chord -> admission passed = ${L2} ms (cold, --no-standby) vs ${L1} ms (pre-warmed)"
  check "--no-standby: no standby runner at all, the cold runner works; it is slower than the pre-warmed one by > 500 ms" '! log_has "standby runner started" && log_has "runner started (cold" && [ "$L2" -gt $((L1 + 500)) ]'
  stop_env
}
scn_dds() {
  echo "== S36 (V1.5.1) DDS entity lifecycle: root cause of the field crash reproduced, the fix stress-tested against hot rt/lowcmd + rt/lowstate traffic (loopback robot)"
  kill_test_procs -9; sleep 0.5; SD="/tmp/pm_sim_dds"; rm -rf "$SD"; mkdir -p "$SD"; echo 0 > "$SD/keys"
  "$SIM" --dir "$SD" > "$SD/sim.out" 2>&1 & SIMPID=$!; sleep 1.0
  ST="$B/dev/dds_stress"
  out=$(timeout 120 "$ST" --mechanism 1000 --iters 100 2>&1); rc=$?
  if echo "$out" | grep -q "prevent_callbacks.*Assertion"; then ok "ROOT CAUSE reproduced: destroying a reader with a data_available listener while callbacks are in flight aborts in EntityDelegate::prevent_callbacks() (rc $rc = SIGABRT) - the same assertion as the field log"
  else echo "  [info] mechanism demo did not abort here (rc=$rc): this CycloneDDS build has assertions disabled; the field robot's build has them enabled"; fi
  out=$(timeout 300 "$ST" --iters 600 --window 0.05 --link-cycles 60 2>&1); rc=$?
  check "Link::measure_traffic / discover_writers x600 in two threads + 60 Link create/close/destroy cycles against hot traffic: no crash, entities never destroyed (rc 0)" '[ $rc -eq 0 ] && echo "$out" | grep -q "STRESS OK: 600" && echo "$out" | grep -q "LINK CYCLES OK: 60" && ! echo "$out" | grep -q "Assertion"'
  check "rolling history after warm-up reports the factory rt/lowcmd writer traffic (~500 Hz) and lowstate rate (monitors are live)" 'echo "$out" | grep -q "writers(lowcmd)=1" && echo "$out" | grep -q "lowstate [0-9]* Hz"'
  echo "  -- V1.8 additions: the rest of the README 16 rule (no DDS entity is ever destroyed) is checked too"
  check "static rule: no DDS entity is destroyed anywhere in src/ (no CloseChannel / dds_delete / delete of a reader|writer / AudioClient reset); Link::close parks into the process-lifetime graveyard; Tts parks its AudioClient" '! grep -nE "CloseChannel\(|dds_delete|delete +(sub|pub|reader|writer|audio|client)|audio\.reset\(\)|audio_client\.reset\(\)" "$HERE"/src/*.cpp && grep -q "graveyard().push_back" "$HERE/src/link.cpp" && grep -q "(void)I.audio.release()" "$HERE/src/tts.cpp"'
  out=$(timeout 300 "$ST" --link-cycles 40 --write --iters 50 --window 0.05 2>&1); rc=$?
  check "40 Link create/enable_write/close/destroy cycles (the guardian / runner pattern: command writer + RPC client every cycle) against hot traffic: no crash, no Assertion" '[ $rc -eq 0 ] && echo "$out" | grep -q "LINK CYCLES OK: 40" && ! echo "$out" | grep -q "Assertion"'
  out=$(timeout 60 "$ST" --reinit 2>&1); rc=$?
  check "a second Link on another DDS domain is refused loudly (the SDK singleton would silently keep the first network); the same network again is fine" '[ $rc -eq 0 ] && echo "$out" | grep -q "REINIT OK: refused" && echo "$out" | grep -q "REINIT SAME-NETWORK OK"'
  kill -TERM "$SIMPID" 2>/dev/null; sleep 0.5; kill -9 "$SIMPID" 2>/dev/null; wait 2>/dev/null
  echo "  -- whole-process lifecycle: 4 service start/stop cycles (service + guardian + standby runner, each with its own DDS participant) against the hot loopback robot"
  for c in 1 2 3 4; do
    start_env ddscyc$c -- --run-s 1.0
    [ $c -ge 3 ] && { trig 0.5; waitfor "$LG/service.log" "READY: model loaded" 30; }
    stop_env
    check "cycle $c: service exited by itself (no kill -9 needed), no DDS Assertion / abort / SIGABRT in any process log" '! kill -0 "$SVCPID" 2>/dev/null && ! grep -rlE "Assertion|prevent_callbacks|terminate called|Aborted" "$LG" 2>/dev/null | grep -q .'
  done
}
scn_timeline() {
  echo "== S37 (V1.5.1) full-clip timeline on the loopback robot: lead-in frozen first frame + the WHOLE clip + last frame held; nothing cut by the runner fail-safe (TL_RUN_S / PM_ROOT_OVERRIDE select another package)"
  RS="${TL_RUN_S:-7.1}"
  start_env timeline -- --run-s "$RS" --ref-mode running
  press $KEY_PREP ${1:-0.5}
  if [ -n "${TL_TRIGGER_BITS:-}" ]; then press "$TL_TRIGGER_BITS" 0.5; else press $KEY_GO 0.5; fi   # default first dance; V2.9 may select R1+A for diy_full
  waitfor "$LG/service.log" "READY: model loaded" 30
  check "run finished COMPLETED (window $RS s)" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" $(( ${TL_WAIT:-90} ))'
  sleep 3.5; R=$(latest_report); R=${R%/}
  LI=$(jq -r .lead_in_frames "$R/manifest.json"); MF=$(jq -r .motion_frames "$R/manifest.json"); PL=$(jq -r .planned_total_s "$R/manifest.json"); FS=$(jq -r .failsafe_s "$R/manifest.json")
  MAXF=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="ssb_frame") c=i} NR>1{if($c+0>m)m=$c+0} END{print m}' "$R/trace.csv")
  HOLDN=$(awk -F, -v last=$((LI+MF-1)) 'NR==1{for(i=1;i<=NF;i++) if($i=="ssb_frame") c=i} NR>1 && $c+0==last{n++} END{print n+0}' "$R/trace.csv")
  FIRSTN=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i ~ /^ref_jp:/) f[++n]=i; next} NR==2{for(k=1;k<=n;k++) b[k]=$f[k]} NR>1{for(k=1;k<=n;k++) if (($f[k]-b[k])^2 > 1e-12) {print NR-2; exit}} END{}' "$R/trace.csv")
  TICKS=$(jq -r .control_ticks "$R/run_report.json")
  echo "  [info] lead-in $LI frames, clip $MF frames, last frame index $((LI+MF-1)); reference reached frame $MAXF; last frame held for $HOLDN ticks; first frame held for $FIRSTN ticks; $TICKS ticks, planned $PL s, fail-safe $FS s"
  check "the reference reached the LAST frame of lead-in + clip (index $((LI+MF-1))): the dance was not cut" '[ "$MAXF" = "$((LI+MF-1))" ]'
  check "last frame held ~0.5 s (end_hold_s) before the hand-back: 25 +- 2 ticks at 50 Hz" '[ "$HOLDN" -ge 23 ] && [ "$HOLDN" -le 28 ]'
  check "first frame frozen for the lead-in (>= $LI ticks on frame 0/1)" '[ "$FIRSTN" -ge $((LI - 1)) ]'
  check "total control ticks match the plan (planned $PL s +- 0.3 s) and stay below the fail-safe $FS s" 'awk -v t=$TICKS -v p=$PL -v f=$FS "BEGIN{d=t*0.02; exit !(d > p-0.3 && d < p+0.3 && d < f)}"'
  check "manifest records covers_whole_dance (running full window) and the runner logged the timeline line" '[ "$(jq -r .covers_whole_dance "$R/manifest.json")" = true ] && (grep -q "timeline: lead-in" "$R/console.log" || grep -q "timeline: lead-in" "$LG/standby.out")'
  stop_env
}
# ---------------------------------------------------------------- V1.6 announce_wait: the robot is taken over only after "开始舞蹈，请保持安全距离" finished + announce_wait_s, and the wait can be cancelled
evt() { jq -r "select(.kind==\"$2\") | .t_mono" "$(latest_report)events.jsonl" 2>/dev/null | head -1; }          # evt <report dir/> <kind>  (first event time)
evt_in() { jq -r "select(.kind==\"$1\") | $2" "$(latest_report)events.jsonl" 2>/dev/null | head -1; }              # evt_in kind jq-expr
sv_has() { grep -q -- "$1" "$LG/service_events.jsonl"; }
# GO prologue for the wait scenarios: F1+F3, READY, L1+A pressed; returns when the announcement phase has begun. args: sim args... -- service args...
wait_prologue() { local name="$1"; shift; start_env "$name" "$@"; trig; waitfor "$LG/service.log" "READY: model loaded" 30; waitfor "$LG/service.log" "keys released, announcing" 10; }
wait_after_announce() { waitfor "$LG/service.log" "announcement finished (" 10; sleep "${1:-0.8}"; }   # the runner is now inside announce_wait_s
cancelled_checks() {   # reason
  CR="$1"
  check "[$CR] cancelled BEFORE take-over: rc 7, service back to IDLE, nothing sent (no SwitchToUserCtrl, no user_lowcmd frame)" 'waitfor "$LG/service.log" "take-over CANCELLED" 20 && ! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff" && ! sim_has "first damping"'
  sleep 1
  check "[$CR] run_report: CANCELLED_BEFORE_TAKEOVER, took_control false; events.jsonl has the cancel event with reason $CR" '[ "$(rj .summary.result)" = CANCELLED_BEFORE_TAKEOVER ] && [ "$(rj .summary.took_control)" = false ] && [[ "$(evt_in cancel .reason)" =~ ^($CR)$ ]] && [ "$(evt_in cancel .took_control)" = false ]'
}
scn_v161() {
  echo "== S45 (V1.6.1 hotfix) deployment chain: plain ./start.sh runs the FULL dance with no authorisation / confirmation / prompt; READY is HELD (no timeout); L1+A runs; every end returns to IDLE; repeatable"
  echo "  -- (a) package contents / start.sh options: nothing of the manual-authorisation design is left"
  check "no authorize.sh, no config/authz.conf, no src/authz.cpp in the framework" '[ ! -e "$HERE/authorize.sh" ] && [ ! -e "$HERE/config/authz.conf" ] && [ ! -e "$HERE/src/authz.cpp" ]'
  check "no phrase / --confirm-protection / authz / register wording in start.sh or build.sh; start.sh never reads stdin" '! grep -qiE "I-ACCEPT|--phrase|--confirm-protection|authz|authorize\.sh|--revoke|--authorize" "$HERE/start.sh" "$HERE/build.sh" && ! grep -nE "(^|[;&| ])read( |$)" "$HERE/start.sh" | grep -v "while read -r name ref rs val voice desc" | grep -q .'
  out=$(PM_BIN="$EXE" PM_LOGS=/tmp/pm_logs_dry PM_ROOT="$HERE" bash "$HERE/start.sh" --dry-run --iface eth0 < /dev/null 2>&1)
  check "dry-run of plain ./start.sh (real interface name): mode dance, armed=1, service args carry NO authorisation/confirmation flag" 'echo "$out" | grep -q "mode=dance armed=1" && ! echo "$out" | grep -q -- "--accept-unvalidated\|--confirm-protection\|--i-confirm"'
  out=$(PM_BIN="$EXE" PM_LOGS=/tmp/pm_logs_dry PM_ROOT="$HERE" bash "$HERE/start.sh" --dry-run --iface eth0 --yes --accept-unvalidated < /dev/null 2>&1)
  check "old flags --yes / --accept-unvalidated are ignored (NOTE), never forwarded" 'echo "$out" | grep -q "obsolete and ignored" && echo "$out" | grep -q "armed=1" && ! echo "$out" | grep "^DRY-RUN" | grep -q -- "--yes\|--accept-unvalidated"'
  for m in hold exit clip2 clip4 dance; do d=$(dry --mode $m); check "[$m] armed=1 without any flag" 'echo "$d" | grep -q "armed=1"'; done
  d=$(dry --mode check); check "[check] read-only mode: armed=0 (the only unarmed mode)" 'echo "$d" | grep -q "armed=0"'
  out=$(PM_BIN="$EXE" PM_ROOT="$HERE" bash "$HERE/start.sh" --clear-estop < /dev/null 2>&1); rc=$?
  check "start.sh --clear-estop needs no confirmation (stdin closed: rc 0)" '[ $rc -eq 0 ]'
  echo "  -- (b) plain ./start.sh --sim (no other flag, stdin closed): F1+F3 -> READY -> held for 135 s (the old 120 s timeout is gone) -> L1+A -> FULL dance -> IDLE"
  start_sim_only v161
  run_start_sh; rc=$?
  check "start.sh (no flag, no prompt): rc 0, mode dance, armed, voice 程序启动成功" '[ $rc -eq 0 ] && grep -q "READY TO USE (mode dance" "$LG/start.out" && grep -q "armed=1" "$LG/service.log" && sim_has "TTS.*程序启动成功"'
  trig 0.5
  check "F1+F3: model loaded, admission passed, READY, voice 舞蹈准备就绪" 'waitfor "$LG/service.log" "READY: model loaded" 30 && sim_has "TTS.*准备就绪"'
  sleep 135
  check "still READY after 135 s: runner alive, no timeout, state READY, nothing sent to the robot" 'jq -e ".state == \"READY\"" "$LG/state.json" >/dev/null && ! log_has "timed out" && ! log_has "READY timeout" && ! log_has "ended before taking control" && ! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff"'
  press $KEY_GO 0.5
  check "L1+A after the long READY: voice 开始舞蹈，请保持安全距离, then the take-over (announcement + announce_wait_s), the FULL dance (7.1 s window) completes" 'sim_has "TTS.*开始舞蹈，请保持安全距离" && waitfor "$SD/sim_events.log" "first stiff user_lowcmd frame" 20 && waitfor "$LG/service.log" "RUN FINISHED rc=0" 60'
  sleep 1; R=$(latest_report)
  check "run_report: COMPLETED, mode dance, took control, WalkRun confirmed; announce_wait_s (1.0 s) respected" '[ "$(jq -r .result "${R}run_report.json")" = COMPLETED ] && [ "$(jq -r .mode "${R}run_report.json")" = dance ] && [ "$(jq -r .summary.took_control "${R}run_report.json")" = true ] && W0=$(evt "$R" wait_begin) && W1=$(evt "$R" wait_end) && awk -v a=$W0 -v b=$W1 "BEGIN{exit !(b-a >= 1.0)}"'
  check "settled back to IDLE by itself (no ack, no HOLD)" 'waitfor "$LG/service.log" "SETTLED" 40 && waitfor "$LG/state.json" "\"state\":\"IDLE\"" 10 && ! log_has "HOLD:"'
  echo "  -- (c) repeat: the same service runs the dance again; START x2 during the run hands back; abnormal end (runner killed) returns to IDLE and a further run works"
  trig 0.5
  check "second F1+F3 -> READY" 'waitn "$LG/service.log" "READY: model loaded" 2 30'
  press $KEY_GO 0.5
  waitfor "$LG/runner_status.json" "\"phase\":\"RUN\"" 25; sleep 1.5; dclick
  check "START x2 during the run: hand-back to WalkRun (rc=10), settle -> IDLE without ack" 'waitn "$LG/service.log" "RUN FINISHED rc=10" 1 40 && waitn "$LG/service.log" "SETTLED" 2 40 && ! log_has "HOLD:"'
  trig 0.5
  check "third F1+F3 -> READY" 'waitn "$LG/service.log" "READY: model loaded" 3 30'
  press $KEY_GO 0.5
  waitfor "$LG/runner_status.json" "\"phase\":\"RUN\"" 25; sleep 1.0
  RP=$(pgrep -f "partymimic runner --iface lo" | head -1); kill -9 "$RP"
  check "abnormal end (runner killed in control): guardian hands back, service returns to IDLE by itself (no HOLD, no ack)" 'waitfor "$LG/service.log" "ABNORMAL end" 40 && waitfor "$LG/service.log" "SETTLED (abnormal end" 40 && waitfor "$LG/state.json" "\"state\":\"IDLE\"" 10 && ! log_has "HOLD:" && [ ! -e "$LG/ACK" ]'
  sleep 2
  trig 0.5
  check "after the abnormal end a new F1+F3 is accepted and READY is reached again" 'waitn "$LG/service.log" "READY: model loaded" 4 40'
  dclick
  check "START x2 in READY cancels before control, back to IDLE" 'waitn "$LG/service.log" "back to IDLE" 1 20'
  stop_sh
  echo "  -- (d) emergency / protection paths still active in the same build: L2+B, runtime instability, e-stop file (see S5 fault, S9 unstable, S14 estop, S15 l2b) - run those scenarios too"
}
scn_announce_wait() {
  echo "== S39 (V1.6) announce_wait: L1+A -> announce 开始舞蹈，请保持安全距离 -> announcement FINISHED -> wait announce_wait_s (0.5 s) -> re-verify -> take-over; every step is logged"
  start_env annwait -- --run-s 1.0
  press $KEY_PREP 0.5; sleep 4   # the operator hears 检查中 + 舞蹈准备就绪 (est. 1.2 + 2.1 s) before choosing: the estimate below is then the go phrase alone (a quicker chord waits behind the phrase in flight, never starts earlier)
  press $KEY_GO 0.5
  check "run finished normally (rc 0) after the wait" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40'
  sleep 1
  R=$(latest_report)
  check "service_events.jsonl: announce_begin / announce_done (via estimated, not the cap)" 'sv_has "\"kind\":\"announce_begin\"" && sv_has "\"kind\":\"announce_done\",\"via\":\"estimated\""'
  check "events.jsonl: announce_begin / announce_done / wait_begin / wait_end all present, in this time order" 'for k in announce_begin announce_done wait_begin wait_end; do [ "$(ev_count "$R" $k)" -eq 1 ] || { echo "event $k"; exit 1; }; done; jq -s -r "[.[]|select(.kind|test(\"^(announce_begin|announce_done|wait_begin|wait_end)$\"))]|sort_by(.t_mono)|map(.kind)|join(\" \")" "$R/events.jsonl" | grep -q "^announce_begin announce_done wait_begin wait_end$"'
  A0=$(evt "$R" announce_begin); A1=$(evt "$R" announce_done); W0=$(evt "$R" wait_begin); W1=$(evt "$R" wait_end)
  ARM=$(jq -r 'select(.kind=="phase" and .phase=="ARM") | .t_mono' "$R/events.jsonl" | head -1)
  echo "  [info] announce_begin->announce_done $(awk -v a=$A0 -v b=$A1 'BEGIN{printf "%.2f",b-a}') s, wait $(awk -v a=$W0 -v b=$W1 'BEGIN{printf "%.2f",b-a}') s, wait_end->ARM $(awk -v a=$W1 -v b=$ARM 'BEGIN{printf "%.2f",b-a}') s"
  check "the announcement took its estimate (12 characters: 3.9 s) and did not hit the 6 s cap" 'awk -v a=$A0 -v b=$A1 "BEGIN{exit !(b-a >= 3.6 && b-a < 4.6)}"'
  check "wait after announce_done >= announce_wait_s (0.5 s: the V2.6 default) and < 0.8 s" 'awk -v a=$W0 -v b=$W1 "BEGIN{exit !(b-a >= 0.5 && b-a < 0.8)}"'
  check "take-over (phase ARM) comes AFTER wait_end: the robot was not taken over during the announcement or the wait" 'awk -v a=$W1 -v b=$ARM "BEGIN{exit !(b >= a)}"'
  check "sim: the first stiff user_lowcmd frame is >= announcement (3.9 s) + 0.5 s after the voice request" 'T=$(awk "/TTS.*开始舞蹈/{print \$1; exit}" "$SD/sim_events.log"); F=$(awk "/first stiff user_lowcmd frame/{print \$1; exit}" "$SD/sim_events.log"); awk -v t=$T -v f=$F "BEGIN{exit !(f-t >= 4.8)}"'
  stop_env
  echo "  -- announce_wait_s 0 (site/dev override): no extra wait"
  start_env annwait0 -- --run-s 1.0 --announce-wait-s 0
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  waitfor "$LG/service.log" "RUN FINISHED rc=0" 40; sleep 1
  check "announce_wait_s 0: wait_begin and wait_end within 0.9 s of each other (only the final re-verification: scan window 0.5 s)" 'W0=$(evt "$(latest_report)" wait_begin); W1=$(evt "$(latest_report)" wait_end); awk -v a=$W0 -v b=$W1 "BEGIN{exit !(b-a < 0.9)}"'
  stop_env
  echo "  -- TTS disabled (--no-tts): nothing to wait for, announce_wait_s (0.5 s) still applies"
  start_env annnotts -- --run-s 1.0 --no-tts
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  waitfor "$LG/service.log" "RUN FINISHED rc=0" 40; sleep 1
  check "no audio: announce_done via no_audio at once, wait_end >= 0.5 s after wait_begin, run completed" 'sv_has "\"kind\":\"announce_done\",\"via\":\"no_audio\"" && W0=$(evt "$(latest_report)" wait_begin); W1=$(evt "$(latest_report)" wait_end); awk -v a=$W0 -v b=$W1 "BEGIN{exit !(b-a >= 0.5)}"'
  stop_env
}
scn_cancel_wait() {
  echo "== S40 (V1.6) START x2 (double click) while the announcement is playing / while waiting: cancel, no take-over"
  wait_prologue cancelann -- --run-s 1.0 --announce-wait-s 3.0
  sleep 0.4; dclick
  cancelled_checks start_double_click
  check "voice says 急停 and the service is IDLE again (a new F1+F3 is possible)" 'sim_has "TTS.*急停" && log_has "back to IDLE"'
  stop_env
  wait_prologue cancelwait -- --run-s 1.0 --announce-wait-s 3.0
  wait_after_announce 0.8; dclick
  cancelled_checks start_double_click
  check "the cancel happened INSIDE the wait: announce_done and wait_begin were logged before the cancel, no wait_end" '[ "$(ev_count "$(latest_report)" announce_done)" -eq 1 ] && [ "$(ev_count "$(latest_report)" wait_begin)" -eq 1 ] && [ "$(ev_count "$(latest_report)" wait_end)" -eq 0 ]'
  stop_env
}
scn_estop_wait() {
  echo "== S41 (V1.6) e-stop (latch file) / remote L2+B while waiting: nothing is sent (not yet taken over), cancel; the latch file is NOT cleared (stays until ./start.sh --clear-estop)"
  wait_prologue estopwait -- --run-s 1.0 --announce-wait-s 3.0
  wait_after_announce 0.8; echo "estop" > /tmp/partymimic_cpp_ESTOP
  cancelled_checks estop_file
  check "e-stop latch still set (existing semantics: cleared only by ./start.sh --clear-estop) and the next F1+F3 is BLOCKED by it" '[ -e /tmp/partymimic_cpp_ESTOP ]'
  sleep 4; trig 0.5
  check "F1+F3 after the e-stop: BLOCKED (estop_file_absent) - never READY" 'waitfor "$LG/service.log" "rc=6" 40 && grep -rq "estop_file_absent" "$LG"/runs/*/console.log'
  rm -f /tmp/partymimic_cpp_ESTOP
  stop_env
  wait_prologue l2bwait -- --run-s 1.0 --announce-wait-s 3.0
  wait_after_announce 0.8; setkeys 0x220; sleep 0.6; setkeys $KEY_NONE
  cancelled_checks remote_l2b
  stop_env
}
scn_fsm_wait() {
  echo "== S42 (V1.6) FSM leaves the entry state / attitude / lowstate problems while waiting: cancel, never taken over"
  wait_prologue fsmwait -- --run-s 1.0 --announce-wait-s 3.0
  wait_after_announce 0.8; echo 1 > "$SD/fsm"
  cancelled_checks fsm_changed
  check "the cancel reason is logged, not spoken" '! sim_has "TTS.*检查失败"'
  stop_env
  wait_prologue tiltwait -- --run-s 1.0 --announce-wait-s 3.0
  wait_after_announce 0.8; echo "0.7 0" > "$SD/tilt"
  cancelled_checks tilt
  stop_env
  wait_prologue mutewait -- --run-s 1.0 --announce-wait-s 3.0
  wait_after_announce 0.8; touch "$SD/mute"
  cancelled_checks lowstate_timeout
  rm -f "$SD/mute"
  stop_env
}
scn_term_wait() {
  echo "== S43 (V1.6) service SIGTERM while waiting (and guardian killed while waiting): cancel, nothing sent"
  wait_prologue termwait -- --run-s 1.0 --announce-wait-s 3.0
  wait_after_announce 0.8; kill -TERM "$SVCPID"
  check "runner cancelled by the signal, robot never switched, service exited" 'waitfor "$LG/service_events.jsonl" "service_start" 1; for _ in $(seq 1 300); do kill -0 "$SVCPID" 2>/dev/null || break; sleep 0.1; done; ! kill -0 "$SVCPID" 2>/dev/null && ! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff"'
  check "cancel event reason signal" 'R=$(latest_report); [ "$(jq -r "select(.kind==\"cancel\")|.reason" "$R/events.jsonl" | head -1)" = signal ]'
  stop_env
  wait_prologue gdwait -- --run-s 1.0 --announce-wait-s 3.0
  wait_after_announce 0.8; GP=$(awk '$1=="pid"{print $2}' /tmp/partymimic_cpp_guardian.alive); kill -9 "$GP"
  cancelled_checks 'guardian|signal'   # the runner's own guardian check, or the service (CRITICAL guardian dead) SIGTERMs it first: both cancel
  stop_env
}

# ---- V1.6 A1: reference-aware instability judge, end to end on the loopback robot. The loopback robot REPLAYS the pelvis attitude of a MuJoCo rollout of the whole DIY dance (sim_robot --quat-replay);
#      the runner runs the real policy stack, so its reference quaternion is the real one. Replay files: results/diy/v16/A_deploy/a1_make_replay.py (TJ_REPLAY_DIR, default /tmp/a1_replay).
#      Use PM_ROOT_OVERRIDE=<DIY package root> (the DIY dance, 45.5 s): the default package only has the generic clip.
# ---- V2.3 config scenario helpers: a private copy of the package tree (symlinks except config.yaml), so that config.yaml / assets can be changed freely
cfg_case() {   # cfg_case <name> -> directory with config.yaml (copy) and assets/ (symlinked per dance dir)
  local SRC="${PM_ROOT_OVERRIDE:-$HERE}"; local d=/tmp/pm_cfg_$1; rm -rf "$d"; mkdir -p "$d/assets"; for f in "$SRC"/*; do case "$(basename "$f")" in config.yaml|assets|build|logs) ;; *) ln -s "$f" "$d/$(basename "$f")";; esac; done
  cp "$SRC/config.yaml" "$d/config.yaml"; for a in "$SRC"/assets/*; do ln -s "$a" "$d/assets/$(basename "$a")"; done; rm -f "$d/assets/manifest.sha256"; cp "$SRC/assets/manifest.sha256" "$d/assets/manifest.sha256"; mkdir -p "$d/audio"; echo "$d"   # the model list is COPIED: the binary completes it (new dances) and tests edit it
}
scn_admission_fail() {
  echo "== S47 (V1.8) admission failure (hash / identity / foreign status) never reaches READY, never takes over, and never plays 准备就绪"
  local C D
  echo "  -- (a) assets already differ from the sha256 in config.yaml when the service starts: it REFUSES TO START (V2.3 identity gate)"
  C=$(cfg_case hash1); rm -f "$C/assets/ssb"; mkdir -p "$C/assets/ssb"; for f in "$HERE"/assets/ssb/*; do ln -s "$f" "$C/assets/ssb/$(basename "$f")"; done
  rm -f "$C/assets/ssb/policy_params.txt"; cp "$HERE/assets/ssb/policy_params.txt" "$C/assets/ssb/policy_params.txt"; echo "# edited: hash differs from config.yaml" >> "$C/assets/ssb/policy_params.txt"
  PM_ROOT="$C" start_env hash1 -- --run-s 1.0
  sleep 4
  check "V2.3+: the SERVICE itself refuses to start (identity gate: model file != config.yaml sha256): 'REFUSED TO START', no standby spawned, no runner, nothing spoken" 'log_has "REFUSED TO START: VERSION MISMATCH" && ! log_has "standby runner started" && ! kill -0 "$SVCPID" 2>/dev/null && ! sim_has "TTS"'
  trig 0.5; sleep 1
  check "F1+F3 does nothing (no service is running): no READY, no take-over, nothing sent" '! log_has "READY: model loaded" && ! sim_has "SwitchToUserCtrl" && ! sim_has "TTS"'
  stop_env
  echo "  -- (b) a hash changes AFTER the standby runner started (the V1.6.1 field case): admission BLOCKED; (c) + rogue READY statuses written by ANOTHER pid meanwhile are ignored"
  D=$(cfg_case hash2); rm -f "$D/assets/ssb"; mkdir -p "$D/assets/ssb"; for f in "$HERE"/assets/ssb/*; do ln -s "$f" "$D/assets/ssb/$(basename "$f")"; done
  rm -f "$D/assets/ssb/policy_params.txt"; cp "$HERE/assets/ssb/policy_params.txt" "$D/assets/ssb/policy_params.txt"
  PM_ROOT="$D" start_env hash2 -- --run-s 1.0
  echo "# edited after the standby runner started" >> "$D/assets/ssb/policy_params.txt"
  ( while true; do printf '{"phase":"READY","tm":1.0,"time":1.0,"pid":99999,"pkg":"%s","ver":"V1.8.0","ready_ok":true,"n_fail":0}' "rogue" > "$LG/runner_status.json.tmp"; mv -f "$LG/runner_status.json.tmp" "$LG/runner_status.json"; sleep 0.03; done ) & ROGUE=$!
  trig 0.5
  check "BLOCKED: artifact_rehash_at_trigger / frozen hash FAIL reported; service back to IDLE" 'waitfor "$LG/service.log" "run result=BLOCKED" 30 && grep -q "artifact_rehash_at_trigger\|artifact_policy_params\|package_identity" "$LG/service.log"'
  sleep 2; kill $ROGUE 2>/dev/null; wait $ROGUE 2>/dev/null
  check "NEVER READY: no READY line, no take-over / stiff frame; the hash problem is logged, not spoken (V2.6 select flow: 舞蹈准备就绪 is the selection prompt, spoken at F1+F3 before any admission)" '! log_has "READY: model loaded" && ! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff" && ! sim_has "TTS.*版本不一致"'
  check "the rogue status of another pid was seen and IGNORED (CRITICAL ... IGNORED), never believed" 'log_has "runner_status.json is written by pid 99999" && log_has "IGNORED"'
  check "run_report of the blocked run: result BLOCKED, runner_pid of the real runner, exit code 6; run_report.json .admission has the failing item" '[ "$(rj .result)" = BLOCKED ] && [ "$(rj .runner_pid)" != null ] && jq -e "[.admission[]|select(.pass==false)]|length>=1" "$(latest_report)/run_report.json" >/dev/null'
  stop_env
  echo "  -- (d) the normal path still reaches READY only with a passed admission (ready_ok carried by the status of the service's own runner)"
  start_env adm_ok -- --run-s 1.0
  trig 0.5
  check "clean tree: READY reached, the run completes; run_report.json shows no failing admission item, with the runner pid" 'waitfor "$LG/service.log" "READY: model loaded" 30 && waitfor "$LG/service.log" "RUN FINISHED rc=0" 60 && sleep 3 && jq -e "([.admission[]|select(.pass==false)]|length)==0 and .runner_pid > 0" "$(latest_report)/run_report.json" >/dev/null'
  stop_env
}

scn_residue() {
  echo "== S48 (V1.8) stale / foreign framework processes: one service per machine, refusal or cautious clean-up before start, detection while running, single guardian, only OUR processes are ever touched"
  local H P1 P2 DEC1 DEC2 FH
  stray_runner() {   # a standby runner that does NOT belong to the service (like the old V1.6 one): same exe name, role runner, same logs dir
    PM_LOGS="$LG" "${1:-$EXE}" runner --sim --iface lo --run-s 1.0 --authority-max 1.0 --ref-mode paused --standby --trigger-file "$LG/TRIGGER_stray" --status-file "$LG/stray_status.json" --wait-go "$LG/GO_stray" > "$LG/stray_$2.out" 2>&1 &
    echo $!
  }
  echo "  -- (a) only ONE service per machine: a second service (same or other logs dir) is refused by the /tmp lock; the first keeps working"
  start_env res1 -- --run-s 1.0
  check "second service, same logs: refused (rc 2, 'already holds ... lock' + pid of the first)" 'o=$(PM_LOGS="$LG" "$EXE" service --sim 2>&1); rc=$?; [ $rc -eq 2 ] && echo "$o" | grep -q "already holds" && echo "$o" | grep -q "pid $SVCPID"'
  check "second service with ANOTHER logs dir (a replaced logs/ used to defeat the old lock): refused too" 'mkdir -p /tmp/pm_logs_other; o=$(PM_LOGS=/tmp/pm_logs_other "$EXE" service --sim 2>&1); [ $? -eq 2 ] && echo "$o" | grep -q "already holds /tmp/partymimic_cpp_service_sim.lock"'
  trig 0.5
  check "the first service is unharmed: F1+F3 -> READY" 'waitfor "$LG/service.log" "READY: model loaded" 30 && kill -0 "$SVCPID"'
  echo "  -- (g) one guardian: a second guardian exits with rc 3 and leaves the heartbeat of the service's guardian alone"
  GP=$(awk '$1=="pid"{print $2}' /tmp/partymimic_cpp_guardian.alive)
  o=$(PM_LOGS="$LG" "$EXE" guardian --sim --iface lo 2>&1); rc=$?
  check "second guardian: rc 3 'another guardian is alive'; heartbeat file still belongs to the service's guardian (pid $GP)" '[ $rc -eq 3 ] && echo "$o" | grep -q "another guardian is alive" && [ "$(awk "\$1==\"pid\"{print \$2}" /tmp/partymimic_cpp_guardian.alive)" = "$GP" ] && kill -0 "$GP"'
  stop_env
  echo "  -- (b) stale processes before the service starts: direct start REFUSES (lists them), start.sh cleans up cautiously and starts; decoys are never touched"
  start_sim_only res2
  rm -rf /tmp/pm_old_exe; mkdir -p /tmp/pm_old_exe; cp "$EXE" /tmp/pm_old_exe/partymimic
  P1=$(stray_runner /tmp/pm_old_exe/partymimic old); sleep 3; rm -f /tmp/pm_old_exe/partymimic     # an OLDER BUILD: its executable is gone from disk (replaced) while it runs
  PM_LOGS="$LG" "$EXE" guardian --sim --iface lo --report "$LG/stray_guardian.json" > "$LG/stray_g.out" 2>&1 & P2=$!; sleep 2
  bash -c 'exec -a "partymimic runner --sim --standby" sleep 300' & DEC1=$!               # decoy: argv looks like ours, the executable is sleep
  mkdir -p /tmp/pm_decoy; cp /bin/sleep /tmp/pm_decoy/partymimic; /tmp/pm_decoy/partymimic 300 & DEC2=$!   # decoy: executable name partymimic, but no framework sub-command
  sleep 0.5
  check "procs lists the stray runner (marked: executable replaced on disk) and the stray guardian, and NOT the decoys" 'o=$(PM_LOGS="$LG" "$EXE" procs --sim 2>&1); [ $? -eq 3 ] && echo "$o" | grep -q "pid $P1 .*runner" && echo "$o" | grep -q "EXECUTABLE REPLACED ON DISK" && echo "$o" | grep -q "pid $P2 .*guardian" && ! echo "$o" | grep -q "pid $DEC1 " && ! echo "$o" | grep -q "pid $DEC2 "'
  check "service started directly (no clean-up): REFUSED TO START (rc 2), the stale pids listed, never 'service starting', strays untouched" 'o=$(PM_LOGS="$LG" "$EXE" service --sim 2>&1); rc=$?; [ $rc -eq 2 ] && echo "$o" | grep -q "stale partymimic processes" && echo "$o" | grep -q "pid $P1 " && grep -q "REFUSED TO START" "$LG/service.log" && ! grep -q "service starting" "$LG/service.log" && kill -0 $P1 && kill -0 $P2'
  run_start_sh; rc=$?
  check "./start.sh --sim: cautious clean-up (SIGTERM, verified gone), then the service starts; guardian alive OK" '[ $rc -eq 0 ] && grep -q "SIGTERM -> runner pid $P1" "$LG/service.log" && grep -q "verified gone: runner pid $P1" "$LG/service.log" && grep -q "verified gone: guardian pid $P2" "$LG/service.log" && grep -q "^OK: listening" "$LG/start.out"'
  check "the stray processes are really gone; the decoys are alive (only our own framework processes are ever touched)" '! kill -0 $P1 2>/dev/null && ! kill -0 $P2 2>/dev/null && kill -0 $DEC1 && kill -0 $DEC2'
  echo "  -- (e) a stray appears while the service runs: detected within ~4 s, voice 存在残留进程, F1+F3 refused, cancelled READY runner; gone -> allowed again"
  stop_sh
  kill $DEC1 $DEC2 2>/dev/null; kill_test_procs -9; sleep 0.5
  start_env res3 -- --run-s 1.0
  press $KEY_PREP 0.5; waitfor "$LG/service.log" "F1+F3 accepted" 10
  P1=$(stray_runner "$EXE" late); sleep 0.5
  check "while in SELECT_WAIT: CRITICAL stale/foreign process, not spoken, the selection is cancelled (nothing loaded or sent), state back to IDLE" 'waitfor "$LG/service.log" "CRITICAL: STALE / FOREIGN framework process" 10 && waitfor "$LG/service.log" "dance selection cancelled" 10 && ! sim_has "TTS.*存在残留进程" && ! sim_has "SwitchToUserCtrl"'
  press $KEY_PREP 0.5; sleep 0.5
  check "F1+F3 REFUSED with the reason while the stray lives (no SELECT_WAIT again), not spoken" 'log_has "F1+F3 REFUSED" && jq -e ".blocked | startswith(\"STALE\")" "$LG/state.json" >/dev/null'
  press $KEY_GO 0.5
  check "a dance chord does nothing dangerous (IDLE: ignored); still nothing sent" '! sim_has "SwitchToUserCtrl" && ! sim_has "first stiff"'
  kill -TERM "$P1"; wait "$P1" 2>/dev/null
  check "stray gone: 'F1+F3 allowed again' logged, F1+F3 + dance chord -> READY again" 'waitfor "$LG/service.log" "are gone: F1+F3 allowed again" 10 && trig 0.5 && waitn "$LG/service.log" "READY: model loaded" 1 30'
  stop_env
  echo "  -- (c) the control lock is HELD (a runner may be driving the robot): the clean-up touches NOTHING; once released it cleans"
  start_sim_only res4
  P1=$(stray_runner "$EXE" held); sleep 3
  flock -n /tmp/partymimic_cpp_control.lock -c "sleep 40" & FH=$!; sleep 0.5
  check "procs --cleanup with the lock held: REFUSED ('control lock is HELD'), rc 3, the stray is still alive (never kill while possibly in control)" 'o=$(PM_LOGS="$LG" "$EXE" procs --sim --cleanup 2>&1); rc=$?; [ $rc -eq 3 ] && echo "$o" | grep -q "control lock is HELD" && kill -0 $P1'
  kill $FH 2>/dev/null; pkill -f "sleep 40" 2>/dev/null; sleep 0.5
  check "lock released: the same command cleans up (SIGTERM, verified gone), rc 0" 'o=$(PM_LOGS="$LG" "$EXE" procs --sim --cleanup 2>&1); [ $? -eq 0 ] && echo "$o" | grep -q "verified gone: runner pid $P1" && ! kill -0 $P1 2>/dev/null'
  kill -TERM "$SIMPID" 2>/dev/null; sleep 0.5; kill -9 "$SIMPID" 2>/dev/null; wait 2>/dev/null; rm -f /tmp/partymimic_cpp_control.lock /tmp/partymimic_cpp_guardian.alive
}

scn_switch() {
  echo "== S50 (V2.5/V2.6) multi-dance trigger latency: F1+F3 then the dance chord -> admission passed (READY) and -> take-over (ARM) for every ENABLED dance (needs a >= 2-dance package: PM_ROOT_OVERRIDE=<unzipped package>)"
  start_env switch -- --run-s 1.0
  local names=() chordbits=() n=0
  mapfile -t names < <(python3 - "$PM_ROOT/config.yaml" <<'PY'
import re,sys
t=open(sys.argv[1]).read(); i=t.index("dances:"); j=t.index("\nmodes:")
for blk in re.split(r"\n  - name: ", "\n"+t[i:j])[1:]:
    nm=blk.split("\n")[0].strip(); en=re.search(r"enabled:\s*(\S+)",blk)
    if en and en.group(1)=="false": continue
    print(nm)
PY
)
  mapfile -t chordbits < <(python3 - "$PM_ROOT/config.yaml" <<'PY'
import re,sys
t=open(sys.argv[1]).read(); i=t.index("dances:"); j=t.index("\nmodes:")
bits={"R1":0x1,"L1":0x2,"START":0x4,"SELECT":0x8,"R2":0x10,"L2":0x20,"F1":0x40,"F3":0x80,"A":0x100,"B":0x200,"X":0x400,"Y":0x800,"UP":0x1000,"RIGHT":0x2000,"DOWN":0x4000,"LEFT":0x8000}
for blk in re.split(r"\n  - name: ", "\n"+t[i:j])[1:]:
    en=re.search(r"enabled:\s*(\S+)",blk)
    if en and en.group(1)=="false": continue
    m=re.search(r"trigger:\s*(\S+)",blk); v=0
    for k in m.group(1).split("+"): v|=bits[k]
    print(hex(v))
PY
)
  sleep 4   # the pre-warmed standby of the default dance is ready
  local k=0
  for rep in 1 2; do
    for i in "${!chordbits[@]}"; do
      k=$((k+1))
      press $KEY_PREP 0.5; waitfor "$LG/service.log" "F1+F3 accepted" 10
      press "${chordbits[$i]}" 0.5
      waitn "$LG/service.log" "READY: model loaded" $k 60
      local t0 t1 t2
      t0=$(cat "$LG/service_events.jsonl" "$(latest_report)/events.jsonl" 2>/dev/null | jq -r 'select(.kind=="trigger_chord") | .t_mono' | tail -1)   # service events go to the active run's events.jsonl (V2.6.2)
      t1=$(cat "$LG/service_events.jsonl" "$(latest_report)/events.jsonl" 2>/dev/null | jq -r 'select(.kind=="state_note" and (.msg|startswith("READY: model loaded"))) | .t_mono' | tail -1)
      waitn "$LG/service.log" "RUN FINISHED" $k 90; sleep 1   # the k-th finished run (a plain waitfor matches the first one forever)
      t2=$(jq -r 'select(.kind=="phase" and .phase=="ARM") | .t_mono' "$(latest_report)/events.jsonl" 2>/dev/null | head -1)
      echo "  [info] rep $rep dance #$i (${names[$i]:-?}) chord ${chordbits[$i]}: trigger -> admission passed (READY) = $(awk -v a=$t0 -v b=$t1 'BEGIN{printf "%.0f", (b-a)*1000}') ms; trigger -> take-over (ARM) = $(awk -v a=$t0 -v b=$t2 'BEGIN{printf "%.2f", (b-a)}') s"
      sleep "${SWITCH_SETTLE:-7}"   # the standbys are re-warmed one after the other after the run (~1.2 s each); SWITCH_SETTLE=3 shows the first seconds
    done
  done
  check "every enabled dance was triggered and COMPLETED" '[ "$(grep -c "RUN FINISHED rc=0" "$LG/service.log")" -ge $(( 2*${#chordbits[@]} )) ]'
  stop_env
}

scn_config() {
  echo "== S49 (V2.3) config.yaml: strict validation / refusal matrix, and a TWO-dance config (second dance = model files + YAML only, no rebuild) switched by its own load chord"
  local C o rc
  edit() { python3 - "$@" <<'PY'
import sys,re
p,a,b=sys.argv[1],sys.argv[2],sys.argv[3]
t=open(p).read(); assert a in t,(a); open(p,'w').write(t.replace(a,b,1))
PY
  }
  echo "  -- (a) every kind of broken config is REFUSED before anything starts (check rc 2 with the reason; a direct service start refuses too and never logs 'service starting')"
  refuse_case() {   # refuse_case <name> <expected text> <edit python-args...>
    local n="$1" want="$2"; shift 2
    C=$(cfg_case "$n"); edit "$C/${EDIT_REL:-config.yaml}" "$@"
    o=$(PM_ROOT="$C" "$EXE" check 2>&1); rc=$?
    local o2; o2=$(PM_ROOT="$C" PM_LOGS="/tmp/pm_cfgrefuse_logs" timeout 8 "$EXE" service --sim 2>&1); local rc2=$?
    if [ $rc -eq 2 ] && echo "$o" | grep -q -- "$want" && [ $rc2 -eq 2 ] && ! grep -q "service starting" /tmp/pm_cfgrefuse_logs/service.log 2>/dev/null; then ok "refused: $n  ($want)"; else bad "refused: $n  (rc=$rc/$rc2: $o)"; fi
    rm -rf /tmp/pm_cfgrefuse_logs
  }
  C=$(cfg_case good); check "the shipped example config validates (check rc 0, dance listed, protections named)" 'o=$(PM_ROOT="$C" "$EXE" check 2>&1); [ $? -eq 0 ] && echo "$o" | grep -q "dance ssb" && echo "$o" | grep -q "START x2 = hand back to WalkRun, L2+B = emergency PASSIVE"'
  rm -rf /tmp/pm_cfgrefuse_logs
  EDIT_REL=assets/manifest.sha256   # the model list is the integrity source now: a changed hash in it must refuse the start
  refuse_case badsha "sha256 .* != assets/manifest.sha256" "$(head -1 "$HERE/assets/manifest.sha256" | cut -c1-64)" "0000000000000000000000000000000000000000000000000000000000000000"
  EDIT_REL=config.yaml
  refuse_case shaform "64 lowercase hex" "    run_s: 7.1" $'    run_s: 7.1\n    sha256:\n      onnx: abc123\n      params: abc123\n      motion: abc123'
  refuse_case nomodel "is missing" "    run_s: 7.1" $'    run_s: 7.1\n    onnx: assets/ssb/nothere.onnx'
  refuse_case escape "relative path under assets" "    run_s: 7.1" $'    run_s: 7.1\n    onnx: ../../etc/passwd'
  refuse_case badyaml "YAML error" "package: dev_ssb_example" "package: [unterminated"
  refuse_case tabs "tab indentation" "  prepare: F1+F3" "	prepare: F1+F3"
  refuse_case unknownkey "unknown top-level key" "
keys:
" "
bogus: 1
keys:
"
  refuse_case badver "framework" "framework: V2.6.2" "framework: V1.8.0"
  refuse_case startkey "START is reserved" "trigger: L1+A" "trigger: L1+START"
  refuse_case dampkey "L2+B" "trigger: L1+A" "trigger: L2+B+F1"
  refuse_case singlekey "at least two keys" "trigger: L1+A" "trigger: R1"
  refuse_case sameasprepare "ambiguous chords" "trigger: L1+A" "trigger: F1+F3"
  refuse_case containsprepare "ambiguous chords" "trigger: L1+A" "trigger: F1+F3+A"
  refuse_case oldgokey "go" "  prepare: F1+F3" "  go: L1+A"
  refuse_case oldloadkey "load" "    trigger: L1+A" "    load: L1+A"
  refuse_case notrigger 'needs a `trigger` chord' $'    trigger: L1+A\n' ""
  refuse_case badenabled "true|false" "    run_s: 7.1" $'    enabled: maybe\n    run_s: 7.1'
  refuse_case noneenabled "no dance is enabled" "    run_s: 7.1" $'    enabled: false\n    run_s: 7.1'
  refuse_case badkeyname "unknown key" "trigger: L1+A" "trigger: L1+ZZ"
  refuse_case toolong "max_run_s" "run_s: 7.1" "run_s: 30"
  refuse_case rangebad "watchdog_s must be" "  authority: 1.0" "  watchdog_s: 9
  authority: 1.0"
  echo "  -- (b) a SECOND dance: copy its model files + add a YAML entry (no rebuild); F1+F3 then ITS trigger chord (L1+B) runs it, F1+F3 then L1+A runs the default; a THIRD, disabled dance has no trigger and is never warmed"
  C=$(cfg_case two); rm -f "$C/assets/ssb"; mkdir -p "$C/assets/ssb" "$C/assets/ssb2"; for f in "$HERE"/assets/ssb/*; do ln -s "$f" "$C/assets/ssb/$(basename "$f")"; cp "$f" "$C/assets/ssb2/"; done
  python3 - "$C/config.yaml" <<'PY'
import sys
p=sys.argv[1]; t=open(p).read()
i=t.index('  - name: ssb'); j=t.index('modes:')
blk=t[i:j].rstrip('\n')+'\n'
b2=blk.replace('name: ssb','name: ssb2').replace('trigger: L1+A','trigger: L1+B').replace('assets/ssb/','assets/ssb2/')
b3=blk.replace('name: ssb','name: ssb3').replace('trigger: L1+A','trigger: L1+X').replace('assets/ssb/','assets/ssb2/').replace('    run_s','    enabled: false\n    run_s')
open(p,'w').write(t[:j].rstrip('\n')+'\n'+b2+'\n'+b3+'\n'+t[j:])
PY
  check "two-dance config validates, both dances listed with their chords" 'o=$(PM_ROOT="$C" "$EXE" check 2>&1); [ $? -eq 0 ] && echo "$o" | grep -q "dance ssb  " && echo "$o" | grep -q "dance ssb2 .*trigger L1+B" && echo "$o" | grep -q "dance ssb3 .*DISABLED"'
  PM_ROOT="$C" start_env two -- --run-s 1.0
  check "service log names the dances: ssb default, ssb2 on L1+B, ssb3 DISABLED (no trigger, not warmed)" 'log_has "dance ssb \[default, pre-warmed first\]: trigger L1+A" && log_has "dance ssb2: trigger L1+B" && log_has "dance ssb3: DISABLED"'
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "F1+F3 -> L1+A: dance ssb COMPLETED, report + manifest name the dance" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40 && [ "$(rj .summary.result)" = COMPLETED ] && [ "$(rj .policy_name)" = ssb ]'
  sleep 3
  press $KEY_PREP 0.5; press 0x202 0.5   # F1+F3, release, L1+B (0x2 + 0x200)
  check "F1+F3 then L1+B: dance ssb2 (its OWN pre-warmed standby takes over), COMPLETED as ssb2 with its own model files" 'log_has "trigger chord L1+B detected (dance ssb2)" && waitn "$LG/service.log" "RUN FINISHED rc=0" 2 40 && [ "$(rj .policy_name)" = ssb2 ]'
  check "protections unchanged for the second dance: no damping frame on the WALKRUN hand-back, fsm 802 confirmed" '! sim_has "first damping user_lowcmd frame" && sim_has "SwitchToInternalCtrl mode=2(WALKRUN) -> fsm 802"'
  sleep 3
  press $KEY_PREP 0.5; press 0x402 0.5   # F1+F3, release, L1+X = the DISABLED dance: no trigger exists
  check "the disabled dance has no trigger: L1+X does nothing (still SELECT_WAIT, nothing sent)" '! log_has "detected (dance ssb3)" && [ "$(jq -r .state "$LG/state.json")" = SELECT_WAIT ]'
  dclick
  stop_env
  echo "  -- (c) config.yaml EDITED while the service runs (identity changes): F1+F3 / L1+A refused with VERSION MISMATCH until restarted"
  C=$(cfg_case edit); PM_ROOT="$C" start_env edit -- --run-s 1.0
  echo "# edited while running" >> "$C/config.yaml"; sleep 5
  check "service notices (CRITICAL config.yaml changed), not spoken" 'log_has "config.yaml changed on disk after this service started" && ! sim_has "TTS.*版本不一致"'
  press $KEY_PREP 0.5; sleep 1
  check "F1+F3 REFUSED, no READY, nothing sent" 'log_has "F1+F3 REFUSED" && ! log_has "READY: model loaded" && ! sim_has "SwitchToUserCtrl"'
  stop_env
}

scn_select() {
  echo "== S51 (V2.6) dance selection flow: F1+F3 only enters SELECT_WAIT; a trigger in IDLE is ignored; one trigger per selection; held chord does not repeat; full release needed; after a run F1+F3 is needed again; START x2 / L2+B cancel; disabled dance has no trigger"
  local C
  C=$(cfg_case select); rm -f "$C/assets/ssb"; mkdir -p "$C/assets/ssb" "$C/assets/ssb2"; for f in "$HERE"/assets/ssb/*; do ln -s "$f" "$C/assets/ssb/$(basename "$f")"; cp "$f" "$C/assets/ssb2/"; done
  python3 - "$C/config.yaml" <<'PY'
import sys
p=sys.argv[1]; t=open(p).read()
i=t.index('  - name: ssb'); j=t.index('modes:')
blk=t[i:j].rstrip('\n')+'\n'
b2=blk.replace('name: ssb','name: ssb2').replace('trigger: L1+A','trigger: L1+B').replace('assets/ssb/','assets/ssb2/')
b3=blk.replace('name: ssb','name: ssb3').replace('trigger: L1+A','trigger: L1+X').replace('assets/ssb/','assets/ssb2/').replace('    run_s','    enabled: false\n    run_s')
open(p,'w').write(t[:j].rstrip('\n')+'\n'+b2+'\n'+b3+'\n'+t[j:])
PY
  PM_ROOT="$C" start_env select -- --run-s 1.0
  press $KEY_GO 0.5
  check "a dance chord in IDLE (without F1+F3) does nothing: ignored, nothing loaded or sent" 'log_has "ignored in state IDLE: press F1+F3 first" && ! log_has "READY: model loaded" && ! sim_has "SwitchToUserCtrl"'
  press $KEY_PREP 0.5
  check "F1+F3 only enters SELECT_WAIT (no runner triggered, nothing loaded, nothing sent), voice 检查中 + 舞蹈准备就绪" 'waitfor "$LG/service.log" "F1+F3 accepted: precheck passed" 10 && ! log_has "READY: model loaded" && [ "$(jq -r .state "$LG/state.json")" = SELECT_WAIT ] && sim_has "TTS.*检查中" && sim_has "TTS.*准备就绪"'
  sleep 3
  check "SELECT_WAIT has no timeout (still waiting after 3 s)" '[ "$(jq -r .state "$LG/state.json")" = SELECT_WAIT ]'
  press 0x400 0.4; press 0x402 0.5   # X alone (single key), then L1+X (the disabled dance: no trigger exists)
  check "a single key and the DISABLED dance's chord (L1+X) do nothing" '[ "$(jq -r .state "$LG/state.json")" = SELECT_WAIT ] && ! log_has "detected (dance ssb3)"'
  press 0x202 0.5   # L1+B -> ssb2
  check "L1+B starts dance ssb2: admission + announcement + take-over (voice only 开始舞蹈, no second 检查中)" 'waitfor "$LG/service.log" "trigger chord L1+B detected (dance ssb2)" 10 && waitfor "$LG/service.log" "READY: model loaded" 30 && [ "$(sim_count "TTS.*检查中")" -le 1 ] && [ "$(sim_count "TTS.*准备就绪")" -le 1 ]'
  press 0x102 0.4; press 0x202 0.4   # a second trigger while loading / running
  check "a second trigger while loading/running is ignored (one selection per F1+F3)" 'log_has "ignored in state RUNNING\|ignored in state LOADING" '
  check "the dance runs to the end (COMPLETED, ssb2) and the service returns to IDLE" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40 && [ "$(rj .policy_name)" = ssb2 ] && waitfor "$LG/service.log" "SETTLED" 20'
  press $KEY_GO 0.5
  check "after the run a dance chord alone does nothing: F1+F3 is needed again" 'log_has "ignored in state IDLE: press F1+F3 first" && [ "$(grep -c "RUN FINISHED" "$LG/service.log")" -eq 1 ]'
  echo "  -- F1+F3 and the dance chord without a full release in between"
  setkeys $KEY_PREP; sleep 0.5; setkeys 0x1C2; sleep 0.5; setkeys $KEY_NONE; sleep 0.6   # F1+F3 held, then L1+A+... superset (never an exact chord)
  setkeys $KEY_PREP; sleep 0.4; setkeys 0x102; sleep 0.5; setkeys $KEY_NONE; sleep 1.0    # F1+F3 -> L1+A WITHOUT 0.2 s of all-keys-up in between
  check "no dance starts without a full key release between F1+F3 and the dance chord" 'log_has "all keys must be released after F1+F3" || [ "$(grep -c "RUN FINISHED" "$LG/service.log")" -eq 1 ]'
  echo "  -- a held chord does not repeat; START x2 / L2+B cancel the selection"
  sleep 3; press $KEY_PREP 0.5; waitfor "$LG/service.log" "F1+F3 accepted" 10; dclick
  check "START x2 in SELECT_WAIT cancels (voice 急停); then L2+B in SELECT_WAIT cancels too (voice 阻尼模式)" 'waitfor "$LG/service.log" "START x2 in SELECT_WAIT" 10'
  press $KEY_PREP 0.5; waitn "$LG/service.log" "F1+F3 accepted" 3 10; press 0x220 0.5
  check "L2+B in SELECT_WAIT: selection cancelled, nothing sent" 'log_has "dance selection cancelled (L2+B)" && sim_has "TTS.*阻尼模式"'
  stop_env
}
scn_noresp() {
  echo "== S60 (V2.11) reference-aware NO_RESPONSE: --sim injections into the DETECTOR input only (the policy and the robot are untouched); joint 8 = right_hip_yaw_joint, inject tick 60"
  local R
  local kind
  for kind in noresp_stuck noresp_hard; do
    export PM_SIM_INJECT="$kind:60"; export PM_SIM_INJECT_JOINT=8
    go_run nr_$kind -- --run-s 4.0 --ref-mode paused
    unset PM_SIM_INJECT PM_SIM_INJECT_JOINT
    check "[$kind] NO_RESPONSE exit (rc=10 -> EXITED_WALKRUN)" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 40 && sleep 1 && [ "$(rj .summary.fault)" = NO_RESPONSE ] && [ "$(rj .summary.result)" = EXITED_WALKRUN ]'
    check "[$kind] exit reason carries the per-joint counters (joint name, err, dq, approach, cmd_step, ref_speed, ref_err, streak)" 'grep -q "NO_RESPONSE.*right_hip_yaw_joint err .* dq .* appr .* cmd_step .* ref_spd .* ref_err .* cnt " "$(latest_report)/run_report.json" && grep -q "SIM INJECT $kind at tick 60" "$(latest_report)/console.log"'
  done
  check "[noresp_stuck] dynamic rule fired: static command (1.7 rad off), joint not approaching, streak 8" 'R=$(ls -d /tmp/pm_logs_nr_noresp_stuck/runs/*/ | tail -1); grep -q "not approaching the command" "${R}run_report.json" && grep -q "right_hip_yaw_joint err 1.70 dq 0.00 appr 0.00 cmd_step 0.00 ref_spd 0.00 .* cnt 8" "${R}run_report.json"'
  check "[noresp_hard] absolute emergency fired although the joint was approaching (dynamic streak stayed 0): 2.8 rad > 2.5" 'R=$(ls -d /tmp/pm_logs_nr_noresp_hard/runs/*/ | tail -1); grep -q "ABSOLUTE emergency" "${R}run_report.json" && grep -q "appr 5.00 .* cnt 0" "${R}run_report.json"'
  # V2.13 E5: a WRIST-ONLY reference error must no longer trip TRACKING_LOST (the rule now uses the 15 leg+waist joints)
  export PM_SIM_INJECT="noresp_wrist:60"; export PM_SIM_INJECT_JOINT=8
  go_run nr_wrist -- --run-s 4.0 --ref-mode paused
  unset PM_SIM_INJECT PM_SIM_INJECT_JOINT
  check "[noresp_wrist] V2.13 E5: six wrist joints 2.8 rad off the reference -> all-29 RMS > 0.6 but leg+waist RMS 0 -> run COMPLETED, no fault (the old rule would have fired TRACKING_LOST)" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40 && sleep 1 && [ "$(rj .summary.result)" = COMPLETED ] && [ "$(rj .summary.fault)" = NONE ] && jq -e ".noresp_stats.max_ref_rms_rad > 0.6 and .noresp_stats.max_ref_rms_body_rad < 0.1" "$(latest_report)/run_report.json" >/dev/null'
  check "[noresp_wrist] the wrist WARN counter reached its 25-tick window (WARN only, never a fault)" 'jq -e ".noresp_stats.wrist_warn_ticks >= 25" "$(latest_report)/run_report.json" >/dev/null'
  for kind in noresp_slewcmd noresp_slewref noresp_approach noresp_reflead; do
    export PM_SIM_INJECT="$kind:60"; export PM_SIM_INJECT_JOINT=8
    go_run nr_$kind -- --run-s 4.0 --ref-mode paused
    unset PM_SIM_INJECT PM_SIM_INJECT_JOINT
    check "[$kind] must NOT fault (joint > 1.5 rad off its command but exempt): run COMPLETED rc=0, fault NONE" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40 && sleep 1 && [ "$(rj .summary.result)" = COMPLETED ] && [ "$(rj .summary.fault)" = NONE ] && grep -q "SIM INJECT $kind at tick 60" "$(latest_report)/console.log"'
    check "[$kind] run_report noresp stats: command error > 1.5 seen, longest dynamic streak < 8" 'jq -e ".noresp_stats.max_cmd_err_rad > 1.5 and .noresp_stats.max_streak_ticks < 8" "$(latest_report)/run_report.json" >/dev/null'
  done
  export PM_SIM_INJECT="noresp_tracklost:60"; export PM_SIM_INJECT_JOINT=8
  go_run nr_tracklost -- --run-s 4.0 --ref-mode paused
  unset PM_SIM_INJECT PM_SIM_INJECT_JOINT
  check "[noresp_tracklost] command followed but 1.4 rad off the reference for 8 ticks -> NO_RESPONSE with a TRACKING_LOST reason (rc=10)" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 40 && sleep 1 && [ "$(rj .summary.fault)" = NO_RESPONSE ] && jq -r .summary.exit_reason "$(latest_report)/run_report.json" | grep -q "TRACKING_LOST: joint right_hip_yaw_joint"'
  stop_env
}
scn_refrate() {
  echo "== S61 (V2.11) ABS_RATE is reference-relative: a fast torso rotation WITH the reference (sim: published reference := measured attitude, roll ramp 0.36 rad in 0.1 s = 3.6 rad/s > 3.0) must not fire; ref_aware_rate=0 (legacy) fires"
  local C
  export PM_SIM_INJECT="refrot:0"
  go_run refrate --tilt-ramp 3.0,0.36,0.1 -- --run-s 6.0 --ref-mode running
  unset PM_SIM_INJECT
  check "reference rotates with the robot: no UNSTABLE, run COMPLETED rc=0 (fault NONE)" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40 && sleep 1 && [ "$(rj .summary.result)" = COMPLETED ] && [ "$(rj .summary.fault)" = NONE ]'
  check "tilt_judge stats: reference valid during the ramp, reference tilt rate > 3 rad/s, robot tilt > 0.30 rad, no trigger" 'jq -e ".tilt_judge.stats.samples_ref_valid > 20 and .tilt_judge.stats.max_ref_tilt_rate_rad_s > 3.0 and .tilt_judge.stats.max_tilt_rad > 0.3 and .tilt_judge.ref_aware_rate == true" "$(latest_report)/run_report.json" >/dev/null'
  stop_env
  C=$(cfg_case refrate_legacy); sed -i 's/^  log_mode: compact/  log_mode: compact\n  ref_aware_rate: 0/' "$C/config.yaml"
  export PM_SIM_INJECT="refrot:0"
  PM_ROOT="$C" go_run refrate_legacy --tilt-ramp 3.0,0.36,0.1 -- --run-s 6.0 --ref-mode running
  unset PM_SIM_INJECT
  check "legacy (config ref_aware_rate=0): the same motion fires UNSTABLE[ABS_RATE] -> EXITED_WALKRUN rc=10" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 40 && sleep 1 && [ "$(rj .summary.fault)" = UNSTABLE ] && grep -q "ABS_RATE" "$(latest_report)/run_report.json"'
  stop_env
}
[ -f "$HERE/dev/audio_scn.sh" ] && . "$HERE/dev/audio_scn.sh"   # V2.6.1 dance music + LED strip scenarios (audio_sync audio_offset audio_exits audio_crash_recover audio_faults audio_repeat audio_realtime audio_light_hold)
[ -f "$HERE/dev/log_scn.sh" ] && . "$HERE/dev/log_scn.sh"   # V2.6 log-system scenarios (logc_complete logc_fault logc_full logc_compat)
SCN=("$@"); [ ${#SCN[@]} -eq 0 ] && SCN=(clean abort_ready abort_run guardian fault blocked term rival fsm_change unstable oem_fall recovery_fail estop l2b race rpc_delay inject release arm_fail caps commloss start_sh guardian_fatal log_complete log_clips log_events log_async log_crash modes settle leadin standby dds timeline announce_wait cancel_wait estop_wait fsm_wait term_wait admission_fail residue config switch noresp refrate)
# V2.6.2: scenarios that analyse the 50 Hz trace / obs.bin / state_stream (bit-exact replay, per-tick columns) need the FULL log set: they run on a private package copy with log_mode: full (compact is the default
# and writes none of these files). Everything else runs on the shipped config (compact).
FULL_SCN=" log_complete log_clips log_events log_async log_crash leadin settle timeline "
for s in "${SCN[@]}"; do
  if [[ "$FULL_SCN" == *" $s "* ]] && declare -F full_case >/dev/null; then OLD_ROOT="$PM_ROOT"; PM_ROOT="$(full_case "x$s")"; export PM_ROOT; "scn_$s"; PM_ROOT="$OLD_ROOT"; export PM_ROOT
  else "scn_$s"; fi
done
echo; echo "exit-path checks: $PASS passed, $FAILN failed"; [ $FAILN -eq 0 ]

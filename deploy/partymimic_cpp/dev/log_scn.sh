# V2.6 log-system scenarios (sourced by exit_paths.sh; uses its helpers): compact layout, fault snapshot, compact <-> full consistency, full mode.
full_case() { local C; C=$(cfg_case "lf$1"); sed -i 's/^  log_mode: compact/  log_mode: full/' "$C/config.yaml"; echo "$C"; }
cr() { jq -r "$1" "$R/run_report.json" 2>/dev/null; }

scn_logc_complete() {
  echo "== S51 compact logging (default): clean run -> only the compact file set, field_summary, merged events, last tick in the trace"
  export PM_KEEP_TRACE50=1
  start_env logcc -- --run-s 4.0 --ref-mode paused
  unset PM_KEEP_TRACE50
  trig; waitfor "$LG/service.log" "READY: model loaded" 30
  check "run finished" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 40'
  sleep 3.5; R=$(latest_report); R=${R%/}
  check "compact file set present: run_report field_summary manifest events trace_compact safety_clips" 'for f in run_report.json field_summary.txt manifest.json events.jsonl trace_compact.csv safety_clips.csv; do [ -s "$R/$f" ] || { echo missing $f; exit 1; }; done'
  check "NOT written in compact mode: obs.bin state_stream.bin exit_frames.csv anomaly_summary.* fault_snapshot.json (normal completion) runner.out duplicate" 'for f in obs.bin state_stream.bin exit_frames.csv anomaly_summary.json anomaly_summary.txt fault_snapshot.json runner.out; do [ ! -e "$R/$f" ] || { echo unexpected $f; exit 1; }; done'
  check "manifest records log_mode=compact; run_report schema pm-run-log-5; logtool check PASS (compact layout)" '[ "$(jq -r .log_mode "$R/manifest.json")" = compact ] && [ "$(cr .schema)" = pm-run-log-5 ] && ltool check "$R" > "$LG/check.out" 2>&1 && grep -q "LOGCHECK PASS" "$LG/check.out"'
  check "trace_compact.csv at 10 Hz: rows ~ ticks/5 (+ rate-limited extremes), 29-joint q/dq/q_policy/q_cmd/ref_jp/ref_jv columns, last tick present" 'n=$(( $(wc -l < "$R/trace_compact.csv") - 1 )); t=$(cr .control_ticks); [ "$n" -ge $((t/5)) ] && [ "$n" -le $((t/5 + t/4 + 8)) ] && h=$(head -1 "$R/trace_compact.csv") && for g in q: dq: q_policy: q_cmd: ref_jp: ref_jv:; do echo "$h" | grep -q ",${g}left_hip_pitch_joint" || exit 1; done; for c in tilt infer_ms_max step_ms_max trk_ref_rms_max trk_cmd_rms_max tau_ratio_max margin_min; do echo "$h" | grep -q "$c" || exit 1; done; lastn=$(tail -1 "$R/trace_compact.csv" | cut -d, -f2); [ "$lastn" -ge $((t-1)) ]'
  check "compact <-> 50 Hz consistency: every 10 Hz sample row equals the 50 Hz trace row with the same tick n (q, dq, q_cmd, ref_jp)" 'python3 - "$R" <<PY
import csv,sys
R=sys.argv[1]
full={int(float(r["n"])):r for r in csv.DictReader(open(R+"/trace.csv"))}
bad=0;n=0
for r in csv.DictReader(open(R+"/trace_compact.csv")):
    f=full.get(int(r["n"]))
    if f is None: bad+=1; continue
    n+=1
    for k in r:
        if k.split(":")[0] in ("q","dq","q_cmd","ref_jp") and ":" in k:
            if abs(float(r[k])-float(f[k]))>1e-3*max(1,abs(float(f[k]))): bad+=1; break
sys.exit(0 if n>10 and bad==0 else 1)
PY'
  check "events.jsonl is the ONE per-run stream: runner events + service events (voice with the announcement wait), no per-tick GetFsmId polling" '[ "$(ev_count "$R" voice)" -ge 1 ] && [ "$(ev_count "$R" announce_begin)" -ge 1 ] && [ "$(ev_count "$R" runner_phase)" -ge 3 ] && [ "$(ev_count "$R" manifest)" = 1 ] && [ "$(jq -s "[.[]|select(.kind==\"rpc\" and .api==\"GetFsmId\")]|length" "$R/events.jsonl")" -le 3 ] && [ ! -e "$R/service_events.jsonl" ]'
  check "field_summary.txt written; control timing unaffected (dt p99 < 22 ms, no dropped log records)" '[ -s "$R/field_summary.txt" ] && awk -v p="$(cr .timing.dt_ms.p99)" "BEGIN{exit !(p<22)}" && [ "$(cr .logging.dropped.ticks)" = 0 ]'
  echo "  [info] run dir: $(du -sk "$R" | cut -f1) KB compact (full-mode runs are ~ 5-6 KB/tick trace + obs.bin + state_stream)"
  stop_env
}

scn_logc_fault() {
  echo "== S52 fault snapshot (compact): JOINT_SPEED / NO_RESPONSE (sim injections of the two robot exits) + inference exception + watchdog hang -> the TRIGGER TICK is in trace_compact.csv and fault_snapshot.json (2 s before, 1 s after)"
  for spec in jspeed:JOINT_SPEED noresp:NO_RESPONSE inference:INFERENCE hang:WATCHDOG; do
    kind=${spec%%:*}; fault=${spec##*:}
    export PM_SIM_INJECT="$kind:120"
    go_run logf_$kind -- --run-s 8.0 --ref-mode paused
    unset PM_SIM_INJECT
    check "[$kind] run ended recoverably (EXITED_WALKRUN)" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 40'
    sleep 2; R=$(latest_report); R=${R%/}
    check "[$kind] fault $fault, WalkRun recovery confirmed (control logic unchanged)" '[ "$(cr .summary.fault)" = '$fault' ] && [ "$(cr .summary.result)" = EXITED_WALKRUN ] && [ "$(cr .summary.recovery_ok)" = true ]'
    check "[$kind] fault_snapshot.json: final, fault name + detail = the exit reason, trigger tick marked" 'F="$R/fault_snapshot.json"; jq -e --arg f '$fault' ".final==true and .fault==\$f and (.detail|length>0) and .class==\"FAULT\" and ([.ticks[]|select(.fault_row)]|length)==1" "$F" >/dev/null'
    check "[$kind] pre-window ~2 s at 50 Hz (>= 80 ticks), post window ~1 s (>= 30 lowstate samples at 50 Hz, exit command frames), 29 joints per array" 'F="$R/fault_snapshot.json"; jq -e "([.ticks[]|select(.when==\"pre\")]|length)>=80 and (.post_state|length)>=30 and ((.post_cmd|length)>=1 or \"$kind\"==\"hang\") and (.ticks[0].q|length)==29 and (.ticks[0].q_cmd|length)==29 and (.ticks[0].ref_jv|length)==29 and (.worst_joints_at_trigger.abs_dq|length)==3" "$F" >/dev/null'
    check "[$kind] the trigger tick (fault_row) is the LAST tick of the run and is a row of trace_compact.csv (flag column F), same tick number" 'F="$R/fault_snapshot.json"; n=$(jq -r "[.ticks[]|select(.fault_row)][0].n" "$F"); [ "$n" = "$(cr .control_ticks)" ] && awk -F, -v n="$n" "NR>1 && \$2==n {f=1} END{exit !f}" "$R/trace_compact.csv"'
    stop_env
  done
}

scn_logc_full() {   # the V2.5 full-mode behaviour (existing scenarios) under log_mode: full, + finalize identity compact <-> full
  echo "== S53 full mode (log_mode: full): the complete V2.5 file set + the existing logging scenarios; field_summary is identical whatever the mode"
  local C OLD="$PM_ROOT"; C=$(full_case 1); export PM_ROOT="$C"
  scn_log_complete; scn_log_clips; scn_log_events; scn_log_async
  start_env logfull2 -- --run-s 4.0 --ref-mode paused
  trig; waitfor "$LG/service.log" "READY: model loaded" 30; waitfor "$LG/service.log" "RUN FINISHED rc=0" 40; sleep 3.5
  R=$(latest_report); R=${R%/}
  check "full mode keeps trace.csv obs.bin state_stream.bin exit_frames.csv anomaly_summary.* and has no trace_compact.csv" 'for f in trace.csv obs.bin state_stream.bin exit_frames.csv anomaly_summary.txt; do [ -s "$R/$f" ] || exit 1; done; [ ! -e "$R/trace_compact.csv" ] && [ "$(jq -r .log_mode "$R/manifest.json")" = full ]'
  check "finalize identity: the same 50 Hz trace finalized as a compact run gives the byte-identical field_summary.txt" 'T=$(mktemp -d); cp -r "$R/." "$T/"; sed -i "s/\"log_mode\":\"full\"/\"log_mode\":\"compact\"/" "$T/manifest.json"; PM_KEEP_TRACE50=1 ltool finalize "$T" >/dev/null 2>&1; cmp -s "$R/field_summary.txt" "$T/field_summary.txt"; rc=$?; rm -rf "$T"; [ $rc -eq 0 ]'
  stop_env
  export PM_ROOT="$OLD"
}

scn_logc_compat() {   # real G1 logs of the V2.5 package (old format) through the finalize / check tools
  echo "== S54 old-format (V2.5, real robot) logs still parse: logtool check + finalize on copies of the three real runs"
  local RL=/home/unitree/workwpace/zjy_ws/PartyMimic/results/_reallogs/20261201_083439/logs/runs
  [ -d "$RL" ] || { echo "  [skip] real logs not present"; return; }
  for r in $(ls "$RL"); do
    T=$(mktemp -d); cp -r "$RL/$r/." "$T/"
    check "[$r] logtool check on the V2.5 log (full layout) does not FAIL on the new tool" 'ltool check "$T" > "$T/check.out" 2>&1; ! grep -q "^\[FAIL\].*\(trace.csv\|run_report\|events\)" "$T/check.out"'
    check "[$r] logtool finalize re-derives field_summary from the old trace.csv (schema pm-run-log-4, no log_mode) and keeps the full layout" 'ltool finalize "$T" >/dev/null 2>&1; [ -s "$T/field_summary.txt" ] && [ -s "$T/trace.csv" ] && [ -s "$T/anomaly_summary.txt" ] && grep -q "舞蹈段跟踪" "$T/field_summary.txt"'
    rm -rf "$T"
  done
}

# ---- V2.6: adapt the expectations of the V2.5 logging scenarios (S26 / S28) to the merged event stream WITHOUT editing exit_paths.sh:
#  * GetFsmId polls are no longer recorded one by one (only failed / slow ones; every FSM change is still an fsm_change event)
#  * events before the run directory exists (F1+F3 selection, its voice) live in logs/service_events.jsonl; the run's events.jsonl holds the run's own + the service events of the run
#  * the version string is the framework version; the config.yaml hash of a private config copy is compared with that copy
adapt() { local fn="$1"; shift; local body; body="$(declare -f "$fn")" || return 0; local e; for e in "$@"; do body="$(printf '%s' "$body" | sed "$e")"; done; eval "$body"; }
adapt scn_log_complete \
  's/= V2.5.0 \]/= "$(jq -r .program_version "$R\/manifest.json")" ]/' \
  's/(map(.api)|unique|contains(\[\\"GetFsmId\\",/(map(.api)|unique|contains([/' \
  's/\[\.\[\] | select(\.kind==\\"rpc\\")\] | (length>5)/[.[] | select(.kind==\\"rpc\\")] | (length>=2)/' \
  's/"\$(sha256sum "\$HERE\/config.yaml" | cut -d" " -f1)"/"$(sha256sum "${PM_ROOT:-$HERE}\/config.yaml" | cut -d" " -f1)"/'
adapt scn_log_events \
  's/\.control_active==false)\] | length>=2/.control_active==false)] | length>=1/' \
  's/length>=2" "\$R\/service_events.jsonl"/length>=2" "$R\/events.jsonl"/' \
  's/\[\.\[\]|select(\.kind==\\"voice\\")\]|length>=3/[.[]|select(.kind==\\"voice\\")]|length>=2/'

scn_logc_oldfull() {   # the V2.5 crash / kill -9 / async-writer scenarios assert the FULL layout (trace rows == obs rows): run them with log_mode: full
  echo "== S55 full mode: crash / kill -9 / async-writer-stall scenarios of V2.5 (log_mode: full)"
  local C OLD="$PM_ROOT"; C=$(full_case 2); export PM_ROOT="$C"
  scn_log_crash; scn_log_async
  export PM_ROOT="$OLD"
}
scn_logc_crash() {
  echo "== S56 compact mode: runner SIGSEGV / kill -9 in control -> CRASH marker, salvaged run_report, trace_compact rows up to the crash, finalize keeps the 50 Hz trace (V2.13)"
  export PM_SIM_INJECT="segv:30"
  go_run logcsegv -- --run-s 8.0 --ref-mode paused
  unset PM_SIM_INJECT
  check "service salvaged the run report (guardian took over)" 'waitfor "$LG/service.log" "salvaged run_report.json" 40'
  sleep 5; R=$(latest_report); R=${R%/}
  check "CRASH marker in events.jsonl; trace_compact.csv has the ticks up to the crash; finalize KEEPS the 50 Hz trace (V2.13 default, PM_DROP_TRACE50=1 to drop it)" '[ "$(ev_count "$R" CRASH)" -ge 1 ] && n=$(( $(wc -l < "$R/trace_compact.csv") - 1 )) && [ "$n" -ge 4 ] && [ -s "$R/trace.csv" ]'
  check "run_report.json: CRASH_NO_REPORT reconstructed from the logs; anomaly section present; logtool check reports only the (expected) crash marker" '[ "$(jq -r .result "$R/run_report.json")" = CRASH_NO_REPORT ] && [ "$(jq -r .reconstructed_from_logs "$R/run_report.json")" = true ] && jq -e ".anomaly.level" "$R/run_report.json" >/dev/null && ltool check "$R" > "$LG/check.out" 2>&1; [ "$(grep -c "^\[FAIL\]" "$LG/check.out")" = 1 ] && grep -q "FAIL.*no_crash_marker" "$LG/check.out"'
  stop_env
}

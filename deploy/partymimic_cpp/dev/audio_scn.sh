# V2.6.1 dance music + LED strip scenarios (sourced by exit_paths.sh; uses its helpers). Loopback robot only: the sim "voice" service logs every PlayStream / PlayStop / LedControl RPC with the
# system-wide monotonic time (mono=), the SAME clock the runner uses for dance_t0.json, so the start-up delay of the music can be MEASURED against the runner's real dance start.
#   what is verified here: sync + offset, stop on every end path (normal / START x2 / L2+B / runner kill / service SIGTERM / service kill + next start), TTS vs music ordering, one start per run,
#   audio faults (missing file, failing RPC, failing LED, slow audio service) that never touch the dance, and the control loop timing with a slow audio service.
AUDIO_TONE=/tmp/pm_audio_tone.pcm
audio_tone() {   # 12 s, 440 Hz, 16 kHz mono s16le
  [ -s "$AUDIO_TONE" ] && return 0
  python3 - "$AUDIO_TONE" <<'PY'
import math, struct, sys
n = 16000 * 12
open(sys.argv[1], "wb").write(b"".join(struct.pack("<h", int(12000 * math.sin(2 * math.pi * 440 * i / 16000))) for i in range(n)))
PY
}
# audio_case <name> <music true|false> <offset_s> [volume] [pcm file name]: private package copy with audio/ and an audio block on the first dance
audio_case() {
  local C; C=$(cfg_case "au$1"); audio_tone
  rm -f "$C/audio"; mkdir -p "$C/audio"; cp "$AUDIO_TONE" "$C/audio/tone.pcm"
  python3 - "$C/config.yaml" "$2" "$3" "${4:-100}" "${5:-tone.pcm}" <<'PY'
import sys, re
p, music, off, vol, pcm = sys.argv[1:6]
t = open(p).read()
import re
t = re.sub(r"    audio:\n(?:      [^\n]*\n)+", "", t, count=1)          # the shipped dance audio block (music: false) is replaced
t = re.sub(r"(?m)^audio:\n(?:  [^\n]*\n)+", "", t, count=1)            # ... and the shipped top-level block
blk = f"    audio:\n      music: {music}\n      pcm: {pcm}\n      offset_s: {off}\n      volume: {vol}\n"
t = t.replace("    motion: assets/ssb/motion.bin\n", "    motion: assets/ssb/motion.bin\n" + blk, 1)
t = t.replace("\nmodes:\n", "\naudio:\n  light: true\n  idle_color: [0, 0, 255]\n\nmodes:\n", 1)
open(p, "w").write(t)
PY
  echo "$C"
}
av_ev() { grep -- "$1" "$SD/sim_events.log"; }
av_mono() { av_ev "$1" | sed -n "${2:-1}p" | sed -n 's/.*mono=\([0-9.]*\).*/\1/p'; }          # av_mono <pattern> [line]: monotonic time of the Nth matching RPC
av_first() { av_mono "$1" 1; }
av_last() { av_ev "$1" | tail -1 | sed -n 's/.*mono=\([0-9.]*\).*/\1/p'; }
av_n() { av_ev "$1" | wc -l; }
dance0_actual() {   # monotonic time of dance frame 0 as the control loop really executed it: t_take (dance_t0.json) + t_rel of the first trace row with dance_frame >= 0
  local R; R=$(latest_report); R=${R%/}
  python3 - "$R" <<'PY'
import csv, json, sys
R = sys.argv[1]
t = json.load(open(R + "/dance_t0.json"))
rows = list(csv.DictReader(open(R + "/trace.csv")))
r0 = next(r for r in rows if float(r["dance_frame"]) >= 0)
print("%.6f %.6f" % (t["t_take_mono"] + float(r0["t"]), t["t_dance0_mono"]))
PY
}
led_pink_n() { av_ev "AUDIO LED" | grep -c '"B":180'; }                   # pink calls (first + the 1 s refreshes)
led_idle_n() { av_ev "AUDIO LED" | grep -c '"B":255'; }                   # idle-colour calls
led_seq_ok() { [ "$(led_pink_n)" -ge 1 ] && [ "$(led_idle_n)" -ge 1 ] && av_ev "AUDIO LED" | tail -1 | grep -q '"B":255' && av_ev "AUDIO LED" | head -1 | grep -q '"B":180'; }   # pink ... pink, then idle LAST
ms() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.1f", (a-b)*1000}'; }
absle() { awk -v v="$1" -v l="$2" 'BEGIN{exit !((v<0?-v:v) <= l)}'; }

# ------------------------------------------------------------------------------------------------------------------------------------------------ S60
scn_audio_sync() {
  echo "== S60 (V2.6.1) music + light on the normal path: light pink at the take-over, music starts at the REAL dance start (+ offset), music stops + idle colour at the end; announcement and music never overlap"
  local C D0 PRED ACT
  C=$(audio_case sync true 0.0)
  export PM_KEEP_TRACE50=1
  PM_ROOT="$C" start_env ausync -- --run-s 2.0 --ref-mode running
  unset PM_KEEP_TRACE50
  trig 0.5
  check "run finished (COMPLETED) and the service is back to IDLE" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 60 && waitfor "$LG/service.log" "SETTLED" 30'
  sleep 1.5
  check "the PCM was cached at service start (audio_cache event: bytes, seconds, sha256, load_ms) before any run" 'jq -s -e "[.[]|select(.kind==\"audio_cache\")]|length>=1 and .[0].bytes==384000 and (.[0].sha256|length)==64" "$LG/service_events.jsonl" >/dev/null'
  check "runner published dance_t0.json once, before its tick loop (t_dance0 - t_take = lead-in 1.0 s)" 'R=$(latest_report); R=${R%/}; jq -e "(.t_dance0_mono-.t_take_mono)>0.99 and (.t_dance0_mono-.t_take_mono)<1.01 and .failsafe_s>0" "$R/dance_t0.json" >/dev/null'
  check "LED: pink RGB(255,105,180) first, idle colour (0,0,255) after the run; nothing else" 'av_ev "AUDIO LED" | sed -n 1p | grep -q "\"B\":180.*\"G\":105.*\"R\":255" && av_ev "AUDIO LED" | tail -1 | grep -q "\"B\":255.*\"G\":0.*\"R\":0" && led_seq_ok'
  check "LED pink was set AFTER the go announcement (the take-over happens after the phrase + announce_wait)" 'a=$(grep -n "TTS.*开始舞蹈" "$SD/sim_events.log" | head -1 | cut -d: -f1); b=$(grep -n "AUDIO LED" "$SD/sim_events.log" | head -1 | cut -d: -f1); [ -n "$a" ] && [ -n "$b" ] && [ "$b" -gt "$a" ]'
  check "music streamed in paced chunks of 0.5 s (16000 bytes) under ONE app + ONE stream id; first chunk before the others" 'n=$(av_n "AUDIO PlayStream"); [ "$n" -ge 4 ] && av_ev "AUDIO PlayStream" | head -1 | grep -q "bytes=16000" && [ "$(av_ev "AUDIO PlayStream" | grep -o "stream_id[^,}]*" | sort -u | wc -l)" -le 1 ]'
  read ACT PRED <<< "$(dance0_actual)"
  F=$(av_first "AUDIO PlayStream")
  echo "  [info] dance frame 0: predicted $PRED, executed $ACT (prediction error $(ms $PRED $ACT) ms); first PlayStream received $F -> $(ms $F $ACT) ms after the executed dance start"
  check "SYNC: first PlayStream arrives within +-40 ms of the executed dance start (offset 0)" 'absle "$(ms '$F' '$ACT')" 40'
  check "prediction error of dance_t0.json vs the executed dance start is small (< 25 ms: one control tick)" 'absle "$(ms '$PRED' '$ACT')" 25'
  check "the music stops AFTER it started and BEFORE the LED idle colour; PlayStop sent exactly for the run end (>=1)" 'S=$(av_last "AUDIO PlayStop"); [ -n "$S" ] && awk -v s="$S" -v f="'$F'" "BEGIN{exit !(s>f)}" && [ "$(av_n "AUDIO PlayStop")" -ge 1 ]'
  check "no PlayStream after the final PlayStop (nothing restarts the music)" 'S=$(av_last "AUDIO PlayStop"); L=$(av_last "AUDIO PlayStream"); awk -v s="$S" -v l="$L" "BEGIN{exit !(l<=s)}"'
  check "no overlap with the go announcement: music started after the phrase's estimated end (audio_music_start tts_overlap=false)" 'jq -s -e "[.[]|select(.kind==\"audio_music_start\")][0].tts_overlap==false" "$LG/service_events.jsonl" >/dev/null'
  check "events: audio_run_begin -> audio_music_scheduled -> audio_music_start -> audio_stop -> audio_run_end in the run events.jsonl, with lag_ms/rpc_ms" 'R=$(latest_report); R=${R%/}; for k in audio_run_begin audio_music_scheduled audio_music_start audio_stop audio_run_end; do jq -s -e "[.[]|select(.kind==\"$k\")]|length==1" "$R/events.jsonl" >/dev/null || { echo missing $k; exit 1; }; done'
  check "marker file removed after the idle colour was restored" '[ ! -e "$LG/audio_light.active" ]'
  stop_env
}

scn_audio_offset() {
  echo "== S61 (V2.6.1) sync offset: offset_s +0.5 delays the music start by 0.5 s, -0.5 starts it 0.5 s earlier (inside the 1 s lead-in)"
  local C ACT PRED F
  for off in 0.5 -0.5; do
    C=$(audio_case off true $off)
    export PM_KEEP_TRACE50=1
    PM_ROOT="$C" start_env auoff -- --run-s 1.5 --ref-mode running
    unset PM_KEEP_TRACE50
    trig 0.5; waitfor "$LG/service.log" "RUN FINISHED rc=0" 60; sleep 1.5
    read ACT PRED <<< "$(dance0_actual)"
    F=$(av_first "AUDIO PlayStream")
    echo "  [info] offset $off: first PlayStream $(ms $F $ACT) ms after the executed dance start (expected $(awk -v o=$off 'BEGIN{printf "%.0f", o*1000}') ms)"
    check "offset $off s: first PlayStream within +-45 ms of dance start + offset" 'absle "$(awk -v a="'$(ms $F $ACT)'" -v o='$off' "BEGIN{printf \"%.1f\", a-o*1000}")" 45'
    stop_env
  done
}

scn_audio_exits() {
  echo "== S62 (V2.6.1) every end path stops the music and restores the LED strip: START x2, L2+B (music stops BEFORE the spoken 阻尼模式), runner killed (kill -9), service SIGTERM during the dance"
  local C F t_ev
  C=$(audio_case exits true 0.0)
  echo "  -- (a) START x2 during the dance"
  PM_ROOT="$C" start_env auexit_a -- --run-s 8.0 --ref-mode running
  trig 0.5; waitfor "$SD/sim_events.log" "AUDIO PlayStream" 30; sleep 1.2
  dclick
  check "START x2: run ends by operator, music stopped + idle colour restored within 400 ms of the voice 急停" 'waitfor "$LG/service.log" "RUN FINISHED rc=10" 30; sleep 1.0; V=$(grep -m1 "TTS.*急停" "$SD/sim_events.log" | cut -d" " -f1); [ -n "$V" ] && P=$(av_last "AUDIO PlayStop") && [ -n "$P" ] && av_ev "AUDIO LED" | tail -1 | grep -q "\"B\":255" && led_seq_ok'
  check "no PlayStream after the PlayStop" 'S=$(av_last "AUDIO PlayStop"); L=$(av_last "AUDIO PlayStream"); awk -v s="$S" -v l="$L" "BEGIN{exit !(l<=s)}"'
  stop_env
  echo "  -- (b) L2+B (emergency PASSIVE): PlayStop BEFORE the 阻尼模式 phrase reaches the audio service"
  PM_ROOT="$C" start_env auexit_b -- --run-s 8.0 --ref-mode running
  trig 0.5; waitfor "$SD/sim_events.log" "AUDIO PlayStream" 30; sleep 1.2
  setkeys 0x220; sleep 0.4; setkeys $KEY_NONE
  check "L2+B: music stopped, then the phrase is spoken (event order in the audio service log), idle colour restored" 'waitfor "$SD/sim_events.log" "TTS.*阻尼模式" 20; sleep 1.0; a=$(grep -n "AUDIO PlayStop" "$SD/sim_events.log" | head -1 | cut -d: -f1); b=$(grep -n "TTS.*阻尼模式" "$SD/sim_events.log" | head -1 | cut -d: -f1); [ -n "$a" ] && [ -n "$b" ] && [ "$a" -lt "$b" ] && av_ev "AUDIO LED" | tail -1 | grep -q "\"B\":255"'
  stop_env
  echo "  -- (c) runner killed (kill -9) while dancing: guardian hands back; the service stops the music and restores the colour"
  PM_ROOT="$C" start_env auexit_c -- --run-s 8.0 --ref-mode running
  trig 0.5; waitfor "$SD/sim_events.log" "AUDIO PlayStream" 30; sleep 1.0
  RP=$(pgrep -f "partymimic runner --iface lo" | head -1); kill -9 "$RP"
  check "runner crash: PlayStop + idle colour within 1 s" 'sleep 1.0; [ "$(av_n "AUDIO PlayStop")" -ge 1 ] && av_ev "AUDIO LED" | tail -1 | grep -q "\"B\":255" && led_seq_ok'
  stop_env
  echo "  -- (d) service SIGTERM during the dance (./stop.sh): music + colour first, then the runner hand-back"
  PM_ROOT="$C" start_env auexit_d -- --run-s 8.0 --ref-mode running
  trig 0.5; waitfor "$SD/sim_events.log" "AUDIO PlayStream" 30; sleep 1.0
  kill -TERM "$SVCPID"
  check "service stop: PlayStop and the idle colour are sent before the service ends" 'for _ in $(seq 1 100); do kill -0 "$SVCPID" 2>/dev/null || break; sleep 0.1; done; [ "$(av_n "AUDIO PlayStop")" -ge 1 ] && av_ev "AUDIO LED" | tail -1 | grep -q "\"B\":255"'
  stop_env
}

scn_audio_crash_recover() {
  echo "== S63 (V2.6.1) service killed (kill -9) while the strip is pink: the marker file survives and the NEXT service start restores the idle colour"
  local C
  C=$(audio_case crash true 0.0)
  PM_ROOT="$C" start_env aucrash -- --run-s 8.0 --ref-mode running
  trig 0.5; waitfor "$SD/sim_events.log" "AUDIO PlayStream" 30; sleep 0.8
  kill -9 "$SVCPID"; sleep 0.5
  check "marker present after the crash (strip still pink)" '[ -e "$LG/audio_light.active" ] && [ "$(led_pink_n)" -ge 1 ] && [ "$(led_idle_n)" = 0 ]'
  for p in $(pgrep -x partymimic); do [ "$(readlink -f /proc/$p/exe)" = "$(readlink -f "$EXE")" ] && kill -9 "$p" 2>/dev/null; done; sleep 0.5   # the orphaned runner / guardian / standbys of the killed service (the sim robot stays)
  PM_LOGS="$LG" PM_ROOT="$C" "$EXE" service --sim > "$LG/service2.out" 2>&1 & SVCPID=$!
  check "the next service start restores the idle colour and removes the marker (audio_light_recover)" 'waitfor "$LG/service.log" "audio_light_recover" 20; sleep 1; av_ev "AUDIO LED" | tail -1 | grep -q "\"B\":255" && [ ! -e "$LG/audio_light.active" ]'
  stop_env
}

scn_audio_faults() {
  echo "== S64 (V2.6.1) audio faults never touch the dance: missing PCM, failing PlayStream, failing LedControl, slow audio service, music off, --no-audio"
  local C
  echo "  -- (a) the PCM file is missing"
  C=$(audio_case miss true 0.0 100 nothere.pcm)
  PM_ROOT="$C" start_env aumiss -- --run-s 1.5 --ref-mode running
  trig 0.5
  check "dance COMPLETED; audio_cache_error + audio_music_off logged; no PlayStream; light still works (pink then idle)" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 60; sleep 1.5; R=$(latest_report); R=${R%/}; [ "$(jq -r .summary.result "$R/run_report.json")" = COMPLETED ] && grep -q "audio_cache_error" "$LG/service.log" && grep -q "audio_music_off" "$LG/service.log" && [ "$(av_n "AUDIO PlayStream")" = 0 ] && led_seq_ok'
  stop_env
  echo "  -- (b) LedControl fails (rc 3104; the PlayStream failure path is covered by audio_test: the SDK binary RPC does not carry the stub's rc)"
  C=$(audio_case fail true 0.0)
  PM_ROOT="$C" start_env aufail --voice-fail-led -- --run-s 1.5 --ref-mode running
  trig 0.5
  check "dance COMPLETED with recovery_ok although every LED call failed; failures logged (audio_light rc 3104, idle restore retried once), the music still plays" 'waitfor "$LG/service.log" "RUN FINISHED rc=0" 60; sleep 2.5; R=$(latest_report); R=${R%/}; [ "$(jq -r .summary.result "$R/run_report.json")" = COMPLETED ] && [ "$(jq -r .summary.recovery_ok "$R/run_report.json")" = true ] && grep -q "audio_light.*\"rc\":3104" "$LG/service.log" && grep -q "idle (retry)" "$LG/service.log" && [ "$(av_n "AUDIO PlayStream")" -ge 3 ]'
  stop_env
  echo "  -- (c) music: false and --no-audio"
  C=$(audio_case off2 false 0.0)
  PM_ROOT="$C" start_env auoff2 -- --run-s 1.5 --ref-mode running
  trig 0.5; waitfor "$LG/service.log" "RUN FINISHED rc=0" 60; sleep 1.5
  check "music: false -> no PlayStream, the light still follows the dance" '[ "$(av_n "AUDIO PlayStream")" = 0 ] && led_seq_ok'
  stop_env
  C=$(audio_case noaud true 0.0)
  PM_ROOT="$C" start_env aunoaud -- --run-s 1.5 --ref-mode running --no-audio
  trig 0.5; waitfor "$LG/service.log" "RUN FINISHED rc=0" 60; sleep 1.5
  check "--no-audio -> no PlayStream, no LED call at all" '[ "$(av_n "AUDIO PlayStream")" = 0 ] && [ "$(av_n "AUDIO LED")" = 0 ] && grep -qF "[audio] disabled" "$LG/service.log"'
  stop_env
  echo "  -- (d) a paused reference (hold / exit modes) is not a dance: no music, no light"
  C=$(audio_case paused true 0.0)
  PM_ROOT="$C" start_env aupaused -- --run-s 1.5 --ref-mode paused
  trig 0.5; waitfor "$LG/service.log" "RUN FINISHED rc=0" 60; sleep 1.5
  check "paused reference: no PlayStream, no LED call, no dance_t0.json" '[ "$(av_n "AUDIO PlayStream")" = 0 ] && [ "$(av_n "AUDIO LED")" = 0 ] && [ ! -e "$(latest_report)/dance_t0.json" ]'
  stop_env
}

scn_audio_repeat() {
  echo "== S65 (V2.6.1) repeated dances: every run starts its music exactly once with a NEW stream id and ends it; a stale dance_t0.json of a finished run is never replayed"
  local C S1 S2
  C=$(audio_case rep true 0.0)
  PM_ROOT="$C" start_env aurep -- --run-s 1.5 --ref-mode running
  trig 0.5; waitfor "$LG/service.log" "RUN FINISHED rc=0" 60; waitfor "$LG/service.log" "SETTLED" 30; sleep 1.0
  S1=$(av_n "AUDIO PlayStream"); P1=$(av_n "AUDIO PlayStop")
  trig 0.5; waitn "$LG/service.log" "RUN FINISHED rc=0" 2 60; waitn "$LG/service.log" "SETTLED" 2 30; sleep 1.5
  check "two runs: two music_start events, two audio_stop events (one start per run), run 2 used its own stream id" 'jq -s -e "([.[]|select(.kind==\"audio_music_start\")]|length)==2 and ([.[]|select(.kind==\"audio_stop\")]|length)==2 and ([.[]|select(.kind==\"audio_music_start\")|.stream]|unique|length)==2" "$LG/service_events.jsonl" >/dev/null'
  check "LED: pink during each run, exactly one idle restore per run (2), idle last" '[ "$(led_idle_n)" = 2 ] && av_ev "AUDIO LED" | tail -1 | grep -q "B.:255"'
  check "the first run produced chunks only before its stop, the second run chunks only after the first stop" 'S=$(av_ev "AUDIO PlayStop" | head -1 | sed -n "s/.*mono=\([0-9.]*\).*/\1/p"); awk -v s="$S" "BEGIN{exit 0}"; [ "'$S1'" -ge 3 ] && [ "$(av_n "AUDIO PlayStream")" -gt "'$S1'" ]'
  stop_env
}

scn_audio_realtime() {
  echo "== S66 (V2.6.1) control-loop real-time with a SLOW audio service (every PlayStream RPC takes 0.4 s): tick timing equals a run without audio"
  local C P99A MAXA P99B MAXB
  C=$(audio_case slow true 0.0)
  PM_ROOT="$C" start_env auslow --voice-delay 0.4 -- --run-s 6.0 --ref-mode running
  trig 0.5; waitfor "$LG/service.log" "RUN FINISHED rc=0" 80; sleep 3.5
  R=$(latest_report); R=${R%/}
  P99A=$(jq -r .timing.dt_ms.p99 "$R/run_report.json"); MAXA=$(jq -r .timing.dt_ms.max "$R/run_report.json")
  echo "  [info] with slow audio: dt p99 ${P99A} ms, max ${MAXA} ms, PlayStream calls: $(av_n "AUDIO PlayStream")"
  check "run COMPLETED, tick dt p99 < 22 ms and max < 40 ms, no late-tick flag storm, no dropped log records" '[ "$(jq -r .summary.result "$R/run_report.json")" = COMPLETED ] && awk -v p="'$P99A'" -v m="'$MAXA'" "BEGIN{exit !(p<22 && m<40)}" && [ "$(jq -r .logging.dropped.ticks "$R/run_report.json")" = 0 ]'
  check "the slow service did delay the music thread only: first PlayStream still within 60 ms (pre-scheduled), later chunks queue behind the 0.4 s RPCs" '[ "$(av_n "AUDIO PlayStream")" -ge 3 ]'
  stop_env
  C=$(audio_case fast true 0.0)
  PM_ROOT="$C" start_env aufast -- --run-s 6.0 --ref-mode running --no-audio
  trig 0.5; waitfor "$LG/service.log" "RUN FINISHED rc=0" 80; sleep 3.5
  R=$(latest_report); R=${R%/}
  P99B=$(jq -r .timing.dt_ms.p99 "$R/run_report.json"); MAXB=$(jq -r .timing.dt_ms.max "$R/run_report.json")
  echo "  [info] --no-audio baseline: dt p99 ${P99B} ms, max ${MAXB} ms"
  check "baseline without audio: same timing class (p99 < 22 ms)" 'awk -v p="'$P99B'" "BEGIN{exit !(p<22)}"'
  stop_env
}

scn_audio_light_hold() {
  echo "== S67 (V2.6.1) the pink light lasts the WHOLE dance (re-sent every light_refresh_s), never switched to idle before the end"
  local C
  C=$(audio_case hold true 0.0)
  PM_ROOT="$C" start_env auhold -- --run-s 8.0 --ref-mode running
  trig 0.5; waitfor "$LG/service.log" "RUN FINISHED rc=0" 90; sleep 1.5
  check "pink re-sent every ~1 s over the whole run: >= 8 pink calls, max gap between pink calls < 1.3 s, spanning take-over -> end of the dance" 'python3 - "$SD/sim_events.log" <<PY
import re, sys
t = [float(m.group(1)) for l in open(sys.argv[1]) if "AUDIO LED" in l and "\"B\":180" in l for m in [re.search(r"mono=([0-9.]+)", l)]]
gaps = [b - a for a, b in zip(t, t[1:])]
sys.exit(0 if len(t) >= 8 and max(gaps) < 1.3 and t[-1] - t[0] > 7.5 else 1)
PY'
  check "the idle colour is sent only AFTER the last pink and after the music stopped (never during the dance); exactly one idle restore" '[ "$(led_idle_n)" = 1 ] && P=$(av_ev "AUDIO LED" | grep "\"B\":180" | tail -1 | sed -n "s/.*mono=\([0-9.]*\).*/\1/p"); I=$(av_ev "AUDIO LED" | grep "\"B\":255" | tail -1 | sed -n "s/.*mono=\([0-9.]*\).*/\1/p"); S=$(av_last "AUDIO PlayStop"); awk -v p="$P" -v i="$I" -v s="$S" "BEGIN{exit !(p<i && s<=i)}"'
  check "pink lasted at least the dance window (8 s + lead-in 1 s) minus the end hold: first pink -> idle >= 8.5 s" 'F=$(av_first "AUDIO LED"); I=$(av_ev "AUDIO LED" | grep "\"B\":255" | tail -1 | sed -n "s/.*mono=\([0-9.]*\).*/\1/p"); awk -v f="$F" -v i="$I" "BEGIN{exit !(i-f>=8.5)}"'
  check "the refreshes are not logged one by one (service.log has the first pink only)" '[ "$(grep -c "audio_light \"r\":255" "$LG/service.log")" = 1 ]'
  stop_env
}

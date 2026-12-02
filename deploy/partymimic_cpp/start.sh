#!/usr/bin/env bash
# PartyMimic - start the remote-controller service. It only LISTENS; the robot moves only after the remote sequence (robot standing in the factory WalkRun):
#   F1+F3 (enter dance selection)  ->  the dance's own chord (config.yaml dances[].trigger): admission, announcement, take-over, run, hand-back.   START x2 = hand back, L2+B = emergency PASSIVE.
# ./start.sh                  start the service (mode dance = the full dance), print ONE result for THIS start: listening | monitor only | failed + the reason
# ./start.sh --list           chord table + test modes     ./start.sh --mode M   check | hold | exit | clip2 | clip4 | dance     ./start.sh --keytest   debug: listen only, log every recognised chord
# options: --iface IFACE (default: the 192.168.123.x interface)  --entry-fsm N  --foreground  --no-tts  --no-standby  --dry-run  --sim (DEV loopback robot)  --no-audio (no dance music / LED strip)  --torque-ff / --no-torque-ff
#          expert: --run-s S  --ref running|paused  --authority A  --ramp-s S  --end-hold-s S   (explicit values leave the named mode)
# No prompt, no authorisation, no confirmation of any kind (never reads stdin). Logs: ./logs/   Stop: ./stop.sh   Status: ./status.sh   Export logs: ./export_logs.sh
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
chmod +x start.sh stop.sh ack.sh status.sh export_logs.sh build.sh 2>/dev/null || true   # a package unpacked by a tool that drops permission bits still works after `bash start.sh`
BIN="${PM_BIN:-$HERE/build/partymimic}"; LOGS="${PM_LOGS:-logs}"
[ -x "$BIN" ] || { echo "not built yet: run ./build.sh first"; exit 1; }
[ -f build/env.sh ] && . build/env.sh
IFACE=""; ENTRY=""; RUN_S=""; REF=""; AUTH=""; RAMP=""; ENDH=""; FG=0; NOTTS=""; NOAUD=0; SIM=0; MODE=""; LIST=0; EXPLICIT=0; DRY=0; FF=0; NOFF=0; NOSB=0; KT=0
while [ $# -gt 0 ]; do case "$1" in
  --mode) MODE="$2"; shift;; --list) LIST=1;; --dry-run) DRY=1;; --keytest) KT=1;;
  --iface) IFACE="$2"; shift;; --entry-fsm) ENTRY="$2"; shift;; --run-s) RUN_S="$2"; EXPLICIT=1; shift;; --ref) REF="$2"; EXPLICIT=1; shift;;
  --authority) AUTH="$2"; EXPLICIT=1; shift;; --ramp-s) RAMP="$2"; shift;; --end-hold-s) ENDH="$2"; shift;;
  --torque-ff) FF=1;; --no-torque-ff) NOFF=1;; --no-standby) NOSB=1;;
  --sim) SIM=1;; --foreground) FG=1;; --no-tts) NOTTS="--no-tts";; --no-audio) NOAUD=1;;
  -h|--help) sed -n 2,9p "$0"; exit 0;; *) echo "unknown argument $1 (./start.sh --help)"; exit 2;; esac; shift; done
chord_table() {   # one call of the binary: prepare chord + per-dance trigger chords (name trigger window enabled experimental)
  echo "  prepare   $("$BIN" cfg prepare)   -> dance selection (nothing is armed)"
  "$BIN" cfg dances | awk '{ if ($4==1) printf "  %-9s %-18s window %5ss%s\n", $2, $1, $3, ($5==1?"  [EXPERIMENTAL]":""); else printf "  %-9s %-18s DISABLED (enabled: false)\n", "-", $1 }'
  echo "  START x2  -> hand back to WalkRun        L2+B  -> emergency PASSIVE (damping)"
}
if [ $LIST -eq 1 ]; then
  echo "remote sequence: F1+F3, release, then the dance chord (one dance per F1+F3):"; chord_table; echo
  echo "test modes (./start.sh --mode M):"
  "$BIN" cfg modes | awk '{d=""; for(i=6;i<=NF;i++) d=d" "$i; printf "  %-6s %-8s %5ss %s\n",$1,$2,$3,d}'
  echo; echo "note: chords other than L1+A are UNVERIFIED against the factory remote on a real robot: test them with ./start.sh --keytest"; exit 0
fi
if [ -z "$MODE" ] && [ $EXPLICIT -eq 0 ]; then MODE=dance; fi
M_REF=""
if [ -n "$MODE" ]; then
  M_REF="$("$BIN" cfg modes | awk -v m="$MODE" '$1==m {print $2; exit}')"
  [ -n "$M_REF" ] || { echo "unknown mode '$MODE' (./start.sh --list)"; exit 2; }
fi
[ $SIM -eq 1 ] && IFACE=lo
ARGS=(); [ -n "$IFACE" ] && ARGS+=(--iface "$IFACE")   # no --iface: the service finds the 192.168.123.x interface itself
[ -n "$MODE" ] && ARGS+=(--mode "$MODE"); [ -n "$ENTRY" ] && ARGS+=(--entry-fsm "$ENTRY"); [ -n "$RUN_S" ] && ARGS+=(--run-s "$RUN_S"); [ -n "$REF" ] && ARGS+=(--ref-mode "$REF"); [ -n "$AUTH" ] && ARGS+=(--authority-max "$AUTH")
[ -n "$RAMP" ] && ARGS+=(--ramp-s "$RAMP"); [ -n "$ENDH" ] && ARGS+=(--end-hold-s "$ENDH")
[ $SIM -eq 1 ] && ARGS+=(--sim); [ -n "$NOTTS" ] && ARGS+=("$NOTTS"); [ $NOAUD -eq 1 ] && ARGS+=(--no-audio); [ $FF -eq 1 ] && ARGS+=(--torque-ff); [ $NOFF -eq 1 ] && ARGS+=(--no-torque-ff); [ $NOSB -eq 1 ] && ARGS+=(--no-standby); [ $KT -eq 1 ] && ARGS+=(--keytest)
ARGS+=(--cleanup-stale)   # the service cleans up older framework processes of this user cautiously (SIGTERM, verified; never while the control lock is held) and refuses to start if that is impossible
if [ $DRY -eq 1 ]; then echo "DRY-RUN: mode=${MODE:-custom} armed=$([ "$M_REF" = check ] && echo 0 || echo 1) service-args: ${ARGS[*]}"; exit 0; fi
mkdir -p "$LOGS"
if [ -f "$LOGS/service.pid" ] && kill -0 "$(cat "$LOGS/service.pid")" 2>/dev/null; then echo "service already running (pid $(cat "$LOGS/service.pid")): ./stop.sh first"; exit 1; fi
[ -e /tmp/partymimic_cpp_ESTOP ] && echo "NOTE: e-stop latch /tmp/partymimic_cpp_ESTOP exists (./stop.sh --estop): F1+F3 is refused until ./ack.sh removes it."
for f in "$LOGS"/start_*.json; do [ -e "$f" ] || continue; p="${f##*/start_}"; p="${p%.json}"; kill -0 "$p" 2>/dev/null || rm -f "$f"; done   # results of services that no longer exist
if [ $FG -eq 1 ]; then exec "$BIN" service "${ARGS[@]}"; fi
nohup "$BIN" service "${ARGS[@]}" >> "$LOGS/service.out" 2>&1 &
PID=$!
# ONE result for THIS start (keyed by this pid, never a stale file): the service itself did the whole check (config.yaml, every enabled dance's model sha256, one parameter set, identity, stale processes,
# guardian, fresh rt/lowstate) and wrote logs/start_<pid>.json: listening | monitor_only | failed (+ reason).
RES=""
for i in $(seq 1 50); do
  [ -f "$LOGS/start_$PID.json" ] && { RES="$(cat "$LOGS/start_$PID.json")"; break; }
  kill -0 "$PID" 2>/dev/null || break
  sleep 0.5
done
field() { echo "$RES" | sed -n "s/.*\"$1\":\"\([^\"]*\)\".*/\1/p"; }
if [ -z "$RES" ]; then
  if kill -0 "$PID" 2>/dev/null; then echo "FAILED: no start result within 25 s (pid $PID still running): ./status.sh, tail $LOGS/service.log"; else echo "FAILED: the service exited before it reported a result:"; tail -n 8 "$LOGS/service.out" | sed 's/^/  /'; fi
  exit 1
fi
case "$(field result)" in
  listening)    echo "OK: listening (pid $PID) - $(field reason)"; chord_table;;
  monitor_only) echo "OK: monitor only (pid $PID) - $(field reason)"; if [ $KT -eq 1 ]; then echo "  press each chord, then: grep KEYTEST $LOGS/service.log"; fi;;
  *)            echo "FAILED: $(field reason)"; echo "  (details: $LOGS/service.log)"; exit 1;;
esac

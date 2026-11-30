#!/usr/bin/env bash
# Stop the service (a running motion is stopped: immediate hand-back to WalkRun, confirmed by GetFsmId). ./stop.sh --estop also latches the software e-stop = emergency PASSIVE channel (/tmp/partymimic_cpp_ESTOP; remove with ./ack.sh).
# V1.8: ./stop.sh --stale  additionally cleans up OTHER partymimic service/runner/guardian processes of this user (an older package that was never stopped): cautious - nothing is touched while the control lock is held,
#       SIGTERM then verification, a service is never SIGKILLed.  Without --stale the leftovers are only listed.   --sim: the loopback test robot instead of the real target.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
STALE=0; SIMF=""; ESTOP=0
for a in "$@"; do case "$a" in --estop) ESTOP=1;; --stale) STALE=1;; --sim) SIMF="--sim";; *) echo "unknown argument $a (./stop.sh [--estop] [--stale] [--sim])"; exit 2;; esac; done
[ $ESTOP -eq 1 ] && { echo "estop $(date +%s)" > /tmp/partymimic_cpp_ESTOP; echo "e-stop latched"; }
BIN="${PM_BIN:-$HERE/build/partymimic}"; [ -f build/env.sh ] && . build/env.sh
LOGS="${PM_LOGS:-logs}"
rc=0
P="$(cat "$LOGS/service.pid" 2>/dev/null || true)"
if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then
  grep -q '"state":"RUNNING"' "$LOGS/state.json" 2>/dev/null && echo "WARNING: a run is in progress: it is stopped now (immediate hand-back to WalkRun). Keep the remote e-stop in hand."
  kill -TERM "$P"; stopped=0
  for i in $(seq 1 60); do kill -0 "$P" 2>/dev/null || { echo "service stopped"; stopped=1; break; }; sleep 1; done
  [ $stopped -eq 1 ] || { echo "service did not exit within 60 s (pid $P). Check $LOGS/service.log. NOT killing it: a runner may still be handing control back."; rc=1; }
else echo "service (logs/service.pid) is not running"; fi
if [ -x "$BIN" ]; then
  if [ $STALE -eq 1 ]; then "$BIN" procs $SIMF --cleanup || rc=1; else "$BIN" procs $SIMF || echo "  (other partymimic processes are alive: ./stop.sh --stale cleans them up cautiously)"; fi
fi
exit $rc

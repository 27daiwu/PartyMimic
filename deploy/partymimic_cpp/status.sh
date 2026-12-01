#!/usr/bin/env bash
# Concise status: service, state, guardian, last run.   ./status.sh [--follow]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; cd "$HERE"
LOGS="${PM_LOGS:-logs}"; BIN="${PM_BIN:-$HERE/build/partymimic}"
show() {
  P="$(cat "$LOGS/service.pid" 2>/dev/null || true)"
  if [ -n "$P" ] && kill -0 "$P" 2>/dev/null; then echo "service : RUNNING pid $P"; else echo "service : NOT running (./start.sh)"; fi
  if [ -f "$LOGS/state.json" ]; then
    if command -v jq >/dev/null 2>&1; then jq -r '"state   : \(.state)  mode \(.mode)  armed \(.armed)  guardian_alive \(.guardian_alive)  lowstate_age \(.lowstate_age_s)s  standby \(.standby)\(if (.blocked // "") != "" then "\nblocked : \(.blocked)" else "" end)\nlast run: \(.last_result) final_fsm \(.last_final_fsm) recovery_ok \(.last_recovery_ok)"' "$LOGS/state.json"
    else cat "$LOGS/state.json"; echo; fi
  fi
  D="$(grep '"dance_selected"' "$LOGS/service_events.jsonl" 2>/dev/null | tail -1 | sed -n 's/.*"dance":"\([^"]*\)".*/\1/p')"; echo "dance   : ${D:-<none selected yet>} (last dance chord)"
  L="$(readlink -f "$LOGS/latest" 2>/dev/null || true)"; [ -d "$L" ] && { echo "latest  : $L"; [ -f "$L/field_summary.txt" ] && sed -n 1,12p "$L/field_summary.txt" | sed 's/^/  /'; }
  tail -n 4 "$LOGS/service.log" 2>/dev/null | cut -c1-200 | sed 's/^/  | /'
}
if [ "${1:-}" = "--follow" ]; then while true; do clear; show; sleep 1; done; else show; fi

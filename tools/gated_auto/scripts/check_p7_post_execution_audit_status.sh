#!/usr/bin/env bash
# Status check for detached P7 post-execution audit (safe after reconnect).
set -euo pipefail
PROJECT="/home/sda/Users/temp_user/Ridoy/Other_Projects/DL_project"
OUT="$PROJECT/research_tier_b/experiments/p7/post_execution_audit"
echo "=== P7 post-execution audit status ==="
echo "out=$OUT"
if [[ -f "$OUT/WORKFLOW.pid" ]]; then
  PID=$(cat "$OUT/WORKFLOW.pid")
  echo "pidfile=$PID"
  if kill -0 "$PID" 2>/dev/null; then
    ps -p "$PID" -o pid,ppid,etime,tty,stat,cmd
    echo "alive=YES"
  else
    echo "alive=NO (process not running)"
  fi
else
  echo "pidfile=MISSING"
fi
if [[ -f "$OUT/WORKFLOW.logpath" ]]; then
  LOG=$(cat "$OUT/WORKFLOW.logpath")
  echo "log=$LOG"
  if [[ -f "$LOG" ]]; then
    echo "--- log tail ---"
    tail -n 30 "$LOG"
  fi
fi
if [[ -f "$OUT/STATUS.json" ]]; then
  echo "--- STATUS.json ---"
  cat "$OUT/STATUS.json"
fi
if [[ -f "$OUT/COMPLETION_MARKER.json" ]]; then
  echo "--- COMPLETION_MARKER.json ---"
  cat "$OUT/COMPLETION_MARKER.json"
fi
if [[ -f "$OUT/EXIT_CODE.txt" ]]; then
  echo "exit_code=$(cat "$OUT/EXIT_CODE.txt")"
fi
echo "=== key outputs ==="
ls -la "$OUT" 2>/dev/null || true
ls -la "$PROJECT/research_tier_b/gated_auto/reports/P7_POST_EXECUTION_INDEPENDENT_AUDIT.md" \
       "$PROJECT/research_tier_b/gated_auto/reports/P7_REPORTING_SEAL.json" \
       "$PROJECT/research_tier_b/reporting/p7/" 2>/dev/null || true

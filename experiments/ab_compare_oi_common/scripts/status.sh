#!/usr/bin/env bash
# Show AB_COMPARE detached pipeline progress (safe while laptop was offline).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PID_FILE="$ROOT/logs/pipeline.pid"
LOG_FILE="$ROOT/logs/run_pipeline.log"
STAGE="$ROOT/logs/stage.json"
STATUS="$ROOT/STATUS.json"

echo "=== AB_COMPARE_OI_COMMON status ==="
if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE" || true)"
  if [[ -n "${pid}" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "process: RUNNING pid=$pid"
    ps -p "$pid" -o etime,pcpu,pmem,cmd --no-headers 2>/dev/null || true
  else
    echo "process: not running (last pid=${pid:-none})"
  fi
else
  echo "process: no pid file"
fi
echo
if [[ -f "$STATUS" ]]; then
  echo "--- STATUS.json ---"
  cat "$STATUS"
  echo
fi
if [[ -f "$STAGE" ]]; then
  echo "--- stage.json ---"
  cat "$STAGE"
  echo
fi
if [[ -f "$LOG_FILE" ]]; then
  echo "--- last 30 log lines ---"
  tail -n 30 "$LOG_FILE"
fi

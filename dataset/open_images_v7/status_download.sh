#!/usr/bin/env bash
# Show auto-download progress (safe while laptop was offline).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$ROOT/logs/auto_download.pid"
LOG_FILE="$ROOT/logs/auto_download.log"
STATE_FILE="$ROOT/logs/auto_state.json"
RIDOY_PY="/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python"

echo "=== OI auto-download status ==="
if [[ -f "$PID_FILE" ]] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "process: RUNNING pid=$(cat "$PID_FILE")"
else
  echo "process: NOT RUNNING"
fi

if [[ -f "$STATE_FILE" ]]; then
  echo "--- state ---"
  cat "$STATE_FILE"
fi

echo "--- disk ---"
"$RIDOY_PY" "$ROOT/download.py" status || true

echo "--- image counts ---"
for s in train validation test; do
  d="$ROOT/images/$s"
  if [[ -d "$d" ]]; then
    n=$(find "$d" -type f -name '*.jpg' 2>/dev/null | wc -l)
    echo "  $s: $n jpgs"
  else
    echo "  $s: (no dir)"
  fi
done

if [[ -f "$LOG_FILE" ]]; then
  echo "--- log tail ---"
  tail -n 30 "$LOG_FILE"
fi

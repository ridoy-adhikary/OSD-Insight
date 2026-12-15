#!/usr/bin/env bash
# Stop the background Open Images auto-download job.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$ROOT/logs/auto_download.pid"

if [[ ! -f "$PID_FILE" ]]; then
  echo "No pid file; nothing to stop."
  exit 0
fi
pid="$(cat "$PID_FILE")"
if kill -0 "$pid" 2>/dev/null; then
  kill "$pid" 2>/dev/null || true
  sleep 2
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null || true
  fi
  echo "Stopped pid=$pid"
else
  echo "Process $pid not running."
fi
rm -f "$PID_FILE"

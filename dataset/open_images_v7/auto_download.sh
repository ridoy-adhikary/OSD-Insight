#!/usr/bin/env bash
# Start Open Images V7 auto-download on the SERVER (survives laptop/SSH disconnect).
# Uses ridoy only. Resume-safe: re-run continues from existing files.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")" && pwd)"
RIDOY_PY="/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python"
LOG_DIR="$ROOT/logs"
PID_FILE="$LOG_DIR/auto_download.pid"
LOG_FILE="$LOG_DIR/auto_download.log"

mkdir -p "$LOG_DIR"

if [[ ! -x "$RIDOY_PY" ]]; then
  echo "ERROR: ridoy python not found: $RIDOY_PY" >&2
  exit 1
fi

if [[ -f "$PID_FILE" ]]; then
  old="$(cat "$PID_FILE" || true)"
  if [[ -n "${old}" ]] && kill -0 "$old" 2>/dev/null; then
    echo "Already running (pid=$old). Use ./status_download.sh"
    exit 0
  fi
fi

cd "$ROOT"
echo "[$(date '+%F %T')] launching auto download (detached)" | tee -a "$LOG_FILE"

# setsid: new session; nohup: ignore hangup when laptop/SSH closes
setsid nohup "$RIDOY_PY" -u "$ROOT/download.py" auto --download \
  >>"$LOG_FILE" 2>&1 < /dev/null &
echo $! >"$PID_FILE"
sleep 1

if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "OK: auto-download running pid=$(cat "$PID_FILE")"
  echo "  log: $LOG_FILE"
  echo "  status: $ROOT/status_download.sh"
  echo "  stop:   $ROOT/stop_download.sh"
  echo "Laptop can disconnect; job continues on the server."
else
  echo "ERROR: process failed to start; see $LOG_FILE" >&2
  exit 1
fi

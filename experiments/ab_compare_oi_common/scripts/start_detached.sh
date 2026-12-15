#!/usr/bin/env bash
# Launch AB_COMPARE Option A pipeline on the SERVER (survives laptop/SSH disconnect).
# Uses ridoy only. Resume-safe for caches (skips existing *.pt caches).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PROJECT="$(cd "$ROOT/../.." && pwd)"
RIDOY_PY="/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python"
LOG_DIR="$ROOT/logs"
PID_FILE="$LOG_DIR/pipeline.pid"
LOG_FILE="$LOG_DIR/run_pipeline.log"
PIPE="$ROOT/scripts/run_pipeline.py"

mkdir -p "$LOG_DIR"

if [[ ! -x "$RIDOY_PY" ]]; then
  echo "ERROR: ridoy python not found: $RIDOY_PY" >&2
  exit 1
fi

if [[ -f "$PID_FILE" ]]; then
  old="$(cat "$PID_FILE" || true)"
  if [[ -n "${old}" ]] && kill -0 "$old" 2>/dev/null; then
    echo "Already running (pid=$old). Use: $ROOT/scripts/status.sh"
    exit 0
  fi
fi

cd "$PROJECT"
export PYTHONPATH="$PROJECT/src:${PYTHONPATH:-}"
echo "[$(date '+%F %T')] launching AB_COMPARE detached pipeline" | tee -a "$LOG_FILE"

# setsid: new session; nohup: ignore hangup when laptop/SSH closes
setsid nohup "$RIDOY_PY" -u "$PIPE" \
  >>"$LOG_FILE" 2>&1 < /dev/null &
echo $! >"$PID_FILE"
sleep 2

if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "OK: AB_COMPARE running pid=$(cat "$PID_FILE")"
  echo "  log:    $LOG_FILE"
  echo "  status: $ROOT/scripts/status.sh"
  echo "  stage:  $LOG_DIR/stage.json"
  echo "Laptop can disconnect; job continues on the server."
else
  echo "ERROR: process failed to start; see $LOG_FILE" >&2
  exit 1
fi

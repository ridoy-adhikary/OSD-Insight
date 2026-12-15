#!/usr/bin/env bash
# Detached server-side P7 post-execution audit (survives SSH/IDE disconnect).
# CPU-only. No inference. No grant. No P8.
set -euo pipefail
PROJECT="/home/sda/Users/temp_user/Ridoy/Other_Projects/DL_project"
OUT="$PROJECT/research_tier_b/experiments/p7/post_execution_audit"
PY="/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python"
mkdir -p "$OUT"
cd "$PROJECT"
export PYTHONPATH="$PROJECT/research_tier_b"
export CUDA_VISIBLE_DEVICES=""   # explicitly no GPU
unset DISPLAY || true
LOG="$OUT/nohup_workflow_$(date +%Y%m%dT%H%M%S).log"
# setsid detaches from controlling TTY; nohup ignores hangup
setsid nohup "$PY" \
  "$PROJECT/research_tier_b/gated_auto/scripts/p7_post_execution_audit_workflow.py" \
  >"$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$OUT/WORKFLOW.pid"
echo "$LOG" > "$OUT/WORKFLOW.logpath"
# Give process a moment to start
sleep 1
if ! kill -0 "$PID" 2>/dev/null; then
  echo "FATAL: workflow pid $PID not alive after start" >&2
  exit 1
fi
# Confirm not attached to a tty
TTY=$(ps -p "$PID" -o tty= 2>/dev/null | tr -d ' ' || true)
PPID_NOW=$(ps -p "$PID" -o ppid= 2>/dev/null | tr -d ' ' || true)
echo "launched pid=$PID ppid=$PPID_NOW tty=${TTY:-?} log=$LOG out=$OUT"
echo "Laptop/SSH disconnect will NOT stop this process (setsid+nohup, stdin from /dev/null)."

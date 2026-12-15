#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
LOG="$ROOT/experiments/cross_tier_matched_comparison/logs/run_cross_tier.log"
source /home/sda/Anaconda/etc/profile.d/conda.sh
conda activate ridoy
export PYTHONPATH="$ROOT/src:$PYTHONPATH"
mkdir -p "$(dirname "$LOG")"
nohup /home/sda/Users/temp_user/.conda/envs/ridoy/bin/python \
  "$ROOT/experiments/cross_tier_matched_comparison/scripts/run_cross_tier.py" \
  "$@" >>"$LOG" 2>&1 &
echo $! >"$ROOT/experiments/cross_tier_matched_comparison/logs/pipeline.pid"
echo "started pid=$(cat "$ROOT/experiments/cross_tier_matched_comparison/logs/pipeline.pid") log=$LOG"
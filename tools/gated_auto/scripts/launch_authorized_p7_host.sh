#!/usr/bin/env bash
# Launch authorized P7 on host TTY / unsandboxed shell (setsid+nohup).
set -euo pipefail
PROJECT="/home/sda/Users/temp_user/Ridoy/Other_Projects/DL_project"
cd "$PROJECT"
# Refuse if CUDA invisible (agent sandbox)
if ! /home/sda/Users/temp_user/.conda/envs/ridoy/bin/python -c 'import torch; assert torch.cuda.is_available()' ; then
  echo "FATAL: CUDA not available in this shell — run from host IDE TTY" >&2
  exit 2
fi
source /home/sda/Anaconda/etc/profile.d/conda.sh
conda activate ridoy
export PYTHONPATH="$PROJECT/research_tier_b"
export CUDA_VISIBLE_DEVICES=0
OUT="$PROJECT/research_tier_b/experiments/p7"
mkdir -p "$OUT"
LOG="$OUT/nohup_p7_$(date +%Y%m%dT%H%M%S).log"
echo "Launching P7 grant=44f687ab-901d-47e1-b289-bfe561bf4be9 log=$LOG"
setsid nohup /home/sda/Users/temp_user/.conda/envs/ridoy/bin/python \
  "$PROJECT/research_tier_b/gated_auto/scripts/run_authorized_p7.py" \
  >"$LOG" 2>&1 < /dev/null &
echo $! > "$OUT/P7_RUN.pid"
echo "pid=$(cat "$OUT/P7_RUN.pid") log=$LOG"
disown || true

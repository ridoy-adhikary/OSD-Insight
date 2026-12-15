#!/usr/bin/env bash
# User-level attempt: invoke setuid nvidia-modprobe (NO sudo).
# Does not reinstall drivers, reboot, or edit udev/config.
# Safe to re-run. Logs to reports/_gpu_alt_try/
set -u
ROOT="/home/sda/Users/temp_user/Ridoy/Other_Projects/DL_project"
OUT="$ROOT/research_tier_b/gated_auto/reports/_gpu_alt_try"
mkdir -p "$OUT"
LOG="$OUT/user_modprobe_$(date +%Y%m%dT%H%M%S).log"
exec > >(tee "$LOG") 2>&1

echo "=== start $(date -Is) ==="
echo "uid=$(id)"
echo "NoNewPrivs=$(grep NoNewPrivs /proc/self/status)"
echo "tty=$(tty 2>/dev/null || true)"
command -v nvidia-modprobe
ls -la "$(command -v nvidia-modprobe)"

echo "=== before /dev/nvidia* ==="
ls -la /dev/nvidia* 2>&1 || true

echo "=== nvidia-modprobe (no sudo) ==="
nvidia-modprobe -u; echo "exit_u=$?"
for i in 0 1 2 3; do
  nvidia-modprobe -c "$i"; echo "exit_c${i}=$?"
done

echo "=== after /dev/nvidia* ==="
ls -la /dev/nvidia* 2>&1 || true

echo "=== nvidia-smi ==="
nvidia-smi -L 2>&1; echo "smi_L=$?"
nvidia-smi 2>&1 | head -30; echo "smi=$?"

echo "=== torch smoke (ridoy) ==="
/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("available", torch.cuda.is_available(), "count", torch.cuda.device_count())
if torch.cuda.is_available():
    x = torch.zeros(1, device="cuda")
    print("alloc_ok", x.device, torch.cuda.get_device_name(0))
    for i in range(torch.cuda.device_count()):
        print(i, torch.cuda.get_device_name(i))
else:
    print("CUDA still unavailable")
PY

echo "=== done $(date -Is) log=$LOG ==="

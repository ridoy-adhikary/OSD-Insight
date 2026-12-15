#!/usr/bin/env bash
# Source this file:  source scripts/use_ridoy.sh
# Activates ONLY the ridoy conda env for DL_project on this shared server.

RIDOY_PYTHON="/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python"
RIDOY_ENV="/home/sda/Users/temp_user/.conda/envs/ridoy"

if [[ ! -x "$RIDOY_PYTHON" ]]; then
  echo "ERROR: ridoy env not found at $RIDOY_ENV" >&2
  echo "Do NOT fall back to another conda env on this shared server." >&2
  return 1 2>/dev/null || exit 1
fi

if [[ -f /home/sda/Anaconda/etc/profile.d/conda.sh ]]; then
  # shellcheck source=/dev/null
  source /home/sda/Anaconda/etc/profile.d/conda.sh
else
  echo "ERROR: conda.sh not found; cannot activate ridoy safely." >&2
  return 1 2>/dev/null || exit 1
fi

conda activate ridoy || {
  echo "ERROR: failed to activate ridoy" >&2
  return 1 2>/dev/null || exit 1
}

ACTIVE="$(command -v python)"
if [[ "$ACTIVE" != "$RIDOY_PYTHON" ]]; then
  echo "ERROR: python is '$ACTIVE' — expected ridoy ($RIDOY_PYTHON)" >&2
  echo "Aborting to protect other shared environments." >&2
  return 1 2>/dev/null || exit 1
fi

export VSC_OSOD_ENV=ridoy
export VSC_OSOD_PYTHON="$RIDOY_PYTHON"
echo "OK: using ridoy -> $ACTIVE"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

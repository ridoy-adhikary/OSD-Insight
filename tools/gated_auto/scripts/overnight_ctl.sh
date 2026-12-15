#!/usr/bin/env bash
# Persistent overnight controller process manager.
# Prefers tmux when available; falls back to setsid+nohup (this host has no tmux/user-systemd).
# Never grants auth. Default loop has research DISABLED.
set -euo pipefail

GATED_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TB_ROOT="$(cd "${GATED_ROOT}/.." && pwd)"
PYTHON="/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python"
LOOP="${GATED_ROOT}/scripts/overnight_loop.py"
PIDFILE="${GATED_ROOT}/state/overnight.pid"
LOG="${GATED_ROOT}/logs/overnight_stdout.log"
SESSION_NAME="gated_auto_overnight"

POLL_SECONDS=60
ALLOW_RESEARCH=0

usage() {
  cat <<EOF
Usage: $(basename "$0") {start|stop|status|restart|heartbeat-check} [--allow-research] [--poll-seconds N]
EOF
}

alive_pid() {
  local pid="${1:-}"
  [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null
}

read_pid() {
  if [[ -f "${PIDFILE}" ]]; then
    tr -d '[:space:]' < "${PIDFILE}" || true
  fi
}

cmd_status() {
  cd "${TB_ROOT}"
  "${PYTHON}" "${LOOP}" --status
}

cmd_start() {
  local existing
  existing="$(read_pid || true)"
  if alive_pid "${existing:-}"; then
    echo "already_running pid=${existing}" >&2
    cmd_status
    return 1
  fi
  mkdir -p "${GATED_ROOT}/state" "${GATED_ROOT}/logs"
  : > "${LOG}"

  local -a args=(--poll-seconds "${POLL_SECONDS}")
  if [[ "${ALLOW_RESEARCH}" -eq 1 ]]; then
    args+=(--allow-research)
  fi

  local manager
  if command -v tmux >/dev/null 2>&1; then
    manager="tmux"
    tmux has-session -t "${SESSION_NAME}" 2>/dev/null && tmux kill-session -t "${SESSION_NAME}" || true
    # shellcheck disable=SC2086
    tmux new-session -d -s "${SESSION_NAME}" \
      "cd '${TB_ROOT}' && export GATED_OVERNIGHT_MANAGER=tmux && '${PYTHON}' '${LOOP}' ${args[*]} >>'${LOG}' 2>&1"
    sleep 1
  else
    manager="setsid"
    (
      cd "${TB_ROOT}"
      export GATED_OVERNIGHT_MANAGER=setsid
      # New session leader; survives SSH hangup / coding-agent exit
      setsid -f "${PYTHON}" "${LOOP}" "${args[@]}" >>"${LOG}" 2>&1
    )
    sleep 1
  fi

  local pid
  pid="$(read_pid || true)"
  if ! alive_pid "${pid:-}"; then
    echo "start_failed manager=${manager}; see ${LOG}" >&2
    tail -n 40 "${LOG}" >&2 || true
    return 2
  fi
  echo "started pid=${pid} manager=${manager} research_allowed=${ALLOW_RESEARCH}"
  cmd_status
}

cmd_stop() {
  local pid
  pid="$(read_pid || true)"
  if alive_pid "${pid:-}"; then
    kill -TERM "${pid}" || true
    for _ in $(seq 1 20); do
      alive_pid "${pid}" || break
      sleep 0.5
    done
    if alive_pid "${pid}"; then
      kill -KILL "${pid}" || true
    fi
  fi
  if command -v tmux >/dev/null 2>&1; then
    tmux has-session -t "${SESSION_NAME}" 2>/dev/null && tmux kill-session -t "${SESSION_NAME}" || true
  fi
  rm -f "${PIDFILE}"
  echo "stopped"
  cmd_status || true
}

cmd_heartbeat_check() {
  cd "${TB_ROOT}"
  "${PYTHON}" - <<'PY'
import json
import sys
import time
from datetime import datetime

from gated_auto.lib.overnight import overnight_status

st = overnight_status()
print(json.dumps(st, indent=2))
if not st.get("alive"):
    sys.exit(2)
hb = st.get("last_heartbeat")
if not hb:
    sys.exit(3)
age = time.time() - datetime.strptime(hb, "%Y-%m-%dT%H:%M:%S").timestamp()
print(f"heartbeat_age_s={age:.1f}")
sys.exit(0 if age < 900 else 4)
PY
}

if [[ $# -lt 1 ]]; then
  usage
  exit 2
fi
CMD="$1"
shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --allow-research) ALLOW_RESEARCH=1 ;;
    --poll-seconds)
      shift || true
      POLL_SECONDS="${1:-60}"
      ;;
    *) echo "unknown_arg $1" >&2; usage; exit 2 ;;
  esac
  shift || true
done

case "${CMD}" in
  start) cmd_start ;;
  stop) cmd_stop ;;
  restart) cmd_stop; cmd_start ;;
  status) cmd_status ;;
  heartbeat-check) cmd_heartbeat_check ;;
  *) usage; exit 2 ;;
esac

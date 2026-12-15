from __future__ import annotations

import time
from datetime import datetime
from typing import Any

from .paths import PHASE_CEILINGS_H, SESSION_MAX_H, SESSION_RESERVE_H

RESEARCH_BUDGET_H = SESSION_MAX_H - SESSION_RESERVE_H  # 68


def phase_ceiling_hours(phase: str) -> float:
    return float(PHASE_CEILINGS_H[phase])


def research_seconds_remaining(state: dict) -> float:
    used = float(state.get("session_research_seconds") or 0)
    return max(0.0, RESEARCH_BUDGET_H * 3600 - used)


def can_start_phase(state: dict, phase: str) -> tuple[bool, str]:
    rem = research_seconds_remaining(state)
    need = min(phase_ceiling_hours(phase) * 3600, rem)
    if rem <= 0:
        return False, "SESSION_RESEARCH_BUDGET_EXHAUSTED"
    if need <= 0:
        return False, "NO_TIME_FOR_PHASE"
    return True, "OK"


def reserve_only_allowed(action: str) -> bool:
    return action in {"safe_shutdown", "recovery_verification", "final_logging"}


def _parse_ts(value: str | None) -> float | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M:%S.%f"):
        try:
            return datetime.strptime(value, fmt).timestamp()
        except ValueError:
            continue
    return None


def session_elapsed_seconds(state: dict[str, Any], *, now: float | None = None) -> float:
    started = _parse_ts(state.get("session_started_at"))
    if started is None:
        return 0.0
    return max(0.0, (now if now is not None else time.time()) - started)


def session_elapsed_hours(state: dict[str, Any], *, now: float | None = None) -> float:
    return session_elapsed_seconds(state, now=now) / 3600.0


def session_wall_exceeded(
    state: dict[str, Any],
    *,
    max_hours: float = SESSION_MAX_H,
    now: float | None = None,
) -> bool:
    return session_elapsed_hours(state, now=now) >= float(max_hours)


def in_session_reserve(
    state: dict[str, Any],
    *,
    max_hours: float = SESSION_MAX_H,
    reserve_hours: float = SESSION_RESERVE_H,
    now: float | None = None,
) -> bool:
    """True when elapsed is within the final reserve window (no research allowed)."""
    elapsed = session_elapsed_hours(state, now=now)
    reserve_start = float(max_hours) - float(reserve_hours)
    return elapsed >= reserve_start


def ensure_session_started(state: dict[str, Any]) -> dict[str, Any]:
    if not state.get("session_started_at"):
        state["session_started_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    return state

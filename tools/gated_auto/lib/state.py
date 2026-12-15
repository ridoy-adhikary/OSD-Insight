from __future__ import annotations

import json
import time
from typing import Any

from .atomic_io import atomic_write_json
from .paths import PHASES, STATE_PATH

DEFAULT_STATE = {
    "controller_version": "0.1.1",
    "mode": "IDLE",
    "active_phase": None,
    "active_task_id": None,
    "grant_instance_id": None,
    "phase_status": {p: "NOT_STARTED" for p in PHASES},
    "g1_g4": None,
    "session_started_at": None,
    "session_research_seconds": 0,
    "last_heartbeat": None,
    "last_outcome": None,
    "last_error": None,
    "stop_reason": None,
    "p1_complete": True,
    "final_test_completed": False,
}


def load_state() -> dict[str, Any]:
    if not STATE_PATH.exists():
        return json.loads(json.dumps(DEFAULT_STATE))
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def save_state(state: dict[str, Any]) -> None:
    state["last_heartbeat"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    atomic_write_json(STATE_PATH, state)


def set_mode(state: dict, mode: str, **kwargs: Any) -> dict:
    state["mode"] = mode
    for k, v in kwargs.items():
        state[k] = v
    save_state(state)
    return state

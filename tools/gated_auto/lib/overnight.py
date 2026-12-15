"""Persistent overnight controller loop (MODE B).

Never auto-grants. Remains PAUSED_BLOCKED when next-phase auth is absent.
Research tasks are off unless explicitly enabled by the operator.
"""
from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Any

from .audit import audit, notify
from .boundary import evaluate_boundary
from .controller_core import ControllerLock, evaluate_and_transition, preflight_or_stop, recover
from .paths import (
    OVERNIGHT_META_PATH,
    OVERNIGHT_PID_PATH,
    SESSION_MAX_H,
    SESSION_RESERVE_H,
    STATE_DIR,
)
from .runtime import (
    ensure_session_started,
    in_session_reserve,
    session_elapsed_hours,
    session_wall_exceeded,
)
from .state import load_state, save_state, set_mode

DEFAULT_POLL_SECONDS = 60.0


class OvernightStop(Exception):
    """Clean loop exit."""


def write_pidfile(pid: int | None = None) -> Path:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    pid = int(pid or os.getpid())
    OVERNIGHT_PID_PATH.write_text(str(pid) + "\n", encoding="utf-8")
    return OVERNIGHT_PID_PATH


def read_pidfile() -> int | None:
    if not OVERNIGHT_PID_PATH.exists():
        return None
    try:
        return int(OVERNIGHT_PID_PATH.read_text(encoding="utf-8").strip())
    except ValueError:
        return None


def pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def clear_pidfile() -> None:
    if OVERNIGHT_PID_PATH.exists():
        OVERNIGHT_PID_PATH.unlink()


def write_process_meta(meta: dict[str, Any]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    OVERNIGHT_META_PATH.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def overnight_status() -> dict[str, Any]:
    pid = read_pidfile()
    alive = bool(pid and pid_is_alive(pid))
    st = load_state()
    meta = {}
    if OVERNIGHT_META_PATH.exists():
        try:
            meta = json.loads(OVERNIGHT_META_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            meta = {"error": "meta_unreadable"}
    return {
        "pid": pid,
        "alive": alive,
        "mode": st.get("mode"),
        "last_heartbeat": st.get("last_heartbeat"),
        "session_started_at": st.get("session_started_at"),
        "session_elapsed_hours": session_elapsed_hours(st),
        "stop_reason": st.get("stop_reason"),
        "meta": meta,
    }


def heartbeat() -> dict[str, Any]:
    st = load_state()
    save_state(st)
    return st


def _safe_shutdown(reason: str) -> dict[str, Any]:
    st = load_state()
    set_mode(st, "STOPPED_SESSION", last_outcome=reason, stop_reason=reason)
    notify(reason)
    audit("OVERNIGHT_STOP", reason=reason)
    return {"ok": True, "outcome": reason}


def overnight_tick(
    *,
    allow_research_tasks: bool = False,
    max_hours: float = SESSION_MAX_H,
    reserve_hours: float = SESSION_RESERVE_H,
    arm_session_clock: bool | None = None,
) -> dict[str, Any]:
    """One locked controller tick: heartbeat, recover, boundary eval / optional enter."""
    with ControllerLock():
        ok, reason = preflight_or_stop()
        if not ok:
            st = load_state()
            set_mode(st, "STOPPED_ERROR", last_outcome=reason, stop_reason=reason)
            audit("OVERNIGHT_PREFLIGHT_FAIL", reason=reason)
            return {"ok": False, "outcome": reason}

        st = load_state()
        # Arm 72h wall clock when research is enabled, or when explicitly requested.
        # Heartbeat-only / PAUSED_BLOCKED infra runs do not consume the session budget.
        if arm_session_clock is None:
            arm_session_clock = bool(allow_research_tasks) or os.environ.get(
                "GATED_ARM_SESSION_CLOCK", ""
            ).strip() in {"1", "true", "TRUE", "yes"}
        if arm_session_clock:
            ensure_session_started(st)
        save_state(st)  # heartbeat

        if st.get("session_started_at") and session_wall_exceeded(st, max_hours=max_hours):
            return _safe_shutdown("STOPPED_SESSION_MAX_72H")

        # Crash recovery for an ACTIVE phase only.
        # If phase is ACTIVE but task finished (no active_task_id) and grant still ACTIVE,
        # leave recovery to human/uncertain path — do not auto-complete.
        if st.get("active_phase") and st.get("active_task_id"):
            rec = recover()
            audit("OVERNIGHT_RECOVER_TICK", result=rec)
            return {"ok": bool(rec.get("ok")), "outcome": "RECOVER_TICK", "recover": rec}
        if st.get("active_phase") and not st.get("active_task_id"):
            # Orphan ACTIVE phase without in-flight task → uncertain stop (fail-closed)
            set_mode(
                st,
                "STOPPED_UNCERTAIN_RECOVERY",
                last_outcome="STOPPED_UNCERTAIN_RECOVERY",
                stop_reason="active_phase_without_task",
            )
            notify("STOPPED_UNCERTAIN_RECOVERY", reason="active_phase_without_task")
            return {"ok": False, "outcome": "STOPPED_UNCERTAIN_RECOVERY"}

        # Preserve blocked boundary; re-evaluate without auto-grant.
        reserve = bool(st.get("session_started_at")) and in_session_reserve(
            st, max_hours=max_hours, reserve_hours=reserve_hours
        )
        research = bool(allow_research_tasks) and not reserve
        if reserve:
            audit(
                "SESSION_RESERVE_ACTIVE",
                elapsed_h=session_elapsed_hours(st),
                allowed=["safe_shutdown", "recovery_verification", "final_logging"],
            )
            # Reserve: evaluate only; never start research.
            decision = evaluate_boundary(st)
            if not decision.get("pass"):
                outcome = decision.get("outcome") or "PAUSED_BLOCKED"
                set_mode(
                    st,
                    "PAUSED_BLOCKED",
                    last_outcome=outcome,
                    stop_reason=decision.get("reason"),
                )
            else:
                # Auth present but research forbidden in reserve → stay paused.
                set_mode(
                    st,
                    "PAUSED_BLOCKED",
                    last_outcome="PAUSED_RESERVE_NO_RESEARCH",
                    stop_reason="session_reserve_no_research",
                )
                decision = {
                    **decision,
                    "pass": False,
                    "outcome": "PAUSED_RESERVE_NO_RESEARCH",
                    "reason": "session_reserve_no_research",
                }
            audit("OVERNIGHT_TICK", decision=decision, research_enabled=False, reserve=True)
            return {"ok": True, "outcome": decision.get("outcome"), "decision": decision, "reserve": True}

        # Normal window: transition only if auth+prereqs pass; research optional.
        decision = evaluate_and_transition(allow_research_tasks=research)
        audit(
            "OVERNIGHT_TICK",
            decision={k: decision.get(k) for k in ("pass", "outcome", "next", "reason")},
            research_enabled=research,
            reserve=False,
        )
        # Ensure blocked stays PAUSED_BLOCKED (evaluate_and_transition already sets this).
        st2 = load_state()
        if not decision.get("pass") and st2.get("mode") not in {
            "RUNNING_TASK",
            "STOPPED_ERROR",
            "STOPPED_UNCERTAIN_RECOVERY",
            "STOPPED_SESSION",
        }:
            if st2.get("mode") != "PAUSED_BLOCKED":
                set_mode(
                    st2,
                    "PAUSED_BLOCKED",
                    last_outcome=decision.get("outcome") or "PAUSED_BLOCKED",
                    stop_reason=decision.get("reason"),
                )
        return {
            "ok": True,
            "outcome": decision.get("outcome"),
            "decision": decision,
            "research_enabled": research,
            "reserve": False,
        }


def run_overnight_loop(
    *,
    poll_seconds: float = DEFAULT_POLL_SECONDS,
    allow_research_tasks: bool = False,
    max_hours: float = SESSION_MAX_H,
    reserve_hours: float = SESSION_RESERVE_H,
    max_ticks: int | None = None,
    arm_session_clock: bool | None = None,
) -> dict[str, Any]:
    """
    Blocking overnight loop. Survives only if launched under a detached session
    (setsid/tmux). Research disabled by default.
    """
    write_pidfile()
    write_process_meta(
        {
            "pid": os.getpid(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "allow_research_tasks": bool(allow_research_tasks),
            "poll_seconds": float(poll_seconds),
            "max_hours": float(max_hours),
            "reserve_hours": float(reserve_hours),
            "manager": os.environ.get("GATED_OVERNIGHT_MANAGER", "setsid"),
            "arm_session_clock": arm_session_clock,
        }
    )
    audit(
        "OVERNIGHT_START",
        pid=os.getpid(),
        allow_research_tasks=bool(allow_research_tasks),
        poll_seconds=float(poll_seconds),
    )
    notify("OVERNIGHT_START", pid=os.getpid())

    stop = {"flag": False}

    def _handle_sig(signum, _frame):  # noqa: ANN001
        stop["flag"] = True
        audit("OVERNIGHT_SIGNAL", signum=int(signum))

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    ticks = 0
    last: dict[str, Any] = {}
    try:
        while not stop["flag"]:
            last = overnight_tick(
                allow_research_tasks=allow_research_tasks,
                max_hours=max_hours,
                reserve_hours=reserve_hours,
                arm_session_clock=arm_session_clock,
            )
            ticks += 1
            outcome = str(last.get("outcome") or "")
            if outcome.startswith("STOPPED_") or outcome in {
                "STOPPED_SESSION_MAX_72H",
                "SESSION_COMPLETE",
            }:
                break
            if max_ticks is not None and ticks >= max_ticks:
                audit("OVERNIGHT_MAX_TICKS", ticks=ticks)
                break
            time.sleep(float(poll_seconds))
    finally:
        audit("OVERNIGHT_EXIT", ticks=ticks, last_outcome=last.get("outcome"), pid=os.getpid())
        clear_pidfile()
        meta = {
            "pid": os.getpid(),
            "exited_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "ticks": ticks,
            "last_outcome": last.get("outcome"),
        }
        write_process_meta(meta)
    return {"ok": True, "ticks": ticks, "last": last}

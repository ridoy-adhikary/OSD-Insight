from __future__ import annotations

import fcntl
import uuid
from pathlib import Path
from typing import Any

from . import auth as authlib
from .audit import audit, notify
from .boundary import check_lvis_local_access, evaluate_boundary, prereqs_ok
from .paths import LOCK_PATH, REPORTS_DIR
from .phase_guards import (
    check_p5_auth_flags,
    check_p6_efficiency_auth_flags,
    check_p7_lvis_auth_flags,
)
from .state import load_state, save_state, set_mode
from .task_audit import close_interrupted_task, run_audited_task
from .tier_a import apply_os_readonly, assert_writable_allowed, verify_hashes, verify_os_readonly


class ControllerLock:
    def __init__(self) -> None:
        LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
        self._fh = None

    def __enter__(self):
        self._fh = LOCK_PATH.open("w")
        fcntl.flock(self._fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return self

    def __exit__(self, *exc):
        if self._fh:
            fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            self._fh.close()


def ensure_idle_unauthorized_state() -> dict:
    st = load_state()
    st["mode"] = "IDLE"
    st["active_phase"] = None
    st["active_task_id"] = None
    st["grant_instance_id"] = None
    st.setdefault("final_test_completed", False)
    save_state(st)
    return st


def preflight_or_stop() -> tuple[bool, str]:
    ok, n, bad = verify_hashes()
    if ok != n:
        audit("STOPPED_TIER_A_INTEGRITY", bad=bad[:5])
        return False, "STOPPED_TIER_A_INTEGRITY"
    rok, rn, rbad = verify_os_readonly()
    if rok != rn:
        # try apply
        aok, aerr = apply_os_readonly()
        if not aok:
            audit("STOPPED_TIER_A_PROTECT_FAILED", errors=aerr[:10])
            return False, "STOPPED_TIER_A_PROTECT_FAILED"
        rok, rn, rbad = verify_os_readonly()
        if rok != rn:
            return False, "STOPPED_TIER_A_PROTECT_FAILED"
    return True, "OK"


def try_enter_phase(phase: str, *, allow_research_tasks: bool = False) -> dict[str, Any]:
    """Consume auth and mark ACTIVE. Research tasks disabled by default."""
    st = load_state()
    pok, preason = prereqs_ok(phase, st)
    if not pok:
        return {"ok": False, "outcome": "PAUSED_BLOCKED_PREREQ", "reason": preason}

    if phase == "P5":
        # Flag checks use current auth file (must already be AUTHORIZED for consume).
        try:
            prec = authlib.load_auth("P5")
        except FileNotFoundError:
            return {"ok": False, "outcome": "PAUSED_BLOCKED_PREREQ", "reason": "NO_AUTH_FILE"}
        fok, freason = check_p5_auth_flags(prec)
        if not fok:
            notify("PAUSED_BLOCKED_PREREQ", phase="P5", reason=freason)
            set_mode(st, "PAUSED_BLOCKED", last_outcome="PAUSED_BLOCKED_PREREQ", stop_reason=freason)
            return {"ok": False, "outcome": "PAUSED_BLOCKED_PREREQ", "reason": freason}

    if phase == "P6":
        # Efficiency — reject mistaken LVIS-enabled P6 grants
        try:
            rec6 = authlib.load_auth("P6")
        except FileNotFoundError:
            return {"ok": False, "outcome": "PAUSED_BLOCKED_PREREQ", "reason": "NO_AUTH_FILE"}
        eok, ereason = check_p6_efficiency_auth_flags(rec6)
        if not eok:
            notify("PAUSED_BLOCKED_PREREQ", phase="P6", reason=ereason)
            set_mode(st, "PAUSED_BLOCKED", last_outcome="PAUSED_BLOCKED_PREREQ", stop_reason=ereason)
            return {"ok": False, "outcome": "PAUSED_BLOCKED_PREREQ", "reason": ereason}

    if phase == "P7":
        # LVIS — require allow_lvis + readable local root evidence
        try:
            rec7 = authlib.load_auth("P7")
        except FileNotFoundError:
            return {"ok": False, "outcome": "PAUSED_BLOCKED_PREREQ", "reason": "NO_AUTH_FILE"}
        lok_flag, lflag_reason = check_p7_lvis_auth_flags(rec7)
        if not lok_flag:
            notify("BLOCKED_EXTERNAL_ACCESS", reason=lflag_reason)
            set_mode(
                st,
                "PAUSED_BLOCKED",
                last_outcome="BLOCKED_EXTERNAL_ACCESS",
                stop_reason=lflag_reason,
            )
            return {"ok": False, "outcome": "BLOCKED_EXTERNAL_ACCESS", "reason": lflag_reason}
        root = rec7.get("lvis_access_root")
        lok, lreason = check_lvis_local_access(root)
        if not lok:
            notify("BLOCKED_EXTERNAL_ACCESS", reason=lreason)
            set_mode(st, "PAUSED_BLOCKED", last_outcome="BLOCKED_EXTERNAL_ACCESS", stop_reason=lreason)
            return {"ok": False, "outcome": "BLOCKED_EXTERNAL_ACCESS", "reason": lreason}

    try:
        rec = authlib.consume_at_entry(phase)
    except Exception as exc:  # noqa: BLE001
        notify("PAUSED_BLOCKED_MISSING_AUTH", phase=phase, error=str(exc))
        set_mode(st, "PAUSED_BLOCKED", last_outcome="PAUSED_BLOCKED_MISSING_AUTH", stop_reason=str(exc))
        return {"ok": False, "outcome": "PAUSED_BLOCKED_MISSING_AUTH", "reason": str(exc)}

    st["mode"] = "RUNNING_TASK"
    st["active_phase"] = phase
    st["grant_instance_id"] = rec.get("grant_instance_id")
    st["phase_status"][phase] = "IN_PROGRESS"
    st["active_task_id"] = None
    save_state(st)
    audit("PHASE_ENTER", phase=phase, grant_instance_id=rec.get("grant_instance_id"))

    if not allow_research_tasks:
        # Leave ACTIVE for recovery tests; do not run research or mark complete.
        notify("PHASE_ENTERED_RESEARCH_DISABLED", phase=phase)
        return {
            "ok": True,
            "outcome": "PHASE_ACTIVE_RESEARCH_DISABLED",
            "phase": phase,
            "note": "research tasks not started",
        }

    # Research path: run audited stub/task (still requires allow_research_tasks=True).
    return run_phase_research(phase, grant_instance_id=rec.get("grant_instance_id"))


# Statuses that must never be treated as successful research completion.
_SCAFFOLD_OR_NONSUCCESS = {
    "FULL_SCAFFOLD_OK_NO_FINAL_TEST_IO",
    "FULL_SCAFFOLD_OK_NO_WORKLOAD",
    "FULL_SCAFFOLD_OK_NO_LVIS_IO",
    "FULL_NOT_IMPLEMENTED_SAFE_STOP",
    "BLOCKED_LVIS_ROOT_INCOMPLETE",
    "FAILED",
}


def _assert_research_result_ok(phase: str, result: Any) -> None:
    if not isinstance(result, dict):
        raise RuntimeError(f"{phase} research result is not a dict")
    status = str(result.get("status") or "")
    if status in _SCAFFOLD_OR_NONSUCCESS or status.startswith("FULL_SCAFFOLD"):
        raise RuntimeError(f"{phase} refused scaffold/non-success status={status!r}")
    if status not in {"FULL_OK", "FULL_OK_NO_WRITE"}:
        raise RuntimeError(f"{phase} unexpected research status={status!r}")


def complete_phase_after_research(phase: str, *, g1_g4: dict | None = None) -> dict:
    """Close ACTIVE grant, mark COMPLETE, clear active_phase (production path)."""
    st = load_state()
    if g1_g4 is not None:
        st["g1_g4"] = g1_g4
    authlib.close_phase_grant(phase)
    st["phase_status"][phase] = "COMPLETE"
    if phase == "P5":
        st["final_test_completed"] = True
    st["active_phase"] = None
    st["grant_instance_id"] = None
    st["active_task_id"] = None
    st["mode"] = "PAUSED_BOUNDARY"
    save_state(st)
    audit("PHASE_COMPLETE", phase=phase)
    report = REPORTS_DIR / f"PHASE_{phase}_COMPLETE.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(f"# {phase} complete\n", encoding="utf-8")
    return st


def run_phase_research(phase: str, *, grant_instance_id: str | None) -> dict[str, Any]:
    """Execute the phase research callable under TASK_START/TASK_END audit."""
    from gated_auto.tasks.stubs import run_phase_task

    st = load_state()
    task_id = f"{phase}-{uuid.uuid4()}"
    st["active_task_id"] = task_id
    save_state(st)

    def _fn():
        result = run_phase_task(phase)
        _assert_research_result_ok(phase, result)
        return result

    try:
        out = run_audited_task(
            phase=phase,
            grant_instance_id=grant_instance_id,
            fn=_fn,
            task_id=task_id,
        )
    except Exception as exc:  # noqa: BLE001
        st = load_state()
        st["active_task_id"] = None
        st["last_error"] = str(exc)
        set_mode(st, "STOPPED_ERROR", last_outcome="STOPPED_ERROR", stop_reason=str(exc))
        return {"ok": False, "outcome": "STOPPED_ERROR", "phase": phase, "error": str(exc)}

    # Success: close grant, mark COMPLETE, clear active handles for chaining.
    complete_phase_after_research(phase)
    return {
        "ok": True,
        "outcome": "PHASE_COMPLETE",
        "phase": phase,
        "task": out,
        "pass": True,
        "next_ready": True,
    }


def complete_phase_for_test(phase: str, *, g1_g4: dict | None = None) -> dict:
    """Test helper: close ACTIVE grant and mark COMPLETE. Not used for real research."""
    st = load_state()
    if g1_g4 is not None:
        st["g1_g4"] = g1_g4
    authlib.close_phase_grant(phase)
    st["phase_status"][phase] = "COMPLETE"
    if phase == "P5":
        st["final_test_completed"] = True
    st["active_phase"] = None
    st["grant_instance_id"] = None
    st["active_task_id"] = None
    st["mode"] = "PAUSED_BOUNDARY"
    save_state(st)
    audit("PHASE_COMPLETE", phase=phase)
    report = REPORTS_DIR / f"PHASE_{phase}_COMPLETE.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(f"# {phase} complete (test/controller)\n", encoding="utf-8")
    return evaluate_and_transition(allow_research_tasks=False)


def handle_p3b_gates(g1_g4: dict) -> dict:
    st = load_state()
    st["g1_g4"] = g1_g4
    save_state(st)
    if all(g1_g4.get(k) for k in ("G1", "G2", "G3", "G4")):
        return {"outcome": "P3B_REQUIRED", "g1_g4": g1_g4}
    authlib.supersede_p3b_unused()
    st["phase_status"]["P3b"] = "NOT_REQUIRED"
    save_state(st)
    notify("P3B_NOT_REQUIRED", g1_g4=g1_g4)
    return {"outcome": "P3B_NOT_REQUIRED", "g1_g4": g1_g4}


def evaluate_and_transition(*, allow_research_tasks: bool = False) -> dict:
    st = load_state()
    decision = evaluate_boundary(st)
    if decision.get("skip_p3b"):
        handle_p3b_gates(st.get("g1_g4") or {"G1": False, "G2": False, "G3": False, "G4": False})
        st = load_state()
        decision = evaluate_boundary(st)

    if decision.get("outcome") == "SESSION_COMPLETE":
        set_mode(st, "IDLE", last_outcome="SESSION_COMPLETE")
        notify("SESSION_COMPLETE")
        return decision

    if not decision.get("pass"):
        outcome = decision.get("outcome") or "PAUSED_BLOCKED"
        set_mode(st, "PAUSED_BLOCKED", last_outcome=outcome, stop_reason=decision.get("reason"))
        notify(outcome, reason=decision.get("reason"), next=decision.get("next"))
        return decision

    nxt = decision["next"]
    return try_enter_phase(nxt, allow_research_tasks=allow_research_tasks)


def recover() -> dict:
    from .audit import read_audit_events
    from .canonical import digest_record

    st = load_state()
    ok, reason = preflight_or_stop()
    if not ok:
        set_mode(st, "STOPPED_ERROR", last_outcome=reason, stop_reason=reason)
        return {"ok": False, "outcome": reason}

    phase = st.get("active_phase")
    if not phase:
        # Close any orphan task without phase.
        if st.get("active_task_id"):
            close_interrupted_task(
                phase="UNKNOWN",
                task_id=st["active_task_id"],
                grant_instance_id=st.get("grant_instance_id"),
            )
            st["active_task_id"] = None
            save_state(st)
        # Preserve PAUSED_BLOCKED (missing next-phase auth) across overnight restarts.
        if st.get("mode") == "PAUSED_BLOCKED":
            save_state(st)  # heartbeat only
            return {"ok": True, "outcome": "PAUSED_BLOCKED", "reason": st.get("stop_reason")}
        set_mode(st, "IDLE")
        return {"ok": True, "outcome": "IDLE"}

    rec = authlib.load_auth(phase)
    gid = st.get("grant_instance_id")
    if rec.get("status") == "ACTIVE" and rec.get("grant_instance_id") == gid:
        has_consume = any(
            e.get("phase") == phase
            and e.get("grant_instance_id") == gid
            and e.get("event") in {"CONSUME", "CONSUME_RECOVERED"}
            for e in read_audit_events()
        )
        if not has_consume:
            audit(
                "CONSUME_RECOVERED",
                phase=phase,
                grant_instance_id=gid,
                auth_digest=digest_record(rec),
            )
        # Interrupted in-flight research task
        if st.get("active_task_id"):
            close_interrupted_task(
                phase=phase,
                task_id=st["active_task_id"],
                grant_instance_id=gid,
            )
            st["active_task_id"] = None
            save_state(st)
        audit("RECOVER_ACTIVE_PHASE", phase=phase, grant_instance_id=gid)
        set_mode(st, "RUNNING_TASK", active_phase=phase)
        return {"ok": True, "outcome": "RECOVERED_ACTIVE", "phase": phase}

    set_mode(st, "STOPPED_UNCERTAIN_RECOVERY", last_outcome="STOPPED_UNCERTAIN_RECOVERY")
    notify("STOPPED_UNCERTAIN_RECOVERY", phase=phase, auth_status=rec.get("status"))
    return {"ok": False, "outcome": "STOPPED_UNCERTAIN_RECOVERY"}


def guarded_write(path: Path, data: bytes) -> None:
    assert_writable_allowed(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)

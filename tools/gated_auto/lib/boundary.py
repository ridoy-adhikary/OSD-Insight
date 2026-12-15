from __future__ import annotations

from pathlib import Path
from typing import Any

from .audit import audit
from .auth import load_auth, validate_authorized_for_entry
from .freeze import validate_freeze
from .phase_guards import (
    check_p5_not_already_completed,
    check_p7_transfer_integrity,
)
from .runtime import can_start_phase
from .tier_a import verify_hashes


def next_phase(state: dict) -> str | None:
    """Return next phase id or None if graph done."""
    order = ["P2", "P3a", "P3b", "P4", "P5", "P6", "P7"]
    ps = state.get("phase_status") or {}
    for p in order:
        st = ps.get(p, "NOT_STARTED")
        if st in {"COMPLETE", "NOT_REQUIRED", "SUPERSEDED_NOT_REQUIRED"}:
            continue
        if p == "P3b":
            g = state.get("g1_g4") or {}
            if g and not all(g.get(k) for k in ("G1", "G2", "G3", "G4")):
                # should already be marked; skip
                continue
        return p
    return None


def prereqs_ok(phase: str, state: dict) -> tuple[bool, str]:
    ps = state.get("phase_status") or {}
    if phase == "P2":
        return (True, "OK") if state.get("p1_complete") else (False, "P1_INCOMPLETE")
    if phase == "P3a":
        return (ps.get("P2") == "COMPLETE", "P2_INCOMPLETE")
    if phase == "P3b":
        if ps.get("P3a") != "COMPLETE":
            return False, "P3a_INCOMPLETE"
        g = state.get("g1_g4") or {}
        if not all(g.get(k) for k in ("G1", "G2", "G3", "G4")):
            return False, "GATES_NOT_ALL_PASS"
        return True, "OK"
    if phase == "P4":
        if ps.get("P3a") != "COMPLETE":
            return False, "P3a_INCOMPLETE"
        if ps.get("P3b") not in {"COMPLETE", "NOT_REQUIRED", "SUPERSEDED_NOT_REQUIRED"}:
            return False, "P3b_PENDING"
        return True, "OK"
    if phase == "P5":
        if ps.get("P4") != "COMPLETE":
            return False, "P4_INCOMPLETE"
        done_ok, done_reason = check_p5_not_already_completed(state)
        if not done_ok:
            return False, done_reason
        fok, freason, _ = validate_freeze()
        if not fok:
            return False, freason
        return True, "OK"
    if phase == "P6":
        # Efficiency — requires P5; no LVIS
        if ps.get("P5") != "COMPLETE":
            return False, "P5_INCOMPLETE"  # allow_p6_without_p5=false
        return True, "OK"
    if phase == "P7":
        # LVIS frozen transfer — after P5 (+ P6 efficiency) and sealed FREEZE
        if ps.get("P5") != "COMPLETE":
            return False, "P5_INCOMPLETE"
        if ps.get("P4") != "COMPLETE":
            return False, "P4_INCOMPLETE"
        if ps.get("P6") != "COMPLETE":
            return False, "P6_INCOMPLETE"
        tok, treason = check_p7_transfer_integrity()
        if not tok:
            return False, treason
        return True, "OK"
    return False, "UNKNOWN_PHASE"


def evaluate_boundary(state: dict, next_p: str | None = None) -> dict[str, Any]:
    """Return decision dict; never auto-grants."""
    ok_h, n, bad = verify_hashes()
    if ok_h != n:
        audit("BOUNDARY_EVAL_FAIL", reason="TIER_A_HASH", bad=bad[:3])
        return {"pass": False, "outcome": "STOPPED_TIER_A_INTEGRITY", "reason": "TIER_A_HASH"}

    nxt = next_p or next_phase(state)
    if nxt is None:
        return {"pass": False, "outcome": "SESSION_COMPLETE", "reason": "GRAPH_DONE", "next": None}

    # P3b skip if gates failed
    if nxt == "P3b":
        g = state.get("g1_g4") or {}
        if g and not all(g.get(k) for k in ("G1", "G2", "G3", "G4")):
            return {
                "pass": False,
                "outcome": "P3B_NOT_REQUIRED",
                "reason": "GATES_FAILED",
                "next": "P4",
                "skip_p3b": True,
            }

    pok, preason = prereqs_ok(nxt, state)
    if not pok:
        audit("BOUNDARY_EVAL_FAIL", reason=preason, next=nxt)
        return {"pass": False, "outcome": "PAUSED_BLOCKED_PREREQ", "reason": preason, "next": nxt}

    rok, rreason = can_start_phase(state, nxt)
    if not rok:
        audit("BOUNDARY_EVAL_FAIL", reason=rreason, next=nxt)
        return {"pass": False, "outcome": "STOPPED_RUNTIME_EXHAUSTED", "reason": rreason, "next": nxt}

    aok, areason, _ = validate_authorized_for_entry(nxt)
    if not aok:
        audit("BOUNDARY_EVAL_FAIL", reason=areason, next=nxt)
        return {
            "pass": False,
            "outcome": "PAUSED_BLOCKED_MISSING_AUTH",
            "reason": areason,
            "next": nxt,
        }

    audit("BOUNDARY_EVAL_PASS", next=nxt)
    return {"pass": True, "outcome": "BOUNDARY_EVAL_PASS", "reason": "OK", "next": nxt}


def check_lvis_local_access(root: str | None) -> tuple[bool, str]:
    """Local root must exist with at least one readable non-empty file. Network alone insufficient."""
    if not root:
        return False, "NO_LVIS_ROOT"
    p = Path(root)
    if not p.is_dir():
        return False, "LVIS_ROOT_NOT_DIR"
    found = False
    try:
        for f in p.rglob("*"):
            if f.is_file() and f.stat().st_size > 0:
                with f.open("rb") as fh:
                    fh.read(1)
                found = True
                break
    except OSError as exc:
        return False, f"LVIS_READ_FAIL:{exc}"
    if not found:
        return False, "LVIS_NO_READABLE_FILES"
    return True, "OK"

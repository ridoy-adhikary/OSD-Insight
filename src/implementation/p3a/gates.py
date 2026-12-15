"""G1–G4 gate evaluation scaffolding (R2.2.1 / R1.6).

Full numeric gate evaluation is a P3a experiment step after provisional thr.
This module only defines the required interface and fail-closed defaults.
"""
from __future__ import annotations

from typing import Any


REQUIRED_GATES = ("G1", "G2", "G3", "G4")


def gates_all_pass(g1_g4: dict[str, bool] | None) -> bool:
    if not g1_g4:
        return False
    return all(g1_g4.get(k) is True for k in REQUIRED_GATES)


def empty_gate_results() -> dict[str, Any]:
    return {
        "G1": None,
        "G2": None,
        "G3": None,
        "G4": None,
        "all_pass": False,
        "status": "NOT_EVALUATED",
        "note": "Gate metrics require authorized P3a Stage-A experiment run",
    }


def p3b_required(g1_g4: dict[str, bool] | None) -> bool:
    """MLP allowed only if every gate is True (M3)."""
    return gates_all_pass(g1_g4)

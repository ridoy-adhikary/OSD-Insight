"""Phase-entry authorization flag and integrity guards (P5/P6/P7).

R2.2.1 mapping:
  P5 — final-test (FREEZE + allow_final_test_eval + oneshot)
  P6 — efficiency (requires P5; no LVIS)
  P7 — LVIS frozen transfer (requires P5+P6+FREEZE; LVIS auth + local root)
"""
from __future__ import annotations

from typing import Any

from .auth import load_auth
from .freeze import validate_freeze


def check_p5_auth_flags(rec: dict[str, Any] | None = None) -> tuple[bool, str]:
    """Require explicit allow_final_test_eval and oneshot_final_test booleans True."""
    try:
        auth = rec if rec is not None else load_auth("P5")
    except FileNotFoundError:
        return False, "NO_AUTH_FILE"
    if "allow_final_test_eval" not in auth:
        return False, "P5_ALLOW_FINAL_TEST_EVAL_MISSING"
    if auth.get("allow_final_test_eval") is not True:
        return False, "P5_ALLOW_FINAL_TEST_EVAL_NOT_TRUE"
    if "oneshot_final_test" not in auth:
        return False, "P5_ONESHOT_FLAG_MISSING"
    if auth.get("oneshot_final_test") is not True:
        return False, "P5_ONESHOT_FLAG_NOT_TRUE"
    root = auth.get("final_test_data_root")
    if root is None or str(root).strip() == "" or str(root).strip().lower() == "null":
        return False, "P5_FINAL_TEST_DATA_ROOT_MISSING"
    return True, "OK"


def check_p5_not_already_completed(state: dict[str, Any]) -> tuple[bool, str]:
    if state.get("final_test_completed") is True:
        return False, "FINAL_TEST_ALREADY_COMPLETED"
    ps = state.get("phase_status") or {}
    if ps.get("P5") == "COMPLETE":
        return False, "P5_ALREADY_COMPLETE"
    return True, "OK"


def check_p6_efficiency_auth_flags(rec: dict[str, Any] | None = None) -> tuple[bool, str]:
    """P6 must not be treated as LVIS. Optional: forbid allow_lvis_dataset_access=True on P6."""
    try:
        auth = rec if rec is not None else load_auth("P6")
    except FileNotFoundError:
        return False, "NO_AUTH_FILE"
    # Efficiency phase: LVIS access must not be required/enabled here.
    if auth.get("allow_lvis_dataset_access") is True:
        return False, "P6_MUST_NOT_ALLOW_LVIS"
    if "allow_p6_without_p5" in auth and auth.get("allow_p6_without_p5") is not False:
        return False, "P6_ALLOW_WITHOUT_P5_NOT_FALSE"
    return True, "OK"


def check_p7_lvis_auth_flags(rec: dict[str, Any] | None = None) -> tuple[bool, str]:
    """P7 LVIS grant must set allow_lvis_dataset_access is True (+ evidence flags)."""
    try:
        auth = rec if rec is not None else load_auth("P7")
    except FileNotFoundError:
        return False, "NO_AUTH_FILE"
    if "allow_lvis_dataset_access" not in auth:
        return False, "P7_ALLOW_LVIS_MISSING"
    val = auth.get("allow_lvis_dataset_access")
    if val is not True:
        if val is False:
            return False, "P7_ALLOW_LVIS_FALSE"
        if val is None:
            return False, "P7_ALLOW_LVIS_NULL"
        return False, "P7_ALLOW_LVIS_MALFORMED"
    if auth.get("require_lvis_access_evidence") is False:
        return False, "P7_LVIS_EVIDENCE_NOT_REQUIRED_FLAG"
    if auth.get("lvis_network_probe_sufficient") is True:
        return False, "P7_NETWORK_PROBE_NOT_SUFFICIENT_VIOLATION"
    return True, "OK"


def check_freeze_integrity() -> tuple[bool, str]:
    ok, reason, _ = validate_freeze()
    return ok, reason


def check_p7_transfer_integrity() -> tuple[bool, str]:
    """P7 prereq integrity: sealed FREEZE required (LVIS root checked at entry)."""
    fok, freason = check_freeze_integrity()
    if not fok:
        return False, freason if freason != "NO_FREEZE" else "P7_NO_FREEZE"
    return True, "OK"

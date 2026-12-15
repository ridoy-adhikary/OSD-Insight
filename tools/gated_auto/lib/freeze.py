"""FREEZE.json structural validation and digest seal checks (R2.2.1 / MODE B)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .canonical import canonical_dumps, digest_bytes
from .paths import PROJECT_ROOT

FREEZE_PATH = PROJECT_ROOT / "research_tier_b" / "FREEZE.json"
FREEZE_DIGEST_PATH = PROJECT_ROOT / "research_tier_b" / "FREEZE.sha256"

# Required top-level fields for a sealed Stage-B FREEZE (protocol R2.2.1).
REQUIRED_FIELDS = (
    "protocol",
    "freeze_version",
    "stage_b_thresholds",
    "epsilon",
    "m0",
    "ap_procedure_version",
    "stage_a_decisions",
    "rpc_keep_drop",
    "excluded_image_ids",
    "gate_outcomes",
    "code_hashes",
)

REQUIRED_STAGE_B_KEYS = ("tau_d", "tau_s", "tau_r")
REQUIRED_STAGE_A_KEYS = ("u_sem_choice", "rpc_decision", "delta", "latency_ms_per_image", "peak_vram_mb")


def freeze_payload_digest(obj: dict[str, Any]) -> str:
    """Digest of FREEZE content excluding optional volatile seal metadata."""
    payload = {k: v for k, v in obj.items() if k not in {"sealed_at", "seal_note"}}
    return digest_bytes(canonical_dumps(payload).encode("utf-8"))


def load_freeze(path: Path | None = None) -> dict[str, Any]:
    p = path or FREEZE_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def validate_freeze_structure(obj: Any) -> tuple[bool, str]:
    if not isinstance(obj, dict):
        return False, "FREEZE_NOT_OBJECT"
    for key in REQUIRED_FIELDS:
        if key not in obj:
            return False, f"FREEZE_MISSING_FIELD:{key}"
    if obj.get("protocol") != "R2.2.1":
        return False, "FREEZE_PROTOCOL_MISMATCH"
    thr = obj.get("stage_b_thresholds")
    if not isinstance(thr, dict):
        return False, "FREEZE_THRESHOLDS_NOT_OBJECT"
    for k in REQUIRED_STAGE_B_KEYS:
        if k not in thr:
            return False, f"FREEZE_MISSING_TAU:{k}"
        if not isinstance(thr[k], (int, float)):
            return False, f"FREEZE_TAU_NOT_NUMERIC:{k}"
    for name in ("epsilon", "m0"):
        if not isinstance(obj.get(name), (int, float)):
            return False, f"FREEZE_{name.upper()}_NOT_NUMERIC"
    if not isinstance(obj.get("ap_procedure_version"), str) or not obj["ap_procedure_version"]:
        return False, "FREEZE_AP_PROCEDURE_INVALID"
    sad = obj.get("stage_a_decisions")
    if not isinstance(sad, dict):
        return False, "FREEZE_STAGE_A_NOT_OBJECT"
    for k in REQUIRED_STAGE_A_KEYS:
        if k not in sad:
            return False, f"FREEZE_MISSING_STAGE_A:{k}"
    if obj.get("rpc_keep_drop") not in {"keep", "drop"} and not isinstance(obj.get("rpc_keep_drop"), dict):
        return False, "FREEZE_RPC_KEEP_DROP_INVALID"
    if not isinstance(obj.get("excluded_image_ids"), list):
        return False, "FREEZE_EXCLUDED_IDS_NOT_LIST"
    if not isinstance(obj.get("gate_outcomes"), dict):
        return False, "FREEZE_GATES_NOT_OBJECT"
    if not isinstance(obj.get("code_hashes"), dict) or not obj["code_hashes"]:
        return False, "FREEZE_CODE_HASHES_INVALID"
    if not isinstance(obj.get("freeze_version"), str) or not obj["freeze_version"]:
        return False, "FREEZE_VERSION_INVALID"
    return True, "OK"


def validate_freeze_digest(
    obj: dict[str, Any],
    digest_path: Path | None = None,
    *,
    expected_digest: str | None = None,
) -> tuple[bool, str, str]:
    """Compare FREEZE payload digest to sealed digest file or explicit expected digest."""
    got = freeze_payload_digest(obj)
    if expected_digest is not None:
        if not isinstance(expected_digest, str) or len(expected_digest) != 64:
            return False, "FREEZE_DIGEST_MALFORMED_EXPECTED", got
        if got != expected_digest.strip().lower():
            return False, "FREEZE_DIGEST_MISMATCH", got
        return True, "OK", got

    dpath = digest_path or FREEZE_DIGEST_PATH
    if not dpath.exists():
        return False, "FREEZE_DIGEST_FILE_MISSING", got
    sealed = dpath.read_text(encoding="utf-8").strip().split()[0].lower()
    if len(sealed) != 64 or any(c not in "0123456789abcdef" for c in sealed):
        return False, "FREEZE_DIGEST_FILE_MALFORMED", got
    if got != sealed:
        return False, "FREEZE_DIGEST_MISMATCH", got
    return True, "OK", got


def validate_freeze(
    freeze_path: Path | None = None,
    digest_path: Path | None = None,
    *,
    expected_digest: str | None = None,
) -> tuple[bool, str, dict[str, Any] | None]:
    """Full FREEZE check: exists, structure, digest vs approved seal."""
    fpath = freeze_path or FREEZE_PATH
    if not fpath.exists():
        return False, "NO_FREEZE", None
    try:
        obj = load_freeze(fpath)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"FREEZE_UNREADABLE:{exc}", None
    ok, reason = validate_freeze_structure(obj)
    if not ok:
        return False, reason, obj
    dok, dreason, _ = validate_freeze_digest(obj, digest_path, expected_digest=expected_digest)
    if not dok:
        return False, dreason, obj
    return True, "OK", obj


def make_valid_freeze_fixture(**overrides: Any) -> dict[str, Any]:
    """Test helper: minimal structurally valid FREEZE object."""
    base: dict[str, Any] = {
        "protocol": "R2.2.1",
        "freeze_version": "1.0",
        "stage_b_thresholds": {"tau_d": 0.5, "tau_s": 0.5, "tau_r": 0.5},
        "epsilon": 0.05,
        "m0": 0.0,
        "ap_procedure_version": "oi_v7_ap_v1",
        "stage_a_decisions": {
            "u_sem_choice": "energy",
            "rpc_decision": "keep",
            "delta": 0.01,
            "latency_ms_per_image": 1.0,
            "peak_vram_mb": 100.0,
        },
        "rpc_keep_drop": "keep",
        "excluded_image_ids": ["9be86e627afe9f7b", "a52964795b0e2475"],
        "gate_outcomes": {"G1": True, "G2": True, "G3": True, "G4": True},
        "code_hashes": {"controller": "abc"},
    }
    base.update(overrides)
    return base

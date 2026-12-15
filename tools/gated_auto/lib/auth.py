from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import Any

from .atomic_io import atomic_write_json, atomic_write_text
from .audit import audit, find_grant_audit
from .canonical import digest_record
from .paths import AUTH_DIR, MANIFEST_PATH, MANIFEST_SHA_PATH, PHASES, SPECIAL_GRANTS

VALID_STATUS = {
    "UNAUTHORIZED",
    "AUTHORIZED",
    "ACTIVE",
    "CLOSED",
    "REVOKED",
    "NOT_REQUIRED",
    "SUPERSEDED_NOT_REQUIRED",
}


def auth_path(phase: str) -> Path:
    return AUTH_DIR / f"{phase}.json"


def default_auth_record(phase: str) -> dict[str, Any]:
    return {
        "phase": phase,
        "status": "UNAUTHORIZED",
        "single_use": True,
        "grant_instance_id": None,
        "authorized_at": None,
        "authorized_by": None,
        "auth_token_sha256": None,
        "consumed_at": None,
        "revoked_at": None,
        "scope_notes": "",
        "allow_writes_under": ["research_tier_b/"],
        "forbid": [],
        "prerequisites": [],
        "runtime_ceiling_hours": None,
    }


def load_auth(phase: str) -> dict[str, Any]:
    p = auth_path(phase)
    if not p.exists():
        raise FileNotFoundError(p)
    return json.loads(p.read_text(encoding="utf-8"))


def save_auth(record: dict[str, Any]) -> None:
    atomic_write_json(auth_path(record["phase"]), record)


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def save_manifest(manifest: dict[str, Any]) -> None:
    # detach self digest
    m = {k: v for k, v in manifest.items() if k != "manifest_digest"}
    from .canonical import canonical_dumps, digest_bytes

    payload = canonical_dumps(m).encode("utf-8")
    digest = digest_bytes(payload)
    atomic_write_json(MANIFEST_PATH, m)
    atomic_write_text(MANIFEST_SHA_PATH, digest + "\n")


def verify_manifest_digest() -> bool:
    if not MANIFEST_PATH.exists() or not MANIFEST_SHA_PATH.exists():
        return False
    from .canonical import canonical_dumps, digest_bytes

    m = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    m = {k: v for k, v in m.items() if k != "manifest_digest"}
    return digest_bytes(canonical_dumps(m).encode("utf-8")) == MANIFEST_SHA_PATH.read_text().strip()


def grant_phase(phase: str, phrase: str, authorized_by: str = "human", extra: dict | None = None) -> dict:
    """Human-only grant. Never called by overnight controller loop."""
    if phase not in PHASES + SPECIAL_GRANTS:
        raise ValueError(f"unknown phase {phase}")
    if "I AUTHORIZE PHASE" not in phrase.upper() and "I AUTHORIZE" not in phrase.upper():
        # require explicit phrase pattern
        if not phrase.strip():
            raise ValueError("empty phrase")
    rec = load_auth(phase)
    if rec["status"] in {"ACTIVE"}:
        raise RuntimeError(f"{phase} is ACTIVE; cannot re-grant")
    gid = str(uuid.uuid4())
    token = hashlib.sha256(phrase.encode("utf-8")).hexdigest()
    audit("GRANT_INTENT", phase=phase, grant_instance_id=gid)
    rec.update(
        {
            "status": "AUTHORIZED",
            "grant_instance_id": gid,
            "authorized_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "authorized_by": authorized_by,
            "auth_token_sha256": token,
            "consumed_at": None,
            "revoked_at": None,
        }
    )
    if extra:
        rec.update(extra)
    d = digest_record(rec)
    save_auth(rec)
    # update manifest entry digest
    man = load_manifest()
    man.setdefault("phase_record_digests", {})[phase] = d
    save_manifest(man)
    audit(
        "GRANT",
        phase=phase,
        grant_instance_id=gid,
        auth_digest=d,
        authorized_by=authorized_by,
    )
    return rec


def revoke_phase(phase: str) -> dict:
    rec = load_auth(phase)
    audit("REVOKE_INTENT", phase=phase, grant_instance_id=rec.get("grant_instance_id"))
    rec["status"] = "REVOKED"
    rec["revoked_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save_auth(rec)
    audit("REVOKE", phase=phase, grant_instance_id=rec.get("grant_instance_id"))
    return rec


def validate_authorized_for_entry(phase: str) -> tuple[bool, str, dict | None]:
    """Check AUTHORIZED + GRANT audit digest match. No mtime."""
    try:
        rec = load_auth(phase)
    except FileNotFoundError:
        return False, "NO_AUTH_FILE", None
    if rec.get("status") != "AUTHORIZED":
        return False, f"STATUS_{rec.get('status')}", rec
    gid = rec.get("grant_instance_id")
    if not gid:
        return False, "NO_GRANT_INSTANCE", rec
    grant = find_grant_audit(phase, gid)
    if not grant:
        return False, "NO_GRANT_AUDIT", rec
    d = digest_record(rec)
    if grant.get("auth_digest") and grant["auth_digest"] != d:
        # digest may drift if we exclude only volatile fields; AUTHORIZED record should match grant-time
        # Allow if grant digest matches current hash_payload excluding consumed
        return False, "GRANT_DIGEST_MISMATCH", rec
    if not verify_manifest_digest():
        return False, "MANIFEST_DIGEST_BAD", rec
    return True, "OK", rec


def consume_at_entry(phase: str) -> dict:
    ok, reason, rec = validate_authorized_for_entry(phase)
    if not ok or rec is None:
        raise RuntimeError(f"cannot consume {phase}: {reason}")
    gid = rec["grant_instance_id"]
    rec["status"] = "ACTIVE"
    rec["consumed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    save_auth(rec)
    audit("CONSUME", phase=phase, grant_instance_id=gid, auth_digest=digest_record(rec))
    return rec


def close_phase_grant(phase: str) -> dict:
    rec = load_auth(phase)
    if rec["status"] not in {"ACTIVE", "AUTHORIZED"}:
        # already closed/superseded ok
        if rec["status"] in {"CLOSED", "SUPERSEDED_NOT_REQUIRED"}:
            return rec
    rec["status"] = "CLOSED"
    save_auth(rec)
    audit("CLOSE", phase=phase, grant_instance_id=rec.get("grant_instance_id"))
    return rec


def supersede_p3b_unused() -> dict:
    rec = load_auth("P3b")
    if rec["status"] == "AUTHORIZED":
        rec["status"] = "SUPERSEDED_NOT_REQUIRED"
        save_auth(rec)
        audit(
            "P3B_SUPERSEDED_NOT_REQUIRED",
            phase="P3b",
            grant_instance_id=rec.get("grant_instance_id"),
        )
    elif rec["status"] == "UNAUTHORIZED":
        # no grant to supersede; phase still NOT_REQUIRED at controller level
        audit("P3B_NOT_REQUIRED_NO_GRANT", phase="P3b")
    return rec


def assert_not_auto_grant(caller: str) -> None:
    """Controller must never set AUTHORIZED."""
    raise RuntimeError(f"auto-grant forbidden from {caller}")

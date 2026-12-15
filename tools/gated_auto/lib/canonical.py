from __future__ import annotations

import hashlib
import json
from typing import Any

HASH_EXCLUDE = {"consumed_at", "last_heartbeat"}


def canonical_dumps(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def hash_payload(record: dict) -> dict:
    return {k: v for k, v in record.items() if k not in HASH_EXCLUDE}


def digest_record(record: dict) -> str:
    return hashlib.sha256(canonical_dumps(hash_payload(record)).encode("utf-8")).hexdigest()


def digest_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest_file(path) -> str:
    return digest_bytes(path.read_bytes())

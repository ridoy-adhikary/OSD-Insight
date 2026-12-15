from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from .paths import AUDIT_PATH, NOTIFY_PATH


def _append(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    event = dict(event)
    event.setdefault("ts", time.strftime("%Y-%m-%dT%H:%M:%S"))
    line = json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()


def audit(event: str, **kwargs: Any) -> None:
    _append(AUDIT_PATH, {"event": event, **kwargs})


def notify(event: str, **kwargs: Any) -> None:
    _append(NOTIFY_PATH, {"event": event, **kwargs})
    audit("NOTIFY", notify_event=event, **kwargs)


def read_audit_events(event: str | None = None) -> list[dict]:
    if not AUDIT_PATH.exists():
        return []
    out = []
    for line in AUDIT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        if event is None or obj.get("event") == event:
            out.append(obj)
    return out


def find_grant_audit(phase: str, grant_instance_id: str) -> dict | None:
    for e in reversed(read_audit_events("GRANT")):
        if e.get("phase") == phase and e.get("grant_instance_id") == grant_instance_id:
            return e
    return None

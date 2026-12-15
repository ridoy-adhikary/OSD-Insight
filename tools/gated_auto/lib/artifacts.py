"""P6 (and related) artifact manifest integrity checks for P7 entry."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .paths import PROJECT_ROOT, REPORTS_DIR

P6_ARTIFACT_MANIFEST_PATH = REPORTS_DIR / "P6_ARTIFACT_MANIFEST.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_p6_artifact_manifest(path: Path | None = None) -> dict[str, Any]:
    p = path or P6_ARTIFACT_MANIFEST_PATH
    return json.loads(p.read_text(encoding="utf-8"))


def validate_p6_artifact_manifest(
    manifest_path: Path | None = None,
    *,
    project_root: Path | None = None,
) -> tuple[bool, str, list[dict]]:
    """
    Verify recorded P6 artifact hashes.
    Manifest schema:
      {
        "phase": "P6",
        "artifacts": [
          {"path": "research_tier_b/...", "sha256": "...", "required": true}
        ]
      }
    Paths are relative to project root unless absolute.
    """
    mpath = manifest_path or P6_ARTIFACT_MANIFEST_PATH
    root = project_root or PROJECT_ROOT
    if not mpath.exists():
        return False, "P6_ARTIFACT_MANIFEST_MISSING", []
    try:
        man = load_p6_artifact_manifest(mpath)
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"P6_ARTIFACT_MANIFEST_UNREADABLE:{exc}", []
    if not isinstance(man, dict):
        return False, "P6_ARTIFACT_MANIFEST_NOT_OBJECT", []
    if man.get("phase") != "P6":
        return False, "P6_ARTIFACT_MANIFEST_PHASE_MISMATCH", []
    arts = man.get("artifacts")
    if not isinstance(arts, list) or not arts:
        return False, "P6_ARTIFACT_MANIFEST_EMPTY", []

    problems: list[dict] = []
    for i, item in enumerate(arts):
        if not isinstance(item, dict):
            problems.append({"index": i, "reason": "ENTRY_NOT_OBJECT"})
            continue
        rel = item.get("path")
        expect = item.get("sha256")
        required = item.get("required", True)
        if not isinstance(rel, str) or not rel:
            problems.append({"index": i, "reason": "PATH_MISSING"})
            continue
        if not isinstance(expect, str) or len(expect) != 64:
            problems.append({"index": i, "path": rel, "reason": "SHA256_MALFORMED"})
            continue
        if required is not True and required is not False:
            problems.append({"index": i, "path": rel, "reason": "REQUIRED_FLAG_MALFORMED"})
            continue
        ap = Path(rel)
        if not ap.is_absolute():
            ap = root / rel
        if not ap.exists():
            if required:
                problems.append({"index": i, "path": rel, "reason": "MISSING"})
            continue
        if not ap.is_file():
            problems.append({"index": i, "path": rel, "reason": "NOT_FILE"})
            continue
        if ap.stat().st_size == 0 and required:
            problems.append({"index": i, "path": rel, "reason": "EMPTY"})
            continue
        got = _sha256_file(ap)
        if got != expect.lower():
            problems.append({"index": i, "path": rel, "reason": "HASH_MISMATCH", "got": got})

    if problems:
        return False, "P6_ARTIFACT_INTEGRITY_FAIL", problems
    return True, "OK", []

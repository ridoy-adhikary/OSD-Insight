from __future__ import annotations

import csv
import hashlib
import os
import stat
from pathlib import Path

from .audit import audit
from .paths import PROJECT_ROOT, TIER_A_CSV


def load_protected_paths() -> list[tuple[Path, str, int]]:
    rows = []
    with TIER_A_CSV.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = PROJECT_ROOT / r["path"]
            rows.append((p, r["sha256"], int(r["size_bytes"])))
    return rows


def verify_hashes() -> tuple[int, int, list[dict]]:
    bad = []
    rows = load_protected_paths()
    ok = 0
    for p, expect, size in rows:
        if not p.exists():
            bad.append({"path": str(p), "reason": "missing"})
            continue
        if p.stat().st_size != size:
            bad.append({"path": str(p), "reason": "size"})
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != expect:
            bad.append({"path": str(p), "reason": "sha256"})
            continue
        ok += 1
    return ok, len(rows), bad


def is_protected_path(target: Path) -> bool:
    try:
        real = target.resolve()
    except OSError:
        real = target
    for p, _, _ in load_protected_paths():
        try:
            if real == p.resolve():
                return True
        except OSError:
            if real == p:
                return True
    return False


def assert_writable_allowed(target: Path) -> None:
    if is_protected_path(target):
        audit("TIER_A_PATH_BLOCK", path=str(target))
        raise PermissionError(f"Tier A protected path blocked: {target}")


def apply_os_readonly() -> tuple[bool, list[str]]:
    """chmod a-w on all 87 paths. Returns (ok, errors). Never modifies content."""
    errors = []
    rows = load_protected_paths()
    for p, _, _ in rows:
        if not p.exists():
            errors.append(f"missing:{p}")
            continue
        try:
            mode = p.stat().st_mode
            # clear write bits for u/g/o
            new_mode = mode & ~stat.S_IWUSR & ~stat.S_IWGRP & ~stat.S_IWOTH
            os.chmod(p, new_mode)
            # verify not writable by owner write bit
            if p.stat().st_mode & stat.S_IWUSR:
                errors.append(f"still_writable:{p}")
        except OSError as exc:
            errors.append(f"chmod_fail:{p}:{exc}")
    ok = len(errors) == 0
    if ok:
        audit("TIER_A_OS_PROTECT_OK", n=len(rows))
    else:
        audit("TIER_A_OS_PROTECT_FAILED", errors=errors[:20], n_errors=len(errors))
    return ok, errors


def verify_os_readonly() -> tuple[int, int, list[str]]:
    bad = []
    rows = load_protected_paths()
    ok = 0
    for p, _, _ in rows:
        if not p.exists():
            bad.append(f"missing:{p}")
            continue
        if p.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH):
            bad.append(f"writable:{p}")
            continue
        ok += 1
    return ok, len(rows), bad

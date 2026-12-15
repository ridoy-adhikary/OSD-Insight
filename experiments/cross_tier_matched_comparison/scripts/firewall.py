"""Writes only under cross_tier_matched_comparison (+ optional report sync paths)."""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
ALLOWED_WRITE_ROOTS = (
    PROJECT_ROOT / "experiments" / "cross_tier_matched_comparison",
    PROJECT_ROOT / "comparative_evaluation",
    PROJECT_ROOT / "project_records",
)

PROTECTED_PREFIXES = (
    PROJECT_ROOT / "experiments" / "FREEZE.json",
    PROJECT_ROOT / "experiments" / "phases" / "p5",
    PROJECT_ROOT / "experiments" / "phases" / "p7",
    PROJECT_ROOT / "experiments" / "ab_compare_oi_common",
    PROJECT_ROOT / "results" / "oi",
    PROJECT_ROOT / "checkpoints",
    PROJECT_ROOT / "experiments" / "oi" / "audit_corrections" / "results",
)


def assert_writable(path: Path) -> Path:
    p = path.resolve()
    for bad in PROTECTED_PREFIXES:
        if bad.is_file() and p == bad.resolve():
            raise PermissionError(f"protected file: {p}")
        if bad.is_dir():
            try:
                p.relative_to(bad.resolve())
                raise PermissionError(f"protected path: {p}")
            except ValueError:
                pass
    ok = False
    for root in ALLOWED_WRITE_ROOTS:
        try:
            p.relative_to(root.resolve())
            ok = True
            break
        except ValueError:
            continue
    if not ok:
        raise PermissionError(f"write outside allowlist: {p}")
    return p
"""Split / class-role helpers for Tier B (R2.2.1)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

IMPL_ROOT = Path(__file__).resolve().parents[1]
CLASSES_YAML = IMPL_ROOT / "config" / "classes_tier_b.yaml"
CONSTANTS_YAML = IMPL_ROOT / "config" / "protocol_constants.yaml"

UNK_DEV_EXCLUDED_DEFAULT = ("9be86e627afe9f7b", "a52964795b0e2475")


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def load_class_roles(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CLASSES_YAML)


def load_protocol_constants(path: Path | None = None) -> dict[str, Any]:
    return load_yaml(path or CONSTANTS_YAML)


def unk_dev_excluded_ids(constants: dict[str, Any] | None = None) -> set[str]:
    c = constants or load_protocol_constants()
    ids = c.get("unk_dev_excluded_image_ids") or list(UNK_DEV_EXCLUDED_DEFAULT)
    return {str(x).lower() for x in ids}


def filter_unk_dev_image_ids(image_ids: list[str], constants: dict[str, Any] | None = None) -> list[str]:
    """Exclude the two locked ImageIDs from unk-dev (they remain available for unk-val)."""
    ban = unk_dev_excluded_ids(constants)
    return [i for i in image_ids if str(i).lower() not in ban]


def assert_roles_disjoint(roles: dict[str, Any] | None = None) -> None:
    r = roles or load_class_roles()
    buckets = {
        "known": set(r["known"]),
        "unknown_dev": set(r["unknown_dev"]),
        "unknown_val": set(r["unknown_val"]),
        "unknown_final_test": set(r["unknown_final_test"]),
        "tier_a_unknown_excluded": set(r.get("tier_a_unknown_excluded") or []),
    }
    names = list(buckets.keys())
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            inter = buckets[a] & buckets[b]
            if inter:
                raise ValueError(f"class-role overlap {a}∩{b}={sorted(inter)}")

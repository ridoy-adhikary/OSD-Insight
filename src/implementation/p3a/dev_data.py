"""Unk-dev development-data accessors for P3a (validation split only).

Never loads unk-final-test test-split ImageIDs for thr/signal work.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from implementation.data.splits import (
    filter_unk_dev_image_ids,
    load_class_roles,
    load_protocol_constants,
    unk_dev_excluded_ids,
)
from implementation.eval.firewall import FINAL_TEST_CLASSES, assert_no_final_test_class_names

PROJECT_ROOT = Path(__file__).resolve().parents[3]
P1_ROOT = PROJECT_ROOT / "src" / "datasets" / "open_images_v7_p1"
VAL_ANN = P1_ROOT / "annotations" / "validation_tier_b_unk_bbox.csv"
VAL_IMG_DIR = P1_ROOT / "images" / "validation"


@dataclass(frozen=True)
class BoxAnn:
    image_id: str
    display_name: str
    xmin: float
    xmax: float
    ymin: float
    ymax: float
    is_occluded: int


def _xyxy_abs(ann: BoxAnn, w: int, h: int) -> tuple[float, float, float, float]:
    return ann.xmin * w, ann.ymin * h, ann.xmax * w, ann.ymax * h


def load_validation_bbox_rows(path: Path | None = None) -> list[dict]:
    p = path or VAL_ANN
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def unk_dev_class_names() -> list[str]:
    return list(load_class_roles()["unknown_dev"])


def iter_unk_dev_annotations(
    *,
    ann_path: Path | None = None,
    exclude_final_test_labels: bool = True,
) -> Iterator[BoxAnn]:
    """Yield bbox rows whose DisplayName is in unknown_dev (not unk-val / final-test)."""
    dev = set(unk_dev_class_names())
    final = {c.lower() for c in FINAL_TEST_CLASSES}
    for row in load_validation_bbox_rows(ann_path):
        name = row["DisplayName"]
        if exclude_final_test_labels and name.lower() in final:
            continue
        if name not in dev:
            continue
        yield BoxAnn(
            image_id=row["ImageID"],
            display_name=name,
            xmin=float(row["XMin"]),
            xmax=float(row["XMax"]),
            ymin=float(row["YMin"]),
            ymax=float(row["YMax"]),
            is_occluded=int(row.get("IsOccluded") or 0),
        )


def unk_dev_image_ids(*, ann_path: Path | None = None) -> list[str]:
    """Unique unk-dev ImageIDs on validation, after R2.2.1 exclusions."""
    ids = sorted({a.image_id for a in iter_unk_dev_annotations(ann_path=ann_path)})
    return filter_unk_dev_image_ids(ids)


def resolve_val_image(image_id: str) -> Path:
    p = VAL_IMG_DIR / f"{image_id}.jpg"
    if not p.exists():
        raise FileNotFoundError(p)
    return p


def assert_dev_pool_safe(image_ids: list[str] | None = None) -> dict:
    """Sanity: exclusions applied; no final-test class names in unk-dev role list."""
    roles = load_class_roles()
    assert_no_final_test_class_names(roles["unknown_dev"], context="unknown_dev role")
    # unk-dev roles must not intersect final-test roles
    inter = set(roles["unknown_dev"]) & set(roles["unknown_final_test"])
    if inter:
        raise RuntimeError(f"unk-dev intersects final-test classes: {sorted(inter)}")
    ids = image_ids if image_ids is not None else unk_dev_image_ids()
    ban = unk_dev_excluded_ids()
    leaked = [i for i in ids if i.lower() in ban]
    if leaked:
        raise RuntimeError(f"excluded ImageIDs still in unk-dev pool: {leaked}")
    consts = load_protocol_constants()
    return {
        "n_unk_dev_images": len(ids),
        "excluded": sorted(ban),
        "det_thr": consts["det_thr"],
        "cutout_frac": consts["cutout_frac"],
        "sample_ids": ids[:5],
    }

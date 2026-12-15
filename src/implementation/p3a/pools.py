"""Unk-dev / unk-val / known-val pool accessors for P3a (validation split only).

Never loads unk-final-test ImageIDs or final-test class annotations for thr work.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from implementation.data.splits import filter_unk_dev_image_ids, load_class_roles
from implementation.eval.firewall import FINAL_TEST_CLASSES, assert_no_final_test_class_names
from implementation.p3a.dev_data import (
    VAL_ANN,
    VAL_IMG_DIR,
    BoxAnn,
    load_validation_bbox_rows,
    resolve_val_image,
    unk_dev_image_ids,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ImagePool:
    name: str
    image_ids: list[str]
    anns_by_id: dict[str, list[BoxAnn]]


def _rows_for_classes(class_names: list[str], *, ann_path: Path | None = None) -> Iterator[BoxAnn]:
    wanted = set(class_names)
    final = {c.lower() for c in FINAL_TEST_CLASSES}
    for row in load_validation_bbox_rows(ann_path):
        name = row["DisplayName"]
        if name.lower() in final:
            continue
        if name not in wanted:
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


def build_unk_pool(role: str) -> ImagePool:
    """role: 'unknown_dev' | 'unknown_val'."""
    roles = load_class_roles()
    names = list(roles[role])
    assert_no_final_test_class_names(names, context=f"pools.{role}")
    anns_by_id: dict[str, list[BoxAnn]] = defaultdict(list)
    for ann in _rows_for_classes(names):
        anns_by_id[ann.image_id].append(ann)
    ids = sorted(anns_by_id.keys())
    if role == "unknown_dev":
        ids = filter_unk_dev_image_ids(ids)
        anns_by_id = {i: anns_by_id[i] for i in ids}
    # Verify images exist under P1 validation tree
    missing = [i for i in ids if not (VAL_IMG_DIR / f"{i}.jpg").exists()]
    if missing:
        raise FileNotFoundError(f"{role}: missing images (sample): {missing[:5]}")
    return ImagePool(name=role, image_ids=ids, anns_by_id=anns_by_id)


def unk_val_image_ids() -> list[str]:
    return build_unk_pool("unknown_val").image_ids


def gt_xyxy_for_image(anns: list[BoxAnn], w: int, h: int):
    import torch

    if not anns:
        return torch.zeros((0, 4), dtype=torch.float32)
    return torch.tensor(
        [[a.xmin * w, a.ymin * h, a.xmax * w, a.ymax * h] for a in anns],
        dtype=torch.float32,
    )


__all__ = [
    "ImagePool",
    "PROJECT_ROOT",
    "VAL_ANN",
    "VAL_IMG_DIR",
    "build_unk_pool",
    "gt_xyxy_for_image",
    "resolve_val_image",
    "unk_dev_image_ids",
    "unk_val_image_ids",
]

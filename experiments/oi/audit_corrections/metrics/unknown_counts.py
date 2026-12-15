"""Corrected unknown / A-OSE counting with explicit denominators."""

from __future__ import annotations

from typing import Dict

import torch

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.known_metrics import box_iou  # noqa: E402


def osod_unknown_counts(
    pred_boxes: torch.Tensor,
    det_scores: torch.Tensor,
    pred_labels: torch.Tensor,
    known_conf: torch.Tensor,
    unk_gt_boxes: torch.Tensor,
    *,
    det_thr: float = 0.3,
    known_thr: float = 0.5,
    iou_thr: float = 0.5,
) -> Dict[str, float]:
    """Count localization / A-OSE with explicit raw fields.

    known_conf < known_thr → treat prediction as unknown (label 0), not A-OSE.
    Localization uses detector boxes (det_thr), independent of known_thr.
    """
    if unk_gt_boxes.numel() == 0:
        return {
            "unk_gt": 0,
            "unk_localized": 0,
            "a_ose_raw": 0,
            "missed_unknown": 0,
            "false_known_assignments": 0,
            "recall": 0.0,
            "a_ose_per_gt": 0.0,
        }

    keep = det_scores >= det_thr
    boxes = pred_boxes[keep]
    labels = pred_labels[keep].clone()
    conf = known_conf[keep]
    if conf.numel():
        labels[conf < known_thr] = 0

    localized = 0
    a_ose = 0
    unk_gt = int(unk_gt_boxes.shape[0])
    for g in range(unk_gt):
        if boxes.numel() == 0:
            break
        ious = box_iou(unk_gt_boxes[g : g + 1], boxes)[0]
        j = int(torch.argmax(ious))
        if float(ious[j]) >= iou_thr:
            localized += 1
            if int(labels[j]) > 0:
                a_ose += 1

    missed = unk_gt - localized
    return {
        "unk_gt": unk_gt,
        "unk_localized": localized,
        "a_ose_raw": a_ose,
        "missed_unknown": missed,
        "false_known_assignments": a_ose,
        "recall": localized / max(unk_gt, 1),
        "a_ose_per_gt": a_ose / max(unk_gt, 1),
    }


def merge_counts(dst: Dict[str, float], src: Dict[str, float]) -> None:
    for k in ("unk_gt", "unk_localized", "a_ose_raw", "missed_unknown", "false_known_assignments"):
        dst[k] = int(dst.get(k, 0)) + int(src.get(k, 0))


def finalize_counts(m: Dict[str, float]) -> Dict[str, float]:
    gt = max(1, int(m.get("unk_gt", 0)))
    m["recall"] = float(m.get("unk_localized", 0)) / gt
    m["a_ose_per_gt"] = float(m.get("a_ose_raw", 0)) / gt
    # if unk_gt was 0, keep zeros
    if int(m.get("unk_gt", 0)) == 0:
        m["recall"] = 0.0
        m["a_ose_per_gt"] = 0.0
    return m

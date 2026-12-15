"""Unknown localization / A-OSE style counts."""

from __future__ import annotations

from typing import Dict, Optional

import torch

from .known_metrics import box_iou


def unknown_localization_counts(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    pred_labels: torch.Tensor,
    unk_gt_boxes: torch.Tensor,
    *,
    iou_thr: float = 0.5,
    score_thr: float = 0.3,
) -> Dict[str, float]:
    """Count how often any prediction covers an unknown GT (recall proxy) and A-OSE.

    A-OSE approx: known-class predictions that match an unknown GT box.
    """
    keep = pred_scores >= score_thr
    pred_boxes = pred_boxes[keep]
    pred_labels = pred_labels[keep]
    pred_scores = pred_scores[keep]

    localized = 0
    a_ose = 0
    if unk_gt_boxes.numel() == 0:
        return {"unk_localized": 0, "unk_gt": 0, "a_ose": 0}

    for g in range(unk_gt_boxes.shape[0]):
        if pred_boxes.numel() == 0:
            break
        ious = box_iou(unk_gt_boxes[g : g + 1], pred_boxes)[0]
        j = int(torch.argmax(ious))
        if float(ious[j]) >= iou_thr:
            localized += 1
            # any non-background known label is A-OSE-like
            if int(pred_labels[j]) > 0:
                a_ose += 1
    return {
        "unk_localized": localized,
        "unk_gt": int(unk_gt_boxes.shape[0]),
        "a_ose": a_ose,
    }


def calibrated_osod_counts(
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
    """OSOD counts with calibration: keep boxes by detector score; relabel by known_conf.

    If known_conf < known_thr, the detection is treated as **unknown** (not A-OSE).
    Localization uses any kept detector box (so recall is not zeroed by a low calibrator).
    """
    keep = det_scores >= det_thr
    pred_boxes = pred_boxes[keep]
    pred_labels = pred_labels[keep].clone()
    known_conf = known_conf[keep]
    if known_conf.numel():
        pred_labels[known_conf < known_thr] = 0
    return unknown_localization_counts(
        pred_boxes,
        torch.ones(pred_boxes.shape[0]) if pred_boxes.numel() else torch.zeros(0),
        pred_labels,
        unk_gt_boxes,
        iou_thr=iou_thr,
        score_thr=0.0,
    )

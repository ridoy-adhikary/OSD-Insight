"""Simple known-class detection metrics (IoU matching)."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]))
    return torchvision_box_iou(a, b)


def torchvision_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    return inter / union.clamp(min=1e-6)


def match_predictions(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    pred_labels: torch.Tensor,
    gt_boxes: torch.Tensor,
    gt_labels: torch.Tensor,
    iou_thr: float = 0.5,
) -> Dict[str, float]:
    """Return TP/FP/FN counts at score-agnostic greedy match (for audit)."""
    tp = fp = 0
    matched = set()
    order = torch.argsort(pred_scores, descending=True)
    for i in order.tolist():
        if gt_boxes.numel() == 0:
            fp += 1
            continue
        ious = box_iou(pred_boxes[i : i + 1], gt_boxes)[0]
        j = int(torch.argmax(ious))
        if float(ious[j]) >= iou_thr and j not in matched and int(pred_labels[i]) == int(gt_labels[j]):
            tp += 1
            matched.add(j)
        else:
            fp += 1
    fn = gt_boxes.shape[0] - len(matched)
    return {"tp": tp, "fp": fp, "fn": fn}

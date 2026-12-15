"""Metric helpers for Tier B (definitions only in P2 — no thr sweeps)."""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import torch


DET_THR_DEFAULT = 0.3
AP_EPSILON_DEFAULT = 0.05


def filter_by_det_thr(
    boxes: torch.Tensor,
    scores: torch.Tensor,
    labels: torch.Tensor,
    *,
    det_thr: float = DET_THR_DEFAULT,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    keep = scores >= float(det_thr)
    return boxes[keep], scores[keep], labels[keep]


def ap_feasible(map50: float, m0: float, eps: float = AP_EPSILON_DEFAULT) -> bool:
    """Feasible iff mAP50 >= m0 - eps (absolute on 0–1 scale)."""
    return float(map50) >= float(m0) - float(eps)


def nanmean(values: Sequence[float]) -> float:
    vals = [float(v) for v in values if v == v]  # filter NaN
    if not vals:
        return float("nan")
    return sum(vals) / len(vals)


def voc_ap_at_iou(
    pred_boxes: torch.Tensor,
    pred_scores: torch.Tensor,
    gt_boxes: torch.Tensor,
    *,
    iou_thr: float = 0.5,
) -> float:
    """
    Single-class VOC-style AP at IoU threshold.
    pred_boxes/scores for one class; gt_boxes for that class.
    """
    from .matching import box_iou

    if gt_boxes.numel() == 0:
        return float("nan")
    if pred_boxes.numel() == 0:
        return 0.0
    order = torch.argsort(pred_scores, descending=True)
    boxes = pred_boxes[order]
    tp = torch.zeros(boxes.shape[0])
    fp = torch.zeros(boxes.shape[0])
    matched = set()
    ious = box_iou(boxes, gt_boxes)
    for i in range(boxes.shape[0]):
        j = int(torch.argmax(ious[i]))
        if float(ious[i, j]) >= iou_thr and j not in matched:
            tp[i] = 1
            matched.add(j)
        else:
            fp[i] = 1
    tp_c = torch.cumsum(tp, dim=0)
    fp_c = torch.cumsum(fp, dim=0)
    recalls = tp_c / float(gt_boxes.shape[0])
    precisions = tp_c / (tp_c + fp_c).clamp(min=1e-9)
    # VOC 11-point-ish integral via envelope
    mrec = torch.cat([torch.tensor([0.0]), recalls, torch.tensor([1.0])])
    mpre = torch.cat([torch.tensor([0.0]), precisions, torch.tensor([0.0])])
    for i in range(mpre.numel() - 1, 0, -1):
        mpre[i - 1] = torch.maximum(mpre[i - 1], mpre[i])
    idx = (mrec[1:] != mrec[:-1]).nonzero(as_tuple=False).squeeze(-1)
    ap = float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())
    return ap


def known_map50_from_kept(
    kept_boxes: torch.Tensor,
    kept_scores: torch.Tensor,
    kept_labels: torch.Tensor,
    gt_boxes_by_class: Dict[int, torch.Tensor],
    *,
    class_ids: Iterable[int],
    iou_thr: float = 0.5,
) -> float:
    """mAP50 over known classes using detector scores of kept (non-rejected) boxes."""
    aps: List[float] = []
    for k in class_ids:
        gt = gt_boxes_by_class.get(int(k), kept_boxes.new_zeros((0, 4)))
        mask = kept_labels == int(k)
        aps.append(
            voc_ap_at_iou(
                kept_boxes[mask],
                kept_scores[mask],
                gt,
                iou_thr=iou_thr,
            )
        )
    return nanmean(aps)

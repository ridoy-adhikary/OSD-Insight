"""VOC-style AP helpers for known / unknown detection."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from .known_metrics import box_iou


def _ap_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def average_precision(
    pred_boxes: List[torch.Tensor],
    pred_scores: List[torch.Tensor],
    gt_boxes: List[torch.Tensor],
    *,
    iou_thr: float = 0.5,
) -> float:
    """Single-class AP over a list of images (class-agnostic boxes)."""
    scores_all: List[float] = []
    matched_flags: List[int] = []
    npos = 0
    for pb, ps, gb in zip(pred_boxes, pred_scores, gt_boxes):
        npos += int(gb.shape[0])
        if pb.numel() == 0:
            continue
        order = torch.argsort(ps, descending=True)
        pb, ps = pb[order], ps[order]
        used = set()
        for i in range(pb.shape[0]):
            scores_all.append(float(ps[i]))
            if gb.numel() == 0:
                matched_flags.append(0)
                continue
            ious = box_iou(pb[i : i + 1], gb)[0]
            j = int(torch.argmax(ious))
            if float(ious[j]) >= iou_thr and j not in used:
                matched_flags.append(1)
                used.add(j)
            else:
                matched_flags.append(0)
    if npos == 0:
        return float("nan")
    if not scores_all:
        return 0.0
    order = np.argsort(-np.asarray(scores_all))
    tp = np.asarray(matched_flags, dtype=np.float64)[order]
    fp = 1.0 - tp
    tp_c = np.cumsum(tp)
    fp_c = np.cumsum(fp)
    recalls = tp_c / npos
    precisions = tp_c / np.maximum(tp_c + fp_c, 1e-9)
    return _ap_from_pr(recalls, precisions)


def known_map50(
    per_class: Dict[int, Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]],
    iou_thr: float = 0.5,
) -> Dict[str, float]:
    aps = {}
    for cid, (pbs, pss, gbs) in per_class.items():
        aps[str(cid)] = average_precision(pbs, pss, gbs, iou_thr=iou_thr)
    vals = [v for v in aps.values() if v == v]
    return {"per_class_ap50": aps, "mAP50": float(np.mean(vals)) if vals else float("nan")}

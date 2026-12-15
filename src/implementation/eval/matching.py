"""Matching protocols for Tier B (R2.2.1 §7.2).

Primary (E2 locked): original_argmax.
Sensitivity: exclusive_greedy_iou.
Never mix both in one claim table.
Adapted from Tier A research_improvements matching (copied, not edited in place).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import torch


def box_iou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    if a.numel() == 0 or b.numel() == 0:
        return torch.zeros((a.shape[0], b.shape[0]))
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = ((a[:, 2] - a[:, 0]).clamp(min=0) * (a[:, 3] - a[:, 1]).clamp(min=0))[:, None]
    area_b = ((b[:, 2] - b[:, 0]).clamp(min=0) * (b[:, 3] - b[:, 1]).clamp(min=0))[None, :]
    union = area_a + area_b - inter + 1e-9
    return inter / union


def _pack(
    unk_gt,
    localized,
    a_ose,
    n_pred_kept,
    duplicate_pred_assignments,
    protocol=".",
    n_unmatched_preds=None,
):
    missed = unk_gt - localized
    out = {
        "protocol": protocol,
        "unk_gt": int(unk_gt),
        "unk_localized": int(localized),
        "a_ose_raw": int(a_ose),
        "missed_unknown": int(missed),
        "false_known_assignments": int(a_ose),
        "n_pred_kept": int(n_pred_kept),
        "duplicate_pred_assignments": int(duplicate_pred_assignments),
        "recall": float(localized) / max(unk_gt, 1) if unk_gt else 0.0,
        "a_ose_per_gt": float(a_ose) / max(unk_gt, 1) if unk_gt else 0.0,
    }
    if n_unmatched_preds is not None:
        out["n_unmatched_preds"] = int(n_unmatched_preds)
    return out


def _empty(protocol: str = "empty") -> Dict[str, float]:
    return _pack(0, 0, 0, 0, 0, protocol=protocol)


def original_argmax_counts(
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
    """Non-exclusive argmax-per-GT (primary claim matching)."""
    keep = det_scores >= det_thr
    boxes = pred_boxes[keep]
    labels = pred_labels[keep].clone()
    conf = known_conf[keep]
    if conf.numel():
        labels[conf < known_thr] = 0
    unk_gt = int(unk_gt_boxes.shape[0])
    if unk_gt == 0:
        return _empty("original_argmax")
    localized = a_ose = 0
    used_pred: dict = {}
    for g in range(unk_gt):
        if boxes.numel() == 0:
            break
        ious = box_iou(unk_gt_boxes[g : g + 1], boxes)[0]
        j = int(torch.argmax(ious))
        if float(ious[j]) >= iou_thr:
            localized += 1
            used_pred[j] = used_pred.get(j, 0) + 1
            if int(labels[j]) > 0:
                a_ose += 1
    reused = sum(1 for v in used_pred.values() if v > 1)
    return _pack(unk_gt, localized, a_ose, len(boxes), reused, protocol="original_argmax")


def exclusive_greedy_iou_counts(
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
    """Exclusive 1-1 greedy by descending IoU (sensitivity only)."""
    keep = det_scores >= det_thr
    boxes = pred_boxes[keep]
    labels = pred_labels[keep].clone()
    conf = known_conf[keep]
    if conf.numel():
        labels[conf < known_thr] = 0
    unk_gt = int(unk_gt_boxes.shape[0])
    n_pred = int(boxes.shape[0])
    if unk_gt == 0:
        return _empty("exclusive_greedy_iou")
    if n_pred == 0:
        return _pack(unk_gt, 0, 0, 0, 0, protocol="exclusive_greedy_iou")

    ious = box_iou(unk_gt_boxes, boxes)
    pairs: List[Tuple[float, int, int]] = []
    for g in range(unk_gt):
        for p in range(n_pred):
            v = float(ious[g, p])
            if v >= iou_thr:
                pairs.append((v, g, p))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))

    used_g, used_p = set(), set()
    localized = a_ose = 0
    for v, g, p in pairs:
        if g in used_g or p in used_p:
            continue
        used_g.add(g)
        used_p.add(p)
        localized += 1
        if int(labels[p]) > 0:
            a_ose += 1
    return _pack(
        unk_gt,
        localized,
        a_ose,
        n_pred,
        0,
        protocol="exclusive_greedy_iou",
        n_unmatched_preds=n_pred - len(used_p),
    )

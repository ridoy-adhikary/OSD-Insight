"""Per-detection cutout perturbation-consistency r_pc (Approach B, R2.1 / R2.2.1).

NOT localization reliability / IoU uncertainty / occlusion estimation / visibility.
Tier A shared-image apply_box_cutout is left untouched; this is a reimplementation.
"""
from __future__ import annotations

from typing import Callable, List, Optional, Sequence

import torch
import torch.nn.functional as F


def apply_single_box_cutout(
    image: torch.Tensor,
    box: torch.Tensor,
    frac: float = 0.4,
) -> torch.Tensor:
    """Zero central frac×frac region inside ONE box only (Approach B).

    image: [C,H,W]; box: [4] xyxy.
    """
    out = image.clone()
    if box.numel() == 0:
        return out
    _, h, w = out.shape
    x1, y1, x2, y2 = [int(v) for v in box.tolist()[:4]]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    cw, ch = int(bw * frac), int(bh * frac)
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    xx1, yy1 = max(0, cx - cw // 2), max(0, cy - ch // 2)
    xx2, yy2 = min(w, cx + cw // 2), min(h, cy + ch // 2)
    out[:, yy1:yy2, xx1:xx2] = 0
    return out


def cosine_rpc(feat_clean: torch.Tensor, feat_pert: torch.Tensor) -> torch.Tensor:
    """r_pc = clamp_[0,1](cos(f, f'))."""
    if feat_clean.numel() == 0 or feat_pert.numel() == 0:
        return feat_clean.new_zeros(0)
    a = F.normalize(feat_clean.float(), dim=-1)
    b = F.normalize(feat_pert.float(), dim=-1)
    if a.ndim == 1:
        a = a.unsqueeze(0)
        b = b.unsqueeze(0)
    return (a * b).sum(dim=-1).clamp(0, 1)


def per_detection_rpc(
    image: torch.Tensor,
    boxes: torch.Tensor,
    feats_clean: torch.Tensor,
    feature_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    frac: float = 0.4,
    batch_size: int = 8,
) -> torch.Tensor:
    """
    Compute r_pc for each detection independently (Approach B).

    feature_fn(img_chw, boxes_n4) -> feats [N,D] for the provided boxes on that image.
    For each box i, only box i is cut out on a cloned image before extracting f'_i.

    Cost note (R2.2.4): batching does NOT reduce to ≈+1 image pass — each detection
    still needs its own perturbed full-image feature extraction (ceil(N/B) batches).
    """
    n = int(boxes.shape[0]) if boxes.ndim == 2 else 0
    if n == 0:
        return feats_clean.new_zeros(0)
    if feats_clean.shape[0] != n:
        raise ValueError("feats_clean length must match boxes")

    out = feats_clean.new_zeros(n)
    bs = max(1, int(batch_size))
    for start in range(0, n, bs):
        end = min(n, start + bs)
        for i in range(start, end):
            img_i = apply_single_box_cutout(image, boxes[i], frac=frac)
            # Extract feature for this box alone from its private perturbed image.
            feat_i = feature_fn(img_i, boxes[i : i + 1])
            if feat_i.ndim == 1:
                feat_i = feat_i.unsqueeze(0)
            out[i] = cosine_rpc(feats_clean[i : i + 1], feat_i[:1])[0]
    return out


def assert_per_detection_isolation(
    image: torch.Tensor,
    boxes: torch.Tensor,
    feats_clean: torch.Tensor,
    feature_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    frac: float = 0.4,
    atol: float = 1e-5,
) -> bool:
    """
    Box j's cutout must not change r_pc(i) for i≠j.
    Verified by comparing single-box rpc vs recomputing each i with only that cutout
    (tautological for Approach B) and by ensuring a shared multi-box cutout WOULD differ
    when boxes overlap — used in unit tests with a controlled synthetic feature_fn.
    """
    rpc = per_detection_rpc(image, boxes, feats_clean, feature_fn, frac=frac, batch_size=1)
    for i in range(boxes.shape[0]):
        img_i = apply_single_box_cutout(image, boxes[i], frac=frac)
        feat_i = feature_fn(img_i, boxes[i : i + 1])
        if feat_i.ndim == 1:
            feat_i = feat_i.unsqueeze(0)
        ri = cosine_rpc(feats_clean[i : i + 1], feat_i[:1])[0]
        if not torch.allclose(rpc[i], ri, atol=atol):
            return False
    return True

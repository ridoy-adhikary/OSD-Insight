"""Visual reliability branch (E3): scale, occlusion, consistency."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def box_scale_feature(boxes: torch.Tensor, image_hw: tuple[int, int]) -> torch.Tensor:
    """Normalized sqrt(area) in [0,1]. boxes xyxy, image_hw=(H,W)."""
    if boxes.numel() == 0:
        return torch.zeros(0)
    h, w = image_hw
    area = ((boxes[:, 2] - boxes[:, 0]).clamp(min=0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=0))
    diag = float((h * h + w * w) ** 0.5) + 1e-6
    return (area.sqrt() / diag).clamp(0, 1)


def occlusion_visibility(
    is_occluded: Optional[torch.Tensor] = None,
    *,
    n: Optional[int] = None,
) -> torch.Tensor:
    """Visibility in [0,1]. is_occluded: 1=occluded → visibility 0.4, else 1.0."""
    if is_occluded is None:
        if n is None:
            return torch.zeros(0)
        return torch.ones(n)
    vis = torch.ones(is_occluded.shape[0], dtype=torch.float32, device=is_occluded.device)
    vis = torch.where(is_occluded.bool(), torch.full_like(vis, 0.4), vis)
    return vis


def synthetic_cutout_consistency(
    feat_clean: torch.Tensor,
    feat_occluded: torch.Tensor,
) -> torch.Tensor:
    """Cosine similarity between clean and cutout ROI features → consistency."""
    if feat_clean.numel() == 0 or feat_occluded.numel() == 0:
        return torch.zeros(0)
    a = F.normalize(feat_clean, dim=-1)
    b = F.normalize(feat_occluded, dim=-1)
    return (a * b).sum(dim=-1).clamp(0, 1)


def score_consistency(scores_a: torch.Tensor, scores_b: torch.Tensor) -> torch.Tensor:
    n = min(scores_a.numel(), scores_b.numel())
    if n == 0:
        return torch.zeros(0)
    return 1.0 - (scores_a[:n] - scores_b[:n]).abs().clamp(0, 1)


def reliability_score(
    scale: torch.Tensor,
    visibility: Optional[torch.Tensor] = None,
    consistency: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if scale.numel() == 0:
        return scale
    acc = scale.clone().float()
    n = 1
    if visibility is not None and visibility.numel():
        acc = acc + visibility.to(scale.device).float()[: scale.numel()]
        n += 1
    if consistency is not None and consistency.numel():
        acc = acc + consistency.to(scale.device).float()[: scale.numel()]
        n += 1
    return (acc / n).clamp(0, 1)


def apply_box_cutout(image: torch.Tensor, boxes: torch.Tensor, frac: float = 0.4) -> torch.Tensor:
    """Zero out a central frac×frac region inside each box (synthetic occlusion)."""
    if boxes.numel() == 0:
        return image
    out = image.clone()
    _, h, w = out.shape
    for box in boxes:
        x1, y1, x2, y2 = [int(v) for v in box.tolist()]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        cw, ch = int(bw * frac), int(bh * frac)
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        xx1, yy1 = max(0, cx - cw // 2), max(0, cy - ch // 2)
        xx2, yy2 = min(w, cx + cw // 2), min(h, cy + ch // 2)
        out[:, yy1:yy2, xx1:xx2] = 0
    return out


def build_reliability_branch(*args, **kwargs):
    return {
        "box_scale_feature": box_scale_feature,
        "occlusion_visibility": occlusion_visibility,
        "synthetic_cutout_consistency": synthetic_cutout_consistency,
        "reliability_score": reliability_score,
        "apply_box_cutout": apply_box_cutout,
    }

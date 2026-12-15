"""Scale + consistency reliability (NO occlusion claim).

Original locked inference used occlusion_visibility(n=...) → all ones, so
'occlusion' never entered the score. This module makes that honest:

  reliability_sc = mean(scale, cutout_consistency)

Do not call this occlusion-aware.
"""

from __future__ import annotations

import torch

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from models.reliability_branch import (  # noqa: E402
    apply_box_cutout,
    box_scale_feature,
    synthetic_cutout_consistency,
)


def reliability_scale_consistency(
    scale: torch.Tensor,
    consistency: torch.Tensor,
) -> torch.Tensor:
    if scale.numel() == 0:
        return scale
    cons = consistency.to(scale.device).float()[: scale.numel()]
    return ((scale.float() + cons) / 2.0).clamp(0, 1)


def reliability_legacy_with_constant_vis(
    scale: torch.Tensor,
    consistency: torch.Tensor,
) -> torch.Tensor:
    """Reproduce locked behavior: vis≡1 averaged with scale and consistency."""
    if scale.numel() == 0:
        return scale
    cons = consistency.to(scale.device).float()[: scale.numel()]
    vis = torch.ones_like(scale)
    return ((scale.float() + vis + cons) / 3.0).clamp(0, 1)


def cutout_consistency_for_boxes(model, img: torch.Tensor, boxes: torch.Tensor, feats_clean: torch.Tensor):
    from models.roi_features import extract_box_features

    if boxes.numel() == 0:
        return torch.zeros(0, device=img.device)
    img_cut = apply_box_cutout(img.cpu(), boxes.cpu()).to(img.device)
    feats_cut = extract_box_features(model, [img_cut], [boxes])[0]
    return synthetic_cutout_consistency(feats_clean, feats_cut)


def scale_for_boxes(boxes: torch.Tensor, hw: tuple[int, int], device) -> torch.Tensor:
    return box_scale_feature(boxes.cpu(), hw).to(device)

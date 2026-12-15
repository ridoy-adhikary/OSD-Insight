"""Extract ROI box-head features from torchvision Faster R-CNN."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


def _resize_boxes(boxes_list, original_sizes, new_sizes):
    out = []
    for boxes, (h, w), (nh, nw) in zip(boxes_list, original_sizes, new_sizes):
        if boxes.numel() == 0:
            out.append(boxes)
            continue
        ratios = [float(nw) / float(w), float(nh) / float(h)]
        scaled = boxes.clone()
        scaled[:, [0, 2]] *= ratios[0]
        scaled[:, [1, 3]] *= ratios[1]
        out.append(scaled)
    return out


@torch.no_grad()
def extract_box_features(
    model: nn.Module,
    images: List[torch.Tensor],
    boxes_list: List[torch.Tensor],
) -> List[torch.Tensor]:
    """Return per-image [N_i, D] features after box_head for given xyxy boxes."""
    device = images[0].device
    original_image_sizes = [tuple(img.shape[-2:]) for img in images]
    images_t, _ = model.transform(images, None)
    features = model.backbone(images_t.tensors)
    if isinstance(features, torch.Tensor):
        features = {"0": features}
    proposals = _resize_boxes(
        [b.to(device) for b in boxes_list],
        original_image_sizes,
        images_t.image_sizes,
    )
    if sum(p.shape[0] for p in proposals) == 0:
        # box_head out dim is typically 1024 for ResNet50 FPN
        return [torch.zeros(0, 1024, device=device) for _ in images]
    box_features = model.roi_heads.box_roi_pool(features, proposals, images_t.image_sizes)
    box_features = model.roi_heads.box_head(box_features)
    lengths = [p.shape[0] for p in proposals]
    return list(box_features.split(lengths, dim=0))

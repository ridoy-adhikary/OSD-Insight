"""Closed-set Faster R-CNN ResNet-50-FPN baseline (torchvision)."""

from __future__ import annotations

from typing import Optional

import torch
import torchvision
from torchvision.models.detection import FasterRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


def build_faster_rcnn(num_classes: int, pretrained: bool = True) -> torch.nn.Module:
    """Build Faster R-CNN with ResNet-50-FPN.

    num_classes includes the background class (COCO-style):
      e.g. 20 known categories -> num_classes=21
    """
    if num_classes < 2:
        raise ValueError("num_classes must be >= 2 (background + at least one class)")

    if pretrained:
        weights = FasterRCNN_ResNet50_FPN_Weights.DEFAULT
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=weights)
    else:
        # Explicitly disable backbone hub download (needed when DNS/offline).
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(
            weights=None,
            weights_backbone=None,
        )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    return model


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

"""Read-only loaders for frozen Tier A E1 detector + ROI prototypes (no training)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
E1_CKPT = PROJECT_ROOT / "checkpoints" / "e1_baseline.pt"
PROTO_ROI = PROJECT_ROOT / "experiments" / "oi" / "e2_semantic" / "known_prototypes_roi.pt"
PROTO_FALLBACK = PROJECT_ROOT / "experiments" / "oi" / "e2_semantic" / "known_prototypes.pt"

# Ensure project root importable for models.*
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_e1_detector(device: torch.device, *, num_classes: int = 21) -> torch.nn.Module:
    from models.detector import build_faster_rcnn

    model = build_faster_rcnn(num_classes=num_classes, pretrained=False)
    blob = torch.load(E1_CKPT, map_location=device)
    state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def load_prototype_matrix(device: torch.device | None = None) -> torch.Tensor:
    """Return [K, D] prototype matrix (ROI preferred)."""
    path = PROTO_ROI if PROTO_ROI.exists() else PROTO_FALLBACK
    blob = torch.load(path, map_location="cpu")
    if isinstance(blob, dict) and "prototypes" in blob:
        proto_dict = blob["prototypes"]
        mats = [torch.as_tensor(v).float().reshape(-1) for v in proto_dict.values()]
        mat = torch.stack(mats, dim=0)
    elif isinstance(blob, dict) and "matrix" in blob:
        mat = torch.as_tensor(blob["matrix"]).float()
    else:
        mat = torch.as_tensor(blob).float()
    if device is not None:
        mat = mat.to(device)
    return mat


def extract_roi_features(model: torch.nn.Module, images: list[torch.Tensor], boxes_list: list[torch.Tensor]):
    from models.roi_features import extract_box_features

    return extract_box_features(model, images, boxes_list)


@torch.no_grad()
def detect(
    model: torch.nn.Module,
    image_chw: torch.Tensor,
    *,
    score_thresh: float = 0.3,
) -> dict[str, Any]:
    """Run E1 detector; return boxes/scores/labels filtered by score_thresh."""
    device = next(model.parameters()).device
    out = model([image_chw.to(device)])[0]
    scores = out["scores"]
    keep = scores >= float(score_thresh)
    return {
        "boxes": out["boxes"][keep].detach(),
        "scores": scores[keep].detach(),
        "labels": out["labels"][keep].detach(),
    }

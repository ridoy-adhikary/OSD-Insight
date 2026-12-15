"""Per-detection known-confidence scores for correction eval (read-only checkpoints)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import torch

import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evaluation.fix_e5 import e5_known_conf  # noqa: E402
from models.calibration_head import CalibrationHead, naive_fuse  # noqa: E402
from models.roi_features import extract_box_features  # noqa: E402
from models.semantic_branch import semantic_compatibility  # noqa: E402

from audit_corrections.scoring.reliability_sc import (  # noqa: E402
    cutout_consistency_for_boxes,
    reliability_legacy_with_constant_vis,
    reliability_scale_consistency,
    scale_for_boxes,
)


@torch.no_grad()
def score_image(
    model,
    img: torch.Tensor,
    prototypes: Dict[str, torch.Tensor],
    head: Optional[CalibrationHead] = None,
) -> Tuple[dict, Dict[str, torch.Tensor]]:
    """Return detector out + method known-confidence tensors.

    Methods:
      e1         — detector score
      e2         — semantic prototype max cosine
      e4_legacy  — naive fuse with locked-style rel (vis≡1)
      e4_sc      — naive fuse with scale+consistency only (no occlusion claim)
      e5_legacy  — locked E5 formula + locked head, legacy rel features
    """
    out = model([img])[0]
    boxes, scores = out["boxes"], out["scores"]
    empty = {
        "e1": torch.zeros(0),
        "e2": torch.zeros(0),
        "e4_legacy": torch.zeros(0),
        "e4_sc": torch.zeros(0),
        "e5_legacy": torch.zeros(0),
        "sem": torch.zeros(0),
        "rel_legacy": torch.zeros(0),
        "rel_sc": torch.zeros(0),
    }
    if boxes.numel() == 0:
        return out, empty

    feats = extract_box_features(model, [img], [boxes])[0]
    sem = semantic_compatibility(feats, prototypes)
    _, h, w = img.shape
    scale = scale_for_boxes(boxes, (h, w), img.device)
    cons = cutout_consistency_for_boxes(model, img, boxes, feats).to(img.device)
    rel_legacy = reliability_legacy_with_constant_vis(scale, cons)
    rel_sc = reliability_scale_consistency(scale, cons)

    e1 = scores
    e2 = sem
    e4_legacy = naive_fuse(sem, rel_legacy, scores)
    e4_sc = naive_fuse(sem, rel_sc, scores)
    e5_legacy = e5_known_conf(sem, rel_legacy, scores, head)

    return out, {
        "e1": e1,
        "e2": e2,
        "e4_legacy": e4_legacy,
        "e4_sc": e4_sc,
        "e5_legacy": e5_legacy,
        "sem": sem,
        "rel_legacy": rel_legacy,
        "rel_sc": rel_sc,
    }


def load_calibration_head(path: Path, device: torch.device) -> CalibrationHead:
    blob = torch.load(path, map_location=device)
    head = CalibrationHead(hidden=64).to(device)
    head.load_state_dict(blob["state_dict"])
    head.eval()
    return head

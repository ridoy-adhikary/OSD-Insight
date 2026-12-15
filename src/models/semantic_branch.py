"""Semantic compatibility branch (E2)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
DEFAULT_PROTO = PROJECT_ROOT / "experiments" / "oi" / "e2_semantic" / "known_prototypes.pt"


def load_prototypes(path: Path | None = None) -> Dict[str, torch.Tensor]:
    blob = torch.load(path or DEFAULT_PROTO, map_location="cpu")
    return {k: torch.tensor(v) for k, v in blob["prototypes"].items()}


def semantic_compatibility(roi_feat: torch.Tensor, prototypes: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Max cosine similarity to known prototypes. roi_feat: [N, D]."""
    if roi_feat.numel() == 0:
        return torch.zeros(0)
    mats = torch.stack([F.normalize(p, dim=0) for p in prototypes.values()], dim=0)  # [K, D]
    x = F.normalize(roi_feat, dim=-1)
    return (x @ mats.T).max(dim=-1).values


def unknownness_from_semantic(compat: torch.Tensor) -> torch.Tensor:
    """Low compatibility → higher unknownness."""
    return 1.0 - compat.clamp(0, 1)


def build_semantic_branch(*args, **kwargs):
    return {"load_prototypes": load_prototypes, "score": semantic_compatibility}

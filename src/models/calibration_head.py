"""Condition-aware calibration head (E5) + naive fusion (E4)."""

from __future__ import annotations

import torch
import torch.nn as nn


class CalibrationHead(nn.Module):
    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def naive_fuse(semantic: torch.Tensor, reliability: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """E4: weighted product / average without learned condition structure."""
    return (0.34 * semantic + 0.33 * reliability + 0.33 * score).clamp(0, 1)


def build_calibration_head(hidden: int = 32) -> CalibrationHead:
    return CalibrationHead(hidden=hidden)

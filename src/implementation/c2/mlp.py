"""C2-MLP stub — executable only if G1–G4 all pass (M3). Not trained in P2."""
from __future__ import annotations

from typing import Iterable

import torch
import torch.nn as nn


class C2MLP(nn.Module):
    """Logistic on [d, u_sem, r_pc]. Threshold selection is a later-phase concern."""

    def __init__(self):
        super().__init__()
        self.net = nn.Linear(3, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def assert_mlp_gates_allow(gates: dict[str, bool]) -> None:
    required = ("G1", "G2", "G3", "G4")
    if not all(gates.get(k) is True for k in required):
        raise RuntimeError("C2-MLP forbidden unless G1–G4 all PASS")


def mlp_reject_mask(
    d: torch.Tensor,
    u_sem: torch.Tensor,
    r_pc: torch.Tensor,
    model: C2MLP,
    *,
    tau: float,
    gates: dict[str, bool],
) -> torch.Tensor:
    assert_mlp_gates_allow(gates)
    x = torch.stack([d.float(), u_sem.float(), r_pc.float()], dim=-1)
    with torch.no_grad():
        score = torch.sigmoid(model(x))
    return score < float(tau)

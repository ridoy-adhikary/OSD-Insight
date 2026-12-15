"""C2 / baseline reject rules (R2.2.1 §4.3).

Reject known label (relabel → unknown) under C2 iff:
  (d < τ_d) OR (u_sem < τ_s AND r_pc < τ_r)
"""
from __future__ import annotations

from typing import Optional

import torch


def e1_reject_mask(d: torch.Tensor, tau: float) -> torch.Tensor:
    """E1: reject (as unknown) if d < tau."""
    if d.numel() == 0:
        return d.new_zeros(0, dtype=torch.bool)
    return d < float(tau)


def energy_reject_mask(energy: torch.Tensor, tau_e: float) -> torch.Tensor:
    """Energy: known if E < tau_E → reject if E >= tau_E."""
    if energy.numel() == 0:
        return energy.new_zeros(0, dtype=torch.bool)
    return energy >= float(tau_e)


def c2_reject_mask(
    d: torch.Tensor,
    u_sem: torch.Tensor,
    r_pc: torch.Tensor,
    *,
    tau_d: float,
    tau_s: float,
    tau_r: float,
    use_rpc: bool = True,
) -> torch.Tensor:
    """
    Primary C2 rule. If use_rpc=False (ablation \\r), second clause uses only u_sem < tau_s.
    """
    n = d.numel()
    if n == 0:
        return d.new_zeros(0, dtype=torch.bool)
    if u_sem.numel() != n or r_pc.numel() != n:
        raise ValueError("d, u_sem, r_pc length mismatch")
    low_d = d < float(tau_d)
    if use_rpc:
        low_sem_rpc = (u_sem < float(tau_s)) & (r_pc < float(tau_r))
    else:
        low_sem_rpc = u_sem < float(tau_s)
    return low_d | low_sem_rpc


def c1_fixed_fuse_reject(
    d: torch.Tensor,
    u_sem: torch.Tensor,
    r_pc: Optional[torch.Tensor] = None,
    *,
    w_d: float = 0.5,
    w_s: float = 0.5,
    w_r: float = 0.0,
    tau: float = 0.5,
) -> torch.Tensor:
    """
    Weak fixed-weight fuse baseline (expect E4-like failure). Higher score = keep-known.
    Reject if fused < tau.
    """
    n = d.numel()
    if n == 0:
        return d.new_zeros(0, dtype=torch.bool)
    score = w_d * d.float() + w_s * u_sem.float()
    if r_pc is not None and w_r != 0.0:
        if r_pc.numel() != n:
            raise ValueError("r_pc length mismatch")
        score = score + w_r * r_pc.float()
    # renormalize weights for interpretability when w_r used
    wsum = float(w_d + w_s + (w_r if r_pc is not None else 0.0))
    if wsum > 0:
        score = score / wsum
    return score < float(tau)


def apply_reject_to_labels(
    labels: torch.Tensor,
    reject: torch.Tensor,
    *,
    unknown_label: int = 0,
) -> torch.Tensor:
    """Copy labels; set rejected detections to unknown_label (default 0 = background/unk)."""
    out = labels.clone()
    if reject.numel() == 0:
        return out
    out[reject] = int(unknown_label)
    return out

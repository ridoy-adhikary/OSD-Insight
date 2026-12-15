"""Score signals for Tier B C2 (R2.2.1 §4.2).

Directions (higher = more keep-as-known) for d, u_sem, r_pc.
Energy uses separate convention: known if E < tau_E.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def detector_score(scores: torch.Tensor) -> torch.Tensor:
    """d — detector confidence (↑ known-conf)."""
    if scores.numel() == 0:
        return scores.reshape(0)
    return scores.float().clamp(0, 1)


def prototype_cosine_scores(features: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """
    features: [N, D], prototypes: [K, D] → [N, K] cosine similarities.
    """
    if features.numel() == 0:
        return features.new_zeros((0, prototypes.shape[0]))
    f = F.normalize(features.float(), dim=-1)
    p = F.normalize(prototypes.float(), dim=-1)
    return f @ p.t()


def semantic_margin(proto_scores: torch.Tensor) -> torch.Tensor:
    """u_sem default (M1): top-2 prototype margin s_(1) - s_(2). ↑ more decisive."""
    if proto_scores.numel() == 0:
        return proto_scores.new_zeros(0)
    if proto_scores.shape[-1] < 2:
        # single prototype → margin vs 0
        return proto_scores.squeeze(-1).clamp(0, 1)
    top2 = torch.topk(proto_scores, k=2, dim=-1).values
    return (top2[:, 0] - top2[:, 1]).clamp(0, 1)


def semantic_entropy_known_conf(proto_scores: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """u_H = 1 - normalized entropy of softmax(s/T). ↑ more keep-as-known."""
    if proto_scores.numel() == 0:
        return proto_scores.new_zeros(0)
    t = max(float(temperature), 1e-6)
    log_pi = F.log_softmax(proto_scores.float() / t, dim=-1)
    pi = log_pi.exp()
    h = -(pi * log_pi).sum(dim=-1)
    # max entropy for K-way = log(K)
    k = proto_scores.shape[-1]
    h_max = float(torch.log(torch.tensor(float(k)))) if k > 1 else 1.0
    h_norm = (h / max(h_max, 1e-6)).clamp(0, 1)
    return (1.0 - h_norm).clamp(0, 1)


def energy_score(logits: torch.Tensor) -> torch.Tensor:
    """
    E = -logsumexp(z_{1:}) over known-class logits (exclude background index 0 if present).
    Lower E ⇒ more known-like (Energy baseline: known if E < tau_E).
    """
    if logits.numel() == 0:
        return logits.reshape(0)
    if logits.shape[-1] <= 1:
        return -logits.squeeze(-1)
    return -torch.logsumexp(logits[:, 1:].float(), dim=-1)


def select_u_sem(proto_scores: torch.Tensor, mode: str = "margin", temperature: float = 1.0) -> torch.Tensor:
    """Select semantic known-conf. Default margin; entropy available for unk-dev comparison (P3a)."""
    if mode == "margin":
        return semantic_margin(proto_scores)
    if mode in {"entropy", "u_H", "u_h"}:
        return semantic_entropy_known_conf(proto_scores, temperature=temperature)
    raise ValueError(f"unknown u_sem mode: {mode}")

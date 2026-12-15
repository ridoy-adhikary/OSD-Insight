"""C2 signals, per-detection r_pc, and decision rules (R2.2.1)."""

from .decision import c1_fixed_fuse_reject, c2_reject_mask, e1_reject_mask, energy_reject_mask
from .signals import detector_score, energy_score, semantic_entropy_known_conf, semantic_margin

__all__ = [
    "detector_score",
    "semantic_margin",
    "semantic_entropy_known_conf",
    "energy_score",
    "c2_reject_mask",
    "e1_reject_mask",
    "energy_reject_mask",
    "c1_fixed_fuse_reject",
]

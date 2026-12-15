"""AUROC / FPR95 / OSCR-proxy helpers with documented semantics."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """labels: 1=known-match, 0=unknown-match. Higher score = more known."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    correct = 0.0
    for p in pos:
        correct += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(correct / (len(pos) * len(neg)))


def fpr95(scores: np.ndarray, labels: np.ndarray) -> float:
    """FPR at ~95% TPR for known-as-positive (higher score = known)."""
    pos = np.sort(scores[labels == 1])
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = pos[max(0, int(math.floor(0.05 * len(pos))))]
    return float(np.mean(neg >= thr))


def oscr_proxy(scores: np.ndarray, labels: np.ndarray, correct_cls: np.ndarray) -> float:
    """Simplified CCR–FPR area (proxy — not standard OSCR)."""
    order = np.argsort(-scores)
    scores, labels, correct_cls = scores[order], labels[order], correct_cls[order]
    n_unk = max(1, int(np.sum(labels == 0)))
    n_kn = max(1, int(np.sum(labels == 1)))
    fp = 0
    cc = 0
    prev_fpr = 0.0
    area = 0.0
    for s, y, c in zip(scores, labels, correct_cls):
        if y == 0:
            fp += 1
        else:
            cc += int(c)
        fpr = fp / n_unk
        ccr = cc / n_kn
        area += (fpr - prev_fpr) * ccr
        prev_fpr = fpr
    return float(area)


def summarize_ranking(scores, labels, correct_cls) -> Dict[str, float]:
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    correct_cls = np.asarray(correct_cls, dtype=np.int64)
    return {
        "AUROC": auroc(scores, labels),
        "FPR95": fpr95(scores, labels),
        "OSCR_proxy": oscr_proxy(scores, labels, correct_cls),
        "n_rank_samples": int(len(scores)),
        "n_pos_known": int(np.sum(labels == 1)),
        "n_neg_unknown": int(np.sum(labels == 0)),
    }

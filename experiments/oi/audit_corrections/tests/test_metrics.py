#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Unit tests for corrected A-OSE / ranking metrics."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from audit_corrections.metrics.ranking import auroc, fpr95, oscr_proxy
from audit_corrections.metrics.unknown_counts import osod_unknown_counts


def test_aose_equals_recall_when_all_known_labels():
    # one unk GT, one overlapping known-labeled pred
    pred_boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    det = torch.tensor([0.9])
    labels = torch.tensor([3])
    conf = torch.tensor([0.9])
    gt = torch.tensor([[1.0, 1.0, 9.0, 9.0]])
    u = osod_unknown_counts(pred_boxes, det, labels, conf, gt, det_thr=0.3, known_thr=0.5)
    assert u["unk_localized"] == 1
    assert u["a_ose_raw"] == 1
    assert abs(u["recall"] - u["a_ose_per_gt"]) < 1e-9


def test_low_known_conf_removes_aose_keeps_localization():
    pred_boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    det = torch.tensor([0.9])
    labels = torch.tensor([3])
    conf = torch.tensor([0.2])  # below known_thr
    gt = torch.tensor([[1.0, 1.0, 9.0, 9.0]])
    u = osod_unknown_counts(pred_boxes, det, labels, conf, gt, det_thr=0.3, known_thr=0.5)
    assert u["unk_localized"] == 1
    assert u["a_ose_raw"] == 0
    assert u["missed_unknown"] == 0


def test_missed_when_no_overlap():
    pred_boxes = torch.tensor([[100.0, 100.0, 110.0, 110.0]])
    det = torch.tensor([0.9])
    labels = torch.tensor([1])
    conf = torch.tensor([0.9])
    gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    u = osod_unknown_counts(pred_boxes, det, labels, conf, gt, det_thr=0.3, known_thr=0.5)
    assert u["unk_localized"] == 0
    assert u["missed_unknown"] == 1
    assert u["a_ose_raw"] == 0


def test_auroc_perfect():
    scores = np.array([0.9, 0.8, 0.1, 0.2])
    labels = np.array([1, 1, 0, 0])
    assert auroc(scores, labels) == 1.0


def test_fpr95_and_oscr_smoke():
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.1])
    labels = np.array([1, 1, 1, 0, 0])
    correct = np.array([1, 1, 0, 0, 0])
    f = fpr95(scores, labels)
    o = oscr_proxy(scores, labels, correct)
    assert 0.0 <= f <= 1.0
    assert o == o  # not NaN


def main():
    test_aose_equals_recall_when_all_known_labels()
    test_low_known_conf_removes_aose_keeps_localization()
    test_missed_when_no_overlap()
    test_auroc_perfect()
    test_fpr95_and_oscr_smoke()
    print("OK: all metric unit tests passed")


if __name__ == "__main__":
    main()

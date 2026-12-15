#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Corrected energy baseline on the SAME unk-val / unk-test pools as E1–E5.

Why original N4 had 14 unk_gt:
  It iterated OpenImagesDetection('val') (known-class images) and only counted
  unknown_val boxes that co-occurred on those images — not the dedicated
  unk-val/unk-test image pools (236 / 379 GT).

Protocol:
  - Tune energy thr on unk-val only (median of matched known vs unk energies on
    known-val images that contain unk_val, plus dedicated unk-val detections).
  - Evaluate once on unk-test with same matching as correction metrics.
"""

from __future__ import annotations

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from audit_corrections.eval.common import (
    AC,
    ROOT,
    collate,
    gt_boxes_px,
    list_unk_ids,
    load_rgb,
    meta_block,
    setup,
    unk_index_for,
    write_json,
)
from audit_corrections.metrics.unknown_counts import (
    finalize_counts,
    merge_counts,
    osod_unknown_counts,
)
from datasets.oi_detection import OpenImagesDetection
from evaluation.known_metrics import box_iou
from models.roi_features import extract_box_features


@torch.no_grad()
def energies_for_image(model, img, boxes):
    if boxes.numel() == 0:
        return torch.zeros(0)
    feats = extract_box_features(model, [img], [boxes])[0]
    logits = model.roi_heads.box_predictor.cls_score(feats)
    # higher energy = more uncertain
    return -torch.logsumexp(logits[:, 1:], dim=-1)


def collect_thr_stats(model, device, oi_cfg, det_thr):
    """Collect known/unk energies for threshold on validation only."""
    ds = OpenImagesDetection("val")
    unk_index = unk_index_for("validation", oi_cfg["unknown_val"])
    e_known, e_unk = [], []
    for i, (images, targets) in enumerate(DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)):
        if i >= 400:
            break
        img = images[0].to(device)
        tgt = targets[0]
        out = model([img])[0]
        keep = out["scores"] >= det_thr
        boxes = out["boxes"][keep]
        if boxes.numel() == 0:
            continue
        eng = energies_for_image(model, img, boxes).cpu()
        known_gt = tgt["boxes"].cpu()
        _, h, w = img.shape
        ub = torch.zeros(0, 4)
        oi_id = tgt.get("oi_id", "")
        if oi_id in unk_index:
            ub = gt_boxes_px(unk_index[oi_id], h, w)
        for j in range(boxes.shape[0]):
            e = float(eng[j])
            if known_gt.numel() and float(box_iou(boxes[j : j + 1].cpu(), known_gt).max()) >= 0.5:
                e_known.append(e)
            if ub.numel() and float(box_iou(boxes[j : j + 1].cpu(), ub).max()) >= 0.5:
                e_unk.append(e)

    # also sample dedicated unk-val detections matched to unk GT
    ids = list_unk_ids("validation", oi_cfg["unknown_val"])
    index = unk_index_for("validation", oi_cfg["unknown_val"])
    for oi_id in ids:
        img = load_rgb("validation", oi_id, device)
        out = model([img])[0]
        keep = out["scores"] >= det_thr
        boxes = out["boxes"][keep]
        if boxes.numel() == 0:
            continue
        eng = energies_for_image(model, img, boxes).cpu()
        _, h, w = img.shape
        ub = gt_boxes_px(index[oi_id], h, w)
        for j in range(boxes.shape[0]):
            if ub.numel() and float(box_iou(boxes[j : j + 1].cpu(), ub).max()) >= 0.5:
                e_unk.append(float(eng[j]))

    if e_known and e_unk:
        thr = 0.5 * (float(np.median(e_known)) + float(np.median(e_unk)))
    else:
        thr = float(np.median(e_known + e_unk)) if (e_known or e_unk) else 0.0
    return thr, {"n_known_energy": len(e_known), "n_unk_energy": len(e_unk), "median_known": float(np.median(e_known)) if e_known else None, "median_unk": float(np.median(e_unk)) if e_unk else None}


@torch.no_grad()
def eval_pool(model, device, split, names, energy_thr, det_thr, iou_thr):
    ids = list_unk_ids(split, names)
    index = unk_index_for(split, names)
    remote = "validation" if split in {"val", "validation"} else split
    e1 = {"unk_gt": 0, "unk_localized": 0, "a_ose_raw": 0, "missed_unknown": 0, "false_known_assignments": 0}
    energy = {"unk_gt": 0, "unk_localized": 0, "a_ose_raw": 0, "missed_unknown": 0, "false_known_assignments": 0}
    for oi_id in ids:
        img = load_rgb(remote, oi_id, device)
        _, h, w = img.shape
        ub = gt_boxes_px(index[oi_id], h, w)
        out = model([img])[0]
        keep = out["scores"] >= det_thr
        boxes, scores, labels = out["boxes"][keep], out["scores"][keep], out["labels"][keep]
        # E1: known_conf = det score, thr=0 → never relabel via energy
        u1 = osod_unknown_counts(
            boxes.cpu(), scores.cpu(), labels.cpu(), scores.cpu(), ub,
            det_thr=0.0, known_thr=0.0, iou_thr=iou_thr,
        )
        # already filtered by det_thr above; pass thr 0
        merge_counts(e1, u1)
        if boxes.numel() == 0:
            energy["unk_gt"] += int(ub.shape[0])
            energy["missed_unknown"] += int(ub.shape[0])
            continue
        eng = energies_for_image(model, img, boxes)
        # known_conf proxy: low energy → known. Map to [0,1]-like via -energy ranking:
        # treat as known if energy < thr ⇒ known_conf = 1 if eng < thr else 0
        known_conf = (eng < energy_thr).float().cpu()
        u_e = osod_unknown_counts(
            boxes.cpu(), scores.cpu(), labels.cpu(), known_conf, ub,
            det_thr=0.0, known_thr=0.5, iou_thr=iou_thr,
        )
        merge_counts(energy, u_e)
    finalize_counts(e1)
    finalize_counts(energy)
    e1["n_images"] = len(ids)
    energy["n_images"] = len(ids)
    return e1, energy


@torch.no_grad()
def main():
    cfg, device, model, oi_cfg, prototypes, head = setup()
    det_thr = cfg["det_thr"]
    iou_thr = cfg["iou_thr"]
    print(f"[energy] device={device}", flush=True)
    thr, stats = collect_thr_stats(model, device, oi_cfg, det_thr)
    print(f"[energy] thr={thr} stats={stats}", flush=True)
    val_e1, val_en = eval_pool(model, device, "validation", oi_cfg["unknown_val"], thr, det_thr, iou_thr)
    test_e1, test_en = eval_pool(model, device, "test", oi_cfg["unknown_test"], thr, det_thr, iou_thr)
    result = {
        "meta": meta_block(cfg),
        "energy_thr": thr,
        "thr_stats": stats,
        "why_original_n4_had_14_gt": (
            "Original N4 looped known-val OpenImagesDetection images and only "
            "counted co-occurring unknown_val boxes (14 on first 400). "
            "Corrected protocol uses dedicated unk-val (236 GT) and unk-test (379 GT) pools."
        ),
        "unk_val": {"e1": val_e1, "energy": val_en},
        "unk_test": {"e1": test_e1, "energy": test_en},
        "comparable_to_locked_e1_e5_table": True,
        "note": "Energy thr tuned on validation energies only; unk-test evaluated once.",
    }
    write_json(AC / "results" / "energy_baseline_corrected.json", result)
    print(json.dumps(result["unk_test"], indent=2))


if __name__ == "__main__":
    main()

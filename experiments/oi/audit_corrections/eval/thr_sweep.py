#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Per-method threshold sweep on VAL; freeze thr; evaluate unk-test once.

Precomputes detections/scores once per image, then sweeps thresholds offline.

Selection (validation only):
  Among thr with known_mAP50 >= (e1_baseline_mAP50 - known_ap_drop_tol),
  minimize a_ose_raw (then maximize recall). If none feasible, pick thr with
  known_mAP50 closest to e1_baseline_mAP50.
Never uses unk-test for selection.
"""

from __future__ import annotations

import json
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

from audit_corrections.eval.common import (
    AC,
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
from audit_corrections.scoring.score_image import score_image
from datasets.oi_detection import OpenImagesDetection
from evaluation.ap_metrics import average_precision, known_map50

METHODS = ["e1", "e2", "e4_legacy", "e4_sc", "e5_legacy"]


@torch.no_grad()
def precompute_known(model, prototypes, head, device, max_images):
    """List of dicts with boxes/scores/labels/confs + known GT per image."""
    ds = OpenImagesDetection("val")
    n = min(max_images, len(ds))
    rows = []
    for i, (images, targets) in enumerate(DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)):
        if i >= n:
            break
        img = images[0].to(device)
        tgt = targets[0]
        out, sc = score_image(model, img, prototypes, head)
        rows.append({
            "gt_boxes": tgt["boxes"].cpu(),
            "gt_labels": tgt["labels"].cpu(),
            "boxes": out["boxes"].cpu(),
            "scores": out["scores"].cpu(),
            "labels": out["labels"].cpu(),
            "conf": {m: sc[m].cpu() for m in METHODS},
        })
        if (i + 1) % 50 == 0:
            print(f"[precompute] known val {i+1}/{n}", flush=True)
    return rows, len(ds.cfg["known"]), n


@torch.no_grad()
def precompute_unk(model, prototypes, head, device, split, names):
    ids = list_unk_ids(split, names)
    index = unk_index_for(split, names)
    remote = "validation" if split in {"val", "validation"} else split
    rows = []
    for k, oi_id in enumerate(ids):
        img = load_rgb(remote, oi_id, device)
        _, h, w = img.shape
        ub = gt_boxes_px(index[oi_id], h, w)
        out, sc = score_image(model, img, prototypes, head)
        rows.append({
            "image_id": oi_id,
            "unk_gt": ub,
            "boxes": out["boxes"].cpu(),
            "scores": out["scores"].cpu(),
            "labels": out["labels"].cpu(),
            "conf": {m: sc[m].cpu() for m in METHODS},
        })
        if (k + 1) % 40 == 0:
            print(f"[precompute] unk {split} {k+1}/{len(ids)}", flush=True)
    return rows


def known_maps_from_cache(cache, n_classes, thr_by_method, det_thr, need_75=True):
    per50 = {m: {i + 1: ([], [], []) for i in range(n_classes)} for m in METHODS}
    per75 = {m: {i + 1: ([], [], []) for i in range(n_classes)} for m in METHODS} if need_75 else None
    for row in cache:
        for m in METHODS:
            conf = row["conf"][m]
            keep = (row["scores"] >= det_thr) & (conf >= thr_by_method[m])
            boxes, scores, labels = row["boxes"][keep], row["scores"][keep], row["labels"][keep]
            for cid in per50[m]:
                gb = row["gt_boxes"][row["gt_labels"] == cid]
                pb = boxes[labels == cid]
                ps = scores[labels == cid]
                per50[m][cid][0].append(pb)
                per50[m][cid][1].append(ps)
                per50[m][cid][2].append(gb)
                if need_75:
                    per75[m][cid][0].append(pb)
                    per75[m][cid][1].append(ps)
                    per75[m][cid][2].append(gb)
    out = {}
    for m in METHODS:
        m50 = known_map50(per50[m], iou_thr=0.5)["mAP50"]
        if need_75:
            aps = [average_precision(*bags, iou_thr=0.75) for bags in per75[m].values()]
            m75 = float(np.nanmean([v for v in aps if v == v])) if aps else float("nan")
        else:
            m75 = float("nan")
        out[m] = {"known_mAP50": m50, "known_mAP75": m75, "known_thr": thr_by_method[m]}
    return out


def unk_metrics_from_cache(cache, thr_by_method, det_thr, iou_thr, dump=False):
    metrics = {
        m: {"unk_gt": 0, "unk_localized": 0, "a_ose_raw": 0, "missed_unknown": 0, "false_known_assignments": 0}
        for m in METHODS
    }
    pred_dump = []
    for row in cache:
        entry = {"image_id": row.get("image_id"), "n_unk_gt": int(row["unk_gt"].shape[0]), "methods": {}}
        for m in METHODS:
            u = osod_unknown_counts(
                row["boxes"],
                row["scores"],
                row["labels"],
                row["conf"][m],
                row["unk_gt"],
                det_thr=det_thr,
                known_thr=thr_by_method[m],
                iou_thr=iou_thr,
            )
            merge_counts(metrics[m], u)
            if dump:
                entry["methods"][m] = {
                    "known_thr": thr_by_method[m],
                    "a_ose_raw": u["a_ose_raw"],
                    "unk_localized": u["unk_localized"],
                    "unk_gt": u["unk_gt"],
                }
        if dump:
            pred_dump.append(entry)
    for m in METHODS:
        finalize_counts(metrics[m])
        metrics[m]["known_thr"] = thr_by_method[m]
        metrics[m]["n_images"] = len(cache)
    return metrics, pred_dump


def select_thresholds(sweep_rows, e1_ref_map, drop_tol):
    chosen = {}
    for m in METHODS:
        rows = [r for r in sweep_rows if r["method"] == m]
        feasible = [r for r in rows if r["known_mAP50"] >= e1_ref_map - drop_tol]
        if feasible:
            best = sorted(feasible, key=lambda r: (r["a_ose_raw"], -r["recall"], -r["known_mAP50"]))[0]
            rule = "min_a_ose_among_knownAP_within_tol"
        else:
            best = sorted(rows, key=lambda r: (abs(r["known_mAP50"] - e1_ref_map), r["a_ose_raw"]))[0]
            rule = "closest_knownAP_to_e1_ref"
        chosen[m] = {
            "known_thr": best["known_thr"],
            "rule": rule,
            "val_known_mAP50": best["known_mAP50"],
            "val_known_mAP75": best["known_mAP75"],
            "val_a_ose_raw": best["a_ose_raw"],
            "val_recall": best["recall"],
            "val_missed_unknown": best["missed_unknown"],
        }
    return chosen


@torch.no_grad()
def main():
    cfg, device, model, oi_cfg, prototypes, head = setup()
    det_thr = cfg["det_thr"]
    iou_thr = cfg["iou_thr"]
    grid = cfg["thr_grid"]
    drop_tol = cfg["known_ap_drop_tol"]
    max_ap_img = cfg["known_ap_max_images"]

    print(f"[sweep] device={device}", flush=True)
    print("[sweep] precompute known val ...", flush=True)
    known_cache, n_classes, n_known = precompute_known(model, prototypes, head, device, max_ap_img)
    print("[sweep] precompute unk-val ...", flush=True)
    unkval_cache = precompute_unk(model, prototypes, head, device, "validation", oi_cfg["unknown_val"])

    ref_thr = {m: 0.0 for m in METHODS}
    ref_maps = known_maps_from_cache(known_cache, n_classes, ref_thr, det_thr, need_75=True)
    e1_ref = ref_maps["e1"]["known_mAP50"]
    print(f"[sweep] e1_ref_mAP50={e1_ref:.4f} n_known={n_known} n_unkval={len(unkval_cache)}", flush=True)

    sweep_rows = []
    for thr in grid:
        thr_map = {m: float(thr) for m in METHODS}
        kap = known_maps_from_cache(known_cache, n_classes, thr_map, det_thr, need_75=True)
        unk, _ = unk_metrics_from_cache(unkval_cache, thr_map, det_thr, iou_thr)
        for m in METHODS:
            sweep_rows.append({
                "method": m,
                "known_thr": float(thr),
                "known_mAP50": kap[m]["known_mAP50"],
                "known_mAP75": kap[m]["known_mAP75"],
                **{k: unk[m][k] for k in (
                    "unk_gt", "unk_localized", "a_ose_raw", "missed_unknown",
                    "false_known_assignments", "recall", "a_ose_per_gt",
                )},
            })
        print(
            f"[sweep] thr={thr:.2f} e1_map={kap['e1']['known_mAP50']:.3f} "
            f"e2_aose={unk['e2']['a_ose_raw']} e4sc_aose={unk['e4_sc']['a_ose_raw']} "
            f"e5_aose={unk['e5_legacy']['a_ose_raw']}",
            flush=True,
        )

    chosen = select_thresholds(sweep_rows, e1_ref, drop_tol)
    thr_by_method = {m: chosen[m]["known_thr"] for m in METHODS}
    write_json(AC / "results" / "thr_sweep_unkval.json", {
        "meta": meta_block(cfg),
        "e1_ref_known_mAP50": e1_ref,
        "e1_ref_maps": ref_maps,
        "drop_tol": drop_tol,
        "selection": chosen,
        "rows": sweep_rows,
    })

    print("[sweep] precompute unk-test (frozen once) ...", flush=True)
    unktest_cache = precompute_unk(model, prototypes, head, device, "test", oi_cfg["unknown_test"])
    test_m, pred_dump = unk_metrics_from_cache(unktest_cache, thr_by_method, det_thr, iou_thr, dump=True)
    test_kap = known_maps_from_cache(known_cache, n_classes, thr_by_method, det_thr, need_75=True)

    matched = []
    for m in METHODS:
        matched.append({
            "method": m,
            "known_thr": thr_by_method[m],
            "selection_rule": chosen[m]["rule"],
            "val_known_mAP50": chosen[m]["val_known_mAP50"],
            "val_known_mAP75": chosen[m]["val_known_mAP75"],
            "known_mAP50_at_selected_thr": test_kap[m]["known_mAP50"],
            "known_mAP75_at_selected_thr": test_kap[m]["known_mAP75"],
            **{k: test_m[m][k] for k in (
                "unk_gt", "unk_localized", "a_ose_raw", "missed_unknown",
                "false_known_assignments", "recall", "a_ose_per_gt", "n_images",
            )},
        })

    write_json(AC / "predictions" / "unk_test_counts_by_image.json", {
        "meta": meta_block(cfg),
        "thr_by_method": thr_by_method,
        "images": pred_dump,
    })
    write_json(AC / "results" / "matched_compare_test.json", {
        "meta": meta_block(cfg),
        "e1_ref_known_mAP50": e1_ref,
        "selection": chosen,
        "table": matched,
        "decision_note": (
            "Remain Tier A unless a method clearly reduces a_ose_raw vs e1/e2/e4 "
            "at matched known AP. Do not claim Tier B from this correction alone."
        ),
    })
    # also save caches metadata sizes
    write_json(AC / "results" / "precompute_sizes.json", {
        "n_known_val_images": len(known_cache),
        "n_unk_val_images": len(unkval_cache),
        "n_unk_test_images": len(unktest_cache),
        "device": str(device),
    })
    print(json.dumps({"selection": chosen, "matched": matched}, indent=2))


if __name__ == "__main__":
    main()

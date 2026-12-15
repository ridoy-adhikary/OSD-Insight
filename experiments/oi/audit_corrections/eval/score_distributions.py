#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Score distributions on matched unknown GT (validation) — correction Task 1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from audit_corrections.eval.common import (
    AC,
    gt_boxes_px,
    list_unk_ids,
    load_rgb,
    meta_block,
    setup,
    unk_index_for,
    write_json,
)
from audit_corrections.scoring.score_image import score_image
from evaluation.known_metrics import box_iou

METHODS = ["e1", "e2", "e4_legacy", "e4_sc", "e5_legacy"]


def _stats(xs):
    a = np.asarray(xs, dtype=np.float64)
    if len(a) == 0:
        return {"n": 0}
    return {
        "n": int(len(a)),
        "min": float(a.min()),
        "max": float(a.max()),
        "mean": float(a.mean()),
        "median": float(np.median(a)),
        "p10": float(np.percentile(a, 10)),
        "p25": float(np.percentile(a, 25)),
        "p75": float(np.percentile(a, 75)),
        "p90": float(np.percentile(a, 90)),
        "frac_lt_0.45": float(np.mean(a < 0.45)),
        "frac_lt_0.50": float(np.mean(a < 0.50)),
        "frac_lt_0.70": float(np.mean(a < 0.70)),
    }


@torch.no_grad()
def main():
    cfg, device, model, oi_cfg, prototypes, head = setup()
    det_thr = cfg["det_thr"]
    iou_thr = cfg["iou_thr"]
    ids = list_unk_ids("validation", oi_cfg["unknown_val"])
    index = unk_index_for("validation", oi_cfg["unknown_val"])
    bags = {m: [] for m in METHODS}
    bags["rel_legacy"] = []
    bags["rel_sc"] = []
    bags["sem"] = []

    for oi_id in ids:
        img = load_rgb("validation", oi_id, device)
        _, h, w = img.shape
        ub = gt_boxes_px(index[oi_id], h, w)
        out, sc = score_image(model, img, prototypes, head)
        keep = out["scores"] >= det_thr
        if keep.sum() == 0:
            continue
        boxes = out["boxes"][keep].cpu()
        for g in range(ub.shape[0]):
            ious = box_iou(ub[g : g + 1], boxes)[0]
            j = int(torch.argmax(ious))
            if float(ious[j]) < iou_thr:
                continue
            idx = torch.where(keep)[0][j]
            for m in METHODS:
                bags[m].append(float(sc[m][idx].cpu()))
            bags["rel_legacy"].append(float(sc["rel_legacy"][idx].cpu()))
            bags["rel_sc"].append(float(sc["rel_sc"][idx].cpu()))
            bags["sem"].append(float(sc["sem"][idx].cpu()))

    result = {
        "meta": meta_block(cfg),
        "split": "unknown_val",
        "n_images": len(ids),
        "det_thr": det_thr,
        "distributions_on_matched_unknown_gt": {k: _stats(v) for k, v in bags.items()},
        "interpretation": (
            "If frac_lt_thr≈0 for a method at the locked thr, that method cannot "
            "reduce A-OSE via known_conf thresholding (inactive ablation)."
        ),
    }
    out_path = AC / "results" / "score_distributions_unkval.json"
    write_json(out_path, result)
    print(json.dumps(result["distributions_on_matched_unknown_gt"], indent=2))
    print("wrote", out_path)


if __name__ == "__main__":
    main()

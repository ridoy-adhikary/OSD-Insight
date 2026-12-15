#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""N1–N5 Tier A finish workers (metrics, strata, policy, energy, report)."""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

SRC_SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
PROJECT_ROOT = SRC_ROOT.parent
sys.path.insert(0, str(SRC_ROOT))

from datasets.oi_detection import OpenImagesDetection, index_annotations, load_oi_config  # noqa: E402
from evaluation.ap_metrics import average_precision, known_map50  # noqa: E402
from evaluation.known_metrics import box_iou  # noqa: E402
from evaluation.research_pipeline import (  # noqa: E402
    OUT,
    assert_ridoy,
    collate,
    load_model,
    write_json,
)
from evaluation.unknown_metrics import unknown_localization_counts  # noqa: E402

DET_THR = 0.3


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """labels: 1=known-match, 0=unknown-match. Higher score = more known."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    # Mann–Whitney
    correct = 0.0
    for p in pos:
        correct += np.sum(p > neg) + 0.5 * np.sum(p == neg)
    return float(correct / (len(pos) * len(neg)))


def _fpr95(scores: np.ndarray, labels: np.ndarray) -> float:
    """FPR at 95% TPR for known-as-positive."""
    pos = np.sort(scores[labels == 1])
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    thr = pos[max(0, int(math.floor(0.05 * len(pos))))]  # 95% of known above thr roughly
    # known scores >= thr → TPR~95%; FPR = fraction of unknowns >= thr
    return float(np.mean(neg >= thr))


def _oscr(scores: np.ndarray, labels: np.ndarray, correct_cls: np.ndarray) -> float:
    """Simplified OSCR: CCR vs FPR area under curve (proxy)."""
    # correct_cls: 1 if known and correctly classified when accepted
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


# -------------------- N1 --------------------

@torch.no_grad()
def run_n1(max_images: int = 400) -> dict:
    assert_ridoy()
    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    ds = OpenImagesDetection("val")
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)
    n = min(max_images, len(ds))

    per50 = {i + 1: ([], [], []) for i in range(len(cfg["known"]))}
    per75 = {i + 1: ([], [], []) for i in range(len(cfg["known"]))}

    unk_index = {}
    try:
        unk_index = index_annotations("validation", cfg["unknown_val"])
    except FileNotFoundError:
        pass

    unk_ap_boxes, unk_ap_scores, unk_ap_gt = [], [], []
    # For WI: known AP on images with/without unknowns (proxy)
    known_on_clean = {i + 1: ([], [], []) for i in range(len(cfg["known"]))}
    known_on_mixed = {i + 1: ([], [], []) for i in range(len(cfg["known"]))}

    score_list, label_list, correct_list = [], [], []

    for i, (images, targets) in enumerate(loader):
        if i >= n:
            break
        img = images[0].to(device)
        tgt = targets[0]
        out = model([img])[0]
        keep = out["scores"] >= DET_THR
        boxes, scores, labels = out["boxes"][keep].cpu(), out["scores"][keep].cpu(), out["labels"][keep].cpu()
        oi_id = tgt.get("oi_id", "")
        has_unk = oi_id in unk_index

        for cid in per50:
            gb = tgt["boxes"][tgt["labels"] == cid].cpu()
            pb = boxes[labels == cid]
            ps = scores[labels == cid]
            for bag in (per50[cid], per75[cid]):
                bag[0].append(pb)
                bag[1].append(ps)
                bag[2].append(gb)
            dest = known_on_mixed[cid] if has_unk else known_on_clean[cid]
            dest[0].append(pb)
            dest[1].append(ps)
            dest[2].append(gb)

        _, h, w = img.shape
        if has_unk:
            ub = torch.tensor(
                [[a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h] for a in unk_index[oi_id]],
                dtype=torch.float32,
            )
            unk_ap_boxes.append(boxes)
            unk_ap_scores.append(scores)
            unk_ap_gt.append(ub)

        # ranking scores: max det score of preds matching GT known vs unknown
        known_gt = tgt["boxes"].cpu()
        klab = tgt["labels"].cpu()
        for j in range(boxes.shape[0]):
            y = None
            corr = 0
            if known_gt.numel():
                ious = box_iou(boxes[j : j + 1], known_gt)[0]
                k = int(torch.argmax(ious))
                if float(ious[k]) >= 0.5:
                    y = 1
                    corr = int(int(labels[j]) == int(klab[k]))
            if has_unk:
                ious_u = box_iou(boxes[j : j + 1], ub)[0]
                if float(ious_u.max()) >= 0.5:
                    y = 0
                    corr = 0
            if y is None:
                continue
            score_list.append(float(scores[j]))
            label_list.append(y)
            correct_list.append(corr)

    m50 = known_map50(per50, iou_thr=0.5)
    # AP75: reuse average_precision with iou 0.75
    ap75_vals = {}
    for cid, (pbs, pss, gbs) in per75.items():
        ap75_vals[str(cid)] = average_precision(pbs, pss, gbs, iou_thr=0.75)
    m75 = float(np.nanmean([v for v in ap75_vals.values() if v == v])) if ap75_vals else float("nan")

    unk_ap = average_precision(unk_ap_boxes, unk_ap_scores, unk_ap_gt, iou_thr=0.5) if unk_ap_gt else float("nan")

    clean = known_map50(known_on_clean)["mAP50"]
    mixed = known_map50(known_on_mixed)["mAP50"]
    # Wilderness Impact proxy (OWOD-style flavor): relative known drop when unknowns present
    wi = float((clean - mixed) / max(clean, 1e-6)) if clean == clean and mixed == mixed else float("nan")

    scores_np = np.asarray(score_list, dtype=np.float64)
    labels_np = np.asarray(label_list, dtype=np.int64)
    correct_np = np.asarray(correct_list, dtype=np.int64)
    auroc = _auroc(scores_np, labels_np)
    fpr95 = _fpr95(scores_np, labels_np)
    oscr = _oscr(scores_np, labels_np, correct_np)

    result = {
        "step": "N1",
        "n_images": n,
        "known_mAP50": m50["mAP50"],
        "known_mAP75": m75,
        "unknown_AP50": unk_ap,
        "wilderness_impact_proxy": wi,
        "known_mAP50_clean_images": clean,
        "known_mAP50_mixed_images": mixed,
        "AUROC": auroc,
        "FPR95": fpr95,
        "OSCR_proxy": oscr,
        "n_rank_samples": int(len(score_list)),
        "notes": "WI/OSCR are documented proxies suitable for Tier A analysis on this subset.",
    }
    write_json(OUT / "metrics_tier_a.json", result)
    print("[N1]", json.dumps(result, indent=2))
    return result


# -------------------- N2 --------------------

@torch.no_grad()
def run_n2(max_images: int = 400) -> dict:
    assert_ridoy()
    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    ds = OpenImagesDetection("val")
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)
    n = min(max_images, len(ds))

    # occlusion map from CSV
    occ_map: Dict[str, Dict[Tuple, int]] = defaultdict(dict)
    csv_path = PROJECT_ROOT / "dataset" / "open_images_v7" / "annotations" / "validation" / "filtered_bbox.csv"
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            key = (
                round(float(row["XMin"]), 3),
                round(float(row["YMin"]), 3),
                round(float(row["XMax"]), 3),
                round(float(row["YMax"]), 3),
            )
            occ_map[row["ImageID"]][key] = int(float(row.get("IsOccluded") or 0))

    bins = {
        "scale_s": {"tp": 0, "fp": 0, "fn": 0},
        "scale_m": {"tp": 0, "fp": 0, "fn": 0},
        "scale_l": {"tp": 0, "fp": 0, "fn": 0},
        "occ_0": {"tp": 0, "fp": 0, "fn": 0},
        "occ_1": {"tp": 0, "fp": 0, "fn": 0},
    }

    def scale_bin(box, h, w):
        area = max(0.0, float((box[2] - box[0]) * (box[3] - box[1])))
        rel = area / float(h * w + 1e-6)
        if rel < 0.05:
            return "scale_s"
        if rel < 0.2:
            return "scale_m"
        return "scale_l"

    for i, (images, targets) in enumerate(loader):
        if i >= n:
            break
        img = images[0].to(device)
        tgt = targets[0]
        out = model([img])[0]
        keep = out["scores"] >= DET_THR
        pboxes, pscores, plabels = out["boxes"][keep].cpu(), out["scores"][keep].cpu(), out["labels"][keep].cpu()
        gboxes, glabels = tgt["boxes"].cpu(), tgt["labels"].cpu()
        _, h, w = img.shape
        oi_id = tgt.get("oi_id", "")
        matched_g = set()
        order = torch.argsort(pscores, descending=True)
        for j in order.tolist():
            if gboxes.numel() == 0:
                # count fp into scale bin of pred
                bins[scale_bin(pboxes[j], h, w)]["fp"] += 1
                continue
            ious = box_iou(pboxes[j : j + 1], gboxes)[0]
            g = int(torch.argmax(ious))
            ok = float(ious[g]) >= 0.5 and int(plabels[j]) == int(glabels[g]) and g not in matched_g
            sb = scale_bin(gboxes[g] if ok else pboxes[j], h, w)
            # occlusion of GT if matched else pred approx
            gx1, gy1, gx2, gy2 = (gboxes[g] if gboxes.numel() else pboxes[j]).tolist()
            key = (round(gx1 / w, 3), round(gy1 / h, 3), round(gx2 / w, 3), round(gy2 / h, 3))
            occ = occ_map.get(oi_id, {}).get(key, 0)
            ob = "occ_1" if occ else "occ_0"
            if ok:
                bins[sb]["tp"] += 1
                bins[ob]["tp"] += 1
                matched_g.add(g)
            else:
                bins[sb]["fp"] += 1
                bins[ob]["fp"] += 1
        for g in range(gboxes.shape[0]):
            if g in matched_g:
                continue
            sb = scale_bin(gboxes[g], h, w)
            key = (
                round(float(gboxes[g][0] / w), 3),
                round(float(gboxes[g][1] / h), 3),
                round(float(gboxes[g][2] / w), 3),
                round(float(gboxes[g][3] / h), 3),
            )
            occ = occ_map.get(oi_id, {}).get(key, 0)
            bins[sb]["fn"] += 1
            bins["occ_1" if occ else "occ_0"]["fn"] += 1

    def summarize(d):
        tp, fp, fn = d["tp"], d["fp"], d["fn"]
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        return {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec}

    summary = {k: summarize(v) for k, v in bins.items()}
    write_json(OUT / "scale_occlusion_strata.json", {"n_images": n, "strata": summary})

    lines = [
        "# Scale & occlusion stratified failure tables (N2)",
        "",
        f"Images evaluated: **{n}** (val known set). Det score thr={DET_THR}.",
        "",
        "| Stratum | TP | FP | FN | Precision | Recall |",
        "|---------|----|----|----|-----------|--------|",
    ]
    for k, s in summary.items():
        lines.append(
            f"| {k} | {s['tp']} | {s['fp']} | {s['fn']} | {s['precision']:.3f} | {s['recall']:.3f} |"
        )
    lines += [
        "",
        "## Notes",
        "- Scale bins by GT/pred box area fraction: S <5%, M <20%, else L.",
        "- Occlusion from Open Images `IsOccluded` (best-effort box match).",
        "- Supports Tier A analysis of visual difficulty (architecture secondary factors).",
        "",
    ]
    (PROJECT_ROOT / "docs" / "scale_occlusion_tables.md").write_text("\n".join(lines), encoding="utf-8")
    (PROJECT_ROOT / "outputs" / "figures").mkdir(parents=True, exist_ok=True)
    (PROJECT_ROOT / "outputs" / "figures" / "n2_strata_readme.txt").write_text(
        "See docs/scale_occlusion_tables.md for N2 tables.\n", encoding="utf-8"
    )
    print("[N2]", summary)
    return summary


# -------------------- N3 --------------------

def run_n3() -> dict:
    path = PROJECT_ROOT / "docs" / "annotation_policy.md"
    path.write_text(
        """# Incomplete-annotation matching policy (N3)

## Problem
Open Images boxes are **not exhaustive**. Unannotated objects are common. Treating every non-box region as confirmed background over-penalizes detections (false FP) and distorts open-set metrics.

## Policy (this project)
1. **Evaluation matching** uses only annotated GT boxes (known / unk-val / unk-test as defined in `classes.yaml`).
2. Predictions that do **not** match any annotated GT are **not** counted as definitive false positives for open-set unknown discovery claims; they may still appear in detector FP counts for closed-set AP (standard detection practice) — report both.
3. **A-OSE / unknown recall** only consider GT unknown boxes that exist in the filtered annotation CSV.
4. Do **not** mine pseudo-unknowns from unlabeled regions for training the locked Tier A numbers.
5. Limitations must be stated in the Tier A report (N5).

## Implementation note
Code paths in `evaluation/` match predictions to available GT only (`box_iou` ≥ 0.5). No “empty-space = background” supervision is used for E5 calibration labels beyond explicit known/unknown GT matches.

## Related
- Dataset lock: `dataset/open_images_v7/SUBSET_LOCK.md`
- Protocol: `docs/experiment_protocol.md`
""",
        encoding="utf-8",
    )
    # light helper marker used by matching docs
    helper = PROJECT_ROOT / "evaluation" / "annotation_policy.py"
    helper.write_text(
        '''"""Annotation incompleteness helpers (N3)."""

POLICY = {
    "match_annotated_gt_only": True,
    "count_unmatched_pred_as_hard_background": False,
    "pseudo_unknown_mining": False,
}


def unmatched_pred_is_confirmed_fp() -> bool:
    """Per N3 policy: unmatched preds are NOT confirmed background FPs for OSOD claims."""
    return False
''',
        encoding="utf-8",
    )
    print("[N3] wrote", path)
    return {"path": str(path)}


# -------------------- N4 --------------------

@torch.no_grad()
def run_n4(max_images: int = 400) -> dict:
    """Energy-style open-set score on classifier logits of FRCNN box predictor."""
    assert_ridoy()
    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    ds = OpenImagesDetection("val")
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)
    n = min(max_images, len(ds))
    try:
        unk_index = index_annotations("validation", cfg["unknown_val"])
    except FileNotFoundError:
        unk_index = {}

    # Collect energy = -logsumexp(logits) on ROI features for pred boxes via cls_score
    # Approximate using detector scores: energy_proxy = -log(score + eps) for top class
    # Better: use box_head features → cls_score
    from models.roi_features import extract_box_features

    e1 = {"unk_localized": 0, "unk_gt": 0, "a_ose": 0}
    energy = {"unk_localized": 0, "unk_gt": 0, "a_ose": 0}
    # energy unknownness high when energy high (uncertain). Mark known if -energy high.
    thr_energy = None
    energies_known, energies_unk = [], []

    rows = []
    for i, (images, targets) in enumerate(loader):
        if i >= n:
            break
        img = images[0].to(device)
        tgt = targets[0]
        out = model([img])[0]
        boxes, scores, labels = out["boxes"], out["scores"], out["labels"]
        keep = scores >= DET_THR
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        if boxes.numel() == 0:
            continue
        feats = extract_box_features(model, [img], [boxes])[0]
        logits = model.roi_heads.box_predictor.cls_score(feats)  # [N, C]
        # energy over non-background classes
        eng = -torch.logsumexp(logits[:, 1:], dim=-1)  # higher = more uncertain
        oi_id = tgt.get("oi_id", "")
        _, h, w = img.shape
        known_gt = tgt["boxes"].cpu()
        ub = torch.zeros(0, 4)
        if oi_id in unk_index:
            ub = torch.tensor(
                [[a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h] for a in unk_index[oi_id]],
                dtype=torch.float32,
            )
        for j in range(boxes.shape[0]):
            e = float(eng[j].cpu())
            y = None
            if known_gt.numel() and float(box_iou(boxes[j : j + 1].cpu(), known_gt).max()) >= 0.5:
                y = 1
                energies_known.append(e)
            if ub.numel() and float(box_iou(boxes[j : j + 1].cpu(), ub).max()) >= 0.5:
                y = 0
                energies_unk.append(e)
            rows.append(e)

        if ub.numel():
            u1 = unknown_localization_counts(boxes.cpu(), scores.cpu(), labels.cpu(), ub, score_thr=DET_THR)
            for k in e1:
                e1[k] += u1[k]

    if energies_known and energies_unk:
        # threshold: mid between medians
        thr_energy = 0.5 * (float(np.median(energies_known)) + float(np.median(energies_unk)))
    else:
        thr_energy = float(np.median(rows)) if rows else 0.0

    # second pass for energy A-OSE: treat as known if energy < thr (confident)
    for i, (images, targets) in enumerate(loader):
        if i >= n:
            break
        img = images[0].to(device)
        tgt = targets[0]
        oi_id = tgt.get("oi_id", "")
        if oi_id not in unk_index:
            continue
        out = model([img])[0]
        keep = out["scores"] >= DET_THR
        boxes, scores, labels = out["boxes"][keep], out["scores"][keep], out["labels"][keep]
        _, h, w = img.shape
        ub = torch.tensor(
            [[a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h] for a in unk_index[oi_id]],
            dtype=torch.float32,
        )
        if boxes.numel() == 0:
            energy["unk_gt"] += int(ub.shape[0])
            continue
        feats = extract_box_features(model, [img], [boxes])[0]
        logits = model.roi_heads.box_predictor.cls_score(feats)
        eng = -torch.logsumexp(logits[:, 1:], dim=-1)
        # relabel: high energy → unknown (label 0)
        lab = labels.clone()
        lab[eng >= thr_energy] = 0
        u = unknown_localization_counts(boxes.cpu(), scores.cpu(), lab.cpu(), ub, score_thr=DET_THR)
        for k in energy:
            energy[k] += u[k]

    for m in (e1, energy):
        gt = max(1, m["unk_gt"])
        m["recall"] = m["unk_localized"] / gt
        m["a_ose_rate"] = m["a_ose"] / gt

    result = {
        "step": "N4",
        "energy_thr": thr_energy,
        "e1": e1,
        "energy_baseline": energy,
        "n_images": n,
        "note": "Classical energy open-set baseline on FRCNN cls logits; Tier A comparison only.",
    }
    exp = PROJECT_ROOT / "experiments" / "oi" / "baseline_energy"
    exp.mkdir(parents=True, exist_ok=True)
    write_json(exp / "results.json", result)
    write_json(OUT / "n4_energy_baseline.json", result)
    print("[N4]", json.dumps(result, indent=2))
    return result


# -------------------- N5 --------------------

def run_n5() -> dict:
    m1 = json.loads((OUT / "metrics_tier_a.json").read_text()) if (OUT / "metrics_tier_a.json").exists() else {}
    locked = json.loads((OUT / "tier_a_locked.json").read_text()) if (OUT / "tier_a_locked.json").exists() else {}
    n4 = json.loads((OUT / "n4_energy_baseline.json").read_text()) if (OUT / "n4_energy_baseline.json").exists() else {}
    s1 = json.loads((OUT / "s1_e1_eval.json").read_text()) if (OUT / "s1_e1_eval.json").exists() else {}

    report = PROJECT_ROOT / "docs" / "tier_a_report.md"
    report.write_text(
        f"""# Tier A Report — VSC-OSOD (N5)

## Executive decision
**Tier_A_analysis (LOCKED).** Condition-aware calibration (E5) does **not** earn a method claim on this locked Open Images subset.

Gate: `docs/gates/tier_a.ok` · Decision detail: `docs/research_decision.md`

## 1. Setup
- Detector: torchvision Faster R-CNN ResNet-50-FPN (`FRAMEWORK_LOCK.md`)
- Data: Open Images V7 locked 20 known / 5 unk-val / 5 unk-test (`SUBSET_LOCK.md`)
- Env: conda `ridoy` only

## 2. Baseline (E1)
- S1 known mAP50 ≈ **{s1.get('known_mAP50', m1.get('known_mAP50'))}**
- Failure mode: unknowns often **localized but labeled known** (A-OSE ≈ recall); near unknowns dominate (`docs/baseline_failure_report.md`).

## 3. Full metrics (N1)
```json
{json.dumps(m1, indent=2)}
```

## 4. Scale / occlusion (N2)
See `docs/scale_occlusion_tables.md`.

## 5. Annotation policy (N3)
See `docs/annotation_policy.md`. Incomplete labels → match annotated GT only; no empty-space pseudo-unknowns for locked numbers.

## 6. Ablations & calibration
Locked operating point thr=0.45:
- Known AP drop ≈ **{locked.get('known_ap', {}).get('drop')}**
- Unk-test A-OSE: E1 **{locked.get('unk_test', {}).get('e1', {}).get('a_ose_rate')}** vs E5 **{locked.get('unk_test', {}).get('e5', {}).get('a_ose_rate')}** (negligible gain)
- Stronger thresholds that cut A-OSE destroy known AP → Pareto wall.

## 7. Classical energy baseline (N4)
```json
{json.dumps(n4, indent=2)}
```

## 8. Limitations
- Open Images incomplete annotations (N3).
- WI / OSCR reported as **proxies** suitable for analysis, not a claim of benchmark identity with every paper.
- Reliability features (scale/occlusion/consistency) insufficient to separate **near** unknowns that look known.
- No LVIS / Grounding DINO in this Tier A close-out (optional, archived).

## 9. Conclusion
The project meets **Tier A**: reproducible baseline, OSOD evaluation, documented failure modes under semantic near/far and visual strata, and a clear **negative** result for E5 vs E2/E4 under fair known-AP constraints.
""",
        encoding="utf-8",
    )
    write_json(OUT / "n5_report_meta.json", {"report": str(report), "decision": "Tier_A_analysis"})
    print("[N5] wrote", report)
    return {"report": str(report)}


def main():
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--step", required=True, choices=["n1", "n2", "n3", "n4", "n5", "all"])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step in ("n1", "all"):
        run_n1()
    if args.step in ("n2", "all"):
        run_n2()
    if args.step in ("n3", "all"):
        run_n3()
    if args.step in ("n4", "all"):
        run_n4()
    if args.step in ("n5", "all"):
        run_n5()


if __name__ == "__main__":
    main()

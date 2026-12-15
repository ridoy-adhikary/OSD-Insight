#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Architecture-faithful research steps S1–S5 (real metrics + ROI + calib)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
sys.path.insert(0, str(SRC_ROOT))

from datasets.oi_detection import (  # noqa: E402
    OpenImagesDetection,
    build_near_far_map,
    index_annotations,
    load_oi_config,
)
from evaluation.ap_metrics import average_precision, known_map50  # noqa: E402
from evaluation.unknown_metrics import unknown_localization_counts  # noqa: E402
from models.calibration_head import CalibrationHead, naive_fuse  # noqa: E402
from models.detector import build_faster_rcnn  # noqa: E402
from models.reliability_branch import (  # noqa: E402
    apply_box_cutout,
    box_scale_feature,
    occlusion_visibility,
    reliability_score,
    synthetic_cutout_consistency,
)
from models.roi_features import extract_box_features  # noqa: E402
from models.semantic_branch import semantic_compatibility  # noqa: E402

RIDOY_PREFIX = "/home/sda/Users/temp_user/.conda/envs/ridoy"
CKPT = PROJECT_ROOT / "checkpoints" / "e1_baseline.pt"
OUT = PROJECT_ROOT / "results" / "oi"


def assert_ridoy():
    if RIDOY_PREFIX not in Path(sys.executable).resolve().as_posix():
        raise SystemExit(f"ridoy required, got {sys.executable}")


def collate(batch):
    return tuple(zip(*batch))


def load_model(device: torch.device):
    cfg = load_oi_config()
    num_classes = len(cfg["known"]) + 1
    model = build_faster_rcnn(num_classes=num_classes, pretrained=False)
    blob = torch.load(CKPT, map_location=device)
    model.load_state_dict(blob["model"])
    model.to(device).eval()
    return model, cfg


def _gt_maps(split: str, names: Sequence[str]) -> Dict[str, List[dict]]:
    try:
        return index_annotations(split, names)
    except FileNotFoundError:
        if split == "val":
            return index_annotations("validation", names)
        raise


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


# -------------------- S1: real E1 eval --------------------

@torch.no_grad()
def step1_e1_eval(max_images: int = 0) -> dict:
    assert_ridoy()
    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    ds = OpenImagesDetection("val")
    if len(ds) == 0:
        raise RuntimeError("empty val known set")
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)
    per_class = {i + 1: ([], [], []) for i in range(len(cfg["known"]))}

    unk_index = _gt_maps("validation", cfg["unknown_val"])
    near_far = build_near_far_map(cfg)
    unk_stats = {"all": {"unk_localized": 0, "unk_gt": 0, "a_ose": 0}, "near": {"unk_localized": 0, "unk_gt": 0, "a_ose": 0}, "far": {"unk_localized": 0, "unk_gt": 0, "a_ose": 0}}
    unk_ap_boxes: List[torch.Tensor] = []
    unk_ap_scores: List[torch.Tensor] = []
    unk_ap_gt: List[torch.Tensor] = []

    n_img = len(ds) if max_images <= 0 else min(max_images, len(ds))
    for i, (images, targets) in enumerate(loader):
        if i >= n_img:
            break
        img = images[0].to(device)
        out = model([img])[0]
        tgt = targets[0]
        # known AP bags
        for cid in per_class:
            pb = out["boxes"][out["labels"] == cid].cpu()
            ps = out["scores"][out["labels"] == cid].cpu()
            gb = tgt["boxes"][tgt["labels"] == cid].cpu()
            per_class[cid][0].append(pb)
            per_class[cid][1].append(ps)
            per_class[cid][2].append(gb)

        oi_id = tgt.get("oi_id", "")
        _, h, w = img.shape
        if oi_id in unk_index:
            rows = unk_index[oi_id]
            ub = torch.tensor([[a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h] for a in rows], dtype=torch.float32)
            # treat any pred as localization candidate for unknown AP (class-agnostic)
            unk_ap_boxes.append(out["boxes"].cpu())
            unk_ap_scores.append(out["scores"].cpu())
            unk_ap_gt.append(ub)
            u = unknown_localization_counts(out["boxes"].cpu(), out["scores"].cpu(), out["labels"].cpu(), ub)
            for k in unk_stats["all"]:
                unk_stats["all"][k] += u[k]
            # near/far by first unknown name on image (coarse)
            tag = near_far.get(rows[0]["name"], "far")
            for k in unk_stats[tag]:
                unk_stats[tag][k] += u[k]

    known = known_map50(per_class)
    unk_ap = average_precision(unk_ap_boxes, unk_ap_scores, unk_ap_gt, iou_thr=0.5) if unk_ap_gt else float("nan")
    result = {
        "step": "S1_e1_eval",
        "n_images": n_img,
        "known_mAP50": known["mAP50"],
        "known_per_class_ap50": known["per_class_ap50"],
        "unknown_AP50_proxy": unk_ap,
        "unknown_counts": unk_stats,
        "checkpoint": str(CKPT),
    }
    write_json(OUT / "s1_e1_eval.json", result)
    report = PROJECT_ROOT / "docs" / "baseline_failure_report.md"
    report.write_text(
        "# Baseline failure report (S1 — real eval)\n\n"
        f"- known mAP50: **{known['mAP50']:.4f}**\n"
        f"- unknown AP50 (proxy): **{unk_ap if unk_ap == unk_ap else float('nan'):.4f}**\n"
        f"- unknown counts: `{unk_stats}`\n"
        f"- images: {n_img}\n",
        encoding="utf-8",
    )
    print("[S1]", json.dumps({k: result[k] for k in ("known_mAP50", "unknown_AP50_proxy", "unknown_counts")}, indent=2))
    return result


# -------------------- S2: ROI prototypes --------------------

@torch.no_grad()
def step2_roi_prototypes(max_images: int = 800) -> dict:
    assert_ridoy()
    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    ds = OpenImagesDetection("train")
    loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate)
    sums = {name: torch.zeros(1024) for name in cfg["known"]}
    counts = {name: 0 for name in cfg["known"]}
    id_to_name = {i + 1: n for i, n in enumerate(cfg["known"])}

    for i, (images, targets) in enumerate(loader):
        if i >= max_images:
            break
        img = images[0].to(device)
        tgt = targets[0]
        boxes = tgt["boxes"].to(device)
        labels = tgt["labels"]
        if boxes.numel() == 0:
            continue
        feats = extract_box_features(model, [img], [boxes])[0].cpu()
        for f, lab in zip(feats, labels.tolist()):
            name = id_to_name.get(int(lab))
            if name is None:
                continue
            # grow dim if needed
            if f.numel() != sums[name].numel():
                sums[name] = torch.zeros(f.numel())
            sums[name] += f
            counts[name] += 1
        if i % 100 == 0:
            print(f"[S2] {i}/{max_images} prototypes accumulating")

    prototypes = {}
    for name in cfg["known"]:
        if counts[name] == 0:
            prototypes[name] = torch.zeros(sums[name].numel()).tolist()
        else:
            prototypes[name] = (sums[name] / counts[name]).tolist()

    exp = PROJECT_ROOT / "experiments" / "oi" / "e2_semantic"
    exp.mkdir(parents=True, exist_ok=True)
    path = exp / "known_prototypes_roi.pt"
    torch.save({"prototypes": prototypes, "counts": counts, "source": "roi_box_head_mean"}, path)

    # also update default path used by semantic_branch
    torch.save({"prototypes": prototypes, "counts": counts, "source": "roi_box_head_mean"}, exp / "known_prototypes.pt")

    result = {"step": "S2_roi_prototypes", "path": str(path), "counts": counts}
    write_json(OUT / "s2_roi_prototypes.json", result)
    print("[S2] OK", {k: counts[k] for k in list(counts)[:5]}, "...")
    return result


# -------------------- S3: reliability diagnostics --------------------

@torch.no_grad()
def step3_reliability(max_images: int = 200) -> dict:
    assert_ridoy()
    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    ds = OpenImagesDetection("val")
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)
    # natural occlusion from CSV if present
    import csv

    occ_map: Dict[str, Dict[tuple, int]] = defaultdict(dict)
    csv_path = PROJECT_ROOT / "dataset" / "open_images_v7" / "annotations" / "validation" / "filtered_bbox.csv"
    with csv_path.open() as f:
        for row in csv.DictReader(f):
            key = (round(float(row["XMin"]), 4), round(float(row["YMin"]), 4), round(float(row["XMax"]), 4), round(float(row["YMax"]), 4))
            occ_map[row["ImageID"]][key] = int(float(row.get("IsOccluded") or 0))

    scale_vals, vis_vals, cons_vals, rel_vals = [], [], [], []
    for i, (images, targets) in enumerate(loader):
        if i >= max_images:
            break
        img = images[0].to(device)
        tgt = targets[0]
        boxes = tgt["boxes"].to(device)
        if boxes.numel() == 0:
            continue
        _, h, w = img.shape
        scale = box_scale_feature(boxes.cpu(), (h, w))
        # natural occlusion flags (best-effort match)
        oi_id = tgt.get("oi_id", "")
        flags = []
        for b in boxes.cpu():
            # approximate via normalized coords
            key = (round(float(b[0] / w), 4), round(float(b[1] / h), 4), round(float(b[2] / w), 4), round(float(b[3] / h), 4))
            flags.append(occ_map.get(oi_id, {}).get(key, 0))
        vis = occlusion_visibility(torch.tensor(flags, dtype=torch.int64))
        feats = extract_box_features(model, [img], [boxes])[0]
        img_cut = apply_box_cutout(img.cpu(), boxes.cpu()).to(device)
        feats_cut = extract_box_features(model, [img_cut], [boxes])[0]
        cons = synthetic_cutout_consistency(feats.cpu(), feats_cut.cpu())
        rel = reliability_score(scale, vis, cons)
        scale_vals.append(float(scale.mean()))
        vis_vals.append(float(vis.mean()))
        cons_vals.append(float(cons.mean()) if cons.numel() else 0.0)
        rel_vals.append(float(rel.mean()))

    import numpy as np

    result = {
        "step": "S3_reliability",
        "n_images": min(max_images, len(ds)),
        "mean_scale": float(np.mean(scale_vals)) if scale_vals else None,
        "mean_visibility": float(np.mean(vis_vals)) if vis_vals else None,
        "mean_cutout_consistency": float(np.mean(cons_vals)) if cons_vals else None,
        "mean_reliability": float(np.mean(rel_vals)) if rel_vals else None,
    }
    exp = PROJECT_ROOT / "experiments" / "oi" / "e3_reliability"
    exp.mkdir(parents=True, exist_ok=True)
    write_json(exp / "diagnostics.json", result)
    write_json(OUT / "s3_reliability.json", result)
    print("[S3]", result)
    return result


# -------------------- helpers for scoring --------------------

def _proto_dict(device) -> Dict[str, torch.Tensor]:
    path = PROJECT_ROOT / "experiments" / "oi" / "e2_semantic" / "known_prototypes_roi.pt"
    if not path.exists():
        path = PROJECT_ROOT / "experiments" / "oi" / "e2_semantic" / "known_prototypes.pt"
    blob = torch.load(path, map_location="cpu")
    return {k: torch.tensor(v, device=device) for k, v in blob["prototypes"].items()}


@torch.no_grad()
def _score_image(model, img, prototypes, head: Optional[CalibrationHead] = None):
    """Return dict of E1/E2/E3/E4/E5 known-confidence for each detection."""
    out = model([img])[0]
    boxes, scores, labels = out["boxes"], out["scores"], out["labels"]
    if boxes.numel() == 0:
        return out, {
            "sem": torch.zeros(0),
            "rel": torch.zeros(0),
            "e2": torch.zeros(0),
            "e4": torch.zeros(0),
            "e5": torch.zeros(0),
        }
    feats = extract_box_features(model, [img], [boxes])[0]
    sem = semantic_compatibility(feats, prototypes)
    _, h, w = img.shape
    scale = box_scale_feature(boxes.cpu(), (h, w)).to(img.device)
    # consistency via cutout
    img_cut = apply_box_cutout(img.cpu(), boxes.cpu()).to(img.device)
    feats_cut = extract_box_features(model, [img_cut], [boxes])[0]
    cons = synthetic_cutout_consistency(feats, feats_cut)
    vis = occlusion_visibility(n=boxes.shape[0]).to(img.device)
    rel = reliability_score(scale, vis, cons.to(img.device))
    e2 = sem  # semantic-only known-confidence proxy
    e4 = naive_fuse(sem, rel, scores)
    if head is not None:
        x = torch.stack([sem, rel, scores], dim=-1)
        e5 = head(x)
    else:
        e5 = e4
    return out, {"sem": sem, "rel": rel, "e2": e2, "e4": e4, "e5": e5}


# -------------------- S4: train calibrator + ablation on unk-val --------------------

def step4_calibrate(max_train_images: int = 400, max_eval_images: int = 400) -> dict:
    assert_ridoy()
    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    prototypes = _proto_dict(device)

    # Build training pairs from validation images that include unk_val and/or known
    ds = OpenImagesDetection("val")
    unk_index = _gt_maps("validation", cfg["unknown_val"])
    loader = DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate)

    xs, ys = [], []
    with torch.no_grad():
        for i, (images, targets) in enumerate(loader):
            if i >= max_train_images:
                break
            img = images[0].to(device)
            tgt = targets[0]
            out, scores = _score_image(model, img, prototypes, head=None)
            boxes = out["boxes"].cpu()
            if boxes.numel() == 0:
                continue
            # label: 1 if IoU>=0.5 with known GT, 0 if IoU>=0.5 with unknown GT, else skip hard FPs for training simplicity use 0
            from evaluation.known_metrics import box_iou

            known_gt = tgt["boxes"].cpu()
            oi_id = tgt.get("oi_id", "")
            _, h, w = img.shape
            unk_gt = torch.zeros(0, 4)
            if oi_id in unk_index:
                unk_gt = torch.tensor(
                    [[a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h] for a in unk_index[oi_id]],
                    dtype=torch.float32,
                )
            for j in range(boxes.shape[0]):
                y = 0.0
                if known_gt.numel():
                    iou_k = float(box_iou(boxes[j : j + 1], known_gt).max())
                    if iou_k >= 0.5:
                        y = 1.0
                if unk_gt.numel():
                    iou_u = float(box_iou(boxes[j : j + 1], unk_gt).max())
                    if iou_u >= 0.5:
                        y = 0.0
                xs.append(torch.stack([scores["sem"][j].cpu(), scores["rel"][j].cpu(), out["scores"][j].cpu()]))
                ys.append(y)

    if len(xs) < 50:
        raise RuntimeError(f"too few calib samples: {len(xs)}")

    X = torch.stack(xs)
    Y = torch.tensor(ys, dtype=torch.float32)
    head = CalibrationHead().to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    Xd, Yd = X.to(device), Y.to(device)
    head.train()
    for epoch in range(80):
        pred = head(Xd)
        loss = F.binary_cross_entropy(pred, Yd)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch % 20 == 0:
            print(f"[S4] epoch={epoch} loss={float(loss):.4f} n={len(ys)}")

    exp = PROJECT_ROOT / "experiments" / "oi" / "e5_calibrated"
    exp.mkdir(parents=True, exist_ok=True)
    ckpt = exp / "calibration_head_real.pt"
    torch.save({"state_dict": head.state_dict(), "n_samples": len(ys), "pos_rate": float(Y.mean())}, ckpt)

    # Ablation on unk-val images
    head.eval()
    metrics = {k: {"unk_localized": 0, "unk_gt": 0, "a_ose": 0} for k in ("e1", "e2", "e4", "e5")}
    # For e2/e4/e5: re-rank / re-threshold known confidence; A-OSE uses label still from detector
    # Proxy: count A-OSE when known-confidence (method score) > 0.5 on unknown GT matches
    n_eval = 0
    with torch.no_grad():
        for i, (images, targets) in enumerate(DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)):
            if n_eval >= max_eval_images:
                break
            img = images[0].to(device)
            tgt = targets[0]
            oi_id = tgt.get("oi_id", "")
            if oi_id not in unk_index:
                continue
            n_eval += 1
            _, h, w = img.shape
            ub = torch.tensor(
                [[a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h] for a in unk_index[oi_id]],
                dtype=torch.float32,
            )
            out, sc = _score_image(model, img, prototypes, head=head)
            # E1: detector scores/labels
            u1 = unknown_localization_counts(out["boxes"].cpu(), out["scores"].cpu(), out["labels"].cpu(), ub)
            for k in metrics["e1"]:
                metrics["e1"][k] += u1[k]
            # For E2/E4/E5: use method score as confidence; keep labels
            for name, score_t in (("e2", sc["e2"]), ("e4", sc["e4"]), ("e5", sc["e5"])):
                u = unknown_localization_counts(out["boxes"].cpu(), score_t.cpu(), out["labels"].cpu(), ub, score_thr=0.5)
                for k in metrics[name]:
                    metrics[name][k] += u[k]

    table = {"n_calib_samples": len(ys), "n_unk_eval_images": n_eval, "metrics": metrics, "checkpoint": str(ckpt)}
    # go/no-go rough: lower a_ose better among methods with similar localization
    write_json(PROJECT_ROOT / "experiments" / "oi" / "e4_combined" / "ablation_unkval.json", table)
    write_json(exp / "ablation_unkval.json", table)
    write_json(OUT / "s4_calibrate.json", table)
    print("[S4]", json.dumps(metrics, indent=2))
    return table


# -------------------- S5: frozen unk-test once --------------------

@torch.no_grad()
def step5_unk_test(max_images: int = 500) -> dict:
    assert_ridoy()
    freeze_flag = OUT / "e5_frozen.flag"
    freeze_flag.parent.mkdir(parents=True, exist_ok=True)
    freeze_flag.write_text("frozen\n", encoding="utf-8")

    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    prototypes = _proto_dict(device)
    head = CalibrationHead().to(device)
    ckpt = PROJECT_ROOT / "experiments" / "oi" / "e5_calibrated" / "calibration_head_real.pt"
    head.load_state_dict(torch.load(ckpt, map_location=device)["state_dict"])
    head.eval()

    # Eval on test split images that contain unk_test boxes
    unk_index = _gt_maps("test", cfg["unknown_test"])
    near_far = build_near_far_map(cfg)
    # Use test images via OpenImagesDetection known-only for loading images that exist;
    # iterate unk_index image ids directly
    from PIL import Image
    import torchvision.transforms.functional as TF

    img_dir = PROJECT_ROOT / "dataset" / "open_images_v7" / "images" / "test"
    metrics = {k: {"unk_localized": 0, "unk_gt": 0, "a_ose": 0} for k in ("e1", "e2", "e4", "e5")}
    near_m = {k: {"unk_localized": 0, "unk_gt": 0, "a_ose": 0} for k in ("e1", "e5")}
    far_m = {k: {"unk_localized": 0, "unk_gt": 0, "a_ose": 0} for k in ("e1", "e5")}

    ids = [iid for iid in sorted(unk_index) if (img_dir / f"{iid}.jpg").exists()][:max_images]
    for n, oi_id in enumerate(ids):
        img = TF.to_tensor(Image.open(img_dir / f"{oi_id}.jpg").convert("RGB")).to(device)
        _, h, w = img.shape
        rows = unk_index[oi_id]
        ub = torch.tensor([[a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h] for a in rows], dtype=torch.float32)
        out, sc = _score_image(model, img, prototypes, head=head)
        u1 = unknown_localization_counts(out["boxes"].cpu(), out["scores"].cpu(), out["labels"].cpu(), ub)
        for k in metrics["e1"]:
            metrics["e1"][k] += u1[k]
        for name, score_t in (("e2", sc["e2"]), ("e4", sc["e4"]), ("e5", sc["e5"])):
            u = unknown_localization_counts(out["boxes"].cpu(), score_t.cpu(), out["labels"].cpu(), ub, score_thr=0.5)
            for k in metrics[name]:
                metrics[name][k] += u[k]
        tag = near_far.get(rows[0]["name"], "far")
        bucket = near_m if tag == "near" else far_m
        for k in bucket["e1"]:
            bucket["e1"][k] += u1[k]
        u5 = unknown_localization_counts(out["boxes"].cpu(), sc["e5"].cpu(), out["labels"].cpu(), ub, score_thr=0.5)
        for k in bucket["e5"]:
            bucket["e5"][k] += u5[k]
        if n % 50 == 0:
            print(f"[S5] {n}/{len(ids)}")

    # Decision
    e5_a = metrics["e5"]["a_ose"]
    e2_a = metrics["e2"]["a_ose"]
    e4_a = metrics["e4"]["a_ose"]
    method_ok = e5_a < e2_a and e5_a < e4_a
    decision = "Tier_B_method_candidate" if method_ok else "Tier_A_analysis"
    result = {
        "step": "S5_unk_test_frozen",
        "n_images": len(ids),
        "metrics": metrics,
        "near": near_m,
        "far": far_m,
        "decision": decision,
        "note": "A-OSE lower is better in this proxy; known AP retention not re-measured here.",
    }
    write_json(OUT / "s5_unk_test.json", result)
    write_json(PROJECT_ROOT / "experiments" / "oi" / "e5_calibrated" / "unk_test_once.json", result)
    (PROJECT_ROOT / "docs" / "research_decision.md").write_text(
        f"# Research decision (S5)\n\n**{decision}**\n\n```json\n{json.dumps(result, indent=2)}\n```\n",
        encoding="utf-8",
    )
    print("[S5]", decision, metrics)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--step", required=True, choices=["s1", "s2", "s3", "s4", "s5", "all"])
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.step in ("s1", "all"):
        step1_e1_eval()
    if args.step in ("s2", "all"):
        step2_roi_prototypes()
    if args.step in ("s3", "all"):
        step3_reliability()
    if args.step in ("s4", "all"):
        step4_calibrate()
    if args.step in ("s5", "all"):
        step5_unk_test()


if __name__ == "__main__":
    main()

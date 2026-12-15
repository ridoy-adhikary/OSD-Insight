#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Fix E5 v3: joint thr sweep on unk-val A-OSE + known mAP retention + frozen unk-test."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

SRC_SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_SRC_ROOT.parent
sys.path.insert(0, str(SRC_SRC_ROOT))

from datasets.oi_detection import OpenImagesDetection  # noqa: E402
from evaluation.ap_metrics import known_map50  # noqa: E402
from evaluation.known_metrics import box_iou  # noqa: E402
from evaluation.research_pipeline import (  # noqa: E402
    OUT,
    _gt_maps,
    _proto_dict,
    _score_image,
    assert_ridoy,
    collate,
    load_model,
    write_json,
)
from evaluation.unknown_metrics import calibrated_osod_counts, unknown_localization_counts  # noqa: E402
from models.calibration_head import CalibrationHead  # noqa: E402

DET_THR = 0.3
random.seed(0)


def condition_aware_known_conf(sem, rel, score):
    return (rel * sem + (1.0 - rel) * score).clamp(0, 1)


def e5_known_conf(sem, rel, det_score, head):
    # Keep all tensors on the same device as det_score (usually CUDA).
    device = det_score.device
    sem = sem.to(device)
    rel = rel.to(device)
    det_score = det_score.to(device)
    base = condition_aware_known_conf(sem, rel, det_score)
    if head is None or sem.numel() == 0:
        return base
    head = head.to(device)
    gate = head(torch.stack([sem, rel, det_score], dim=-1))
    return (0.5 * base + 0.5 * gate).clamp(0, 1)


def collect_pairs(model, prototypes, cfg, device, max_images=900):
    ds = OpenImagesDetection("val")
    unk_index = _gt_maps("validation", cfg["unknown_val"])
    pos, neg = [], []
    with torch.no_grad():
        for i, (images, targets) in enumerate(DataLoader(ds, batch_size=1, shuffle=True, collate_fn=collate)):
            if i >= max_images:
                break
            img = images[0].to(device)
            tgt = targets[0]
            out, sc = _score_image(model, img, prototypes, head=None)
            boxes = out["boxes"].cpu()
            if boxes.numel() == 0:
                continue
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
                if float(out["scores"][j]) < DET_THR:
                    continue
                feat = torch.stack([sc["sem"][j].cpu(), sc["rel"][j].cpu(), out["scores"][j].cpu()])
                y = None
                if known_gt.numel() and float(box_iou(boxes[j : j + 1], known_gt).max()) >= 0.5:
                    y = 1.0
                if unk_gt.numel() and float(box_iou(boxes[j : j + 1], unk_gt).max()) >= 0.5:
                    y = 0.0
                if y is None:
                    continue
                (pos if y > 0.5 else neg).append(feat)
    return pos, neg


def train_head(pos, neg, device):
    if len(neg) < 5:
        raise RuntimeError(f"too few negatives: {len(neg)}")
    neg_bal = (neg * ((len(pos) // len(neg)) + 1))[: len(pos)]
    xs = pos + neg_bal
    ys = [1.0] * len(pos) + [0.0] * len(neg_bal)
    idx = list(range(len(xs)))
    random.shuffle(idx)
    X = torch.stack([xs[i] for i in idx]).to(device)
    Y = torch.tensor([ys[i] for i in idx], dtype=torch.float32, device=device)
    head = CalibrationHead(hidden=64).to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
    head.train()
    for epoch in range(150):
        sem, rel, sc = X[:, 0], X[:, 1], X[:, 2]
        base = condition_aware_known_conf(sem, rel, sc)
        pred = (0.5 * base + 0.5 * head(X)).clamp(1e-4, 1 - 1e-4)
        loss = F.binary_cross_entropy(pred, Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if epoch % 30 == 0:
            acc = ((pred > 0.5) == (Y > 0.5)).float().mean()
            print(f"[fix] epoch={epoch} loss={float(loss):.4f} acc={float(acc):.3f} pos={len(pos)} neg={len(neg)}")
    head.eval()
    return head


def eval_unk(model, prototypes, head, device, split, unk_names, max_images, known_thr):
    from PIL import Image
    import torchvision.transforms.functional as TF

    remote = "validation" if split in {"val", "validation"} else split
    unk_index = _gt_maps(remote, unk_names)
    img_dir = PROJECT_ROOT / "dataset" / "open_images_v7" / "images" / remote
    ids = [i for i in sorted(unk_index) if (img_dir / f"{i}.jpg").exists()]
    if max_images:
        ids = ids[:max_images]
    metrics = {k: {"unk_localized": 0, "unk_gt": 0, "a_ose": 0} for k in ("e1", "e2", "e4", "e5")}
    with torch.no_grad():
        for oi_id in ids:
            img = TF.to_tensor(Image.open(img_dir / f"{oi_id}.jpg").convert("RGB")).to(device)
            _, h, w = img.shape
            ub = torch.tensor(
                [[a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h] for a in unk_index[oi_id]],
                dtype=torch.float32,
            )
            out, sc = _score_image(model, img, prototypes, head=None)
            boxes, det_s, labels = out["boxes"].cpu(), out["scores"].cpu(), out["labels"].cpu()
            e5 = e5_known_conf(sc["sem"], sc["rel"], out["scores"], head).cpu()
            u1 = unknown_localization_counts(boxes, det_s, labels, ub, score_thr=DET_THR)
            for k in metrics["e1"]:
                metrics["e1"][k] += u1[k]
            for name, conf in (("e2", sc["e2"].cpu()), ("e4", sc["e4"].cpu()), ("e5", e5)):
                u = calibrated_osod_counts(boxes, det_s, labels, conf, ub, det_thr=DET_THR, known_thr=known_thr)
                for k in metrics[name]:
                    metrics[name][k] += u[k]
    for m in metrics.values():
        gt = max(1, m["unk_gt"])
        m["recall"] = m["unk_localized"] / gt
        m["a_ose_rate"] = m["a_ose"] / gt
    return metrics, len(ids)


@torch.no_grad()
def known_ap(model, prototypes, head, cfg, device, known_thr, max_images=350):
    ds = OpenImagesDetection("val")
    per_e1 = {i + 1: ([], [], []) for i in range(len(cfg["known"]))}
    per_e5 = {i + 1: ([], [], []) for i in range(len(cfg["known"]))}
    n = min(max_images, len(ds))
    for i, (images, targets) in enumerate(DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)):
        if i >= n:
            break
        img = images[0].to(device)
        tgt = targets[0]
        out, sc = _score_image(model, img, prototypes, head=None)
        e5 = e5_known_conf(sc["sem"], sc["rel"], out["scores"], head)
        keep1 = out["scores"] >= DET_THR
        keep5 = keep1 & (e5 >= known_thr)
        for cid in per_e1:
            gb = tgt["boxes"][tgt["labels"] == cid].cpu()
            b1, s1, l1 = out["boxes"][keep1].cpu(), out["scores"][keep1].cpu(), out["labels"][keep1].cpu()
            b5, s5, l5 = out["boxes"][keep5].cpu(), out["scores"][keep5].cpu(), out["labels"][keep5].cpu()
            per_e1[cid][0].append(b1[l1 == cid]); per_e1[cid][1].append(s1[l1 == cid]); per_e1[cid][2].append(gb)
            per_e5[cid][0].append(b5[l5 == cid]); per_e5[cid][1].append(s5[l5 == cid]); per_e5[cid][2].append(gb)
    e1, e5m = known_map50(per_e1), known_map50(per_e5)
    return {"e1_mAP50": e1["mAP50"], "e5_mAP50": e5m["mAP50"], "drop": e1["mAP50"] - e5m["mAP50"], "n": n}


def main():
    assert_ridoy()
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    model, cfg = load_model(device)
    prototypes = _proto_dict(device)

    print("[fix] collect pairs...")
    pos, neg = collect_pairs(model, prototypes, cfg, device)
    print(f"[fix] pos={len(pos)} neg={len(neg)}")
    head = train_head(pos, neg, device)
    exp = PROJECT_ROOT / "experiments" / "oi" / "e5_calibrated"
    exp.mkdir(parents=True, exist_ok=True)
    ckpt = exp / "calibration_head_fixed.pt"
    torch.save({"state_dict": head.state_dict(), "n_pos": len(pos), "n_neg": len(neg)}, ckpt)

    print("[fix] joint sweep (unk-val + known AP)...")
    candidates = []
    for thr in [round(x * 0.05, 2) for x in range(2, 19)]:
        unk_m, _ = eval_unk(model, prototypes, head, device, "validation", cfg["unknown_val"], 250, thr)
        kap = known_ap(model, prototypes, head, cfg, device, thr, max_images=250)
        e1, e5 = unk_m["e1"], unk_m["e5"]
        ok_rec = e5["recall"] >= 0.85 * e1["recall"]
        ok_ap = kap["drop"] <= 0.05
        # primary: among feasible, minimize a_ose_rate then maximize a_ose reduction vs e2
        feasible = ok_rec and ok_ap
        score = (
            (1000.0 if feasible else 0.0)
            - e5["a_ose_rate"]
            + 0.25 * max(0.0, unk_m["e2"]["a_ose_rate"] - e5["a_ose_rate"])
            - 0.5 * max(0.0, kap["drop"])
        )
        row = {"thr": thr, "feasible": feasible, "score": score, "unk": unk_m, "known": kap}
        candidates.append(row)
        print(
            f"[fix] thr={thr:.2f} feas={feasible} e5_aose={e5['a_ose_rate']:.3f} "
            f"e5_rec={e5['recall']:.3f} known_drop={kap['drop']:.3f} score={score:.3f}"
        )

    # pick best feasible; else best score overall (Tier A)
    feas = [c for c in candidates if c["feasible"]]
    best = max(feas or candidates, key=lambda c: c["score"])
    best_thr = best["thr"]
    print(f"[fix] selected thr={best_thr} feasible={best['feasible']}")

    print("[fix] frozen unk-test...")
    test_m, n_test = eval_unk(model, prototypes, head, device, "test", cfg["unknown_test"], 0, best_thr)
    # refresh known AP on larger set at chosen thr
    kap = known_ap(model, prototypes, head, cfg, device, best_thr, max_images=400)
    e1, e2, e4, e5 = test_m["e1"], test_m["e2"], test_m["e4"], test_m["e5"]
    method_ok = (
        best["feasible"]
        and e5["a_ose_rate"] + 1e-9 < e2["a_ose_rate"]
        and e5["a_ose_rate"] + 1e-9 < e4["a_ose_rate"]
        and e5["recall"] >= 0.85 * e1["recall"]
        and kap["drop"] <= 0.05
    )
    decision = "Tier_B_method_candidate" if method_ok else "Tier_A_analysis"
    result = {
        "best_thr": best_thr,
        "feasible_on_val": best["feasible"],
        "unk_val": best["unk"],
        "known_ap": kap,
        "unk_test": test_m,
        "n_test_images": n_test,
        "decision": decision,
        "checkpoint": str(ckpt),
        "candidates": [
            {"thr": c["thr"], "feasible": c["feasible"], "score": c["score"], "e5_aose": c["unk"]["e5"]["a_ose_rate"], "drop": c["known"]["drop"]}
            for c in candidates
        ],
    }
    write_json(OUT / "s6_fix_e5.json", result)
    write_json(exp / "fix_e5_result.json", result)
    (PROJECT_ROOT / "docs" / "research_decision.md").write_text(
        f"# Research decision (E5 fix v3 — joint constraints)\n\n**{decision}**\n\n"
        f"- thr={best_thr} (val feasible={best['feasible']})\n"
        f"- known mAP50 E1={kap['e1_mAP50']:.4f} E5={kap['e5_mAP50']:.4f} drop={kap['drop']:.4f}\n"
        f"- unk-test E1 rec/aose={e1['recall']:.3f}/{e1['a_ose_rate']:.3f}\n"
        f"- unk-test E5 rec/aose={e5['recall']:.3f}/{e5['a_ose_rate']:.3f}\n"
        f"- unk-test E2 aose={e2['a_ose_rate']:.3f} E4={e4['a_ose_rate']:.3f}\n\n"
        f"```json\n{json.dumps(result, indent=2)}\n```\n",
        encoding="utf-8",
    )
    gate_dir = PROJECT_ROOT / "docs" / "gates"
    gate_dir.mkdir(parents=True, exist_ok=True)
    (gate_dir / "s6.ok").write_text(
        json.dumps({"step": 6, "decision": decision, "best_thr": best_thr, "feasible": best["feasible"]}, indent=2) + "\n"
    )
    print("[fix] DONE", decision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""GPU cache builder for P3a: detections + d / u_sem / energy / r_pc.

Writes under experiments/phases/ only. Never touches unk-final-test.
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from implementation.c2.cutout_rpc import per_detection_rpc
from implementation.c2.signals import (
    detector_score,
    energy_score,
    prototype_cosine_scores,
    select_u_sem,
)
from implementation.data.splits import load_class_roles, load_protocol_constants
from implementation.p3a.model_io import detect, extract_roi_features, load_e1_detector
from implementation.p3a.pools import build_unk_pool, gt_xyxy_for_image, resolve_val_image

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CACHE_DIR = PROJECT_ROOT / "experiments" / "phases" / "p3a" / "cache"


def load_prototypes_ordered(device: torch.device) -> torch.Tensor:
    """Stack prototypes in Tier A known-class order (label 1..K)."""
    path = PROJECT_ROOT / "experiments" / "oi" / "e2_semantic" / "known_prototypes_roi.pt"
    blob = torch.load(path, map_location="cpu")
    proto_dict = blob["prototypes"]
    known = list(load_class_roles()["known"])
    mats = []
    for name in known:
        if name not in proto_dict:
            raise KeyError(f"missing prototype for known class {name}")
        mats.append(torch.as_tensor(proto_dict[name]).float().reshape(-1))
    return torch.stack(mats, dim=0).to(device)


def _peak_vram_mb(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    idx = device.index if device.index is not None else 0
    return float(torch.cuda.max_memory_allocated(idx) / (1024 * 1024))


@torch.no_grad()
def _process_image(
    model: torch.nn.Module,
    protos: torch.Tensor,
    img: torch.Tensor,
    *,
    det_thr: float,
    cutout_frac: float,
    rpc_batch: int,
    compute_rpc: bool,
) -> dict[str, Any]:
    device = next(model.parameters()).device
    det = detect(model, img, score_thresh=det_thr)
    boxes, scores, labels = det["boxes"], det["scores"], det["labels"]
    n = int(boxes.shape[0])
    empty = {
        "boxes": boxes.detach().cpu(),
        "scores": scores.detach().cpu(),
        "labels": labels.detach().cpu(),
        "d": torch.zeros(0),
        "u_sem_margin": torch.zeros(0),
        "u_sem_entropy": torch.zeros(0),
        "energy": torch.zeros(0),
        "r_pc": torch.zeros(0),
        "n_det": 0,
    }
    if n == 0:
        return empty

    d = detector_score(scores)
    feats = extract_roi_features(model, [img.to(device)], [boxes])[0]
    logits = model.roi_heads.box_predictor.cls_score(feats)
    energy = energy_score(logits)
    proto_scores = prototype_cosine_scores(feats, protos)
    u_m = select_u_sem(proto_scores, mode="margin")
    u_h = select_u_sem(proto_scores, mode="entropy")

    if compute_rpc:

        def feature_fn(im: torch.Tensor, bx: torch.Tensor) -> torch.Tensor:
            return extract_roi_features(model, [im.to(device)], [bx.to(device)])[0]

        r_pc = per_detection_rpc(
            img.to(device),
            boxes,
            feats,
            feature_fn,
            frac=cutout_frac,
            batch_size=rpc_batch,
        )
    else:
        r_pc = torch.ones(n, device=device)

    return {
        "boxes": boxes.detach().cpu(),
        "scores": scores.detach().cpu(),
        "labels": labels.detach().cpu(),
        "d": d.detach().cpu(),
        "u_sem_margin": u_m.detach().cpu(),
        "u_sem_entropy": u_h.detach().cpu(),
        "energy": energy.detach().cpu(),
        "r_pc": r_pc.detach().cpu(),
        "n_det": n,
    }


@torch.no_grad()
def build_unk_cache(
    pool_name: str,
    out_path: Path,
    *,
    device: torch.device,
    compute_rpc: bool = True,
    max_images: int | None = None,
) -> dict[str, Any]:
    consts = load_protocol_constants()
    det_thr = float(consts["det_thr"])
    cutout_frac = float(consts["cutout_frac"])
    rpc_batch = int(consts.get("rpc_batch_size") or 8)

    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        torch.cuda.set_device(idx)
        torch.cuda.reset_peak_memory_stats(idx)
        torch.cuda.synchronize(idx)

    t0 = time.perf_counter()
    model = load_e1_detector(device)
    protos = load_prototypes_ordered(device)
    pool = build_unk_pool("unknown_dev" if pool_name == "unk-dev" else "unknown_val")
    ids = list(pool.image_ids)
    if max_images is not None:
        ids = ids[: int(max_images)]

    rows: list[dict[str, Any]] = []
    for k, image_id in enumerate(ids):
        path = resolve_val_image(image_id)
        pil = Image.open(path).convert("RGB")
        img = to_tensor(pil)
        _, h, w = img.shape
        unk_gt = gt_xyxy_for_image(pool.anns_by_id[image_id], w, h)
        payload = _process_image(
            model,
            protos,
            img,
            det_thr=det_thr,
            cutout_frac=cutout_frac,
            rpc_batch=rpc_batch,
            compute_rpc=compute_rpc,
        )
        payload["image_id"] = image_id
        payload["unk_gt"] = unk_gt
        payload["hw"] = (int(h), int(w))
        rows.append(payload)
        if (k + 1) % 20 == 0 or (k + 1) == len(ids):
            print(f"[p3a-cache] {pool_name} {k+1}/{len(ids)} rpc={compute_rpc}", flush=True)

    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        torch.cuda.synchronize(idx)
    elapsed = time.perf_counter() - t0
    meta = {
        "pool": pool_name,
        "n_images": len(rows),
        "compute_rpc": compute_rpc,
        "det_thr": det_thr,
        "cutout_frac": cutout_frac,
        "elapsed_s": elapsed,
        "ms_per_image": 1000.0 * elapsed / max(len(rows), 1),
        "peak_vram_mb": _peak_vram_mb(device),
        "device": str(device),
        "seed": 0,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "rows": rows}, out_path)
    meta_path = out_path.with_suffix(".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


@torch.no_grad()
def build_known_val_cache(
    out_path: Path,
    *,
    device: torch.device,
    compute_rpc: bool = True,
    max_images: int | None = None,
) -> dict[str, Any]:
    """Known-val images via OpenImagesDetection (Tier A paths, read-only)."""
    import sys

    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from datasets.oi_detection import OpenImagesDetection
    from evaluation.research_pipeline import collate
    from torch.utils.data import DataLoader

    consts = load_protocol_constants()
    det_thr = float(consts["det_thr"])
    cutout_frac = float(consts["cutout_frac"])
    rpc_batch = int(consts.get("rpc_batch_size") or 8)

    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        torch.cuda.set_device(idx)
        torch.cuda.reset_peak_memory_stats(idx)
        torch.cuda.synchronize(idx)

    t0 = time.perf_counter()
    model = load_e1_detector(device)
    protos = load_prototypes_ordered(device)
    ds = OpenImagesDetection("val")
    n = len(ds) if max_images is None else min(int(max_images), len(ds))
    rows: list[dict[str, Any]] = []
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=collate)
    for i, (images, targets) in enumerate(loader):
        if i >= n:
            break
        img = images[0]
        tgt = targets[0]
        payload = _process_image(
            model,
            protos,
            img,
            det_thr=det_thr,
            cutout_frac=cutout_frac,
            rpc_batch=rpc_batch,
            compute_rpc=compute_rpc,
        )
        payload["gt_boxes"] = tgt["boxes"].cpu()
        payload["gt_labels"] = tgt["labels"].cpu()
        payload["oi_id"] = tgt.get("oi_id", "")
        rows.append(payload)
        if (i + 1) % 50 == 0 or (i + 1) == n:
            print(f"[p3a-cache] known-val {i+1}/{n} rpc={compute_rpc}", flush=True)

    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        torch.cuda.synchronize(idx)
    elapsed = time.perf_counter() - t0
    meta = {
        "pool": "known-val",
        "n_images": len(rows),
        "compute_rpc": compute_rpc,
        "det_thr": det_thr,
        "cutout_frac": cutout_frac,
        "elapsed_s": elapsed,
        "ms_per_image": 1000.0 * elapsed / max(len(rows), 1),
        "peak_vram_mb": _peak_vram_mb(device),
        "device": str(device),
        "seed": 0,
        "n_known_classes": len(load_class_roles()["known"]),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "rows": rows}, out_path)
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def measure_rpc_timing(
    *,
    device: torch.device,
    n_images: int = 30,
) -> dict[str, Any]:
    """Measure T_full vs T_\\r on the same unk-dev subset (R2.2.4 honesty)."""
    consts = load_protocol_constants()
    det_thr = float(consts["det_thr"])
    cutout_frac = float(consts["cutout_frac"])
    rpc_batch = int(consts.get("rpc_batch_size") or 8)
    pool = build_unk_pool("unknown_dev")
    ids = pool.image_ids[: max(1, int(n_images))]

    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        torch.cuda.set_device(idx)

    model = load_e1_detector(device)
    protos = load_prototypes_ordered(device)

    def run(compute_rpc: bool) -> tuple[float, float | None]:
        if device.type == "cuda":
            idx = device.index if device.index is not None else 0
            torch.cuda.reset_peak_memory_stats(idx)
            torch.cuda.synchronize(idx)
        t0 = time.perf_counter()
        for image_id in ids:
            img = to_tensor(Image.open(resolve_val_image(image_id)).convert("RGB"))
            _process_image(
                model,
                protos,
                img,
                det_thr=det_thr,
                cutout_frac=cutout_frac,
                rpc_batch=rpc_batch,
                compute_rpc=compute_rpc,
            )
        if device.type == "cuda":
            idx = device.index if device.index is not None else 0
            torch.cuda.synchronize(idx)
        return time.perf_counter() - t0, _peak_vram_mb(device)

    # Warmup once without RPC
    _ = run(False)
    t_nor, v_nor = run(False)
    t_full, v_full = run(True)
    ratio = float(t_full / max(t_nor, 1e-9))
    return {
        "n_images": len(ids),
        "T_full_s": t_full,
        "T_nor_s": t_nor,
        "T_full_over_T_nor": ratio,
        "ms_per_image_full": 1000.0 * t_full / len(ids),
        "ms_per_image_nor": 1000.0 * t_nor / len(ids),
        "peak_vram_mb_full": v_full,
        "peak_vram_mb_nor": v_nor,
        "device": str(device),
    }

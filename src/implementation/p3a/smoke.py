"""GPU / development-data smoke for P3a runner (not a full Stage-A experiment)."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from implementation.c2.cutout_rpc import per_detection_rpc
from implementation.c2.decision import c2_reject_mask
from implementation.c2.signals import detector_score, prototype_cosine_scores, select_u_sem
from implementation.p3a.dev_data import resolve_val_image, unk_dev_image_ids
from implementation.p3a.model_io import detect, extract_roi_features, load_e1_detector, load_prototype_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[3]


def _peak_vram_mb(device: torch.device) -> float | None:
    if device.type != "cuda":
        return None
    idx = device.index if device.index is not None else 0
    return float(torch.cuda.max_memory_allocated(idx) / (1024 * 1024))


def run_dev_smoke(
    *,
    n_images: int = 2,
    device: str | None = None,
    det_thr: float = 0.3,
    cutout_frac: float = 0.4,
    max_boxes_rpc: int = 4,
) -> dict[str, Any]:
    """
    Load E1 + prototypes; run detector on a few unk-dev validation images;
    compute d, u_sem (margin), and per-det r_pc for up to max_boxes_rpc boxes.
    Does NOT sweep thresholds, write FREEZE, or touch final-test.
    """
    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dev = torch.device(device)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("requested CUDA device but torch.cuda.is_available() is False")
        idx = dev.index if dev.index is not None else 0
        torch.cuda.set_device(idx)
        torch.cuda.reset_peak_memory_stats(idx)
        torch.cuda.synchronize(idx)

    t0 = time.perf_counter()
    model = load_e1_detector(dev)
    protos = load_prototype_matrix(dev)
    ids = unk_dev_image_ids()[: max(1, int(n_images))]
    per_image: list[dict[str, Any]] = []

    def feature_fn(img: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
        feats = extract_roi_features(model, [img.to(dev)], [boxes.to(dev)])[0]
        return feats

    for image_id in ids:
        path = resolve_val_image(image_id)
        pil = Image.open(path).convert("RGB")
        img = to_tensor(pil)  # [C,H,W] float 0-1
        det = detect(model, img, score_thresh=det_thr)
        boxes, scores, labels = det["boxes"], det["scores"], det["labels"]
        d = detector_score(scores)
        n = int(boxes.shape[0])
        u_sem = torch.zeros(0, device=dev)
        r_pc = torch.zeros(0, device=dev)
        n_rpc = 0
        if n > 0:
            feats = extract_roi_features(model, [img.to(dev)], [boxes])[0]
            proto_scores = prototype_cosine_scores(feats, protos)
            u_sem = select_u_sem(proto_scores, mode="margin")
            # Limit RPC cost in smoke
            n_rpc = min(n, int(max_boxes_rpc))
            r_pc_part = per_detection_rpc(
                img.to(dev),
                boxes[:n_rpc],
                feats[:n_rpc],
                feature_fn,
                frac=cutout_frac,
                batch_size=2,
            )
            r_pc = torch.zeros(n, device=dev)
            r_pc[:n_rpc] = r_pc_part
            # Pad remaining with 1.0 (not used for thr) so shapes align for demo reject
            if n_rpc < n:
                r_pc[n_rpc:] = 1.0
            _ = c2_reject_mask(d, u_sem, r_pc, tau_d=0.0, tau_s=0.0, tau_r=0.0)
        per_image.append(
            {
                "image_id": image_id,
                "path": str(path.relative_to(PROJECT_ROOT)),
                "n_det": n,
                "n_rpc_computed": n_rpc,
                "d_mean": float(d.mean()) if n else None,
                "u_sem_mean": float(u_sem.mean()) if n else None,
                "r_pc_mean_computed": float(r_pc[:n_rpc].mean()) if n_rpc else None,
            }
        )

    if dev.type == "cuda":
        idx = dev.index if dev.index is not None else 0
        torch.cuda.synchronize(idx)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    vram = _peak_vram_mb(dev)
    return {
        "ok": True,
        "device": str(dev),
        "cuda_available": torch.cuda.is_available(),
        "n_images": len(ids),
        "elapsed_ms": elapsed_ms,
        "ms_per_image": elapsed_ms / max(len(ids), 1),
        "peak_vram_mb": vram,
        "det_thr": det_thr,
        "cutout_frac": cutout_frac,
        "per_image": per_image,
        "note": "smoke only — not Stage-A thr selection",
    }

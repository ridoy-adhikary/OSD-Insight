"""P6 efficiency measurement harness (unk-dev only; no final-test; no LVIS).

Does not modify frozen model weights or detector source. Local process arms
mirror E1 / Energy / C2_nor / C2_full scoring cost on the same images.
"""
from __future__ import annotations

import os
import statistics
import time
from typing import Any, Literal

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
from implementation.data.splits import load_protocol_constants
from implementation.p3a.cache import load_prototypes_ordered
from implementation.p3a.model_io import detect, extract_roi_features, load_e1_detector
from implementation.p3a.pools import build_unk_pool, resolve_val_image

Method = Literal["e1", "energy", "c2_nor", "c2_full"]

METHODS: tuple[Method, ...] = ("e1", "energy", "c2_nor", "c2_full")


def _peak_vram(device: torch.device) -> dict[str, float | None]:
    if device.type != "cuda":
        return {"allocated_mb": None, "reserved_mb": None}
    idx = device.index if device.index is not None else 0
    return {
        "allocated_mb": float(torch.cuda.max_memory_allocated(idx) / (1024 * 1024)),
        "reserved_mb": float(torch.cuda.max_memory_reserved(idx) / (1024 * 1024)),
    }


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        torch.cuda.synchronize(idx)


def _reset_peak(device: torch.device) -> None:
    if device.type == "cuda":
        idx = device.index if device.index is not None else 0
        torch.cuda.set_device(idx)
        torch.cuda.reset_peak_memory_stats(idx)


@torch.no_grad()
def _process_arm(
    model: torch.nn.Module,
    protos: torch.Tensor,
    img: torch.Tensor,
    *,
    method: Method,
    det_thr: float,
    cutout_frac: float,
    rpc_batch: int,
) -> dict[str, float]:
    """Run one image for a method arm; return stage timings in milliseconds."""
    device = next(model.parameters()).device
    t_stages: dict[str, float] = {}

    t0 = time.perf_counter()
    det = detect(model, img, score_thresh=det_thr)
    boxes, scores, labels = det["boxes"], det["scores"], det["labels"]
    _sync(device)
    t_stages["forward_ms"] = (time.perf_counter() - t0) * 1000.0

    n = int(boxes.shape[0])
    t1 = time.perf_counter()
    _ = detector_score(scores)
    _sync(device)
    t_stages["e1_score_ms"] = (time.perf_counter() - t1) * 1000.0

    t_stages["roi_ms"] = 0.0
    t_stages["energy_score_ms"] = 0.0
    t_stages["c2_score_ms"] = 0.0
    t_stages["rpc_ms"] = 0.0

    if method == "e1":
        return t_stages

    # ROI features needed for Energy and C2 (not part of frozen detector API change)
    t2 = time.perf_counter()
    feats = extract_roi_features(model, [img.to(device)], [boxes])[0] if n else None
    logits = model.roi_heads.box_predictor.cls_score(feats) if n else None
    _sync(device)
    t_stages["roi_ms"] = (time.perf_counter() - t2) * 1000.0

    if method in ("energy", "c2_nor", "c2_full"):
        t3 = time.perf_counter()
        if n and logits is not None:
            _ = energy_score(logits)
        _sync(device)
        t_stages["energy_score_ms"] = (time.perf_counter() - t3) * 1000.0

    if method in ("c2_nor", "c2_full"):
        t4 = time.perf_counter()
        if n and feats is not None:
            proto_scores = prototype_cosine_scores(feats, protos)
            _ = select_u_sem(proto_scores, mode="margin")
        _sync(device)
        t_stages["c2_score_ms"] = (time.perf_counter() - t4) * 1000.0

    if method == "c2_full" and n and feats is not None:

        def feature_fn(im: torch.Tensor, bx: torch.Tensor) -> torch.Tensor:
            return extract_roi_features(model, [im.to(device)], [bx.to(device)])[0]

        t5 = time.perf_counter()
        _ = per_detection_rpc(
            img.to(device),
            boxes,
            feats,
            feature_fn,
            frac=cutout_frac,
            batch_size=rpc_batch,
        )
        _sync(device)
        t_stages["rpc_ms"] = (time.perf_counter() - t5) * 1000.0

    return t_stages


def _summarize(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {
            "mean": None,
            "median": None,
            "std": None,
            "min": None,
            "max": None,
            "p50": None,
            "p90": None,
            "p95": None,
        }
    xs = sorted(values)
    n = len(xs)

    def pct(p: float) -> float:
        if n == 1:
            return xs[0]
        i = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        return xs[i]

    return {
        "mean": float(statistics.fmean(xs)),
        "median": float(statistics.median(xs)),
        "std": float(statistics.stdev(xs)) if n >= 2 else 0.0,
        "min": float(xs[0]),
        "max": float(xs[-1]),
        "p50": float(pct(50)),
        "p90": float(pct(90)),
        "p95": float(pct(95)),
    }


def _proc_rss_mb() -> float | None:
    try:
        import psutil

        return float(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))
    except Exception:  # noqa: BLE001
        return None


def _proc_cpu_percent() -> float | None:
    try:
        import psutil

        # Non-blocking sample relative to previous call; caller primes once.
        return float(psutil.Process(os.getpid()).cpu_percent(interval=None))
    except Exception:  # noqa: BLE001
        return None


def measure_efficiency(
    *,
    device: torch.device,
    n_images: int = 30,
    n_reps: int = 5,
    n_warmup: int = 1,
    methods: tuple[Method, ...] = METHODS,
) -> dict[str, Any]:
    """Measure end-to-end efficiency for E1 / Energy / C2_nor / C2_full on unk-dev."""
    consts = load_protocol_constants()
    det_thr = float(consts["det_thr"])
    cutout_frac = float(consts["cutout_frac"])
    rpc_batch = int(consts.get("rpc_batch_size") or 8)

    pool = build_unk_pool("unknown_dev")
    ids = list(pool.image_ids[: max(1, int(n_images))])

    # Preload tensors once (decode outside timed loops for cleaner GPU timing;
    # also report an IO-inclusive note).
    images: list[torch.Tensor] = []
    for image_id in ids:
        images.append(to_tensor(Image.open(resolve_val_image(image_id)).convert("RGB")))

    model = load_e1_detector(device)
    protos = load_prototypes_ordered(device)

    try:
        import psutil

        proc = psutil.Process(os.getpid())
        proc.cpu_percent(interval=None)  # prime
        psutil_ok = True
    except Exception:  # noqa: BLE001
        proc = None
        psutil_ok = False

    # Warm-up (not timed)
    for _ in range(max(0, int(n_warmup))):
        for method in methods:
            for img in images:
                _process_arm(
                    model,
                    protos,
                    img,
                    method=method,
                    det_thr=det_thr,
                    cutout_frac=cutout_frac,
                    rpc_batch=rpc_batch,
                )

    per_method: dict[str, Any] = {}
    gpu_util_samples: list[dict[str, Any]] = []

    for method in methods:
        ms_per_image_reps: list[float] = []
        imgs_per_s_reps: list[float] = []
        vram_alloc_reps: list[float] = []
        vram_rsrv_reps: list[float] = []
        rss_peak_reps: list[float] = []
        cpu_samples: list[float] = []
        stage_sums = {
            "forward_ms": [],
            "roi_ms": [],
            "e1_score_ms": [],
            "energy_score_ms": [],
            "c2_score_ms": [],
            "rpc_ms": [],
        }

        for _rep in range(int(n_reps)):
            _reset_peak(device)
            rss0 = _proc_rss_mb()
            if psutil_ok and proc is not None:
                proc.cpu_percent(interval=None)

            _sync(device)
            t0 = time.perf_counter()
            stage_acc = {k: 0.0 for k in stage_sums}
            for img in images:
                st = _process_arm(
                    model,
                    protos,
                    img,
                    method=method,
                    det_thr=det_thr,
                    cutout_frac=cutout_frac,
                    rpc_batch=rpc_batch,
                )
                for k in stage_acc:
                    stage_acc[k] += float(st.get(k, 0.0))
            _sync(device)
            elapsed = time.perf_counter() - t0
            ms_img = 1000.0 * elapsed / max(len(images), 1)
            ms_per_image_reps.append(ms_img)
            imgs_per_s_reps.append(1000.0 / ms_img if ms_img > 0 else 0.0)

            vram = _peak_vram(device)
            if vram["allocated_mb"] is not None:
                vram_alloc_reps.append(float(vram["allocated_mb"]))
            if vram["reserved_mb"] is not None:
                vram_rsrv_reps.append(float(vram["reserved_mb"]))

            rss1 = _proc_rss_mb()
            if rss0 is not None and rss1 is not None:
                rss_peak_reps.append(max(rss0, rss1))
            elif rss1 is not None:
                rss_peak_reps.append(rss1)

            if psutil_ok and proc is not None:
                # short blocking sample for this rep
                cpu_samples.append(float(proc.cpu_percent(interval=0.05)))

            for k in stage_sums:
                stage_sums[k].append(stage_acc[k] / max(len(images), 1))

        per_method[method] = {
            "n_images": len(images),
            "n_reps": int(n_reps),
            "batch_size": 1,
            "ms_per_image": _summarize(ms_per_image_reps),
            "images_per_s": _summarize(imgs_per_s_reps),
            "peak_vram_allocated_mb": _summarize(vram_alloc_reps),
            "peak_vram_reserved_mb": _summarize(vram_rsrv_reps),
            "rss_mb": _summarize(rss_peak_reps) if rss_peak_reps else _summarize([]),
            "cpu_percent": _summarize(cpu_samples) if cpu_samples else _summarize([]),
            "stage_ms_per_image": {k: _summarize(v) for k, v in stage_sums.items()},
            "raw_ms_per_image_reps": ms_per_image_reps,
            "raw_images_per_s_reps": imgs_per_s_reps,
        }

    # Legacy fields for runner contract / P3a-style comparison
    c2f = per_method.get("c2_full", {})
    c2n = per_method.get("c2_nor", {})
    ms_full = (c2f.get("ms_per_image") or {}).get("mean")
    ms_nor = (c2n.get("ms_per_image") or {}).get("mean")
    v_full = (c2f.get("peak_vram_allocated_mb") or {}).get("mean")
    v_nor = (c2n.get("peak_vram_allocated_mb") or {}).get("mean")
    ratio = float(ms_full / ms_nor) if ms_full and ms_nor else None

    # GPU contention snapshot (best-effort; may be unavailable)
    contention: dict[str, Any] = {"source": None, "gpus": []}
    try:
        import subprocess

        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        rows = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                rows.append(
                    {
                        "index": int(parts[0]),
                        "name": parts[1],
                        "util_gpu_pct": float(parts[2]),
                        "mem_used_mb": float(parts[3]),
                        "mem_total_mb": float(parts[4]),
                    }
                )
        contention = {"source": "nvidia-smi", "gpus": rows}
        gpu_util_samples.append(contention)
    except Exception as exc:  # noqa: BLE001
        contention = {"source": "unavailable", "error": str(exc), "gpus": []}

    return {
        "source": "p6.measure_efficiency",
        "remeasured": True,
        "pool": "unknown_dev",
        "n_images": len(images),
        "n_reps": int(n_reps),
        "n_warmup": int(n_warmup),
        "device": str(device),
        "det_thr": det_thr,
        "cutout_frac": cutout_frac,
        "rpc_batch_size": rpc_batch,
        "timing_note": (
            "Images pre-decoded before timed loops; wall times are model+scoring "
            "on GPU with CUDA sync (decode excluded from timed section)."
        ),
        "psutil_available": psutil_ok,
        "methods": per_method,
        # Compatibility with prior rpc_timing schema / runner required keys
        "ms_per_image_full": ms_full,
        "ms_per_image_nor": ms_nor,
        "peak_vram_mb_full": v_full,
        "peak_vram_mb_nor": v_nor,
        "T_full_over_T_nor": ratio,
        "T_full_s": None,
        "T_nor_s": None,
        "gpu_contention": contention,
        "gpu_util_samples": gpu_util_samples,
        "final_test_accessed": False,
        "lvis_accessed": False,
    }

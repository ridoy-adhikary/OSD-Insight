"""CUDA device helpers for Tier B runners (single-GPU cuda:0 by design)."""
from __future__ import annotations

from typing import Any

import torch


DEFAULT_DEVICE = "cuda:0"


class CudaRequiredError(RuntimeError):
    """Raised when GPU execution is required but CUDA is unavailable."""


def resolve_device(device: str | None = None, *, require_gpu: bool = True) -> torch.device:
    """
    Resolve torch device. Default cuda:0.
    If require_gpu=True, never silently fall back to CPU.
    """
    spec = device or DEFAULT_DEVICE
    dev = torch.device(spec)
    if require_gpu:
        if dev.type != "cuda":
            raise CudaRequiredError(f"GPU required but device={spec!r} is not cuda")
        if not torch.cuda.is_available():
            raise CudaRequiredError(
                "GPU required but torch.cuda.is_available() is False "
                "(run unsandboxed on host; sandbox hides /dev/nvidia*)"
            )
        idx = dev.index if dev.index is not None else 0
        if idx >= torch.cuda.device_count():
            raise CudaRequiredError(f"requested cuda:{idx} but device_count={torch.cuda.device_count()}")
        torch.cuda.set_device(idx)
    return dev


def device_inventory() -> dict[str, Any]:
    return {
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
        "default_device": DEFAULT_DEVICE,
        "multi_gpu_supported": False,
        "note": "Workflow intentionally uses single GPU cuda:0",
    }

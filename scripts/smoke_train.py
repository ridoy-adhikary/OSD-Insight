#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Phase 0 smoke test: Faster R-CNN forward + short backward on GPU.

Does not require the Open Images download to be finished.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from models.detector import build_faster_rcnn, count_parameters  # noqa: E402

RIDOY_PREFIX = "/home/sda/Users/temp_user/.conda/envs/ridoy"


def main() -> int:
    exe = Path(sys.executable).resolve().as_posix()
    if RIDOY_PREFIX not in exe:
        raise SystemExit(f"ridoy env required, got {exe}")

    if not torch.cuda.is_available():
        raise SystemExit("CUDA required for smoke test")

    device = torch.device("cuda:0")
    print(f"[smoke] python={exe}")
    print(f"[smoke] torch={torch.__version__} device={device} gpus={torch.cuda.device_count()}")

    # Prefer pretrained weights; fall back if hub download/DNS fails (common on this server).
    # VSC_SMOKE_FAST=1 skips hub entirely (used by auto_pipeline Phase 0).
    import os
    import socket

    socket.setdefaulttimeout(15)
    if os.environ.get("VSC_SMOKE_FAST", "").strip() in {"1", "true", "yes"}:
        model = build_faster_rcnn(num_classes=21, pretrained=False).to(device)
        print("[smoke] VSC_SMOKE_FAST=1 → random init")
    else:
        try:
            model = build_faster_rcnn(num_classes=21, pretrained=True).to(device)
            print("[smoke] loaded COCO-pretrained weights")
        except Exception as exc:  # noqa: BLE001
            print(f"[smoke] pretrained download failed ({exc}); using random init")
            model = build_faster_rcnn(num_classes=21, pretrained=False).to(device)
    print(f"[smoke] params={count_parameters(model):,}")

    # Fake batch: 2 images, random boxes
    images = [torch.rand(3, 320, 320, device=device), torch.rand(3, 280, 400, device=device)]
    targets = [
        {
            "boxes": torch.tensor([[10.0, 10.0, 100.0, 120.0], [50.0, 40.0, 180.0, 200.0]], device=device),
            "labels": torch.tensor([1, 3], dtype=torch.int64, device=device),
        },
        {
            "boxes": torch.tensor([[20.0, 30.0, 90.0, 160.0]], device=device),
            "labels": torch.tensor([2], dtype=torch.int64, device=device),
        },
    ]

    model.train()
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.005, momentum=0.9)
    for step in range(3):
        loss_dict = model(images, targets)
        loss = sum(loss_dict.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        parts = {k: float(v) for k, v in loss_dict.items()}
        print(f"[smoke] step={step} loss={float(loss):.4f} {parts}")

    model.eval()
    with torch.no_grad():
        outs = model(images)
    print(f"[smoke] eval boxes example: {outs[0]['boxes'].shape}")
    print("[smoke] OK — Phase 0 GPU smoke train passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

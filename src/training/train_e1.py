#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""E1 closed-set Faster R-CNN baseline on Open Images known classes."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

SRC_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SRC_ROOT.parent
sys.path.insert(0, str(SRC_ROOT))

from datasets.oi_detection import OpenImagesDetection, load_oi_config  # noqa: E402
from models.detector import build_faster_rcnn  # noqa: E402

RIDOY_PREFIX = "/home/sda/Users/temp_user/.conda/envs/ridoy"


def collate_fn(batch):
    return tuple(zip(*batch))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-steps", type=int, default=0, help="0 = full epoch; >0 caps steps/epoch for smoke")
    p.add_argument("--out", type=str, default=str(PROJECT_ROOT / "checkpoints" / "e1_baseline.pt"))
    args = p.parse_args()

    exe = Path(sys.executable).resolve().as_posix()
    if RIDOY_PREFIX not in exe:
        raise SystemExit(f"ridoy required, got {exe}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required")

    cfg = load_oi_config()
    num_classes = len(cfg["known"]) + 1
    device = torch.device(args.device)

    ds = OpenImagesDetection("train")
    if len(ds) < 10:
        raise SystemExit(f"train dataset too small: {len(ds)}")
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        collate_fn=collate_fn,
    )

    try:
        model = build_faster_rcnn(num_classes=num_classes, pretrained=True)
        print("[e1] pretrained weights loaded")
    except Exception as exc:  # noqa: BLE001
        print(f"[e1] pretrained failed ({exc}); random init")
        model = build_faster_rcnn(num_classes=num_classes, pretrained=False)
    model.to(device)
    params = [x for x in model.parameters() if x.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, args.epochs // 3), gamma=0.1)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log = {"epochs": [], "num_train": len(ds), "num_classes": num_classes, "seed": 42}
    torch.manual_seed(42)

    model.train()
    for epoch in range(args.epochs):
        t0 = time.time()
        running = 0.0
        n = 0
        for step, (images, targets) in enumerate(loader):
            if args.max_steps and step >= args.max_steps:
                break
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) if torch.is_tensor(v) else v for k, v in t.items() if k != "oi_id"} for t in targets]
            # drop empty-box samples (torchvision can choke)
            keep_img, keep_tgt = [], []
            for im, tg in zip(images, targets):
                if tg["boxes"].numel() == 0:
                    continue
                keep_img.append(im)
                keep_tgt.append(tg)
            if not keep_img:
                continue
            loss_dict = model(keep_img, keep_tgt)
            loss = sum(loss_dict.values())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss)
            n += 1
            if step % 50 == 0:
                print(f"[e1] epoch={epoch} step={step} loss={float(loss):.4f}")
        sched.step()
        avg = running / max(1, n)
        log["epochs"].append({"epoch": epoch, "avg_loss": avg, "steps": n, "sec": round(time.time() - t0, 1)})
        print(f"[e1] epoch={epoch} avg_loss={avg:.4f} steps={n}")
        torch.save({"model": model.state_dict(), "epoch": epoch, "cfg_known": cfg["known"]}, out_path)

    meta = out_path.with_suffix(".json")
    meta.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8")
    print(f"[e1] saved {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

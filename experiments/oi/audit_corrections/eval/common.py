"""Shared loaders / IO for correction eval (does not write locked paths)."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from PIL import Image
import torchvision.transforms.functional as TF

ROOT = Path(__file__).resolve().parents[2]
AC = ROOT / "audit_corrections"
sys.path.insert(0, str(ROOT))

from datasets.oi_detection import OpenImagesDetection, index_annotations, load_oi_config  # noqa: E402
from evaluation.research_pipeline import assert_ridoy, collate, load_model, _proto_dict  # noqa: E402
from audit_corrections.scoring.score_image import load_calibration_head  # noqa: E402

DET_THR_DEFAULT = 0.3


def cfg_load() -> dict:
    return json.loads((AC / "configs" / "default.json").read_text())


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def meta_block(cfg: dict) -> dict:
    det = ROOT / cfg["checkpoints"]["detector"]
    head = ROOT / cfg["checkpoints"]["calibration_head"]
    proto = ROOT / cfg["checkpoints"]["prototypes"]
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": cfg["protocol"],
        "seed": cfg["seed"],
        "python": sys.executable,
        "checkpoint_sha256": {
            "detector": sha256_file(det),
            "calibration_head": sha256_file(head),
            "prototypes": sha256_file(proto),
        },
        "git_commit": None,
        "note": "Corrected eval; does not modify locked Tier A artifacts.",
    }


def setup(device: torch.device | None = None):
    assert_ridoy()
    cfg = cfg_load()
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, oi_cfg = load_model(device)
    prototypes = _proto_dict(device)
    head = load_calibration_head(ROOT / cfg["checkpoints"]["calibration_head"], device)
    return cfg, device, model, oi_cfg, prototypes, head


def unk_index_for(split: str, names: Sequence[str]) -> Dict[str, List[dict]]:
    remote = "validation" if split in {"val", "validation"} else split
    return index_annotations(remote, names)


def list_unk_ids(split: str, names: Sequence[str]) -> List[str]:
    remote = "validation" if split in {"val", "validation"} else split
    idx = unk_index_for(remote, names)
    img_dir = ROOT / "dataset" / "open_images_v7" / "images" / remote
    return [i for i in sorted(idx) if (img_dir / f"{i}.jpg").exists()]


def load_rgb(split: str, oi_id: str, device: torch.device) -> torch.Tensor:
    remote = "validation" if split in {"val", "validation"} else split
    path = ROOT / "dataset" / "open_images_v7" / "images" / remote / f"{oi_id}.jpg"
    return TF.to_tensor(Image.open(path).convert("RGB")).to(device)


def gt_boxes_px(anns: List[dict], h: int, w: int) -> torch.Tensor:
    return torch.tensor(
        [[a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h] for a in anns],
        dtype=torch.float32,
    )

"""Open Images V7 subset → torchvision detection format."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OI = PROJECT_ROOT / "dataset" / "open_images_v7"


def load_oi_config(path: Optional[Path] = None) -> dict:
    p = path or (OI / "classes.yaml")
    with p.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def known_class_to_id(cfg: dict) -> Dict[str, int]:
    # 1..K (0 = background for Faster R-CNN)
    return {name: i + 1 for i, name in enumerate(cfg["known"])}


def build_near_far_map(cfg: dict) -> Dict[str, str]:
    """Map unknown display name → 'near' or 'far'."""
    near = {p["unknown"]: "near" for p in cfg.get("near_pairs") or []}
    out: Dict[str, str] = {}
    for name in list(cfg.get("unknown_val") or []) + list(cfg.get("unknown_test") or []):
        out[name] = near.get(name, "far")
    return out


def _ann_csv_for_split(split: str) -> Path:
    # download.py writes: annotations/{train|validation|test}/filtered_bbox.csv
    name = "validation" if split in {"val", "validation"} else split
    candidates = [
        OI / "annotations" / name / "filtered_bbox.csv",
        OI / "annotations" / f"{name}_boxes.csv",
        OI / "splits" / f"{name}_boxes.csv",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"No boxes CSV for split={split}; looked in {candidates}")


def _image_dir(split: str) -> Path:
    name = "validation" if split in {"val", "validation"} else split
    d = OI / "images" / name
    if not d.is_dir():
        raise FileNotFoundError(f"Missing image dir {d}")
    return d


def index_annotations(
    split: str,
    allowed_names: Sequence[str],
    *,
    require_image: bool = True,
) -> Dict[str, List[dict]]:
    """image_id -> list of {name, xmin, ymin, xmax, ymax} in absolute pixels later."""
    csv_path = _ann_csv_for_split(split)
    allowed = set(allowed_names)
    by_id: Dict[str, List[dict]] = defaultdict(list)
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("DisplayName") or "").strip()
            if name not in allowed:
                continue
            by_id[row["ImageID"]].append(
                {
                    "name": name,
                    "xmin": float(row["XMin"]),
                    "ymin": float(row["YMin"]),
                    "xmax": float(row["XMax"]),
                    "ymax": float(row["YMax"]),
                }
            )
    if not require_image:
        return dict(by_id)
    img_dir = _image_dir(split)
    return {iid: boxes for iid, boxes in by_id.items() if (img_dir / f"{iid}.jpg").exists()}


class OpenImagesDetection(Dataset):
    """Known-class detection dataset (background not included in labels)."""

    def __init__(
        self,
        split: str = "train",
        *,
        transforms=None,
        cfg: Optional[dict] = None,
        class_names: Optional[Sequence[str]] = None,
    ) -> None:
        self.split = "validation" if split == "val" else split
        self.cfg = cfg or load_oi_config()
        self.transforms = transforms
        names = list(class_names) if class_names is not None else list(self.cfg["known"])
        self.class_to_id = {n: i + 1 for i, n in enumerate(names)}
        self.id_to_class = {v: k for k, v in self.class_to_id.items()}
        self.img_dir = _image_dir(self.split)
        indexed = index_annotations(self.split if split != "val" else "val", names)
        # fallback: try validation key if val CSV uses validation name
        if not indexed and split in {"val", "validation"}:
            try:
                indexed = index_annotations("validation", names)
            except FileNotFoundError:
                pass
        self.image_ids = sorted(indexed.keys())
        self.ann = indexed

    def __len__(self) -> int:
        return len(self.image_ids)

    def __getitem__(self, idx: int) -> Tuple[Any, dict]:
        iid = self.image_ids[idx]
        path = self.img_dir / f"{iid}.jpg"
        img = Image.open(path).convert("RGB")
        w, h = img.size
        boxes: List[List[float]] = []
        labels: List[int] = []
        for a in self.ann[iid]:
            cid = self.class_to_id.get(a["name"])
            if cid is None:
                continue
            boxes.append([a["xmin"] * w, a["ymin"] * h, a["xmax"] * w, a["ymax"] * h])
            labels.append(cid)
        if not boxes:
            # empty target — torchvision allows empty boxes
            target = {
                "boxes": torch.zeros((0, 4), dtype=torch.float32),
                "labels": torch.zeros((0,), dtype=torch.int64),
                "image_id": torch.tensor([idx]),
                "oi_id": iid,
            }
        else:
            target = {
                "boxes": torch.tensor(boxes, dtype=torch.float32),
                "labels": torch.tensor(labels, dtype=torch.int64),
                "image_id": torch.tensor([idx]),
                "oi_id": iid,
            }
        if self.transforms is not None:
            img, target = self.transforms(img, target)
        else:
            import torchvision.transforms.functional as F

            img = F.to_tensor(img)
        return img, target

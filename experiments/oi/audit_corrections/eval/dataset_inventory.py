#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Reconcile SUBSET_LOCK caps vs on-disk annotations (no split changes)."""

from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from audit_corrections.eval.common import AC, ROOT, write_json


def class_stats(split: str):
    path = ROOT / "dataset" / "open_images_v7" / "annotations" / split / "filtered_bbox.csv"
    boxes = Counter()
    images = defaultdict(set)
    with path.open() as f:
        for row in csv.DictReader(f):
            name = row["DisplayName"]
            boxes[name] += 1
            images[name].add(row["ImageID"])
    return boxes, {k: len(v) for k, v in images.items()}


def load_ids(split: str):
    p = ROOT / "dataset" / "open_images_v7" / "splits" / f"{split}_image_ids.txt"
    return set(p.read_text().split()) if p.exists() else set()


def main():
    cfg = yaml.safe_load((ROOT / "dataset" / "open_images_v7" / "classes.yaml").read_text())
    lock = {
        "documented_caps": {
            "max_images_per_class_train": cfg["limits"]["max_images_per_class_train"],
            "max_images_per_class_val": cfg["limits"]["max_images_per_class_val"],
            "max_images_per_class_test": cfg["limits"]["max_images_per_class_test"],
        },
        "cap_unit": "images_per_DisplayName_class (intended sampling cap, not categories or instances)",
        "twenty_five_five": "CATEGORY counts: 20 known / 5 unk_val / 5 unk_test",
    }
    tr, va, te = load_ids("train"), load_ids("validation"), load_ids("test")
    overlaps = {
        "train_val": len(tr & va),
        "train_test": len(tr & te),
        "val_test": len(va & te),
    }
    inventory = {"lock": lock, "split_id_counts": {"train": len(tr), "validation": len(va), "test": len(te)}, "overlaps": overlaps, "splits": {}}
    violations = []
    for split, cap_key, names_groups in [
        ("train", "max_images_per_class_train", [("known", cfg["known"]), ("unk_val", cfg["unknown_val"]), ("unk_test", cfg["unknown_test"])]),
        ("validation", "max_images_per_class_val", [("known", cfg["known"]), ("unk_val", cfg["unknown_val"]), ("unk_test", cfg["unknown_test"])]),
        ("test", "max_images_per_class_test", [("known", cfg["known"]), ("unk_val", cfg["unknown_val"]), ("unk_test", cfg["unknown_test"])]),
    ]:
        boxes, nimg = class_stats(split)
        cap = cfg["limits"][cap_key]
        split_info = {"cap": cap, "groups": {}}
        for gname, names in names_groups:
            rows = []
            for n in names:
                ni = nimg.get(n, 0)
                nb = boxes.get(n, 0)
                over = ni > cap
                if over and gname == "known":
                    # caps in SUBSET_LOCK primarily target the configured download for known/unk roles;
                    # report all exceedances
                    violations.append({"split": split, "class": n, "group": gname, "images": ni, "cap": cap, "boxes": nb})
                elif over:
                    violations.append({"split": split, "class": n, "group": gname, "images": ni, "cap": cap, "boxes": nb})
                rows.append({"class": n, "images": ni, "boxes": nb, "exceeds_cap": over})
            split_info["groups"][gname] = {
                "n_classes": len(names),
                "total_boxes": sum(boxes.get(n, 0) for n in names),
                "images_with_any": len(set().union(*[set() for _ in [0]])),  # placeholder fixed below
                "per_class": rows,
            }
            # fix images_with_any
            imgset = set()
            path = ROOT / "dataset" / "open_images_v7" / "annotations" / split / "filtered_bbox.csv"
            allowed = set(names)
            with path.open() as f:
                for row in csv.DictReader(f):
                    if row["DisplayName"] in allowed:
                        imgset.add(row["ImageID"])
            split_info["groups"][gname]["images_with_any"] = len(imgset)
        inventory["splits"][split] = split_info

    inventory["cap_violations"] = violations
    inventory["explanation"] = (
        "SUBSET_LOCK / classes.yaml limits are intended as download/sampling caps "
        "(max images per class). On disk, filtered_bbox.csv retains more images than "
        "those caps for several classes (e.g. Chair/Table on train). The 20/5/5 figure "
        "refers to CATEGORIES, not images. This inventory does NOT change the locked split."
    )
    inventory["recommendation"] = (
        "Either (a) update SUBSET_LOCK text to 'soft target / exceeded on disk' with this "
        "inventory attached, or (b) user-unlock and refilter — not done in this correction."
    )
    write_json(AC / "results" / "dataset_inventory.json", inventory)
    print(json.dumps({"violations": len(violations), "overlaps": overlaps}, indent=2))


if __name__ == "__main__":
    main()

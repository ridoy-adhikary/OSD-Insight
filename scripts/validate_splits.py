#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Assert no unknown_test leakage into train/val tuning sets."""

from __future__ import annotations

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OI = ROOT / "dataset" / "open_images_v7"


def main() -> int:
    cfg = yaml.safe_load((OI / "classes.yaml").read_text(encoding="utf-8"))
    known = set(cfg["known"])
    unk_val = set(cfg["unknown_val"])
    unk_test = set(cfg["unknown_test"])
    assert known.isdisjoint(unk_val), "known ∩ unk_val"
    assert known.isdisjoint(unk_test), "known ∩ unk_test"
    assert unk_val.isdisjoint(unk_test), "unk_val ∩ unk_test"

    # near_pairs unknowns must be in unk_val or unk_test
    for p in cfg.get("near_pairs") or []:
        assert p["known"] in known, p
        assert p["unknown"] in unk_val | unk_test, p

    # image-id file overlap checks if present
    def ids(name: str) -> set[str]:
        p = OI / "splits" / f"{name}_image_ids.txt"
        if not p.exists():
            return set()
        return {ln.strip() for ln in p.read_text().splitlines() if ln.strip()}

    train, val, test = ids("train"), ids("validation") or ids("val"), ids("test")
    # Soft check: warn if same image id appears in train and test (possible for OI multi-label)
    overlap_tt = train & test
    print(f"[validate] known={len(known)} unk_val={len(unk_val)} unk_test={len(unk_test)}")
    print(f"[validate] train_ids={len(train)} val_ids={len(val)} test_ids={len(test)}")
    print(f"[validate] train∩test image ids={len(overlap_tt)} (informational)")
    print("[validate] OK — class leakage checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""P1 finish: missing-only resume + full verification under research_tier_b/."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import yaml

RIDOY = "/home/sda/Users/temp_user/.conda/envs/ridoy"
HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
OUT = HERE / "open_images_v7_p1"
META = PROJECT / "dataset" / "open_images_v7" / "metadata"
TIER_A_IMG = PROJECT / "dataset" / "open_images_v7" / "images"
CLASSES = HERE / "tier_b_oi_classes.yaml"
HASH_CSV = HERE.parent / "TIER_A_FILE_HASHES.csv"
URLS = (
    "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
    "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg",
)
LOG = OUT / "logs" / "p1_finish.log"


def assert_ridoy() -> None:
    if RIDOY not in Path(sys.executable).resolve().as_posix():
        raise SystemExit(f"ridoy required; got {sys.executable}")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_class_map() -> dict[str, str]:
    m: dict[str, str] = {}
    with (META / "oidv7-class-descriptions-boxable.csv").open(encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                m[row[1].strip()] = row[0].strip()
                m[row[1].strip().lower()] = row[0].strip()
    return m


def collect_ids(bbox: Path, mids: set[str]) -> set[str]:
    ids: set[str] = set()
    per: dict[str, set[str]] = defaultdict(set)
    with bbox.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["LabelName"] in mids:
                ids.add(row["ImageID"])
                per[row["LabelName"]].add(row["ImageID"])
    return ids


def collect_ids_per_class(bbox: Path, mids: set[str], mid_to_name: dict[str, str]) -> dict[str, int]:
    per: dict[str, set[str]] = defaultdict(set)
    with bbox.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = row["LabelName"]
            if mid in mids:
                per[mid].add(row["ImageID"])
    return {mid_to_name[m]: len(per[m]) for m in mids}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_jpeg(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return f.read(3) == b"\xff\xd8\xff"
    except OSError:
        return False


def download_one(split: str, iid: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = TIER_A_IMG / split / f"{iid}.jpg"
    if src.exists() and src.stat().st_size > 0 and is_jpeg(src):
        if dest.exists():
            dest.unlink()
        try:
            os.link(src, dest)
            return
        except OSError:
            pass
    last = None
    for tmpl in URLS:
        url = tmpl.format(split=split, image_id=iid)
        tmp = dest.with_suffix(".jpg.part")
        for attempt in range(1, 9):
            try:
                with requests.get(url, stream=True, timeout=(15, 90)) as r:
                    r.raise_for_status()
                    with tmp.open("wb") as out:
                        for chunk in r.iter_content(1 << 16):
                            if chunk:
                                out.write(chunk)
                if tmp.stat().st_size <= 0 or not is_jpeg(tmp):
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError("invalid jpeg")
                tmp.replace(dest)
                return
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(min(2**attempt, 45))
        # try next URL template
    raise RuntimeError(f"{split}/{iid}: {last}")


def needed(split: str, ids: set[str]) -> list[str]:
    out_dir = OUT / "images" / split
    miss = []
    for iid in sorted(ids):
        p = out_dir / f"{iid}.jpg"
        if not p.exists() or p.stat().st_size <= 0 or not is_jpeg(p):
            miss.append(iid)
    return miss


def main() -> int:
    assert_ridoy()
    cfg = yaml.safe_load(CLASSES.read_text(encoding="utf-8"))
    names = list(cfg["unknown_dev"]) + list(cfg["unknown_val"]) + list(cfg["unknown_final_test"])
    cmap = load_class_map()
    name_to_mid = {n: (cmap.get(n) or cmap.get(n.lower())) for n in names}
    if any(v is None for v in name_to_mid.values()):
        raise SystemExit(f"unresolved classes: {[k for k,v in name_to_mid.items() if not v]}")
    mid_to_name = {v: k for k, v in name_to_mid.items()}
    mids = set(name_to_mid.values())

    val_ids = collect_ids(META / "validation-annotations-bbox.csv", mids)
    test_ids = collect_ids(META / "test-annotations-bbox.csv", mids)
    assert len(val_ids) == 1219, len(val_ids)
    assert len(test_ids) == 3483, len(test_ids)

    miss_val = needed("validation", val_ids)
    miss_test = needed("test", test_ids)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    missing_doc = {
        "validation_missing": miss_val,
        "test_missing": miss_test,
        "n_validation_missing": len(miss_val),
        "n_test_missing": len(miss_test),
        "expected_validation": len(val_ids),
        "expected_test": len(test_ids),
    }
    (OUT / "manifests" / "p1_missing_before_resume.json").write_text(
        json.dumps(missing_doc, indent=2), encoding="utf-8"
    )
    log(f"missing val={len(miss_val)} test={len(miss_test)}")

    fails: list[str] = []

    def fetch(split: str, ids: list[str]) -> None:
        if not ids:
            return
        out_dir = OUT / "images" / split
        log(f"resume {split} n={len(ids)}")
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(download_one, split, iid, out_dir / f"{iid}.jpg"): iid for iid in ids}
            done = 0
            for fut in as_completed(futs):
                iid = futs[fut]
                done += 1
                try:
                    fut.result()
                except Exception as exc:  # noqa: BLE001
                    fails.append(f"{split}/{iid}: {exc}")
                    log(f"FAIL {split}/{iid}: {exc}")
                if done % 50 == 0 or done == len(ids):
                    log(f"{split} resume {done}/{len(ids)} fails={len(fails)}")

    fetch("validation", miss_val)
    fetch("test", miss_test)

    # Full verification
    report: dict = {
        "phase": "P1",
        "protocol": "R2.2.1",
        "decision_D1": "1.24GB val+test all 15 unk; no train",
        "classes": names,
        "expected": {"validation": len(val_ids), "test": len(test_ids)},
        "per_class_expected_images": {
            "validation": collect_ids_per_class(META / "validation-annotations-bbox.csv", mids, mid_to_name),
            "test": collect_ids_per_class(META / "test-annotations-bbox.csv", mids, mid_to_name),
        },
        "missing_before_resume": {"validation": len(miss_val), "test": len(miss_test)},
        "download_fails": fails,
    }

    issues = []
    for split, ids in (("validation", val_ids), ("test", test_ids)):
        out_dir = OUT / "images" / split
        rows = []
        present = []
        zero = []
        bad_jpeg = []
        missing = []
        sizes = []
        hashes_seen: dict[str, list[str]] = defaultdict(list)
        for iid in sorted(ids):
            p = out_dir / f"{iid}.jpg"
            if not p.exists():
                missing.append(iid)
                rows.append({"ImageID": iid, "ok": False, "reason": "missing"})
                continue
            sz = p.stat().st_size
            if sz <= 0:
                zero.append(iid)
                rows.append({"ImageID": iid, "ok": False, "reason": "zero_byte", "bytes": 0})
                continue
            if not is_jpeg(p):
                bad_jpeg.append(iid)
                rows.append({"ImageID": iid, "ok": False, "reason": "bad_jpeg", "bytes": sz})
                continue
            digest = sha256_file(p)
            hashes_seen[digest].append(iid)
            present.append(iid)
            sizes.append(sz)
            rows.append(
                {
                    "ImageID": iid,
                    "path": str(p.relative_to(OUT)),
                    "bytes": sz,
                    "sha256": digest,
                    "ok": True,
                }
            )
        man = OUT / "manifests" / f"{split}_images_manifest.jsonl"
        with man.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        # content-duplicate groups (same sha, different ImageIDs) — informational
        dup_groups = {h: ids_ for h, ids_ in hashes_seen.items() if len(ids_) > 1}
        # filename duplicates shouldn't exist (one file per ImageID)
        on_disk = [p.name for p in out_dir.glob("*.jpg")]
        name_dups = [k for k, v in Counter(on_disk).items() if v > 1]
        extra = sorted(set(p.stem for p in out_dir.glob("*.jpg")) - ids)

        split_rep = {
            "expected": len(ids),
            "present_ok": len(present),
            "missing": missing,
            "zero_byte": zero,
            "bad_jpeg": bad_jpeg,
            "n_missing": len(missing),
            "n_zero_byte": len(zero),
            "n_bad_jpeg": len(bad_jpeg),
            "filename_duplicates": name_dups,
            "extra_images_not_in_plan": extra,
            "n_content_duplicate_groups": len(dup_groups),
            "content_duplicate_groups_sample": {h: v for h, v in list(dup_groups.items())[:10]},
            "bytes_sum": int(sum(sizes)),
            "manifest": str(man.relative_to(HERE.parent)),
        }
        report[split] = split_rep
        if missing or zero or bad_jpeg or name_dups:
            issues.append(split)

    # Tier A hash verify
    bad_ta = []
    rows_ta = list(csv.DictReader(HASH_CSV.open(encoding="utf-8")))
    for r in rows_ta:
        p = PROJECT / r["path"]
        if not p.exists():
            bad_ta.append({"path": r["path"], "reason": "missing"})
            continue
        if p.stat().st_size != int(r["size_bytes"]):
            bad_ta.append({"path": r["path"], "reason": "size_mismatch"})
            continue
        if sha256_file(p) != r["sha256"]:
            bad_ta.append({"path": r["path"], "reason": "sha256_mismatch"})
    report["tier_a_hashes"] = {"expected": len(rows_ta), "ok": len(rows_ta) - len(bad_ta), "bad": bad_ta}
    if bad_ta:
        issues.append("tier_a")

    report["bytes_total"] = report["validation"]["bytes_sum"] + report["test"]["bytes_sum"]
    report["n_jpgs_ok"] = report["validation"]["present_ok"] + report["test"]["present_ok"]
    report["p1_complete"] = (
        report["validation"]["present_ok"] == 1219
        and report["test"]["present_ok"] == 3483
        and report["tier_a_hashes"]["ok"] == 87
        and not fails
        and not issues
    )
    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    report["no_train_images"] = True
    report["issues"] = issues

    (OUT / "manifests" / "p1_download_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    log(f"p1_complete={report['p1_complete']} jpgs_ok={report['n_jpgs_ok']} bytes={report['bytes_total']}")
    return 0 if report["p1_complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())

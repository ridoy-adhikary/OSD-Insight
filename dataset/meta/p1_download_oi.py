#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""
Phase P1 — Open Images V7 download for Tier B unknown classes (R2.2.1 / D1).

Scope: validation + test images for the 15 Tier B unknown classes.
No training images. Writes only under research_tier_b/.
Does not modify dataset/open_images_v7/ (Tier A) except optional hardlink reuse.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import yaml

RIDOY = "/home/sda/Users/temp_user/.conda/envs/ridoy"
HERE = Path(__file__).resolve().parent
TB = HERE.parent
PROJECT = TB.parent
CLASSES_YAML = HERE / "tier_b_oi_classes.yaml"
OUT = HERE / "open_images_v7_p1"
META_SRC = PROJECT / "dataset" / "open_images_v7" / "metadata"
TIER_A_IMG = PROJECT / "dataset" / "open_images_v7" / "images"
# Prefer virtual-hosted S3 (resolves more reliably on this server than path-style).
OI_IMAGE_URLS = (
    "https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
    "https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg",
)
LOG = OUT / "logs" / "p1_download.log"


def assert_ridoy() -> None:
    if RIDOY not in Path(sys.executable).resolve().as_posix():
        raise SystemExit(f"ridoy required; got {sys.executable}")


def log(msg: str) -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def load_class_map(path: Path) -> dict[str, str]:
    m: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            mid, name = row[0].strip(), row[1].strip()
            m[name] = mid
            m[name.lower()] = mid
    return m


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path, retries: int = 8) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            headers = {}
            mode = "wb"
            if tmp.exists() and tmp.stat().st_size > 0:
                headers["Range"] = f"bytes={tmp.stat().st_size}-"
                mode = "ab"
            with requests.get(url, stream=True, timeout=(15, 90), headers=headers) as r:
                if r.status_code == 416:
                    tmp.replace(dest)
                    return
                r.raise_for_status()
                with tmp.open(mode) as out:
                    for chunk in r.iter_content(1 << 16):
                        if chunk:
                            out.write(chunk)
            tmp.replace(dest)
            if dest.stat().st_size <= 0:
                raise RuntimeError("empty file")
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(min(2**attempt, 45))
    raise RuntimeError(f"{url}: {last_err}")


def download_image(split_dir_name: str, image_id: str, dest: Path) -> None:
    last: Exception | None = None
    for tmpl in OI_IMAGE_URLS:
        url = tmpl.format(split=split_dir_name, image_id=image_id)
        try:
            download_url(url, dest)
            return
        except Exception as exc:  # noqa: BLE001
            last = exc
            continue
    raise RuntimeError(str(last))


def collect_ids(bbox_csv: Path, mids: set[str]) -> tuple[set[str], dict[str, set[str]]]:
    per: dict[str, set[str]] = defaultdict(set)
    with bbox_csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            mid = row["LabelName"]
            if mid in mids:
                per[mid].add(row["ImageID"])
    ids: set[str] = set()
    for s in per.values():
        ids |= s
    return ids, per


def ensure_image(split_dir_name: str, image_id: str, out_dir: Path) -> tuple[str, Path]:
    """Return (source, path). source in {existed, hardlink, downloaded}."""
    dest = out_dir / f"{image_id}.jpg"
    if dest.exists() and dest.stat().st_size > 0:
        return "existed", dest
    src = TIER_A_IMG / split_dir_name / f"{image_id}.jpg"
    if src.exists() and src.stat().st_size > 0:
        try:
            os.link(src, dest)
            return "hardlink", dest
        except OSError:
            # fall through to download / copy
            pass
    download_image(split_dir_name, image_id, dest)
    return "downloaded", dest


def main() -> None:
    assert_ridoy()
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--skip-sha256", action="store_true", help="Write presence manifest without hashing")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "images" / "validation").mkdir(parents=True, exist_ok=True)
    (OUT / "images" / "test").mkdir(parents=True, exist_ok=True)
    (OUT / "manifests").mkdir(parents=True, exist_ok=True)
    (OUT / "annotations").mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(CLASSES_YAML.read_text(encoding="utf-8"))
    names = list(cfg["unknown_dev"]) + list(cfg["unknown_val"]) + list(cfg["unknown_final_test"])
    assert len(names) == 15, names

    class_map = load_class_map(META_SRC / "oidv7-class-descriptions-boxable.csv")
    name_to_mid = {}
    for n in names:
        mid = class_map.get(n) or class_map.get(n.lower())
        if not mid:
            raise SystemExit(f"Unknown OI class: {n}")
        name_to_mid[n] = mid
    mid_to_name = {v: k for k, v in name_to_mid.items()}
    mids = set(name_to_mid.values())

    val_csv = META_SRC / "validation-annotations-bbox.csv"
    test_csv = META_SRC / "test-annotations-bbox.csv"
    val_ids, val_per = collect_ids(val_csv, mids)
    test_ids, test_per = collect_ids(test_csv, mids)

    plan = {
        "protocol": "R2.2.1",
        "decision": "D1 recommended 1.24GB; no train",
        "classes": names,
        "name_to_mid": name_to_mid,
        "validation_unique_images": len(val_ids),
        "test_unique_images": len(test_ids),
        "per_class_val_images": {mid_to_name[m]: len(val_per[m]) for m in mids},
        "per_class_test_images": {mid_to_name[m]: len(test_per[m]) for m in mids},
        "no_train": True,
        "soft_cap_enforced": False,
    }
    (OUT / "manifests" / "p1_download_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    log(f"plan val={len(val_ids)} test={len(test_ids)} classes={len(names)}")

    if args.verify_only:
        return

    # filtered bbox exports (Tier B classes only; all boxes on those images for Tier B mids)
    for split, bbox_path, ids in (
        ("validation", val_csv, val_ids),
        ("test", test_csv, test_ids),
    ):
        out_bbox = OUT / "annotations" / f"{split}_tier_b_unk_bbox.csv"
        with bbox_path.open(encoding="utf-8") as fin, out_bbox.open("w", encoding="utf-8", newline="") as fout:
            reader = csv.DictReader(fin)
            fields = list(reader.fieldnames or []) + ["DisplayName"]
            writer = csv.DictWriter(fout, fieldnames=fields)
            writer.writeheader()
            for row in reader:
                if row["ImageID"] not in ids:
                    continue
                if row["LabelName"] not in mids:
                    continue
                row = dict(row)
                row["DisplayName"] = mid_to_name[row["LabelName"]]
                writer.writerow(row)
        log(f"wrote {out_bbox}")

    stats = {"validation": defaultdict(int), "test": defaultdict(int)}
    fails: list[str] = []

    def run_split(split_name: str, ids: set[str]) -> None:
        out_dir = OUT / "images" / split_name
        id_list = sorted(ids)
        log(f"start {split_name} n={len(id_list)}")

        def one(iid: str) -> tuple[str, str]:
            src, _ = ensure_image(split_name, iid, out_dir)
            return iid, src

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(one, i): i for i in id_list}
            done = 0
            for fut in as_completed(futs):
                iid = futs[fut]
                done += 1
                try:
                    _, src = fut.result()
                    stats[split_name][src] += 1
                    stats[split_name]["ok"] += 1
                except Exception as exc:  # noqa: BLE001
                    stats[split_name]["fail"] += 1
                    fails.append(f"{split_name}/{iid}: {exc}")
                    log(f"FAIL {split_name}/{iid}: {exc}")
                if done % 100 == 0 or done == len(id_list):
                    log(f"{split_name} {done}/{len(id_list)} ok={stats[split_name]['ok']} fail={stats[split_name]['fail']}")

    run_split("validation", val_ids)
    run_split("test", test_ids)

    # manifests (sha256 optional — large trees are slow)
    for split_name, ids in (("validation", val_ids), ("test", test_ids)):
        rows = []
        out_dir = OUT / "images" / split_name
        for iid in sorted(ids):
            p = out_dir / f"{iid}.jpg"
            if not p.exists() or p.stat().st_size <= 0:
                rows.append({"ImageID": iid, "path": str(p.relative_to(OUT)), "ok": False})
                continue
            row = {
                "ImageID": iid,
                "path": str(p.relative_to(OUT)),
                "bytes": p.stat().st_size,
                "ok": True,
            }
            if not args.skip_sha256:
                row["sha256"] = sha256_file(p)
            rows.append(row)
        man = OUT / "manifests" / f"{split_name}_images_manifest.jsonl"
        with man.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        ok_n = sum(1 for r in rows if r.get("ok"))
        log(f"manifest {split_name}: ok={ok_n}/{len(rows)} -> {man}")

    summary = {
        "plan": plan,
        "stats": {k: dict(v) for k, v in stats.items()},
        "n_fails": len(fails),
        "fails_sample": fails[:50],
        "bytes_total": sum(p.stat().st_size for p in (OUT / "images").rglob("*.jpg")),
        "n_jpgs": sum(1 for _ in (OUT / "images").rglob("*.jpg")),
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (OUT / "manifests" / "p1_download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"done bytes={summary['bytes_total']} jpgs={summary['n_jpgs']} fails={len(fails)}")
    if fails:
        sys.exit(2)


if __name__ == "__main__":
    main()

#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""
Open Images V7 downloader — PRIMARY dataset for VSC-OSOD.

Env lock: ridoy only.
Safety: does NOT download images unless you pass --download.
Default actions are status / validate / dry-run planning.

Examples:
  python dataset/open_images_v7/download.py status
  python dataset/open_images_v7/download.py validate
  python dataset/open_images_v7/download.py prepare --split train --dry-run
  python dataset/open_images_v7/download.py prepare --split train --download
  python dataset/open_images_v7/download.py auto --download   # train+val+test, resume-safe

Prefer launching via auto_download.sh so the job survives laptop/SSH disconnect.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[1]
CLASSES_YAML = ROOT / "classes.yaml"
META_DIR = ROOT / "metadata"
IMG_DIR = ROOT / "images"
ANN_DIR = ROOT / "annotations"
SPLITS_DIR = ROOT / "splits"
LOG_DIR = ROOT / "logs"
STATE_FILE = LOG_DIR / "auto_state.json"

RIDOY_PREFIX = "/home/sda/Users/temp_user/.conda/envs/ridoy"

OI_URLS = {
    "class_descriptions": "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv",
    "hierarchy": "https://storage.googleapis.com/openimages/v7/oidv7-classes-hierarchy.json",
    "train_bbox": "https://storage.googleapis.com/openimages/v6/oidv6-train-annotations-bbox.csv",
    "val_bbox": "https://storage.googleapis.com/openimages/v5/validation-annotations-bbox.csv",
    "test_bbox": "https://storage.googleapis.com/openimages/v5/test-annotations-bbox.csv",
}
OI_IMAGE_BASE = "https://s3.amazonaws.com/open-images-dataset"


def assert_ridoy() -> None:
    exe = Path(sys.executable).resolve().as_posix()
    if RIDOY_PREFIX not in exe:
        raise SystemExit(
            f"ERROR: ridoy env required.\n  now: {exe}\n  Fix: source scripts/use_ridoy.sh"
        )


def ensure_dirs() -> None:
    for p in (META_DIR, IMG_DIR, ANN_DIR, SPLITS_DIR, LOG_DIR):
        p.mkdir(parents=True, exist_ok=True)


def write_state(update: dict) -> None:
    ensure_dirs()
    state = {}
    if STATE_FILE.exists():
        try:
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            state = {}
    state.update(update)
    state["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def human_bytes(n: float) -> str:
    v = float(n)
    for u in ("B", "KB", "MB", "GB", "TB"):
        if v < 1024 or u == "TB":
            return f"{v:.2f} {u}"
        v /= 1024.0
    return f"{n} B"


def dir_size(path: Path) -> int:
    total = 0
    if not path.exists():
        return 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += (Path(root) / f).stat().st_size
            except OSError:
                pass
    return total


def free_bytes(path: Path) -> int:
    st = os.statvfs(str(path))
    return st.f_bavail * st.f_frsize


def load_cfg(path: Path = CLASSES_YAML) -> dict:
    import yaml

    if not path.exists():
        raise SystemExit(f"Missing class config: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def download_file(url: str, dest: Path, *, force: bool = False, retries: int = 5) -> Path:
    """Resume-aware download using requests (more reliable SSL on this server)."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        print(f"[skip] {dest.name} ({human_bytes(dest.stat().st_size)})")
        return dest

    tmp = dest.with_suffix(dest.suffix + ".partial")
    headers = {"User-Agent": "VSC-OSOD-OI-downloader/1.1"}
    last_err: Optional[Exception] = None

    for attempt in range(1, retries + 1):
        try:
            existing = tmp.stat().st_size if tmp.exists() else 0
            h = dict(headers)
            if existing > 0:
                h["Range"] = f"bytes={existing}-"
            with requests.get(url, headers=h, stream=True, timeout=120) as resp:
                # If server ignores Range and returns 200, restart file
                if existing > 0 and resp.status_code == 200:
                    existing = 0
                    mode = "wb"
                elif resp.status_code in (200, 206):
                    mode = "ab" if existing > 0 and resp.status_code == 206 else "wb"
                    if mode == "wb":
                        existing = 0
                else:
                    resp.raise_for_status()
                    mode = "wb"
                    existing = 0

                total_header = resp.headers.get("Content-Length")
                # For 206, Content-Length is remaining; Content-Range has full size
                cr = resp.headers.get("Content-Range")  # bytes a-b/total
                total_i = None
                if cr and "/" in cr:
                    try:
                        total_i = int(cr.rsplit("/", 1)[1])
                    except ValueError:
                        total_i = None
                elif total_header and total_header.isdigit():
                    total_i = int(total_header) + (existing if resp.status_code == 206 else 0)

                done = existing
                t0 = time.time()
                with tmp.open(mode) as out:
                    for buf in resp.iter_content(chunk_size=1 << 20):
                        if not buf:
                            continue
                        out.write(buf)
                        done += len(buf)
                        if total_i:
                            pct = 100.0 * done / total_i
                            spd = (done - existing) / max(time.time() - t0, 1e-6)
                            print(
                                f"\r[dl] {dest.name}: {pct:5.1f}% "
                                f"{human_bytes(done)}/{human_bytes(total_i)} ({human_bytes(spd)}/s)",
                                end="",
                                flush=True,
                            )
            print()
            tmp.replace(dest)
            return dest
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            print(f"[warn] attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(f"download failed: {url} ({last_err})")


def fetch_metadata(*, force: bool = False, class_only: bool = False) -> Dict[str, Path]:
    ensure_dirs()
    if class_only:
        keys = ["class_descriptions"]
    else:
        # hierarchy is optional (often flaky); required pieces are class + bbox csvs
        keys = ["class_descriptions", "train_bbox", "val_bbox", "test_bbox"]
    out = {}
    for key in keys:
        url = OI_URLS[key]
        dest = META_DIR / Path(url).name
        download_file(url, dest, force=force)
        out[key] = dest
    # best-effort hierarchy
    if not class_only:
        try:
            hurl = OI_URLS["hierarchy"]
            hdest = META_DIR / Path(hurl).name
            download_file(hurl, hdest, force=force, retries=2)
            out["hierarchy"] = hdest
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] hierarchy skipped: {exc}", file=sys.stderr)
    return out


def load_class_map(class_csv: Path) -> Dict[str, str]:
    m: Dict[str, str] = {}
    with class_csv.open("r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            mid, name = row[0].strip(), row[1].strip()
            m[name] = mid
            m[name.lower()] = mid
    return m


def all_display_names(class_map: Dict[str, str]) -> Sequence[str]:
    return sorted({k for k in class_map if not k.startswith("/m/") and k != k.lower()})


def resolve_names(names: Sequence[str], class_map: Dict[str, str]) -> Dict[str, str]:
    resolved, missing = {}, []
    for n in names:
        mid = class_map.get(n) or class_map.get(n.lower())
        if mid is None:
            missing.append(n)
        else:
            resolved[n] = mid
    if missing:
        raise SystemExit(
            "Invalid Open Images class name(s):\n  - "
            + "\n  - ".join(missing)
            + "\nFix classes.yaml or search: python download.py list-classes --query ..."
        )
    return resolved


def filter_image_ids(bbox_csv: Path, mids: Set[str], max_per_class: int) -> Tuple[Set[str], Dict[str, int]]:
    per: Dict[str, Set[str]] = defaultdict(set)
    with bbox_csv.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mid = row["LabelName"]
            if mid not in mids:
                continue
            if len(per[mid]) < max_per_class:
                per[mid].add(row["ImageID"])
    counts = {k: len(v) for k, v in per.items()}
    ids: Set[str] = set()
    for s in per.values():
        ids |= s
    return ids, counts


def image_url(split: str, image_id: str) -> str:
    remote = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}[split]
    return f"{OI_IMAGE_BASE}/{remote}/{image_id}.jpg"


def export_boxes(bbox_csv: Path, image_ids: Set[str], mid_to_name: Dict[str, str], out_csv: Path) -> int:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with bbox_csv.open("r", encoding="utf-8") as fin, out_csv.open("w", encoding="utf-8", newline="") as fout:
        reader = csv.DictReader(fin)
        fields = list(reader.fieldnames or []) + ["DisplayName"]
        writer = csv.DictWriter(fout, fieldnames=fields)
        writer.writeheader()
        for row in reader:
            if row["ImageID"] not in image_ids:
                continue
            row = dict(row)
            row["DisplayName"] = mid_to_name.get(row["LabelName"], row["LabelName"])
            writer.writerow(row)
            n += 1
    return n


def download_images(split: str, image_ids: Iterable[str], *, workers: int = 8) -> Tuple[int, int]:
    split_name = "validation" if split in {"val", "validation"} else split
    out_dir = IMG_DIR / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = list(image_ids)
    ok = fail = 0

    def one(img_id: str) -> bool:
        dest = out_dir / f"{img_id}.jpg"
        if dest.exists() and dest.stat().st_size > 0:
            return True
        download_file(image_url(split_name, img_id), dest)
        return True

    print(f"[oi] downloading {len(ids)} images -> {out_dir}")
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, i): i for i in ids}
        for n, fut in enumerate(as_completed(futs), 1):
            try:
                fut.result()
                ok += 1
            except Exception as exc:  # noqa: BLE001
                fail += 1
                print(f"[fail] {futs[fut]}: {exc}", file=sys.stderr)
            if n % 25 == 0 or n == len(ids):
                print(f"[oi] {n}/{len(ids)} ok={ok} fail={fail}")
    return ok, fail


# -------------------- commands --------------------

def cmd_status(_: argparse.Namespace) -> None:
    assert_ridoy()
    ensure_dirs()
    print("=== Open Images V7 (PRIMARY) ===")
    print(f"root: {ROOT}")
    print(f"used: {human_bytes(dir_size(ROOT))}")
    print(f"free: {human_bytes(free_bytes(ROOT))}")
    for sub in ("metadata", "images", "annotations", "splits"):
        print(f"  - {sub}: {human_bytes(dir_size(ROOT / sub))}")
    cfg = load_cfg()
    print(f"classes.yaml known={len(cfg.get('known') or [])} "
          f"unk_val={len(cfg.get('unknown_val') or [])} "
          f"unk_test={len(cfg.get('unknown_test') or [])}")


def cmd_list_classes(args: argparse.Namespace) -> None:
    assert_ridoy()
    meta = fetch_metadata(force=False, class_only=True)
    class_map = load_class_map(meta["class_descriptions"])
    q = (args.query or "").lower()
    shown = 0
    for name in all_display_names(class_map):
        if q and q not in name.lower():
            continue
        print(f"{name}\t{class_map[name]}")
        shown += 1
        if args.limit and shown >= args.limit:
            break
    print(f"[oi] listed {shown}")


def cmd_validate(_: argparse.Namespace) -> None:
    assert_ridoy()
    cfg = load_cfg()
    meta = fetch_metadata(force=False, class_only=True)
    class_map = load_class_map(meta["class_descriptions"])
    groups = {
        "known": cfg.get("known") or [],
        "unknown_val": cfg.get("unknown_val") or [],
        "unknown_test": cfg.get("unknown_test") or [],
    }
    # leakage check
    k, uv, ut = set(groups["known"]), set(groups["unknown_val"]), set(groups["unknown_test"])
    leak = (k & uv) | (k & ut) | (uv & ut)
    if leak:
        raise SystemExit(f"Class leakage across splits: {sorted(leak)}")
    for g, names in groups.items():
        resolved = resolve_names(names, class_map)
        print(f"[ok] {g}: {len(resolved)} classes")
        for n, mid in resolved.items():
            print(f"  - {n} -> {mid}")
    print("[ok] classes.yaml validates against Open Images boxable names")


def cmd_prepare(args: argparse.Namespace) -> None:
    assert_ridoy()
    ensure_dirs()
    cfg = load_cfg(Path(args.config) if args.config else CLASSES_YAML)
    limits = cfg.get("limits") or {}
    split = args.split
    max_per = args.max_per_class
    if max_per is None:
        key = {
            "train": "max_images_per_class_train",
            "val": "max_images_per_class_val",
            "validation": "max_images_per_class_val",
            "test": "max_images_per_class_test",
        }[split]
        max_per = int(limits.get(key, 100))
    max_gb = float(args.max_total_gb if args.max_total_gb is not None else limits.get("max_total_gb", 40))

    used = dir_size(ROOT)
    print(f"[disk] used={human_bytes(used)} free={human_bytes(free_bytes(ROOT))} budget={max_gb} GB")
    if used > max_gb * (1 << 30) and not args.force:
        raise SystemExit("Over budget; pass --force to continue.")

    # Always need class list; bbox metadata needed for prepare
    print("[oi] ensuring metadata ...")
    meta = fetch_metadata(force=args.force_meta, class_only=False)
    class_map = load_class_map(meta["class_descriptions"])

    if args.classes == "all_configured":
        names = list(cfg.get("known") or []) + list(cfg.get("unknown_val") or []) + list(cfg.get("unknown_test") or [])
    elif args.classes == "known":
        names = list(cfg.get("known") or [])
    elif args.classes == "unknown":
        names = list(cfg.get("unknown_val") or []) + list(cfg.get("unknown_test") or [])
    else:
        names = [x.strip() for x in args.classes.split(",") if x.strip()]
    # unique
    uniq, seen = [], set()
    for n in names:
        if n not in seen:
            uniq.append(n)
            seen.add(n)

    resolved = resolve_names(uniq, class_map)
    mid_to_name = {m: n for n, m in resolved.items()}
    bbox_key = {"train": "train_bbox", "val": "val_bbox", "validation": "val_bbox", "test": "test_bbox"}[split]
    bbox_csv = meta[bbox_key]

    print(f"[oi] scanning {bbox_csv.name} max_per_class={max_per} ...")
    image_ids, counts = filter_image_ids(bbox_csv, set(resolved.values()), max_per)
    split_name = "validation" if split in {"val", "validation"} else split

    manifest = {
        "dataset": "open_images_v7",
        "role": "primary",
        "split": split_name,
        "classes": resolved,
        "max_per_class": max_per,
        "num_images": len(image_ids),
        "per_class_image_counts": {mid_to_name[m]: counts.get(m, 0) for m in resolved.values()},
        "config": str(CLASSES_YAML),
    }
    man_path = SPLITS_DIR / f"{split_name}_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (SPLITS_DIR / f"{split_name}_image_ids.txt").write_text("\n".join(sorted(image_ids)) + "\n", encoding="utf-8")
    print(f"[oi] selected {len(image_ids)} images; wrote {man_path}")
    for mid, c in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  - {mid_to_name.get(mid, mid)}: {c}")

    if args.dry_run or not args.download:
        print("[oi] DRY PLAN only — no images downloaded.")
        print("     Re-run with --download to fetch images (explicit).")
        return

    ok, fail = download_images(split_name, image_ids, workers=args.workers)
    out_boxes = ANN_DIR / split_name / "filtered_bbox.csv"
    n_boxes = export_boxes(bbox_csv, image_ids, mid_to_name, out_boxes)
    print(f"[oi] boxes={n_boxes} -> {out_boxes}")
    print(f"[oi] done ok={ok} fail={fail}; dir={human_bytes(dir_size(ROOT))}")

    write_state({"last_split": split_name, "last_ok": ok, "last_fail": fail})

    # best-effort activity log
    try:
        rec = PROJECT_ROOT / "project_records" / "auto_recorder.py"
        if rec.exists():
            import subprocess

            subprocess.run(
                [sys.executable, str(rec), "note", f"OI {split_name} download ok={ok} fail={fail}"],
                check=False,
            )
    except Exception:
        pass


def cmd_auto(args: argparse.Namespace) -> None:
    """Download train → val → test with retries; resume-safe if restarted."""
    assert_ridoy()
    ensure_dirs()
    if not args.download:
        raise SystemExit("auto requires --download (refuses to run as dry-only daemon)")

    splits: List[str] = list(args.splits) if args.splits else ["train", "val", "test"]
    write_state({"status": "running", "splits": splits, "pid": os.getpid()})
    print(f"[auto] starting splits={splits} workers={args.workers} (resume skips existing files)")

    failures = []
    for split in splits:
        attempt = 0
        while attempt < args.split_retries:
            attempt += 1
            write_state({"status": "running", "current_split": split, "attempt": attempt})
            print(f"\n[auto] === {split} attempt {attempt}/{args.split_retries} ===")
            ns = argparse.Namespace(
                config=args.config,
                split=split,
                classes=args.classes,
                max_per_class=args.max_per_class,
                max_total_gb=args.max_total_gb,
                workers=args.workers,
                dry_run=False,
                download=True,
                force=args.force,
                force_meta=args.force_meta,
            )
            try:
                cmd_prepare(ns)
                break
            except Exception as exc:  # noqa: BLE001
                print(f"[auto] split {split} failed: {exc}", file=sys.stderr)
                write_state({"status": "retry", "current_split": split, "error": str(exc)})
                if attempt >= args.split_retries:
                    failures.append(split)
                else:
                    time.sleep(min(120, 10 * attempt))

    if failures:
        write_state({"status": "failed", "failed_splits": failures})
        raise SystemExit(f"[auto] unfinished splits: {failures}")
    write_state({"status": "completed", "current_split": None})
    print("[auto] all requested splits completed")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Open Images V7 PRIMARY downloader (ridoy only)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("status", help="Show local folder usage")
    s.set_defaults(func=cmd_status)

    s = sub.add_parser("list-classes", help="Search Open Images boxable class names")
    s.add_argument("--query", default="")
    s.add_argument("--limit", type=int, default=0)
    s.set_defaults(func=cmd_list_classes)

    s = sub.add_parser("validate", help="Validate classes.yaml against OI names")
    s.set_defaults(func=cmd_validate)

    s = sub.add_parser("prepare", help="Plan or download a curated subset")
    s.add_argument("--config", default=str(CLASSES_YAML))
    s.add_argument("--split", default="train", choices=["train", "val", "validation", "test"])
    s.add_argument("--classes", default="all_configured", help="all_configured|known|unknown|name,name")
    s.add_argument("--max-per-class", type=int, default=None)
    s.add_argument("--max-total-gb", type=float, default=None)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--dry-run", action="store_true", help="Plan only (default if --download omitted)")
    s.add_argument("--download", action="store_true", help="Actually download images (required)")
    s.add_argument("--force", action="store_true")
    s.add_argument("--force-meta", action="store_true")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("auto", help="Background-friendly: download all splits with resume/retry")
    s.add_argument("--config", default=str(CLASSES_YAML))
    s.add_argument("--splits", nargs="+", default=["train", "val", "test"], choices=["train", "val", "validation", "test"])
    s.add_argument("--classes", default="all_configured")
    s.add_argument("--max-per-class", type=int, default=None)
    s.add_argument("--max-total-gb", type=float, default=None)
    s.add_argument("--workers", type=int, default=8)
    s.add_argument("--split-retries", type=int, default=3)
    s.add_argument("--download", action="store_true", required=True)
    s.add_argument("--force", action="store_true")
    s.add_argument("--force-meta", action="store_true")
    s.set_defaults(func=cmd_auto)

    return p


def main() -> int:
    assert_ridoy()
    args = build_parser().parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

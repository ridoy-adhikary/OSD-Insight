#!/usr/bin/env python3
"""Build GitHub upload ZIP(s): delta vs prior OSD-Insight-github-ready.zip (skip unchanged overlap)."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PREFIX = "OSD-Insight"
ARCH = PROJECT / "archive" / "github_layout_20261119" / "root_bundles"
DEFAULT_BASELINE = ARCH / "OSD-Insight-github-ready.zip"

EXTRA_EXCLUDE_PREFIXES = (
    "archive/",
    ".cursor/",
    ".git/",
)

MERGE_README = """# GitHub upload merge (delta package)

This ZIP is an **incremental** upload: files identical to your earlier
`OSD-Insight-github-ready.zip` were **omitted** on purpose.

## Merge into an existing GitHub clone

1. Clone or open `https://github.com/ridoy-adhikary/OSD-Insight`.
2. Unzip **this** archive at the repo parent (or use the paths inside `OSD-Insight/`).
3. Overwrite when prompted — only **new or changed** paths are included here.
4. Review `GITHUB_UPLOAD_MANIFEST.json` (skipped / added / updated).
5. Commit and push.

## If you still have only the old zip on disk

Keep the old tree; apply this delta on top. You do **not** need to re-upload
unchanged files listed under `skipped_unchanged` in the manifest.

## Optional full refresh

Run `python scripts/build_github_upload_zip.py --full` locally to build a
complete non-delta package (still gitignore-aware).
"""

TEAM_README = """# Team GitHub handoff (non-overlapping delta)

## What this zip is

- **Baseline on GitHub already:** Nov 2025 `OSD-Insight-github-ready.zip` (commits **#1–30**).
- **This package:** only **new or changed** files vs that baseline — safe to unzip on top.
- **Commit plan:** open `CONTRIBUTORS.md` → section **Day 3 (#31–40)**.

## Workflow (Rafi / Ridoy / Fahim)

1. `git clone git@github.com:ridoy-adhikary/OSD-Insight.git`
2. Unzip this archive; merge the `OSD-Insight/` folder into the clone root.
3. For each commit #31–40: stage **only** the paths in the table, use the exact message.
4. Push to `main` or open a PR for review.

Do **not** re-run Day 1–2 commits unless you are fixing a deliberate mismatch.

## Manifest

`GITHUB_UPLOAD_MANIFEST.json` lists every included path and every skipped
unchanged path (already on GitHub).
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_publish_paths() -> list[str]:
    proc = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard"],
        cwd=PROJECT,
        check=True,
        capture_output=True,
        text=True,
    )
    out: list[str] = []
    for line in proc.stdout.splitlines():
        rel = line.strip()
        if not rel or rel.endswith("/"):
            continue
        if any(rel.startswith(p) for p in EXTRA_EXCLUDE_PREFIXES):
            continue
        out.append(rel)
    return sorted(set(out))


def baseline_hashes(zip_path: Path) -> dict[str, str]:
    """Map repo-relative path -> sha256 of file bytes in baseline zip."""
    if not zip_path.is_file():
        return {}
    prefix = f"{PREFIX}/"
    out: dict[str, str] = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if not name.startswith(prefix):
                continue
            rel = name[len(prefix) :]
            if not rel:
                continue
            data = zf.read(info)
            out[rel] = hashlib.sha256(data).hexdigest()
    return out


@dataclass
class BuildStats:
    included: list[str]
    updated: list[str]
    skipped: list[str]
    missing_on_disk: list[str]
    obsolete_in_baseline: list[str]


def classify_files(
    paths: list[str], baseline: dict[str, str]
) -> tuple[list[str], BuildStats]:
    included: list[str] = []
    updated: list[str] = []
    skipped: list[str] = []
    missing: list[str] = []
    current = set(paths)

    for rel in paths:
        p = PROJECT / rel
        if not p.is_file():
            missing.append(rel)
            continue
        digest = sha256_file(p)
        if rel in baseline and baseline[rel] == digest:
            skipped.append(rel)
            continue
        included.append(rel)
        if rel in baseline:
            updated.append(rel)

    obsolete = sorted(set(baseline) - current)
    stats = BuildStats(
        included=included,
        updated=updated,
        skipped=skipped,
        missing_on_disk=missing,
        obsolete_in_baseline=obsolete,
    )
    return included, stats


def write_zip(out_path: Path, rel_paths: list[str], extra_names: dict[str, str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(
        out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for rel in rel_paths:
            arc = f"{PREFIX}/{rel}"
            zf.write(PROJECT / rel, arcname=arc)
        for arc, text in extra_names.items():
            zf.writestr(arc, text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GitHub upload ZIP (delta or full).")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=DEFAULT_BASELINE,
        help="Prior github-ready zip used to skip unchanged overlap",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Include all publishable files (ignore baseline overlap)",
    )
    parser.add_argument(
        "--tag",
        default=datetime.now(timezone.utc).strftime("%Y%m%d"),
        help="Date tag for output filename",
    )
    parser.add_argument(
        "--team",
        action="store_true",
        help="Team handoff name + TEAM_GITHUB_HANDOFF.md inside zip",
    )
    args = parser.parse_args()

    paths = git_publish_paths()
    baseline = {} if args.full else baseline_hashes(args.baseline)
    included, stats = classify_files(paths, baseline)
    if args.full:
        included = [p for p in paths if (PROJECT / p).is_file()]
        stats.skipped = []
        stats.updated = []

    kind = "full" if args.full else "delta"
    if args.team and not args.full:
        stem = f"OSD-Insight-github-team-delta-{args.tag}"
    else:
        stem = f"OSD-Insight-github-upload-{kind}-{args.tag}"
    out_zip = ARCH / f"{stem}.zip"
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "package_kind": kind,
        "baseline_zip": str(args.baseline) if baseline else None,
        "baseline_file_count": len(baseline),
        "publishable_file_count": len(paths),
        "included_count": len(included),
        "skipped_unchanged_count": len(stats.skipped),
        "updated_count": len(stats.updated),
        "new_count": len(included) - len(stats.updated),
        "missing_on_disk": stats.missing_on_disk,
        "obsolete_in_baseline_only": stats.obsolete_in_baseline,
        "included_paths": included,
        "skipped_unchanged_paths": stats.skipped,
        "updated_paths": stats.updated,
    }
    manifest_json = json.dumps(manifest, indent=2) + "\n"
    extra = {
        f"{PREFIX}/GITHUB_UPLOAD_MERGE.md": MERGE_README,
        f"{PREFIX}/GITHUB_UPLOAD_MANIFEST.json": manifest_json,
    }
    if args.team and not args.full:
        extra[f"{PREFIX}/TEAM_GITHUB_HANDOFF.md"] = TEAM_README
        contrib = PROJECT / "CONTRIBUTORS.md"
        if contrib.is_file() and "CONTRIBUTORS.md" not in included:
            included.append("CONTRIBUTORS.md")
            included.sort()

    write_zip(out_zip, included, extra)

    manifest_path = ARCH / f"{stem}.manifest.json"
    manifest_path.write_text(manifest_json, encoding="utf-8")

    print(out_zip)
    print(f"size_bytes={out_zip.stat().st_size}")
    print(
        f"included={len(included)} skipped={len(stats.skipped)} "
        f"updated={len(stats.updated)} new={len(included) - len(stats.updated)}"
    )
    if stats.obsolete_in_baseline:
        print(f"obsolete_in_baseline_only={len(stats.obsolete_in_baseline)} (see manifest)")


if __name__ == "__main__":
    main()
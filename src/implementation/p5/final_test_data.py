"""Configurable unk-final-test dataset root validation and loading (R2.2.1 C3).

Does not invent paths. A data root must be supplied explicitly via:
  - runner/eval kwarg `final_test_root`
  - P5 auth field `final_test_data_root`
  - config `implementation/config/p5_final_test.yaml` key `data_root`

P1 ships a *combined* test-split CSV (`test_tier_b_unk_bbox.csv`) covering all
Tier B unknowns. Selection semantics mirror `implementation/p3a/pools.py`:
keep rows whose DisplayName is in `unknown_final_test` only; skip other
protocol role classes; fail closed on empty/malformed rows or unknown mappings.

Does not modify the original CSV or P1 tree. Validation is structural only —
callers must not treat this module as final-test *evaluation*.
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import yaml

from implementation.data.splits import load_class_roles
from implementation.eval.firewall import FINAL_TEST_CLASSES
from implementation.p3a.dev_data import BoxAnn

IMPL_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = IMPL_ROOT / "config" / "p5_final_test.yaml"

REQUIRED_COLUMNS_DEFAULT = ("ImageID", "DisplayName", "XMin", "XMax", "YMin", "YMax")
VALIDATION_ANN_DEFAULT = "annotations/validation_tier_b_unk_bbox.csv"


class FinalTestDataError(FileNotFoundError):
    """Missing or invalid final-test dataset root/config."""


@dataclass(frozen=True)
class FinalTestPool:
    root: Path
    annotations_csv: Path
    images_dir: Path
    image_ids: list[str]
    anns_by_id: dict[str, list[BoxAnn]]
    class_names_present: list[str]
    n_boxes: int
    n_rows_skipped_other_roles: int = 0


def load_p5_final_test_config(path: Path | None = None) -> dict[str, Any]:
    p = path or DEFAULT_CONFIG
    if not p.exists():
        raise FinalTestDataError(f"P5 final-test config missing: {p}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(cfg, dict):
        raise FinalTestDataError("P5 final-test config must be a mapping")
    return cfg


def resolve_final_test_root(
    *,
    explicit_root: str | Path | None = None,
    auth_root: str | Path | None = None,
    config: dict[str, Any] | None = None,
) -> Path:
    """Resolve explicit root. Priority: explicit > auth > config.data_root. No invention."""
    for candidate in (explicit_root, auth_root):
        if candidate is not None and str(candidate).strip() and str(candidate).strip().lower() != "null":
            return Path(candidate).expanduser().resolve()
    cfg = config if config is not None else load_p5_final_test_config()
    root = cfg.get("data_root")
    if root is None or str(root).strip() == "" or str(root).strip().lower() == "null":
        raise FinalTestDataError(
            "P5 final-test data_root not configured "
            "(set runner final_test_root, auth final_test_data_root, or p5_final_test.yaml data_root)"
        )
    return Path(str(root)).expanduser().resolve()


def _canonical_final_test_classes() -> list[str]:
    """Door, Bicycle, Cabinetry, Bed, Guitar — roles yaml + firewall must agree."""
    roles = load_class_roles()
    names = list(roles.get("unknown_final_test") or [])
    if not names:
        names = list(FINAL_TEST_CLASSES)
    # Fail closed if role list drifts from firewall
    role_l = {c.lower() for c in names}
    fw_l = {c.lower() for c in FINAL_TEST_CLASSES}
    if role_l != fw_l:
        raise FinalTestDataError(
            f"unknown_final_test roles {sorted(names)} disagree with FINAL_TEST_CLASSES "
            f"{list(FINAL_TEST_CLASSES)}"
        )
    # Preserve firewall order for stable reporting
    return list(FINAL_TEST_CLASSES)


def _skippable_other_role_names_lower() -> set[str]:
    """Protocol roles that may appear in the combined P1 CSV but are not P5 GT."""
    roles = load_class_roles()
    buckets = (
        "known",
        "unknown_dev",
        "unknown_val",
        "optional_stress_only",
        "tier_a_unknown_excluded",
    )
    out: set[str] = set()
    for key in buckets:
        for c in roles.get(key) or []:
            out.add(str(c).lower())
    # Never treat final-test names as skippable
    out -= {c.lower() for c in FINAL_TEST_CLASSES}
    return out


def _dev_val_role_names() -> tuple[set[str], set[str]]:
    roles = load_class_roles()
    return (
        {str(c) for c in (roles.get("unknown_dev") or [])},
        {str(c) for c in (roles.get("unknown_val") or [])},
    )


def _parse_box(row: dict[str, Any], iid: str) -> tuple[float, float, float, float]:
    try:
        xmin = float(row["XMin"])
        xmax = float(row["XMax"])
        ymin = float(row["YMin"])
        ymax = float(row["YMax"])
    except (KeyError, TypeError, ValueError) as exc:
        raise FinalTestDataError(f"final-test CSV malformed box for {iid}: {exc}") from exc
    if not (0.0 <= xmin <= 1.0 and 0.0 <= xmax <= 1.0 and 0.0 <= ymin <= 1.0 and 0.0 <= ymax <= 1.0):
        raise FinalTestDataError(
            f"final-test CSV box out of normalized range for {iid}: "
            f"({xmin},{ymin})-({xmax},{ymax})"
        )
    if xmax <= xmin or ymax <= ymin:
        raise FinalTestDataError(
            f"final-test CSV degenerate box for {iid}: ({xmin},{ymin})-({xmax},{ymax})"
        )
    return xmin, xmax, ymin, ymax


def _classify_display_name(
    name: str,
    *,
    final_lower: set[str],
    skippable_lower: set[str],
) -> str:
    """Return 'final' | 'skip_other_role' | raise on unknown mapping / empty."""
    if not name:
        raise FinalTestDataError("final-test CSV row missing DisplayName")
    low = name.lower()
    if low in final_lower:
        return "final"
    if low in skippable_lower:
        return "skip_other_role"
    raise FinalTestDataError(
        f"final-test CSV unknown category mapping {name!r} "
        f"(not in unknown_final_test or other protocol roles)"
    )


def _canonical_final_name(name: str, final_by_lower: dict[str, str]) -> str:
    return final_by_lower[name.lower()]


def _iter_role_filtered_final_rows(
    rows: Iterable[dict[str, Any]],
    *,
    final_by_lower: dict[str, str],
    skippable_lower: set[str],
) -> tuple[list[dict[str, Any]], int, Counter]:
    """Keep final-test rows; skip other protocol roles; fail on unknown/malformed."""
    kept: list[dict[str, Any]] = []
    n_skipped = 0
    skipped_by_class: Counter = Counter()
    final_lower = set(final_by_lower.keys())
    for row in rows:
        name = str(row.get("DisplayName") or "").strip()
        kind = _classify_display_name(
            name, final_lower=final_lower, skippable_lower=skippable_lower
        )
        if kind == "skip_other_role":
            n_skipped += 1
            skipped_by_class[name] += 1
            continue
        iid = str(row.get("ImageID") or "").strip()
        if not iid:
            raise FinalTestDataError("final-test CSV row missing ImageID")
        _parse_box(row, iid)
        # Normalize DisplayName to canonical firewall spelling
        row_out = dict(row)
        row_out["DisplayName"] = _canonical_final_name(name, final_by_lower)
        row_out["ImageID"] = iid
        kept.append(row_out)
    return kept, n_skipped, skipped_by_class


def _load_csv_rows(path: Path, required_cols: list[str]) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise FinalTestDataError("final-test CSV has no header")
        missing_cols = [c for c in required_cols if c not in reader.fieldnames]
        if missing_cols:
            raise FinalTestDataError(f"final-test CSV missing columns: {missing_cols}")
        rows = list(reader)
    if not rows:
        raise FinalTestDataError("final-test CSV has no rows")
    return rows


def _collect_dev_val_pool_ids(
    root_p: Path,
    *,
    config: dict[str, Any],
) -> tuple[set[str], set[str], set[str]]:
    """
    ImageIDs belonging to unk-dev / unk-val pools on the validation split
    (same class-selection idea as p3a.pools._rows_for_classes), plus the full
    set of ImageIDs present in the validation CSV (split-leak surface).
    """
    rel = config.get("validation_annotations_csv_relpath") or VALIDATION_ANN_DEFAULT
    val_path = root_p / rel
    require = bool(config.get("require_dev_val_overlap_check", True))
    if not val_path.is_file():
        if require:
            raise FinalTestDataError(
                f"validation annotations required for pool-overlap check missing: {val_path}"
            )
        return set(), set(), set()

    required_cols = list(config.get("required_csv_columns") or REQUIRED_COLUMNS_DEFAULT)
    rows = _load_csv_rows(val_path, required_cols)
    dev_names, val_names = _dev_val_role_names()
    # Accept any protocol role label on the validation CSV; fail closed on unknowns.
    accepted_lower = (
        _skippable_other_role_names_lower()
        | {c.lower() for c in FINAL_TEST_CLASSES}
        | {n.lower() for n in dev_names}
        | {n.lower() for n in val_names}
    )
    all_val_ids: set[str] = set()
    dev_ids: set[str] = set()
    val_ids: set[str] = set()
    for row in rows:
        name = str(row.get("DisplayName") or "").strip()
        iid = str(row.get("ImageID") or "").strip()
        if not name:
            raise FinalTestDataError(f"validation CSV row missing DisplayName ({val_path})")
        if not iid:
            raise FinalTestDataError(f"validation CSV row missing ImageID ({val_path})")
        if name.lower() not in accepted_lower:
            raise FinalTestDataError(
                f"validation CSV unknown category mapping {name!r} ({val_path})"
            )
        all_val_ids.add(iid)
        # Same membership idea as p3a.pools: role name sets only (final-test labels
        # on val images do not enter unk-dev / unk-val pools).
        if name in dev_names:
            dev_ids.add(iid)
        if name in val_names:
            val_ids.add(iid)
    return dev_ids, val_ids, all_val_ids


def validate_final_test_root(
    root: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Structural + role-filter validation. Raises FinalTestDataError if invalid."""
    cfg = config if config is not None else load_p5_final_test_config()
    root_p = Path(root).expanduser().resolve()
    evidence: dict[str, Any] = {
        "root": str(root_p),
        "ok": False,
        "annotations_csv": None,
        "images_dir": None,
        "n_images": 0,
        "n_boxes": 0,
        "n_rows_skipped_other_roles": 0,
        "skipped_other_roles_counts": {},
        "classes_present": [],
        "missing_required_classes": [],
        "missing_images_sample": [],
        "overlap_dev_pool": [],
        "overlap_val_pool": [],
        "overlap_validation_split_ids": [],
        "errors": [],
        "role_filter": True,
    }
    if not root_p.is_dir():
        evidence["errors"].append("ROOT_NOT_DIR")
        raise FinalTestDataError(f"final-test root is not a directory: {root_p}")

    ann_rel = cfg.get("annotations_csv_relpath") or "annotations/test_tier_b_unk_bbox.csv"
    img_rel = cfg.get("images_dir_relpath") or "images/test"
    ann_path = root_p / ann_rel
    img_dir = root_p / img_rel
    evidence["annotations_csv"] = str(ann_path)
    evidence["images_dir"] = str(img_dir)

    if not ann_path.is_file():
        evidence["errors"].append("ANNOTATIONS_CSV_MISSING")
        raise FinalTestDataError(f"final-test annotations CSV missing: {ann_path}")
    if not img_dir.is_dir():
        evidence["errors"].append("IMAGES_DIR_MISSING")
        raise FinalTestDataError(f"final-test images dir missing: {img_dir}")

    required_cols = list(cfg.get("required_csv_columns") or REQUIRED_COLUMNS_DEFAULT)
    try:
        raw_rows = _load_csv_rows(ann_path, required_cols)
    except FinalTestDataError as exc:
        evidence["errors"].append(str(exc))
        raise

    final_classes = _canonical_final_test_classes()
    final_by_lower = {c.lower(): c for c in final_classes}
    skippable = _skippable_other_role_names_lower()
    kept, n_skipped, skipped_counts = _iter_role_filtered_final_rows(
        raw_rows, final_by_lower=final_by_lower, skippable_lower=skippable
    )
    evidence["n_rows_skipped_other_roles"] = n_skipped
    evidence["skipped_other_roles_counts"] = dict(skipped_counts)

    if not kept:
        evidence["errors"].append("NO_FINAL_TEST_ROWS_AFTER_ROLE_FILTER")
        raise FinalTestDataError(
            "final-test role filter retained zero rows "
            f"(skipped_other_roles={n_skipped}; required={final_classes})"
        )

    present: set[str] = set()
    ids: set[str] = set()
    n_boxes = 0
    missing_images: list[str] = []
    seen_missing: set[str] = set()
    for row in kept:
        name = str(row["DisplayName"]).strip()
        present.add(name)
        iid = str(row["ImageID"]).strip()
        ids.add(iid)
        n_boxes += 1
        img = img_dir / f"{iid}.jpg"
        if not img.is_file() and iid not in seen_missing:
            seen_missing.add(iid)
            if len(missing_images) < 10:
                missing_images.append(iid)

    if missing_images:
        evidence["missing_images_sample"] = missing_images
        evidence["errors"].append("MISSING_IMAGES")
        raise FinalTestDataError(
            f"final-test missing image files (sample): {missing_images}"
        )

    present_lower = {p.lower() for p in present}
    missing_cls = [c for c in final_classes if c.lower() not in present_lower]
    evidence["classes_present"] = [c for c in final_classes if c.lower() in present_lower]
    evidence["missing_required_classes"] = missing_cls
    evidence["n_images"] = len(ids)
    evidence["n_boxes"] = n_boxes

    min_images = int(cfg.get("min_images") or 1)
    min_boxes = int(cfg.get("min_boxes") or 1)
    if len(ids) < min_images:
        raise FinalTestDataError(f"final-test n_images={len(ids)} < min_images={min_images}")
    if n_boxes < min_boxes:
        raise FinalTestDataError(f"final-test n_boxes={n_boxes} < min_boxes={min_boxes}")

    if bool(cfg.get("require_all_final_test_classes_present", True)) and missing_cls:
        evidence["errors"].append("MISSING_REQUIRED_CLASSES")
        raise FinalTestDataError(f"final-test missing required classes: {missing_cls}")

    # Reject overlap with development / validation pools and validation-split IDs
    if bool(cfg.get("reject_dev_val_pool_overlap", True)):
        # Synthetic fixtures: allow disabling require when no val CSV
        check_cfg = dict(cfg)
        if "require_dev_val_overlap_check" not in check_cfg:
            # default: require only if validation CSV exists
            val_rel = check_cfg.get("validation_annotations_csv_relpath") or VALIDATION_ANN_DEFAULT
            check_cfg["require_dev_val_overlap_check"] = (root_p / val_rel).is_file()
        dev_ids, val_pool_ids, all_val_ids = _collect_dev_val_pool_ids(root_p, config=check_cfg)
        ov_dev = sorted(ids & dev_ids)
        ov_val = sorted(ids & val_pool_ids)
        ov_split = sorted(ids & all_val_ids)
        evidence["overlap_dev_pool"] = ov_dev[:20]
        evidence["overlap_val_pool"] = ov_val[:20]
        evidence["overlap_validation_split_ids"] = ov_split[:20]
        # Split leak first (any ImageID also present on validation CSV)
        if ov_split:
            evidence["errors"].append("OVERLAP_VALIDATION_SPLIT")
            raise FinalTestDataError(
                f"final-test ImageIDs leak into validation split CSV (sample): {ov_split[:10]}"
            )
        if ov_dev:
            evidence["errors"].append("OVERLAP_UNK_DEV_POOL")
            raise FinalTestDataError(
                f"final-test ImageIDs overlap unk-dev pool (sample): {ov_dev[:10]}"
            )
        if ov_val:
            evidence["errors"].append("OVERLAP_UNK_VAL_POOL")
            raise FinalTestDataError(
                f"final-test ImageIDs overlap unk-val pool (sample): {ov_val[:10]}"
            )

    evidence["ok"] = True
    return evidence


def load_final_test_pool(
    root: str | Path,
    *,
    config: dict[str, Any] | None = None,
) -> FinalTestPool:
    """Validate then load *role-filtered* final-test annotations into a pool."""
    cfg = config if config is not None else load_p5_final_test_config()
    evidence = validate_final_test_root(root, config=cfg)
    root_p = Path(evidence["root"])
    ann_path = Path(evidence["annotations_csv"])
    img_dir = Path(evidence["images_dir"])

    required_cols = list(cfg.get("required_csv_columns") or REQUIRED_COLUMNS_DEFAULT)
    raw_rows = _load_csv_rows(ann_path, required_cols)
    final_classes = _canonical_final_test_classes()
    final_by_lower = {c.lower(): c for c in final_classes}
    skippable = _skippable_other_role_names_lower()
    kept, n_skipped, _ = _iter_role_filtered_final_rows(
        raw_rows, final_by_lower=final_by_lower, skippable_lower=skippable
    )

    anns_by_id: dict[str, list[BoxAnn]] = defaultdict(list)
    for row in kept:
        iid = str(row["ImageID"]).strip()
        xmin, xmax, ymin, ymax = _parse_box(row, iid)
        ann = BoxAnn(
            image_id=iid,
            display_name=str(row["DisplayName"]).strip(),
            xmin=xmin,
            xmax=xmax,
            ymin=ymin,
            ymax=ymax,
            is_occluded=int(row.get("IsOccluded") or 0),
        )
        anns_by_id[ann.image_id].append(ann)

    image_ids = sorted(anns_by_id.keys())
    n_boxes = sum(len(v) for v in anns_by_id.values())
    return FinalTestPool(
        root=root_p,
        annotations_csv=ann_path,
        images_dir=img_dir,
        image_ids=image_ids,
        anns_by_id=dict(anns_by_id),
        class_names_present=list(evidence["classes_present"]),
        n_boxes=n_boxes,
        n_rows_skipped_other_roles=n_skipped,
    )

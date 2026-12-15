"""P7 evaluation materialization (isolated; does not mutate raw LVIS / FREEZE).

Builds a harness-ready eval root from:
  - raw `annotations/lvis_v1_val.json` (read-only)
  - authoritative `resolved_categories.json` (read-only)
  - local `images/{val2017,train2017}/` (read-only; linked into eval root)

Harness expectations (transfer_eval / mapping_validate):
  - categories with id/name/role ∈ {known,unknown,excluded,ignored}
  - images with id + file_name (+ federated keys for live transfer)
  - annotations referencing valid image_id/category_id with bbox

Unmapped LVIS categories receive role=`ignored` so annotations are never
silently dropped; known/unknown/excluded roles come only from resolved_categories.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from implementation.p7.federated import require_federated_metadata
from implementation.p7.mapping_validate import (
    MappingValidationError,
    validate_annotations_against_categories,
    validate_resolved_category_table,
)

ALLOWED_SPLITS = frozenset({"val2017", "train2017"})


class MaterializeError(ValueError):
    """Fail-closed materialization error."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def resolve_file_name_from_coco_url(coco_url: str | None) -> tuple[str, str]:
    """Map LVIS coco_url → relative file_name under eval root and COCO split name.

    Example: http://images.cocodataset.org/val2017/000000397133.jpg
          → ('images/val2017/000000397133.jpg', 'val2017')
    """
    if not coco_url or not isinstance(coco_url, str):
        raise MaterializeError("missing coco_url")
    parts = urlparse(coco_url).path.strip("/").split("/")
    if len(parts) < 2:
        raise MaterializeError(f"unparseable coco_url path: {coco_url!r}")
    split, fname = parts[-2], parts[-1]
    if split not in ALLOWED_SPLITS:
        raise MaterializeError(f"unsupported coco split {split!r} in {coco_url!r}")
    if not fname or "/" in fname or "\\" in fname:
        raise MaterializeError(f"invalid image basename in {coco_url!r}")
    if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
        raise MaterializeError(f"unsupported image extension in {coco_url!r}")
    return f"images/{split}/{fname}", split


def build_role_category_table(
    *,
    lvis_categories: list[dict[str, Any]],
    resolved_categories: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Merge LVIS category inventory with authoritative resolved roles.

    - IDs present in resolved_categories → role/name from resolved (names must match LVIS).
    - Remaining LVIS IDs → role=`ignored` (out of P7 known/unknown scope; not fabricated known/unk).
    """
    if not isinstance(lvis_categories, list) or not lvis_categories:
        raise MaterializeError("empty LVIS categories")
    if not isinstance(resolved_categories, list) or not resolved_categories:
        raise MaterializeError("empty resolved_categories")

    # Validate authoritative table first
    resolved_meta = validate_resolved_category_table(resolved_categories)

    lvis_by_id: dict[int, dict[str, Any]] = {}
    for i, c in enumerate(lvis_categories):
        if not isinstance(c, dict) or not isinstance(c.get("id"), int) or isinstance(c.get("id"), bool):
            raise MaterializeError(f"lvis category[{i}] invalid id")
        cid = int(c["id"])
        if cid in lvis_by_id:
            raise MaterializeError(f"duplicate LVIS category id {cid}")
        name = c.get("name")
        if not name or not str(name).strip():
            raise MaterializeError(f"lvis category id {cid} missing name")
        lvis_by_id[cid] = c

    resolved_by_id: dict[int, dict[str, Any]] = {}
    for c in resolved_categories:
        cid = int(c["id"])
        if cid not in lvis_by_id:
            raise MaterializeError(
                f"resolved category id {cid} ({c.get('name')!r}) not present in LVIS categories"
            )
        lvis_name = str(lvis_by_id[cid]["name"])
        if lvis_name != str(c["name"]):
            raise MaterializeError(
                f"resolved name mismatch id {cid}: resolved={c['name']!r} lvis={lvis_name!r}"
            )
        if cid in resolved_by_id:
            raise MaterializeError(f"duplicate resolved category id {cid}")
        resolved_by_id[cid] = c

    out: list[dict[str, Any]] = []
    n_ignored = 0
    for cid in sorted(lvis_by_id.keys()):
        src = lvis_by_id[cid]
        if cid in resolved_by_id:
            rc = resolved_by_id[cid]
            row = {
                "id": cid,
                "name": str(rc["name"]),
                "role": str(rc["role"]),
            }
            if rc.get("oi_display_name") is not None:
                row["oi_display_name"] = rc["oi_display_name"]
            # Preserve useful LVIS metadata without inventing roles
            for k in ("synset", "synonyms", "frequency", "def", "image_count", "instance_count"):
                if k in src:
                    row[k] = src[k]
            out.append(row)
        else:
            n_ignored += 1
            row = {
                "id": cid,
                "name": str(src["name"]),
                "role": "ignored",
                "role_source": "unmapped_lvis_default_ignored",
            }
            for k in ("synset", "synonyms", "frequency", "def", "image_count", "instance_count"):
                if k in src:
                    row[k] = src[k]
            out.append(row)

    meta = validate_resolved_category_table(out)
    stats = {
        "n_lvis_categories": len(lvis_by_id),
        "n_resolved_authoritative": len(resolved_by_id),
        "n_ignored_unmapped": n_ignored,
        "resolved_validation": resolved_meta,
        "merged_validation": meta,
    }
    return out, stats


def materialize_images(
    *,
    raw_images: list[dict[str, Any]],
    lvis_root: Path,
    require_files: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach file_name from coco_url; preserve federated fields and ids."""
    out: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {"val2017": 0, "train2017": 0}
    missing: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    seen_paths: dict[str, int] = {}

    for i, im in enumerate(raw_images):
        if not isinstance(im, dict):
            raise MaterializeError(f"image[{i}] not a dict")
        iid = im.get("id")
        if not isinstance(iid, int) or isinstance(iid, bool):
            raise MaterializeError(f"image[{i}] malformed id {iid!r}")
        if iid in seen_ids:
            raise MaterializeError(f"duplicate image id {iid}")
        seen_ids.add(iid)

        file_name, split = resolve_file_name_from_coco_url(im.get("coco_url"))
        if file_name in seen_paths:
            raise MaterializeError(
                f"ambiguous/duplicate file_name {file_name} for image ids "
                f"{seen_paths[file_name]} and {iid}"
            )
        seen_paths[file_name] = iid
        split_counts[split] = split_counts.get(split, 0) + 1

        abs_path = lvis_root / file_name
        if require_files and not abs_path.is_file():
            missing.append({"image_id": iid, "file_name": file_name, "coco_url": im.get("coco_url")})
            continue

        # Federated keys must remain present (even if empty lists)
        if "not_exhaustive_category_ids" not in im:
            raise MaterializeError(f"image {iid}: missing not_exhaustive_category_ids")
        if "neg_category_ids" not in im and "negative_category_ids" not in im:
            raise MaterializeError(f"image {iid}: missing neg_category_ids")

        row = dict(im)  # preserve all original fields
        row["file_name"] = file_name
        row["coco_split"] = split
        # Normalize neg key presence without dropping the other alias if present
        if "neg_category_ids" not in row and "negative_category_ids" in row:
            row["neg_category_ids"] = row["negative_category_ids"]
        out.append(row)

    if missing:
        raise MaterializeError(
            f"missing local image files: {len(missing)} "
            f"(sample={missing[:5]!r})"
        )
    if len(out) != len(raw_images):
        raise MaterializeError("image materialization count mismatch")

    stats = {
        "n_images": len(out),
        "split_counts": split_counts,
        "n_unique_file_names": len(seen_paths),
    }
    return out, stats


def materialize_annotations(
    *,
    raw_annotations: list[dict[str, Any]],
    image_ids: set[int],
    category_ids: set[int],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Preserve annotations; fail closed on broken references / duplicate ids / bad bbox."""
    out: list[dict[str, Any]] = []
    seen_ann: set[int] = set()
    for j, ann in enumerate(raw_annotations):
        if not isinstance(ann, dict):
            raise MaterializeError(f"annotation[{j}] not a dict")
        aid = ann.get("id")
        if not isinstance(aid, int) or isinstance(aid, bool):
            raise MaterializeError(f"annotation[{j}] malformed id {aid!r}")
        if aid in seen_ann:
            raise MaterializeError(f"duplicate annotation id {aid}")
        seen_ann.add(aid)
        iid = ann.get("image_id")
        cid = ann.get("category_id")
        if iid not in image_ids:
            raise MaterializeError(f"annotation {aid}: invalid image_id {iid!r}")
        if cid not in category_ids:
            raise MaterializeError(f"annotation {aid}: unresolved category_id {cid!r}")
        bbox = ann.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise MaterializeError(f"annotation {aid}: invalid bbox")
        try:
            bbox_f = [float(x) for x in bbox]
        except (TypeError, ValueError) as exc:
            raise MaterializeError(f"annotation {aid}: non-numeric bbox") from exc
        row = dict(ann)
        row["bbox"] = bbox_f
        out.append(row)
    stats = {"n_annotations": len(out), "n_unique_annotation_ids": len(seen_ann)}
    return out, stats


def build_materialized_blob(
    *,
    raw: dict[str, Any],
    resolved_doc: dict[str, Any],
    lvis_root: Path,
    require_files: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Construct harness-ready annotation blob (in memory)."""
    resolved_cats = resolved_doc.get("categories")
    if not isinstance(resolved_cats, list):
        raise MaterializeError("resolved_categories.json missing categories list")

    categories, cat_stats = build_role_category_table(
        lvis_categories=list(raw.get("categories") or []),
        resolved_categories=resolved_cats,
    )
    images, img_stats = materialize_images(
        raw_images=list(raw.get("images") or []),
        lvis_root=lvis_root,
        require_files=require_files,
    )
    anns, ann_stats = materialize_annotations(
        raw_annotations=list(raw.get("annotations") or []),
        image_ids={int(im["id"]) for im in images},
        category_ids={int(c["id"]) for c in categories},
    )

    # Harness validators
    validate_annotations_against_categories(
        categories=categories, images=images, annotations=anns
    )
    require_federated_metadata(images)

    blob: dict[str, Any] = {
        "info": {
            **(raw.get("info") if isinstance(raw.get("info"), dict) else {}),
            "p7_materialized": True,
            "p7_materializer": "implementation.p7.materialize_eval",
            "scientific_p7": "NOT_AUTHORIZED",
        },
        "licenses": raw.get("licenses"),
        "images": images,
        "annotations": anns,
        # Prefer resolved_categories key for clarity; also mirror as categories
        "resolved_categories": categories,
        "categories": categories,
        "door_policy": resolved_doc.get("door_policy"),
        "mapping_status": resolved_doc.get("mapping_status"),
        "resolved_categories_sha256": resolved_doc.get("sha256"),
    }
    stats = {
        "categories": cat_stats,
        "images": img_stats,
        "annotations": ann_stats,
        "n_images": len(images),
        "n_annotations": len(anns),
        "n_categories": len(categories),
    }
    return blob, stats


def ensure_image_symlink(eval_root: Path, lvis_root: Path) -> str:
    """Point eval_root/images at the real images tree (no copy)."""
    link = eval_root / "images"
    target = (lvis_root / "images").resolve()
    if not target.is_dir():
        raise MaterializeError(f"lvis images dir missing: {target}")
    if link.is_symlink():
        if link.resolve() != target:
            raise MaterializeError(f"images symlink points elsewhere: {link} -> {link.resolve()}")
        return str(link)
    if link.exists():
        raise MaterializeError(f"eval images path exists and is not a symlink: {link}")
    os.symlink(target, link, target_is_directory=True)
    return str(link)


def write_materialized_eval_root(
    *,
    lvis_root: Path,
    eval_root: Path,
    raw_ann_path: Path | None = None,
    resolved_path: Path | None = None,
    require_files: bool = True,
) -> dict[str, Any]:
    """Materialize isolated eval root. Never writes into raw annotation/image paths."""
    lvis_root = lvis_root.resolve()
    eval_root = eval_root.resolve()
    raw_ann_path = (raw_ann_path or (lvis_root / "annotations" / "lvis_v1_val.json")).resolve()
    resolved_path = (resolved_path or (lvis_root / "resolved_categories.json")).resolve()

    if not raw_ann_path.is_file():
        raise MaterializeError(f"missing raw annotations: {raw_ann_path}")
    if not resolved_path.is_file():
        raise MaterializeError(f"missing resolved_categories: {resolved_path}")
    if eval_root == lvis_root:
        raise MaterializeError("eval_root must be isolated from lvis_root")
    if raw_ann_path.is_relative_to(eval_root):
        raise MaterializeError("raw annotations must not live under eval_root")
    # Never write into the raw annotations file
    if eval_root in raw_ann_path.parents or eval_root == raw_ann_path.parent:
        raise MaterializeError("refusing to materialize into raw annotations directory")

    raw_sha = _sha256_file(raw_ann_path)
    resolved_sha = _sha256_file(resolved_path)
    raw = json.loads(raw_ann_path.read_text(encoding="utf-8"))
    resolved_doc = json.loads(resolved_path.read_text(encoding="utf-8"))
    if resolved_doc.get("sha256"):
        body = {k: v for k, v in resolved_doc.items() if k != "sha256"}
        recomputed = _sha256_bytes(
            (json.dumps(body, indent=2, sort_keys=True) + "\n").encode("utf-8")
        )
        if resolved_doc["sha256"] != recomputed:
            raise MaterializeError("resolved_categories.json sha256 meta mismatch vs body")

    blob, stats = build_materialized_blob(
        raw=raw,
        resolved_doc=resolved_doc,
        lvis_root=lvis_root,
        require_files=require_files,
    )

    eval_root.mkdir(parents=True, exist_ok=True)
    ann_dir = eval_root / "annotations"
    ann_dir.mkdir(parents=True, exist_ok=True)
    ensure_image_symlink(eval_root, lvis_root)

    # Preferred finder names: also place a top-level copy path via annotations/
    out_ann = ann_dir / "lvis_v1_val.json"
    # Compact JSON (full LVIS is large); pretty-print would waste tens of GB-scale expand
    text = json.dumps(blob, ensure_ascii=False, separators=(",", ":"), sort_keys=False) + "\n"
    out_ann.write_text(text, encoding="utf-8")
    # Also write preferred root-level name for _find_annotations first look
    root_ann = eval_root / "lvis_v1_val.json"
    if root_ann.exists() or root_ann.is_symlink():
        root_ann.unlink()
    os.symlink(out_ann.resolve(), root_ann)

    ann_sha = _sha256_file(out_ann)
    created = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    manifest = {
        "schema": "p7_eval_materialized_v1",
        "created_at": created,
        "scientific_p7": "UNAUTHORIZED",
        "lvis_root": str(lvis_root),
        "eval_root": str(eval_root),
        "inputs": {
            "raw_annotations": {"path": str(raw_ann_path), "sha256": raw_sha},
            "resolved_categories": {
                "path": str(resolved_path),
                "sha256_file": resolved_sha,
                "sha256_meta": resolved_doc.get("sha256"),
            },
        },
        "outputs": {
            "annotations_json": {"path": str(out_ann), "sha256": ann_sha},
            "annotations_symlink": str(root_ann),
            "images_symlink": str(eval_root / "images"),
        },
        "stats": stats,
        "protections": {
            "raw_lvis_unmodified": True,
            "resolved_categories_unmodified": True,
            "no_p7_grant": True,
            "no_detector_inference": True,
        },
    }
    man_path = eval_root / "MATERIALIZATION_MANIFEST.json"
    man_text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    man_path.write_text(man_text, encoding="utf-8")
    manifest["manifest_sha256"] = _sha256_file(man_path)
    # rewrite with self hash
    man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "ok": True,
        "eval_root": str(eval_root),
        "annotations_path": str(out_ann),
        "annotations_sha256": ann_sha,
        "manifest_path": str(man_path),
        "manifest": manifest,
        "stats": stats,
    }


def validate_materialized_root_schema_only(eval_root: Path) -> dict[str, Any]:
    """Load materialized root with harness validators; no detector / no FREEZE IO beyond optional.

    Uses mapping_validate + federated require + file existence checks only.
    """
    from implementation.p7.transfer_eval import _find_annotations

    eval_root = Path(eval_root)
    ann_path = _find_annotations(eval_root)
    blob = json.loads(ann_path.read_text(encoding="utf-8"))
    if not blob.get("info", {}).get("p7_materialized"):
        raise MaterializeError("annotations missing p7_materialized marker")
    categories = blob.get("resolved_categories") or blob.get("categories")
    images = blob.get("images") or []
    annotations = blob.get("annotations") or []
    meta = validate_annotations_against_categories(
        categories=categories, images=images, annotations=annotations
    )
    require_federated_metadata(images)
    missing_files = []
    for im in images:
        fp = eval_root / str(im["file_name"])
        if not fp.is_file():
            missing_files.append({"image_id": im["id"], "path": str(fp)})
            if len(missing_files) >= 20:
                break
    if missing_files:
        raise MaterializeError(f"materialized root missing files sample={missing_files}")
    return {
        "ok": True,
        "ann_path": str(ann_path),
        "ann_sha256": _sha256_file(ann_path),
        "n_images": len(images),
        "n_annotations": len(annotations),
        "n_categories": len(categories),
        "validation": meta,
    }


def harness_software_load_without_detector(eval_root: Path) -> dict[str, Any]:
    """Exercise evaluate_live_frozen_transfer with software_test + stub inference (no GPU model)."""
    from implementation.p7.transfer_eval import evaluate_live_frozen_transfer

    eval_root = Path(eval_root)

    def _stub_inference(image_rec: dict[str, Any], image_path: Path) -> dict[str, Any]:
        if not image_path.is_file():
            raise MaterializeError(f"stub missing file {image_path}")
        # Empty detections — validates IO + federated GT path without claiming science
        return {
            "boxes": [],
            "scores": [],
            "labels": [],
            "d": [],
            "energy": [],
            "u_sem_margin": [],
            "r_pc": [],
        }

    # Limit cost: software path still loops all images; for full root this is heavy.
    # Callers wanting a cheap check should use validate_materialized_root_schema_only.
    out = evaluate_live_frozen_transfer(
        eval_root,
        {},  # resolved cats embedded in annotations
        inference_fn=_stub_inference,
        software_test=True,
    )
    return out

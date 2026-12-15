"""P7 runner: LVIS frozen-transfer evaluation (no recalibration).

Requires explicit allow_lvis + verified local readable root. Door excluded from
LVIS unk metrics (D2). dry_run never opens LVIS files. full fails closed if root
missing — never returns scaffold-success.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

from implementation.common.device import DEFAULT_DEVICE, device_inventory, resolve_device

PROJECT_ROOT = Path(__file__).resolve().parents[3]
MAPPING_DRAFT = (
    PROJECT_ROOT / "dataset" / "meta" / "phase_c0_lvis_name_mapping_draft.json"
)

Mode = Literal["plan_only", "dry_run", "full"]

GPU_OPS = (
    "frozen_e1_forward",
    "frozen_c2_signals",
    "peak_vram_record",
)
CPU_OPS = (
    "load_freeze_thresholds",
    "lvis_category_mapping",
    "federated_annotation_filter",
    "a_ose_and_transfer_tables",
    "report_write",
)


@dataclass
class P7Plan:
    phase: str = "P7"
    protocol: str = "R2.2.1"
    mode: Mode = "plan_only"
    tasks: tuple[str, ...] = (
        "verify_freeze_and_prior_phases",
        "require_local_lvis_readable_root",
        "frozen_transfer_eval_no_recalibrate",
    )
    forbid: tuple[str, ...] = (
        "lvis_recalibration",
        "thr_retune_on_lvis",
        "door_as_primary_unk",
        "unauthorized_lvis_download",
        "unk_final_test_access",
    )
    device: str = DEFAULT_DEVICE
    gpu_ops: tuple[str, ...] = GPU_OPS
    cpu_ops: tuple[str, ...] = CPU_OPS
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_ANN_NAMES = frozenset({"lvis_v1_val.json", "lvis_val.json", "annotations.json"})
_IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png"})


def _path_is_under(path: Path, boundary: Path) -> bool:
    """True iff resolved path is boundary or a descendant (fail closed on errors)."""
    try:
        path.resolve().relative_to(boundary.resolve())
        return True
    except (ValueError, OSError):
        return False


def _approved_dataset_boundary(root: Path) -> Path:
    """Smallest approved boundary for image symlink targets.

    - Default: resolved eval root only (flat / in-tree layouts).
    - Approved materialization layout: ``eval_materialized/`` may symlink
      ``images`` → sibling ``<lvis_dataset>/images``. Allow the parent dataset
      directory only when the root is clearly that materialization node.
    Never expands beyond the immediate parent.
    """
    resolved = root.resolve()
    if root.name == "eval_materialized" or (root / "MATERIALIZATION_MANIFEST.json").is_file():
        return resolved.parent
    return resolved


def _resolve_images_dir(root: Path, boundary: Path) -> tuple[Path | None, str | None]:
    """Resolve ``root/images`` with symlink + boundary checks.

    Returns (resolved_dir, error_code). error_code set ⇒ fail closed.
    None, None ⇒ no images/ entry (flat layout may still supply JPEGs).
    """
    images = root / "images"
    if not images.exists() and not images.is_symlink():
        return None, None
    if images.is_symlink():
        try:
            if not images.exists():
                return None, "BROKEN_IMAGES_SYMLINK"
            target = images.resolve(strict=True)
        except (OSError, RuntimeError):
            return None, "BROKEN_IMAGES_SYMLINK"
        if not target.is_dir():
            return None, "IMAGES_SYMLINK_NOT_DIR"
        if not _path_is_under(target, boundary):
            return None, "IMAGES_SYMLINK_OUTSIDE_BOUNDARY"
        return target, None
    if images.is_dir():
        try:
            target = images.resolve(strict=True)
        except (OSError, RuntimeError):
            return None, "IMAGES_DIR_INACCESSIBLE"
        # Non-symlink images/ must stay inside the eval root itself.
        if not _path_is_under(target, root.resolve()):
            return None, "IMAGES_DIR_OUTSIDE_ROOT"
        return target, None
    return None, "IMAGES_PATH_INVALID"


def _iter_image_files(images_dir: Path):
    """Yield image files under an already-resolved directory (no dir-symlink hop)."""
    for f in images_dir.rglob("*"):
        if f.is_file() and f.suffix.lower() in _IMAGE_SUFFIXES and f.stat().st_size > 0:
            yield f


def _find_annotation_candidates(root: Path) -> list[Path]:
    """Find annotation JSON without following directory symlinks (Path.rglob).

    Dedupes by resolved path so ``lvis_v1_val.json`` symlink + ``annotations/``
    copy are not double-counted for image-ref coverage.
    """
    found: list[Path] = []
    seen: set[Path] = set()
    for f in root.rglob("*"):
        if not f.is_file() or f.stat().st_size <= 0:
            continue
        # Ignore software-harness / smoke fixtures under the eval root.
        if any(part.startswith("harness_") for part in f.parts):
            continue
        name = f.name.lower()
        if name in _ANN_NAMES or ("lvis" in name and f.suffix.lower() == ".json"):
            try:
                key = f.resolve()
            except OSError:
                key = f
            if key in seen:
                continue
            seen.add(key)
            found.append(f)
    # Prefer canonical annotations/ paths when both a symlink and real file exist
    # (we already deduped by resolve; keep stable order: annotations/ first).
    found.sort(key=lambda p: (0 if "annotations" in p.parts else 1, str(p)))
    # If a canonical annotations/<ann> exists, use only that for ref coverage.
    canonical = [p for p in found if p.parent.name == "annotations" and p.name.lower() in _ANN_NAMES]
    if canonical:
        return canonical[:1]
    return found


def _count_flat_root_images(root: Path) -> int:
    """Count JPEGs under root without descending through directory symlinks."""
    n = 0
    for f in root.rglob("*"):
        # rglob does not follow dir symlinks; skips eval_materialized/images → ...
        if f.is_file() and f.suffix.lower() in _IMAGE_SUFFIXES and f.stat().st_size > 0:
            n += 1
    return n


def _validate_annotation_image_refs(
    root: Path, ann_paths: list[Path]
) -> tuple[int, int, list[str]]:
    """Check file_name refs in annotation JSON resolve to real image files.

    Returns (n_refs, n_resolved, errors). If annotations have no file_name fields,
    returns (0, 0, []) and leaves coverage to JPEG presence checks.
    """
    errors: list[str] = []
    n_refs = 0
    n_ok = 0
    root_res = root.resolve()
    for ann in ann_paths:
        try:
            blob = json.loads(ann.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError) as exc:
            errors.append(f"ANN_UNREADABLE:{ann.name}:{exc}")
            continue
        if not isinstance(blob, dict):
            continue
        images = blob.get("images")
        if not isinstance(images, list) or not images:
            continue
        has_fn = any(isinstance(im, dict) and im.get("file_name") for im in images)
        if not has_fn:
            continue
        for im in images:
            if not isinstance(im, dict) or not im.get("file_name"):
                errors.append(f"ANN_IMAGE_MISSING_FILE_NAME:{im.get('id') if isinstance(im, dict) else '?'}")
                continue
            n_refs += 1
            fn = str(im["file_name"])
            if Path(fn).is_absolute() or ".." in Path(fn).parts:
                errors.append(f"ANN_IMAGE_UNSAFE_PATH:{fn}")
                continue
            fp = root / fn
            try:
                if not fp.is_file() or fp.stat().st_size <= 0:
                    errors.append(f"ANN_IMAGE_MISSING:{fn}")
                    continue
                # Resolved file must remain under dataset boundary of this root.
                boundary = _approved_dataset_boundary(root)
                if not _path_is_under(fp, boundary) and not _path_is_under(fp, root_res):
                    errors.append(f"ANN_IMAGE_OUTSIDE_BOUNDARY:{fn}")
                    continue
                if fp.suffix.lower() not in _IMAGE_SUFFIXES:
                    errors.append(f"ANN_IMAGE_BAD_SUFFIX:{fn}")
                    continue
                n_ok += 1
            except OSError as exc:
                errors.append(f"ANN_IMAGE_INACCESSIBLE:{fn}:{exc}")
    return n_refs, n_ok, errors


def assert_lvis_access_blocked(
    *,
    allow_lvis: bool = False,
    lvis_root: str | None = None,
    context: str = "",
) -> None:
    """Fail closed unless explicit allow + existing readable root with ≥1 file."""
    if allow_lvis and lvis_root:
        p = Path(lvis_root)
        if p.is_dir():
            for f in p.rglob("*"):
                if f.is_file() and f.stat().st_size > 0:
                    return
            # Symlinked images/ is invisible to rglob — resolve explicitly.
            boundary = _approved_dataset_boundary(p)
            img_dir, err = _resolve_images_dir(p, boundary)
            if err is None and img_dir is not None:
                for f in _iter_image_files(img_dir):
                    return
    msg = "LVIS dataset access blocked until auth allow_lvis + readable local root"
    if context:
        msg = f"{msg} ({context})"
    raise PermissionError(msg)


def verify_lvis_root(lvis_root: str | Path) -> dict[str, Any]:
    """Evidence checklist for a local LVIS eval root (val annotations + images).

    Handles the approved ``eval_materialized/images`` → ``<dataset>/images``
    symlink by resolving the target and enforcing the dataset boundary.
    Fail-closed on broken/out-of-bound/ambiguous paths. Does not weaken gates.
    """
    root = Path(lvis_root)
    evidence: dict[str, Any] = {
        "root": str(root),
        "exists": root.is_dir(),
        "readable_files": 0,
        "has_annotations_candidate": False,
        "has_images_candidate": False,
        "images_entry": None,
        "images_is_symlink": False,
        "images_resolved": None,
        "boundary": None,
        "n_jpeg_files": 0,
        "n_image_refs": 0,
        "n_image_refs_resolved": 0,
        "errors": [],
        "ok": False,
    }
    if not root.is_dir():
        evidence["errors"].append("ROOT_NOT_DIR")
        return evidence

    boundary = _approved_dataset_boundary(root)
    evidence["boundary"] = str(boundary.resolve())

    ann_paths = _find_annotation_candidates(root)
    evidence["has_annotations_candidate"] = bool(ann_paths)
    evidence["readable_files"] += len(ann_paths)

    images_entry = root / "images"
    evidence["images_entry"] = str(images_entry) if images_entry.exists() or images_entry.is_symlink() else None
    evidence["images_is_symlink"] = images_entry.is_symlink()

    img_dir, img_err = _resolve_images_dir(root, boundary)
    if img_err:
        evidence["errors"].append(img_err)
        return evidence
    if img_dir is not None:
        evidence["images_resolved"] = str(img_dir)
        n_img = 0
        for _f in _iter_image_files(img_dir):
            n_img += 1
            evidence["has_images_candidate"] = True
            # Presence proof only; full coverage enforced via annotation file_name refs.
            break
        evidence["n_jpeg_files"] = n_img
        evidence["readable_files"] += n_img

    # Flat / synthetic layouts: JPEGs directly under root (rglob skips dir symlinks).
    flat_n = _count_flat_root_images(root)
    if flat_n:
        evidence["has_images_candidate"] = True
        evidence["n_jpeg_files"] = max(int(evidence["n_jpeg_files"]), flat_n)
        if img_dir is None:
            evidence["readable_files"] += flat_n

    if ann_paths:
        n_refs, n_ok, ref_errs = _validate_annotation_image_refs(root, ann_paths)
        evidence["n_image_refs"] = n_refs
        evidence["n_image_refs_resolved"] = n_ok
        evidence["errors"].extend(ref_errs[:50])
        if n_refs > 0 and n_ok != n_refs:
            evidence["errors"].append(
                f"INCOMPLETE_IMAGE_REF_COVERAGE:{n_ok}/{n_refs}"
            )

    refs_ok = evidence["n_image_refs"] == 0 or (
        evidence["n_image_refs"] > 0
        and evidence["n_image_refs_resolved"] == evidence["n_image_refs"]
    )
    evidence["ok"] = bool(
        evidence["readable_files"] > 0
        and evidence["has_annotations_candidate"]
        and evidence["has_images_candidate"]
        and refs_ok
        and not any(
            e.startswith(
                (
                    "BROKEN_",
                    "IMAGES_SYMLINK_OUTSIDE",
                    "IMAGES_DIR_OUTSIDE",
                    "IMAGES_PATH_INVALID",
                    "IMAGES_SYMLINK_NOT_DIR",
                    "IMAGES_DIR_INACCESSIBLE",
                    "INCOMPLETE_IMAGE_REF",
                    "ANN_IMAGE_OUTSIDE",
                    "ANN_IMAGE_UNSAFE",
                )
            )
            or e.startswith("ANN_UNREADABLE")
            for e in evidence["errors"]
        )
    )
    # Ambiguity: multiple primary annotation candidates with conflicting refs already
    # surface via ref errors; require at least one clean ann name when multiple exist.
    if len(ann_paths) > 1:
        primary = [p for p in ann_paths if p.name.lower() in _ANN_NAMES]
        if not primary:
            evidence["errors"].append("AMBIGUOUS_ANNOTATION_CANDIDATES")
            evidence["ok"] = False
    return evidence


def load_mapping_draft() -> dict[str, Any]:
    if not MAPPING_DRAFT.exists():
        return {"door_excluded": True, "mappings": {}}
    return json.loads(MAPPING_DRAFT.read_text(encoding="utf-8"))


class P7Runner:
    def __init__(self, *, require_auth_token: str | None = None):
        self.require_auth_token = require_auth_token

    def build_plan(self, mode: Mode = "plan_only") -> P7Plan:
        plan = P7Plan(mode=mode)
        plan.notes.append("Uses frozen OI FREEZE thr; no LVIS recalibration.")
        plan.notes.append("Door excluded from LVIS unk metrics (D2).")
        plan.notes.append("dry_run never opens LVIS files.")
        return plan

    def _require_full_token(self) -> None:
        tok = self.require_auth_token or ""
        if not tok.startswith("P7_AUTHORIZED:"):
            raise PermissionError("P7 full mode blocked: missing P7_AUTHORIZED token")

    def run(
        self,
        mode: Mode = "plan_only",
        *,
        allow_lvis: bool = False,
        lvis_root: str | None = None,
        require_gpu: bool = False,
        device: str | None = None,
        transfer_fn: Callable[[Path, dict[str, Any]], dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if mode == "full":
            self._require_full_token()
            assert_lvis_access_blocked(
                allow_lvis=allow_lvis, lvis_root=lvis_root, context="P7Runner.full"
            )
            require_gpu = True

        plan = self.build_plan(mode)
        mapping = load_mapping_draft()
        out: dict[str, Any] = {
            "phase": "P7",
            "mode": mode,
            "plan": plan.to_dict(),
            "device_inventory": device_inventory(),
            "gpu_ops": list(GPU_OPS),
            "cpu_ops": list(CPU_OPS),
            "lvis_accessed": False,
            "final_test_accessed": False,
            "recalibration": False,
            "door_excluded": True,
            "mapping_draft_present": MAPPING_DRAFT.exists(),
            "mapping_keys": sorted(list((mapping.get("mappings") or mapping).keys()))[:20]
            if isinstance(mapping, dict)
            else [],
        }

        blocked = True
        try:
            assert_lvis_access_blocked(
                allow_lvis=allow_lvis, lvis_root=lvis_root, context="P7Runner.probe"
            )
            blocked = False
        except PermissionError:
            blocked = True
        out["lvis_access_blocked"] = blocked

        if mode == "plan_only":
            out["status"] = "PLAN_ONLY_OK"
            return out

        if require_gpu:
            resolve_device(device, require_gpu=True)

        out["synthetic_transfer"] = {
            "n_images": 0,
            "note": "no_lvis_io_in_dry_run",
            "door_excluded": True,
        }
        if mode == "dry_run":
            out["status"] = "DRY_RUN_OK"
            return out

        # full
        evidence = verify_lvis_root(lvis_root or "")
        out["lvis_evidence"] = evidence
        if not evidence.get("ok"):
            out["status"] = "BLOCKED_LVIS_ROOT_INCOMPLETE"
            raise FileNotFoundError(
                "P7 LVIS root missing annotations/images evidence: " + json.dumps(evidence)
            )

        root = Path(lvis_root)  # type: ignore[arg-type]
        if transfer_fn is None:
            from implementation.p7.transfer_eval import default_transfer_eval

            def transfer_fn(root_path, mapping_blob, **_kw):  # noqa: F811
                # Authorized full runs may evaluate non-synthetic roots only with
                # allow_live_detector; synthetic fixtures never need it.
                return default_transfer_eval(
                    root_path, mapping_blob, allow_live_detector=True
                )

            out["transfer_fn"] = "implementation.p7.transfer_eval.default_transfer_eval"
        else:
            out["transfer_fn"] = "injected"
        metrics = transfer_fn(root, mapping)
        # Synthetic software fixtures are not scientific LVIS access
        is_synth = bool((metrics or {}).get("software_test_only"))
        out["lvis_accessed"] = not is_synth
        out["software_test_only"] = is_synth
        out["metrics"] = metrics
        out["status"] = "FULL_OK"
        return out

"""Default P7 frozen-transfer evaluation harness.

Synthetic fixtures: software tests (precomputed dets and/or injectable inference).
Live path: frozen FREEZE thr + frozen E1 checkpoint + federated GT filtering.

Never writes FREEZE, checkpoints, or Tier A. Never tunes thresholds from transfer data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

from implementation.data.splits import load_protocol_constants
from implementation.eval.matching import original_argmax_counts
from implementation.p3a.cache import _process_image, load_prototypes_ordered
from implementation.p3a.model_io import E1_CKPT, load_e1_detector
from implementation.p3a.offline_eval import reject_for_method
from implementation.p7.federated import (
    FederatedAnnotationError,
    require_federated_metadata,
    select_eligible_unk_gt_boxes,
)
from implementation.p7.mapping_validate import (
    MappingValidationError,
    validate_annotations_against_categories,
    validate_draft_file_structure,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FREEZE_PATH = PROJECT_ROOT / "experiments" / "FREEZE.json"
FORBIDDEN_KWARGS = frozenset(
    {
        "tau_d",
        "tau_s",
        "tau_r",
        "tau_e",
        "e1_tau_d",
        "thresholds",
        "write_freeze",
        "mutate_freeze",
        "freeze_path",
        "tier_a_write",
        "allow_p8",
        "enter_p8",
        "recalibrate",
        "fit_thresholds",
    }
)

InferenceFn = Callable[[dict[str, Any], Path], dict[str, Any]]


class TransferEvalError(RuntimeError):
    """Fail-closed transfer evaluation error."""


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_freeze_readonly() -> dict[str, Any]:
    if not FREEZE_PATH.is_file():
        raise TransferEvalError(f"FREEZE missing: {FREEZE_PATH}")
    return json.loads(FREEZE_PATH.read_text(encoding="utf-8"))


def _stage_b_thr(freeze: dict[str, Any]) -> dict[str, Any]:
    thr = freeze.get("stage_b_thresholds") or {}
    required = ("tau_d", "tau_s", "tau_r", "tau_e", "e1_tau_d", "c2_method")
    missing = [k for k in required if k not in thr]
    if missing:
        raise TransferEvalError(f"FREEZE missing stage_b_thresholds keys: {missing}")
    return {
        "tau_d": float(thr["tau_d"]),
        "tau_s": float(thr["tau_s"]),
        "tau_r": float(thr["tau_r"]),
        "tau_e": float(thr["tau_e"]),
        "e1_tau_d": float(thr["e1_tau_d"]),
        "c2_method": str(thr["c2_method"]),
        "u_sem_mode": "margin",
    }


def _verify_checkpoint(freeze: dict[str, Any]) -> str:
    if not E1_CKPT.is_file():
        raise TransferEvalError(f"invalid checkpoint reference: missing {E1_CKPT}")
    ckpt_sha = _sha256(E1_CKPT)
    expected = (freeze.get("code_hashes") or {}).get("e1")
    if not expected:
        raise TransferEvalError("FREEZE missing code_hashes.e1 (model configuration incomplete)")
    if ckpt_sha != expected:
        raise TransferEvalError("E1 checkpoint sha mismatch vs FREEZE code_hashes.e1")
    return ckpt_sha


def _find_annotations(root: Path) -> Path:
    preferred = ["lvis_v1_val.json", "lvis_val.json", "annotations.json", "synthetic_lvis.json"]
    for name in preferred:
        p = root / name
        if p.is_file() and p.stat().st_size > 0:
            return p
    for p in sorted(root.rglob("*.json")):
        if p.name.lower() in {n.lower() for n in preferred} or "lvis" in p.name.lower():
            if p.stat().st_size > 0:
                return p
    raise TransferEvalError("no annotations JSON found under transfer root")


def _xywh_to_xyxy(bbox: list[float]) -> list[float]:
    x, y, w, h = [float(v) for v in bbox]
    return [x, y, x + w, y + h]


def _reject_kwargs(kwargs: dict[str, Any]) -> None:
    bad = sorted(set(kwargs) & FORBIDDEN_KWARGS)
    if bad:
        raise TransferEvalError(
            f"P7 frozen transfer rejects threshold/FREEZE/Tier-A/P8 kwargs: {bad}"
        )


def _validate_detection_dict(det: dict[str, Any], *, image_id: Any) -> dict[str, torch.Tensor]:
    required = ("boxes", "scores", "labels", "d", "energy", "u_sem_margin", "r_pc")
    for fld in required:
        if fld not in det:
            raise TransferEvalError(f"invalid model output image {image_id}: missing {fld}")
    boxes = torch.as_tensor(det["boxes"], dtype=torch.float32).reshape(-1, 4)
    scores = torch.as_tensor(det["scores"], dtype=torch.float32).reshape(-1)
    labels = torch.as_tensor(det["labels"], dtype=torch.int64).reshape(-1)
    d = torch.as_tensor(det["d"], dtype=torch.float32).reshape(-1)
    energy = torch.as_tensor(det["energy"], dtype=torch.float32).reshape(-1)
    u_m = torch.as_tensor(det["u_sem_margin"], dtype=torch.float32).reshape(-1)
    r_pc = torch.as_tensor(det["r_pc"], dtype=torch.float32).reshape(-1)
    n = int(boxes.shape[0])
    if not all(int(t.shape[0]) == n for t in (scores, labels, d, energy, u_m, r_pc)):
        raise TransferEvalError(f"invalid model output image {image_id}: length mismatch")
    return {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "d": d,
        "energy": energy,
        "u_sem_margin": u_m,
        "u_sem_entropy": u_m.clone(),
        "r_pc": r_pc,
    }


def _aggregate_aose(
    per_image: list[dict[str, Any]],
    method: str,
    thr: dict[str, Any],
) -> dict[str, Any]:
    tot = {
        "method": method,
        "a_ose_raw": 0,
        "unk_gt": 0,
        "unk_localized": 0,
        "missed_unknown": 0,
        "false_known_assignments": 0,
        "n_images": 0,
    }
    tau_d = thr["e1_tau_d"] if method == "e1" else thr["tau_d"]
    for row in per_image:
        reject = reject_for_method(
            row,
            method,
            u_sem_mode=thr["u_sem_mode"],
            tau_d=float(tau_d),
            tau_s=float(thr["tau_s"]),
            tau_r=float(thr["tau_r"]),
            tau_e=float(thr["tau_e"]),
        )
        conf = (~reject).float() if reject.numel() else torch.zeros(0)
        u = original_argmax_counts(
            row["boxes"],
            row["scores"],
            row["labels"],
            conf,
            row["unk_gt_xyxy"],
            det_thr=0.3,
            known_thr=0.5,
        )
        for k in ("unk_gt", "unk_localized", "a_ose_raw", "missed_unknown", "false_known_assignments"):
            tot[k] += int(u[k])
        tot["n_images"] += 1
    gt = int(tot["unk_gt"])
    tot["a_ose_per_gt"] = float(tot["a_ose_raw"]) / float(gt) if gt else 0.0
    tot["recall"] = float(tot["unk_localized"]) / float(gt) if gt else 0.0
    return tot


def _per_class_unk_from_rows(
    per_image_meta: list[dict[str, Any]],
    categories: list[dict[str, Any]],
) -> dict[str, Any]:
    name_by_id = {int(c["id"]): str(c["name"]) for c in categories if c["role"] == "unknown"}
    counts = {n: 0 for n in name_by_id.values()}
    eligibility_summary: dict[str, int] = {}
    for meta in per_image_meta:
        for elig in meta.get("category_eligibility") or []:
            st = str(elig.get("status"))
            eligibility_summary[st] = eligibility_summary.get(st, 0) + 1
            if elig.get("eligible_unk_gt") and elig.get("role") == "unknown":
                # count boxes via n from eligible list split is approximate; use per-image boxes
                pass
        # Count eligible unk boxes by matching category from anns already filtered into meta
        for cid, nbox in (meta.get("eligible_unk_gt_by_class") or {}).items():
            name = name_by_id.get(int(cid))
            if name:
                counts[name] += int(nbox)
    return {"per_class_unk_gt": counts, "eligibility_status_counts": eligibility_summary}


def _build_default_inference_fn(device: torch.device) -> InferenceFn:
    consts = load_protocol_constants()
    det_thr = float(consts["det_thr"])
    cutout_frac = float(consts["cutout_frac"])
    rpc_batch = int(consts.get("rpc_batch_size") or 8)
    model = load_e1_detector(device)
    protos = load_prototypes_ordered(device)
    # FREEZE deploys c2_nor — do not compute rpc for primary transfer scoring path
    compute_rpc = False

    def _fn(image_rec: dict[str, Any], image_path: Path) -> dict[str, Any]:
        if not image_path.is_file():
            raise TransferEvalError(f"invalid image input: missing {image_path}")
        try:
            img = to_tensor(Image.open(image_path).convert("RGB"))
        except Exception as exc:  # noqa: BLE001
            raise TransferEvalError(f"invalid image input {image_path}: {exc}") from exc
        out = _process_image(
            model,
            protos,
            img,
            det_thr=det_thr,
            cutout_frac=cutout_frac,
            rpc_batch=rpc_batch,
            compute_rpc=compute_rpc,
        )
        return {
            "boxes": out["boxes"],
            "scores": out["scores"],
            "labels": out["labels"],
            "d": out["d"],
            "energy": out["energy"],
            "u_sem_margin": out["u_sem_margin"],
            "r_pc": out["r_pc"],
        }

    return _fn


def _run_detector_loop(
    *,
    root: Path,
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    categories: list[dict[str, Any]],
    thr: dict[str, Any],
    inference_fn: InferenceFn,
    require_federated: bool,
) -> dict[str, Any]:
    if require_federated:
        require_federated_metadata(images)
    else:
        # Software tests may omit keys only if every image explicitly opts in
        for im in images:
            if "not_exhaustive_category_ids" not in im or (
                "neg_category_ids" not in im and "negative_category_ids" not in im
            ):
                if not im.get("software_federated_exempt"):
                    raise FederatedAnnotationError(
                        f"image {im.get('id')}: federated fields missing "
                        "(set software_federated_exempt for synthetic-only exemption)"
                    )

    role_by_id = {int(c["id"]): str(c["role"]) for c in categories}
    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for a in annotations:
        anns_by_image.setdefault(int(a["image_id"]), []).append(a)

    rows: list[dict[str, Any]] = []
    per_image_meta: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    skipped_images: list[dict[str, Any]] = []

    for im in images:
        iid = int(im["id"])
        fp = root / str(im["file_name"])
        try:
            gt_info = select_eligible_unk_gt_boxes(
                image=im,
                annotations=anns_by_image.get(iid, []),
                role_by_id=role_by_id,
                xywh_to_xyxy=_xywh_to_xyxy,
            )
            # per-class eligible counts
            by_class: dict[int, int] = {}
            for elig in gt_info["category_eligibility"]:
                if elig.get("eligible_unk_gt"):
                    cid = int(elig["category_id"])
                    # count positive unk boxes for this cat on image
                    n = sum(
                        1
                        for a in anns_by_image.get(iid, [])
                        if int(a["category_id"]) == cid and role_by_id.get(cid) == "unknown"
                    )
                    by_class[cid] = n
            gt_info["eligible_unk_gt_by_class"] = by_class

            det_raw = inference_fn(im, fp)
            det = _validate_detection_dict(det_raw, image_id=iid)
            unk_gt = torch.as_tensor(gt_info["eligible_unk_gt_xyxy"], dtype=torch.float32).reshape(
                -1, 4
            )
            rows.append(
                {
                    "image_id": iid,
                    **det,
                    "unk_gt_xyxy": unk_gt
                    if unk_gt.numel()
                    else torch.zeros((0, 4), dtype=torch.float32),
                }
            )
            per_image_meta.append(gt_info)
        except (TransferEvalError, FederatedAnnotationError, MappingValidationError) as exc:
            failures.append({"image_id": iid, "error": str(exc)})
            skipped_images.append({"image_id": iid, "reason": str(exc)})

    if not rows and failures:
        raise TransferEvalError(
            "detector loop produced no usable images: " + json.dumps(failures[:5])
        )

    c2_method = thr["c2_method"]
    if c2_method not in {"c2_nor", "c2_full"}:
        raise TransferEvalError(f"unsupported FREEZE c2_method {c2_method!r}")

    methods = {
        "e1": _aggregate_aose(rows, "e1", thr),
        "energy": _aggregate_aose(rows, "energy", thr),
        "c2": _aggregate_aose(rows, c2_method, thr),
    }
    class_info = _per_class_unk_from_rows(per_image_meta, categories)
    excluded = [{"id": c["id"], "name": c["name"]} for c in categories if c["role"] == "excluded"]
    return {
        "n_images_evaluated": len(rows),
        "n_images_listed": len(images),
        "n_annotations": len(annotations),
        "methods": methods,
        "per_class_unk_gt": class_info["per_class_unk_gt"],
        "eligibility_status_counts": class_info["eligibility_status_counts"],
        "excluded_categories": excluded,
        "inference_failures": failures,
        "skipped_images": skipped_images,
        "federated_required": require_federated,
        "residual_fn_risk_note": (
            "Non-exhaustive absent unknowns are not counted as GT; "
            "unlabeled instances may cause unmeasured false negatives."
        ),
        "c2_method": c2_method,
        "thresholds_source": "FREEZE.stage_b_thresholds",
        "matching": "original_argmax",
        "recalibration": False,
    }


def evaluate_synthetic_fixture(
    root: Path,
    *,
    mapping_draft: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Precomputed-detection synthetic path (software test only)."""
    ann_path = _find_annotations(root)
    blob = json.loads(ann_path.read_text(encoding="utf-8"))
    if blob.get("synthetic_fixture") is not True:
        raise TransferEvalError("evaluate_synthetic_fixture requires synthetic_fixture=true")
    if blob.get("software_test_only") is not True:
        raise TransferEvalError("synthetic fixture must set software_test_only=true")

    categories = blob.get("categories")
    images = blob.get("images")
    annotations = blob.get("annotations")
    detections = blob.get("detections")
    if not isinstance(detections, dict):
        raise TransferEvalError("synthetic fixture missing detections map")
    if not isinstance(images, list) or len(images) == 0:
        raise TransferEvalError("empty dataset: no images")

    meta = validate_annotations_against_categories(
        categories=categories, images=images, annotations=annotations
    )
    if mapping_draft is not None and (mapping_draft.get("mapping") or mapping_draft.get("mappings")):
        validate_draft_file_structure(mapping_draft)

    for im in images:
        fp = root / str(im["file_name"])
        if not fp.is_file():
            raise TransferEvalError(f"missing image file {fp}")

    freeze = _load_freeze_readonly()
    thr = _stage_b_thr(freeze)
    ckpt_sha = _verify_checkpoint(freeze)

    def _inf(image_rec: dict[str, Any], image_path: Path) -> dict[str, Any]:
        key = str(int(image_rec["id"]))
        if key not in detections:
            raise TransferEvalError(f"synthetic detections missing image_id {key}")
        return detections[key]

    # Ensure federated keys or explicit software exemption
    for im in images:
        im.setdefault("software_federated_exempt", True)
        im.setdefault("not_exhaustive_category_ids", [])
        im.setdefault("neg_category_ids", [])

    loop = _run_detector_loop(
        root=root,
        images=images,
        annotations=annotations,
        categories=categories,
        thr=thr,
        inference_fn=_inf,
        require_federated=False,
    )
    return {
        "software_test_only": True,
        "scientific_evidence": False,
        "door_excluded": meta.get("door_excluded", False),
        "freeze_file_sha256": _sha256(FREEZE_PATH),
        "checkpoint_sha256": ckpt_sha,
        "annotations_sha256": _sha256(ann_path),
        "mapping_meta": {
            k: meta[k] for k in ("n_known", "n_unknown", "n_excluded", "door_excluded")
        },
        "note": "SYNTHETIC SOFTWARE TEST — not a scientific LVIS transfer result",
        **loop,
        "n_images": loop["n_images_evaluated"],
    }


def evaluate_live_frozen_transfer(
    root: Path,
    mapping_draft: dict[str, Any],
    *,
    device: torch.device | None = None,
    inference_fn: InferenceFn | None = None,
    software_test: bool = False,
) -> dict[str, Any]:
    """Frozen detector transfer loop with federated GT filtering.

    `software_test=True` allows injectable inference_fn and federated exemptions
    for synthetic fixtures that exercise the live loop without LVIS.
    """
    if mapping_draft is None:
        raise TransferEvalError("missing class mapping configuration")
    # Draft may be {} when resolved_categories are embedded in annotations JSON.
    if mapping_draft.get("mapping") or mapping_draft.get("mappings"):
        validate_draft_file_structure(mapping_draft)

    ann_path = _find_annotations(root)
    blob = json.loads(ann_path.read_text(encoding="utf-8"))

    # Precomputed-only synthetic_fixture must use evaluate_synthetic_fixture
    if blob.get("synthetic_fixture") is True and not blob.get("exercise_live_loop"):
        raise TransferEvalError("live path refused synthetic_fixture; use synthetic evaluator")

    if "resolved_categories" not in blob and "categories" not in blob:
        raise TransferEvalError(
            "live transfer requires resolved_categories (or categories) with id/name/role"
        )
    categories = blob.get("resolved_categories") or blob.get("categories")
    images = blob.get("images") or []
    annotations = blob.get("annotations") or []
    if not images:
        raise TransferEvalError("empty dataset: no images")

    validate_annotations_against_categories(
        categories=categories, images=images, annotations=annotations
    )

    freeze = _load_freeze_readonly()
    thr = _stage_b_thr(freeze)
    ckpt_sha = _verify_checkpoint(freeze)

    if inference_fn is None:
        if software_test and blob.get("detections"):
            dets = blob["detections"]

            def inference_fn(image_rec: dict[str, Any], image_path: Path) -> dict[str, Any]:
                if not image_path.is_file():
                    raise TransferEvalError(f"invalid image input: missing {image_path}")
                key = str(int(image_rec["id"]))
                if key not in dets:
                    raise TransferEvalError(f"synthetic detections missing image_id {key}")
                return dets[key]
        else:
            dev = device or torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            inference_fn = _build_default_inference_fn(dev)

    require_fed = not software_test
    if software_test:
        for im in images:
            im.setdefault("software_federated_exempt", True)
            im.setdefault("not_exhaustive_category_ids", im.get("not_exhaustive_category_ids", []))
            im.setdefault(
                "neg_category_ids",
                im.get("neg_category_ids", im.get("negative_category_ids", [])),
            )

    loop = _run_detector_loop(
        root=root,
        images=images,
        annotations=annotations,
        categories=categories,
        thr=thr,
        inference_fn=inference_fn,
        require_federated=require_fed,
    )
    out = {
        "software_test_only": bool(software_test),
        "scientific_evidence": not bool(software_test),
        "door_excluded": any(
            str(c.get("name", "")).lower() == "door" and c.get("role") == "excluded"
            for c in categories
        ),
        "freeze_file_sha256": _sha256(FREEZE_PATH),
        "checkpoint_sha256": ckpt_sha,
        "annotations_sha256": _sha256(ann_path),
        "note": (
            "SYNTHETIC SOFTWARE TEST — not a scientific LVIS transfer result"
            if software_test
            else "Frozen-transfer evaluation (scientific only under authorized LVIS root)"
        ),
        **loop,
        "n_images": loop["n_images_evaluated"],
    }
    return out


def default_transfer_eval(
    root: Path | str,
    mapping: dict[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Default `transfer_fn(root, mapping)` for P7Runner."""
    _reject_kwargs(kwargs)
    root_p = Path(root)
    if not root_p.is_dir():
        raise TransferEvalError(f"missing dataset root: {root_p}")

    mapping = mapping or {}
    ann_path = _find_annotations(root_p)
    blob = json.loads(ann_path.read_text(encoding="utf-8"))

    # Precomputed synthetic fixture (legacy path)
    if blob.get("synthetic_fixture") is True and not blob.get("exercise_live_loop"):
        return evaluate_synthetic_fixture(root_p, mapping_draft=mapping or None)

    # Synthetic live-loop exercise (software test)
    if blob.get("exercise_live_loop") is True or blob.get("software_live_loop") is True:
        return evaluate_live_frozen_transfer(
            root_p,
            mapping,
            device=kwargs.get("device"),
            inference_fn=kwargs.get("inference_fn"),
            software_test=True,
        )

    allow_live = kwargs.get("allow_live_detector") is True
    if not allow_live:
        raise TransferEvalError(
            "non-synthetic transfer root requires allow_live_detector=True "
            "(only after explicit human P7 research authorization)"
        )
    return evaluate_live_frozen_transfer(
        root_p,
        mapping,
        device=kwargs.get("device"),
        inference_fn=kwargs.get("inference_fn"),
        software_test=False,
    )

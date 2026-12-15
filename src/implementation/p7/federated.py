"""Federated / non-exhaustive annotation handling for P7 (R2.2.1 + LVIS_EVAL_PLAN).

Protocol-backed rules (LVIS_EVAL_PLAN.md §Federated annotation handling):
1. Read per-image not_exhaustive_category_ids and negative category fields.
2. For unknown A-OSE / recall, only count unknown GT that are positively annotated.
3. Do not invent unknown GT from “category absent.”
4. Known mAP-style checks (optional secondary) must restrict to exhaustive cats —
   primary P7 metric here is A-OSE; known-mAP eligibility is recorded, not invented.
5. Residual FN risk must be documented in outputs.

Fail closed when federated metadata is required but cannot be established.
"""
from __future__ import annotations

from typing import Any


class FederatedAnnotationError(ValueError):
    """Fail-closed federated / completeness error."""


def _as_int_set(vals: Any, *, field: str, image_id: Any) -> set[int]:
    if vals is None:
        return set()
    if not isinstance(vals, (list, tuple)):
        raise FederatedAnnotationError(
            f"image {image_id}: {field} must be a list of ints, got {type(vals).__name__}"
        )
    out: set[int] = set()
    for v in vals:
        if isinstance(v, bool) or not isinstance(v, int):
            raise FederatedAnnotationError(
                f"image {image_id}: {field} contains malformed id {v!r}"
            )
        out.add(int(v))
    return out


def extract_federated_fields(image: dict[str, Any]) -> dict[str, Any]:
    """Extract federated fields; empty lists are valid (means none declared)."""
    if not isinstance(image, dict):
        raise FederatedAnnotationError("image entry must be a dict")
    iid = image.get("id")
    not_exh = _as_int_set(
        image.get("not_exhaustive_category_ids"),
        field="not_exhaustive_category_ids",
        image_id=iid,
    )
    # LVIS uses neg_category_ids; accept negative_category_ids alias
    neg = _as_int_set(
        image.get("neg_category_ids", image.get("negative_category_ids")),
        field="neg_category_ids",
        image_id=iid,
    )
    return {
        "image_id": iid,
        "not_exhaustive_category_ids": sorted(not_exh),
        "neg_category_ids": sorted(neg),
        "has_not_exhaustive_key": "not_exhaustive_category_ids" in image,
        "has_neg_key": ("neg_category_ids" in image) or ("negative_category_ids" in image),
    }


def require_federated_metadata(images: list[dict[str, Any]]) -> None:
    """Fail closed if any image lacks required federated keys for live transfer."""
    if not images:
        raise FederatedAnnotationError("empty image list; completeness cannot be established")
    for im in images:
        fed = extract_federated_fields(im)
        if not fed["has_not_exhaustive_key"]:
            raise FederatedAnnotationError(
                f"image {fed['image_id']}: missing not_exhaustive_category_ids "
                "(completeness cannot be established)"
            )
        if not fed["has_neg_key"]:
            raise FederatedAnnotationError(
                f"image {fed['image_id']}: missing neg_category_ids/negative_category_ids "
                "(completeness cannot be established)"
            )


def classify_category_eligibility(
    *,
    category_id: int,
    role: str,
    not_exhaustive: set[int],
    neg_cats: set[int],
    positively_annotated: bool,
) -> dict[str, Any]:
    """Per-category eligibility on one image.

    Roles: known | unknown | excluded | ignored
    """
    if role == "excluded":
        return {
            "category_id": category_id,
            "role": role,
            "eligible_unk_gt": False,
            "eligible_known_ap": False,
            "status": "excluded",
            "reason": "excluded_category",
        }
    if role == "ignored":
        return {
            "category_id": category_id,
            "role": role,
            "eligible_unk_gt": False,
            "eligible_known_ap": False,
            "status": "ignored",
            "reason": "ignored_category",
        }

    exhaustive = category_id not in not_exhaustive
    is_neg = category_id in neg_cats

    if role == "unknown":
        # A-OSE GT only from positive annotations — never invent from absence
        if positively_annotated:
            return {
                "category_id": category_id,
                "role": role,
                "eligible_unk_gt": True,
                "eligible_known_ap": False,
                "status": "positive_unk_gt",
                "reason": "positively_annotated",
                "exhaustive": exhaustive,
            }
        if not exhaustive:
            return {
                "category_id": category_id,
                "role": role,
                "eligible_unk_gt": False,
                "eligible_known_ap": False,
                "status": "uncertain_non_exhaustive_absent",
                "reason": "non_exhaustive_and_not_positively_annotated_do_not_invent_gt",
                "exhaustive": False,
            }
        # Exhaustive + absent: still no invented GT boxes for A-OSE
        return {
            "category_id": category_id,
            "role": role,
            "eligible_unk_gt": False,
            "eligible_known_ap": False,
            "status": "exhaustive_absent_no_gt_box",
            "reason": "do_not_invent_gt_from_absent",
            "exhaustive": True,
            "confirmed_negative": True,  # exhaustive absence ⇒ no instance of this cat
            "explicit_neg_list": is_neg,
        }

    if role == "known":
        # Optional known-AP: only claim precision-like metrics when exhaustive on image
        if positively_annotated and exhaustive:
            return {
                "category_id": category_id,
                "role": role,
                "eligible_unk_gt": False,
                "eligible_known_ap": True,
                "status": "known_positive_exhaustive",
                "reason": "positive_and_exhaustive",
                "exhaustive": True,
            }
        if positively_annotated and not exhaustive:
            return {
                "category_id": category_id,
                "role": role,
                "eligible_unk_gt": False,
                "eligible_known_ap": False,
                "status": "known_positive_non_exhaustive",
                "reason": "positive_but_non_exhaustive_known_ap_ineligible",
                "exhaustive": False,
            }
        if not exhaustive:
            return {
                "category_id": category_id,
                "role": role,
                "eligible_unk_gt": False,
                "eligible_known_ap": False,
                "status": "uncertain_negative",
                "reason": "non_exhaustive_absent_not_confirmed_negative",
                "exhaustive": False,
            }
        return {
            "category_id": category_id,
            "role": role,
            "eligible_unk_gt": False,
            "eligible_known_ap": True,  # exhaustive confirmed empty is OK for AP denom policy
            "status": "confirmed_negative_exhaustive",
            "reason": "exhaustive_absent_or_explicit_neg",
            "exhaustive": True,
            "confirmed_negative": True,
        }

    raise FederatedAnnotationError(f"unknown role {role!r} for category {category_id}")


def select_eligible_unk_gt_boxes(
    *,
    image: dict[str, Any],
    annotations: list[dict[str, Any]],
    role_by_id: dict[int, str],
    xywh_to_xyxy,
) -> dict[str, Any]:
    """Return eligible unknown GT boxes for A-OSE on one image + eligibility audit."""
    fed = extract_federated_fields(image)
    not_exh = set(fed["not_exhaustive_category_ids"])
    neg = set(fed["neg_category_ids"])
    iid = int(image["id"])

    pos_by_cat: dict[int, list[list[float]]] = {}
    skipped_excluded = 0
    skipped_ignored = 0
    invalid = 0
    for a in annotations:
        if int(a["image_id"]) != iid:
            continue
        cid = int(a["category_id"])
        role = role_by_id.get(cid)
        if role is None:
            raise FederatedAnnotationError(
                f"image {iid}: annotation category_id {cid} not in role map"
            )
        if role == "excluded":
            skipped_excluded += 1
            continue
        if role == "ignored":
            skipped_ignored += 1
            continue
        if role != "unknown":
            # known positives tracked only for eligibility tables
            pos_by_cat.setdefault(cid, [])
            if role == "known":
                pos_by_cat[cid].append(list(a["bbox"]))
            continue
        pos_by_cat.setdefault(cid, []).append(list(a["bbox"]))

    eligible_boxes: list[list[float]] = []
    cat_reports: list[dict[str, Any]] = []
    # Report for every category that appears in role map (completeness transparency)
    for cid, role in sorted(role_by_id.items()):
        positively = bool(pos_by_cat.get(cid))
        elig = classify_category_eligibility(
            category_id=cid,
            role=role,
            not_exhaustive=not_exh,
            neg_cats=neg,
            positively_annotated=positively,
        )
        cat_reports.append(elig)
        if elig.get("eligible_unk_gt") and role == "unknown":
            for bb in pos_by_cat.get(cid, []):
                eligible_boxes.append(xywh_to_xyxy(bb))

    return {
        "image_id": iid,
        "federated": fed,
        "eligible_unk_gt_xyxy": eligible_boxes,
        "n_eligible_unk_gt": len(eligible_boxes),
        "skipped_excluded_anns": skipped_excluded,
        "skipped_ignored_anns": skipped_ignored,
        "invalid_anns": invalid,
        "category_eligibility": cat_reports,
        "residual_fn_risk_note": (
            "Non-exhaustive absent unknowns are not counted as GT; "
            "missed detections against unlabeled instances remain an unmeasured FN risk."
        ),
    }

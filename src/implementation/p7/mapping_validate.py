"""P7 category-mapping validators (synthetic or resolved tables).

Does not load LVIS. Operates on explicit in-memory / file dictionaries only.
Door must be role=excluded (or unmapped) per protocol D2.
"""
from __future__ import annotations

import copy
from collections import Counter, defaultdict
from typing import Any


class MappingValidationError(ValueError):
    """Fail-closed mapping / category table error."""


# Approved 2026-11-07 human mapping correction (runtime overlay; draft file unchanged).
APPROVED_P7_RUNTIME_CORRECTION_ID = "2026-11-07_sofa_bed_couch_optional_stress"
APPROVED_REMOVE_SYNONYMS: dict[str, frozenset[str]] = {
    # Couch must not claim LVIS sofa_bed (id 301)
    "couch": frozenset({"sofa_bed"}),
}


ALLOWED_ROLES = frozenset(
    {"known", "unknown", "excluded", "unk_dev", "unk_val", "unk_final", "optional_stress"}
)
# Roles treated as unknown GT for transfer A-OSE (Door excluded separately).
UNKNOWN_ROLES = frozenset({"unknown", "unk_dev", "unk_val", "unk_final"})
EXCLUDED_ROLES = frozenset({"excluded"})


def _norm_name(s: str) -> str:
    return " ".join(str(s).strip().lower().replace("_", " ").split())


def parse_draft_mapping(draft: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize phase_c0 draft (`mapping` list) into role rows (name-level, no IDs)."""
    rows = draft.get("mapping")
    if rows is None:
        rows = draft.get("mappings")
    if isinstance(rows, dict):
        raise MappingValidationError("draft mappings must be a list, not a dict")
    if not isinstance(rows, list) or not rows:
        raise MappingValidationError("empty mapping")
    out: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        if not isinstance(r, dict):
            raise MappingValidationError(f"mapping row {i} not a dict")
        oi = r.get("oi_display_name")
        role = r.get("role")
        if not oi or not str(oi).strip():
            raise MappingValidationError(f"mapping row {i} missing oi_display_name")
        if role not in ALLOWED_ROLES:
            raise MappingValidationError(f"mapping row {i} invalid role {role!r}")
        mapped = bool(r.get("mapped", True))
        syns = list(r.get("lvis_synonyms") or [])
        if role == "unk_final" and _norm_name(str(oi)) == "door":
            # D2: Door excluded
            out.append(
                {
                    "oi_display_name": str(oi),
                    "role": "excluded",
                    "mapped": False,
                    "lvis_synonyms": [],
                    "notes": r.get("notes") or "Door excluded (D2)",
                }
            )
            continue
        if not mapped and role in UNKNOWN_ROLES | {"known"}:
            # unmapped non-Door known/unk is a gap — allow only if explicitly excluded
            if role != "excluded":
                out.append(
                    {
                        "oi_display_name": str(oi),
                        "role": "excluded",
                        "mapped": False,
                        "lvis_synonyms": syns,
                        "notes": r.get("notes") or "unmapped→excluded",
                    }
                )
                continue
        out.append(
            {
                "oi_display_name": str(oi),
                "role": str(role),
                "mapped": mapped,
                "lvis_synonyms": syns,
                "notes": r.get("notes") or "",
            }
        )
    return out


def validate_resolved_category_table(categories: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate a resolved category-ID table used at runtime.

    Each entry: {id: int, name: str, role: known|unknown|excluded, ...}
    """
    if not isinstance(categories, list) or not categories:
        raise MappingValidationError("empty category table")

    ids: list[Any] = []
    names: list[str] = []
    role_by_id: dict[int, str] = {}
    name_by_id: dict[int, str] = {}

    for i, c in enumerate(categories):
        if not isinstance(c, dict):
            raise MappingValidationError(f"category[{i}] not a dict")
        cid = c.get("id")
        name = c.get("name")
        role = c.get("role")
        if cid is None or isinstance(cid, bool) or not isinstance(cid, int):
            raise MappingValidationError(f"category[{i}] invalid or malformed id {cid!r}")
        if cid < 0:
            raise MappingValidationError(f"category[{i}] negative id {cid}")
        if not name or not str(name).strip():
            raise MappingValidationError(f"category[{i}] missing name")
        if role not in {"known", "unknown", "excluded", "ignored"}:
            raise MappingValidationError(
                f"category[{i}] role must be known|unknown|excluded|ignored, got {role!r}"
            )
        ids.append(cid)
        names.append(_norm_name(str(name)))
        if cid in role_by_id:
            # Duplicate ID — report as duplicate before name/role conflict detail
            raise MappingValidationError(f"duplicate category IDs: [{cid}]")
        role_by_id[cid] = role
        name_by_id[cid] = _norm_name(str(name))

    id_counts = Counter(ids)
    dup_ids = sorted([k for k, v in id_counts.items() if v > 1])
    if dup_ids:
        raise MappingValidationError(f"duplicate category IDs: {dup_ids}")

    name_counts = Counter(names)
    dup_names = sorted([k for k, v in name_counts.items() if v > 1])
    if dup_names:
        raise MappingValidationError(f"duplicate category names: {dup_names}")

    # Conflicting known/unknown/excluded via same normalized name already caught by dup names.
    # Door must be excluded if present
    for c in categories:
        if _norm_name(str(c["name"])) == "door" and c["role"] != "excluded":
            raise MappingValidationError("Door must have role=excluded (D2)")

    known = [c for c in categories if c["role"] == "known"]
    unknown = [c for c in categories if c["role"] == "unknown"]
    excluded = [c for c in categories if c["role"] == "excluded"]
    ignored = [c for c in categories if c["role"] == "ignored"]
    if not known:
        raise MappingValidationError("missing required known categories")
    if not unknown:
        raise MappingValidationError("missing required unknown categories")

    return {
        "ok": True,
        "n_known": len(known),
        "n_unknown": len(unknown),
        "n_excluded": len(excluded),
        "n_ignored": len(ignored),
        "excluded_names": sorted({_norm_name(str(c["name"])) for c in excluded}),
        "door_excluded": any(_norm_name(str(c["name"])) == "door" for c in excluded),
        "ids": sorted(role_by_id.keys()),
    }


def validate_annotations_against_categories(
    *,
    categories: list[dict[str, Any]],
    images: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Validate annotation/image references against a resolved category table."""
    meta = validate_resolved_category_table(categories)
    valid_ids = set(meta["ids"])
    image_ids = set()
    for i, im in enumerate(images):
        if not isinstance(im, dict) or "id" not in im:
            raise MappingValidationError(f"image[{i}] missing id")
        iid = im["id"]
        if not isinstance(iid, int) or isinstance(iid, bool):
            raise MappingValidationError(f"image[{i}] malformed id")
        if iid in image_ids:
            raise MappingValidationError(f"duplicate image id {iid}")
        image_ids.add(iid)
        fn = im.get("file_name") or im.get("file_name".replace("_", ""))
        if not im.get("file_name"):
            raise MappingValidationError(f"image[{i}] missing file_name")

    for j, ann in enumerate(annotations):
        if not isinstance(ann, dict):
            raise MappingValidationError(f"annotation[{j}] not a dict")
        cid = ann.get("category_id")
        iid = ann.get("image_id")
        if cid not in valid_ids:
            raise MappingValidationError(f"annotation[{j}] unknown category_id {cid!r}")
        if iid not in image_ids:
            raise MappingValidationError(f"annotation[{j}] missing/invalid image_id {iid!r}")
        bbox = ann.get("bbox")
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            raise MappingValidationError(f"annotation[{j}] invalid bbox")

    return {"ok": True, "n_images": len(images), "n_annotations": len(annotations), **meta}


def apply_approved_p7_runtime_corrections(draft: dict[str, Any]) -> dict[str, Any]:
    """Return a deep-copied draft with approved P7 runtime overlays applied.

    Does not mutate the caller's dict or the on-disk phase_c0 draft file.
    - Removes disallowed known synonyms (Couch ↛ sofa_bed).
    - Leaves optional_stress rows present for provenance; resolver skips them.
    """
    out = copy.deepcopy(draft)
    rows = out.get("mapping")
    if rows is None:
        rows = out.get("mappings")
    if not isinstance(rows, list):
        raise MappingValidationError("draft mappings must be a list")
    applied: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        oi_key = _norm_name(str(row.get("oi_display_name", "")))
        remove = APPROVED_REMOVE_SYNONYMS.get(oi_key)
        if not remove:
            continue
        before = list(row.get("lvis_synonyms") or [])
        after = [s for s in before if _norm_name(s) not in {_norm_name(x) for x in remove}]
        if after != before:
            row["lvis_synonyms"] = after
            note = (
                f"[P7 runtime correction {APPROVED_P7_RUNTIME_CORRECTION_ID}: "
                f"removed synonyms {[s for s in before if s not in after]}]"
            )
            row["notes"] = ((row.get("notes") or "") + " " + note).strip()
            applied.append(
                {
                    "oi_display_name": row.get("oi_display_name"),
                    "removed_synonyms": [s for s in before if s not in after],
                    "remaining_synonyms": after,
                }
            )
    out["_p7_runtime_corrections"] = {
        "id": APPROVED_P7_RUNTIME_CORRECTION_ID,
        "applied": applied,
        "optional_stress_policy": "excluded_from_runtime_known_unknown_table",
    }
    return out


def build_resolved_table_from_draft_and_lvis_cats(
    draft: dict[str, Any],
    lvis_categories: list[dict[str, Any]],
    *,
    apply_approved_corrections: bool = False,
) -> list[dict[str, Any]]:
    """Resolve draft synonyms onto a provided category list (synthetic or LVIS-like).

    Categories without a draft hit are omitted (not silently assigned).
    Missing required known OI names that are mapped in draft → error.

    ``optional_stress`` rows are appendix-only and do **not** enter the runtime
    known/unknown table (approved 2026-11-07; aligns with draft conflict policy).

    When ``apply_approved_corrections`` is True, applies the isolated P7 runtime
    overlay (Couch ↛ sofa_bed) on a copy before resolving.
    """
    if apply_approved_corrections:
        draft = apply_approved_p7_runtime_corrections(draft)

    draft_rows = parse_draft_mapping(draft)
    by_name: dict[str, dict[str, Any]] = {}
    for c in lvis_categories:
        if not isinstance(c, dict) or "id" not in c or "name" not in c:
            raise MappingValidationError("lvis category entry missing id/name")
        by_name[_norm_name(str(c["name"]))] = c

    resolved: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    syn_to_roles: dict[str, set[str]] = defaultdict(set)

    for row in draft_rows:
        role = row["role"]
        # Appendix-only stress pairs: never assign known/unknown runtime roles.
        if role == "optional_stress":
            continue
        if role == "excluded" or not row.get("mapped", True):
            # If synonyms empty (Door), invent excluded placeholder only if name in lvis cats
            for syn in row.get("lvis_synonyms") or []:
                syn_to_roles[_norm_name(syn)].add("excluded")
            # Door: if a category literally named door exists, mark excluded
            if _norm_name(row["oi_display_name"]) == "door" and "door" in by_name:
                c = by_name["door"]
                cid = int(c["id"])
                if cid not in seen_ids:
                    resolved.append(
                        {
                            "id": cid,
                            "name": str(c["name"]),
                            "role": "excluded",
                            "oi_display_name": row["oi_display_name"],
                        }
                    )
                    seen_ids.add(cid)
            continue

        # Map unk_* → unknown for runtime table
        runtime_role = "known" if role == "known" else "unknown"
        hits = 0
        for syn in row.get("lvis_synonyms") or []:
            key = _norm_name(syn)
            syn_to_roles[key].add(runtime_role)
            if key not in by_name:
                continue
            c = by_name[key]
            cid = int(c["id"])
            hits += 1
            if cid in seen_ids:
                # same id via another synonym — role conflict check
                prev = next(x for x in resolved if x["id"] == cid)
                if prev["role"] != runtime_role:
                    raise MappingValidationError(
                        f"conflicting roles for category id {cid}: {prev['role']} vs {runtime_role}"
                    )
                continue
            resolved.append(
                {
                    "id": cid,
                    "name": str(c["name"]),
                    "role": runtime_role,
                    "oi_display_name": row["oi_display_name"],
                }
            )
            seen_ids.add(cid)
        if role == "known" and hits == 0 and row.get("mapped"):
            raise MappingValidationError(
                f"missing required known category for OI {row['oi_display_name']!r}"
            )

    for syn, roles in syn_to_roles.items():
        if len(roles) > 1:
            raise MappingValidationError(f"conflicting roles for synonym {syn!r}: {sorted(roles)}")

    validate_resolved_category_table(resolved)
    return resolved


def validate_draft_file_structure(draft: dict[str, Any]) -> dict[str, Any]:
    """Validate draft mapping file structure without LVIS IDs."""
    rows = parse_draft_mapping(draft)
    oi = [r["oi_display_name"] for r in rows]
    dups = [k for k, v in Counter(oi).items() if v > 1]
    if dups:
        raise MappingValidationError(f"duplicate mapping entries for OI names: {dups}")
    door = [r for r in rows if _norm_name(r["oi_display_name"]) == "door"]
    if not door:
        raise MappingValidationError("Door entry missing from draft")
    if any(r["role"] != "excluded" for r in door):
        raise MappingValidationError("Door must be excluded in normalized draft")
    # synonym conflicts across opposing roles.
    # optional_stress is appendix-only in the draft and may reuse known synonyms
    # (protocol ambiguity documented in readiness reports) — excluded from hard conflicts.
    syn_roles: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r["role"] == "optional_stress":
            continue
        rr = "excluded" if r["role"] == "excluded" else ("known" if r["role"] == "known" else "unknown")
        for s in r.get("lvis_synonyms") or []:
            syn_roles[_norm_name(s)].add(rr)
    for s, roles in syn_roles.items():
        if "known" in roles and "unknown" in roles:
            raise MappingValidationError(f"synonym {s!r} assigned to both known and unknown")
        if "excluded" in roles and len(roles) > 1:
            raise MappingValidationError(f"synonym {s!r} conflicts with excluded")
    return {
        "ok": True,
        "n_rows": len(rows),
        "door_excluded": True,
        "optional_stress_conflict_policy": "ignored_appendix_only",
    }

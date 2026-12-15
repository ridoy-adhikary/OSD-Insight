#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Cross-tier matched comparison (Tier A + B on common OI + LVIS).

Writes only under experiments/cross_tier_matched_comparison/ (+ comparative_evaluation sync).
Does not modify AB_COMPARE, FREEZE, P5, P7, or Tier A sealed artifacts.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image

PROJECT = Path(__file__).resolve().parents[3]
EXP = PROJECT / "experiments" / "cross_tier_matched_comparison"
AB_EXP = PROJECT / "experiments" / "ab_compare_oi_common"
AB_DATA = PROJECT / "dataset" / "ab_compare_oi_common"
OI_AC = PROJECT / "experiments" / "oi"
LOG = EXP / "logs" / "run_cross_tier.log"

sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(OI_AC))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from firewall import assert_writable  # noqa: E402

METHODS_TIER_A = ["e1", "e2", "e4_legacy", "e4_sc", "e5_legacy"]
DET_THR = 0.3
IOU_THR = 0.5
THR_GRID = [i / 20.0 for i in range(1, 20)]
DROP_TOL = 0.05
BOOTSTRAP_N = 500
BOOTSTRAP_SEED = 0
LVIS_ROOT = PROJECT / "dataset" / "lvis"
LVIS_EVAL_ROOT = LVIS_ROOT / "eval_materialized"


def resolve_lvis_image(file_name: str) -> Path:
    """Resolve materialized file_name to on-disk JPEG (P7-style + dataset/lvis fallback)."""
    fn = str(file_name).lstrip("/")
    if ".." in Path(fn).parts:
        raise ValueError(f"unsafe path {fn}")
    bases = (LVIS_EVAL_ROOT, LVIS_ROOT, PROJECT / "research_tier_b" / "datasets" / "lvis_p7")
    for base in bases:
        fp = base / fn
        if fp.is_file() and fp.stat().st_size > 0:
            return fp
    raise FileNotFoundError(fn)


def log(msg: str) -> None:
    line = f"[{datetime.now(timezone.utc).isoformat()}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def write_json(path: Path, obj: Any) -> None:
    assert_writable(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_ridoy() -> None:
    if "ridoy" not in Path(sys.executable).resolve().as_posix():
        raise SystemExit(f"ridoy required, got {sys.executable}")


def load_ab_image(image_id: str, device: torch.device) -> torch.Tensor:
    for split in ("validation", "test"):
        p = AB_DATA / "images" / split / f"{image_id}.jpg"
        if p.is_file() and p.stat().st_size > 0:
            return TF.to_tensor(Image.open(p).convert("RGB")).to(device)
    raise FileNotFoundError(image_id)


def bbox_csv(path: Path) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by[row["ImageID"]].append(row)
    return by


def gt_xyxy(rows: list[dict], h: int, w: int) -> torch.Tensor:
    if not rows:
        return torch.zeros((0, 4), dtype=torch.float32)
    boxes = [
        [float(r["XMin"]) * w, float(r["YMin"]) * h, float(r["XMax"]) * w, float(r["YMax"]) * h]
        for r in rows
    ]
    return torch.tensor(boxes, dtype=torch.float32)


def yaml_known_labels() -> dict[str, int]:
    import yaml

    cfg = yaml.safe_load((AB_EXP / "config" / "ab_classes.yaml").read_text())
    return {n: i + 1 for i, n in enumerate(cfg["known"])}


@torch.no_grad()
def tier_a_setup(device: torch.device):
    from audit_corrections.scoring.score_image import load_calibration_head
    from evaluation.research_pipeline import _proto_dict, assert_ridoy, load_model

    assert_ridoy()
    model, oi_cfg = load_model(device)
    prototypes = _proto_dict(device)
    head = load_calibration_head(PROJECT / "experiments" / "oi" / "e5_calibrated" / "calibration_head_fixed.pt", device)
    return {}, device, model, oi_cfg, prototypes, head


@torch.no_grad()
def precompute_row(model, prototypes, head, image_id: str, device, *, unk_ann, known_ann, name2lab):
    img = load_ab_image(image_id, device)
    _, h, w = img.shape
    from audit_corrections.scoring.score_image import score_image

    out, conf = score_image(model, img, prototypes, head)
    row: dict[str, Any] = {
        "image_id": image_id,
        "boxes": out["boxes"].cpu(),
        "scores": out["scores"].cpu(),
        "labels": out["labels"].cpu(),
        "conf": {m: conf[m].cpu() for m in METHODS_TIER_A},
        "unk_gt": gt_xyxy(unk_ann or [], h, w),
    }
    gboxes, glabs = [], []
    for r in known_ann or []:
        nm = r.get("DisplayName") or r.get("name")
        if nm not in name2lab:
            continue
        gboxes.append(
            [
                float(r["XMin"]) * w,
                float(r["YMin"]) * h,
                float(r["XMax"]) * w,
                float(r["YMax"]) * h,
            ]
        )
        glabs.append(name2lab[nm])
    row["gt_boxes"] = torch.tensor(gboxes, dtype=torch.float32) if gboxes else torch.zeros((0, 4))
    row["gt_labels"] = torch.tensor(glabs, dtype=torch.int64) if glabs else torch.zeros(0, dtype=torch.int64)
    return row


def import_thr_helpers():
    from audit_corrections.eval.thr_sweep import (  # noqa: WPS433
        known_maps_from_cache,
        select_thresholds,
        unk_metrics_from_cache,
    )

    return known_maps_from_cache, select_thresholds, unk_metrics_from_cache


def stage_audit() -> dict[str, Any]:
    log("S1 audit")
    gates = {
        "project_root": str(PROJECT),
        "git_commit": None,
        "python": sys.executable,
        "cuda_available": bool(torch.cuda.is_available()),
        "checkpoint_sha256": sha256_file(PROJECT / "checkpoints" / "e1_baseline.pt"),
        "freeze_sha256": sha256_file(PROJECT / "experiments" / "FREEZE.json"),
        "ab_compare_status": json.loads((AB_EXP / "STATUS.json").read_text()).get("status"),
        "ab_compare_primary_claim_path": str(AB_EXP / "metrics" / "primary_claim.json"),
    }
    try:
        import subprocess

        gates["git_commit"] = (
            subprocess.check_output(["git", "-C", str(PROJECT), "rev-parse", "--short", "HEAD"], text=True).strip()
        )
    except Exception:
        pass
    gates["timestamp"] = datetime.now(timezone.utc).isoformat()
    protected = {
        "FREEZE.json": gates["freeze_sha256"],
        "e1_baseline.pt": gates["checkpoint_sha256"],
        "ab_compare_primary_claim.json": sha256_file(AB_EXP / "metrics" / "primary_claim.json"),
        "P7_TRANSFER_METRICS_INNER.json": sha256_file(
            PROJECT / "experiments" / "phases" / "p7" / "P7_TRANSFER_METRICS_INNER.json"
        ),
    }
    compat = {
        "E1": {"tier": "A+B", "compatible": True, "note": "shared detector + matching"},
        "Energy": {"tier": "B+impl", "compatible": True, "note": "Tier A historical via separate path"},
        "C2_nor": {"tier": "B", "compatible": True, "note": "ignores r_pc; valid on AB cache"},
        "C2_full": {"tier": "B", "compatible": False, "reason": "requires RPC; AB cache compute_rpc=false"},
        "e2_usem": {"tier": "B proxy", "compatible": True, "note": "abl_u semantic proxy in AB run"},
        "E2": {"tier": "A", "compatible": True, "impl": "score_image.e2"},
        "E4_legacy": {"tier": "A", "compatible": True, "limit": "legacy rel vis=1"},
        "E4_sc": {"tier": "A", "compatible": True, "limit": "no occlusion claim"},
        "E5_legacy": {"tier": "A", "compatible": True, "requires": "calibration_head_fixed.pt"},
    }
    write_json(EXP / "audit" / "project_inventory.json", gates)
    write_json(EXP / "audit" / "protected_artifact_audit.json", {"sha256": protected, "unchanged_policy": True})
    write_json(EXP / "audit" / "method_compatibility_matrix.json", compat)
    import yaml

    ab_cfg = yaml.safe_load((AB_EXP / "config" / "ab_classes.yaml").read_text())
    write_json(
        EXP / "audit" / "category_harmonization.json",
        {
            "known_20": ab_cfg["known"],
            "ab_unknown_val": ab_cfg["unknown_val"],
            "ab_unknown_test": ab_cfg["unknown_test"],
            "tier_a_historical_unknowns": "excluded from AB (see LEAKAGE_AUDIT)",
            "lvis_mapping": str(LVIS_ROOT / "resolved_categories.json"),
        },
    )
    write_json(
        EXP / "audit" / "dataset_overlap_audit.json",
        {
            "ab_compare_sealed": True,
            "ab_test_images": len(json.loads((AB_EXP / "data" / "common_test_image_ids.json").read_text())),
            "lvis_p7_images": 19809,
            "oi_image_overlap_tier_a_vs_ab": "by design disjoint unknown classes",
        },
    )
    feas = EXP / "audit" / "feasibility_report.md"
    assert_writable(feas)
    feas.write_text(
        "\n".join(
            [
                "# Cross-tier feasibility",
                "",
                f"- Gates recorded at `{gates['timestamp']}`",
                f"- AB_COMPARE status: **{gates['ab_compare_status']}** (read-only reference)",
                "- LVIS Tier B: sealed P7 metrics only",
                "- LVIS Tier A: new inference on same 19809 population (labeled secondary)",
                "- C2_full excluded (RPC missing on AB cache)",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return gates


def sealed_ab_reference() -> dict[str, Any]:
    ref = {
        "label": "AB_COMPARE confirmatory (sealed — do not modify)",
        "source_dir": str(AB_EXP.relative_to(PROJECT)),
        "primary_claim": json.loads((AB_EXP / "metrics" / "primary_claim.json").read_text()),
        "common_test_by_method": json.loads((AB_EXP / "metrics" / "common_test_by_method.json").read_text()),
        "ranking": json.loads((AB_EXP / "metrics" / "ranking_table.json").read_text()),
        "freeze_sha256": sha256_file(AB_EXP / "thresholds" / "AB_COMPARE_FREEZE.json"),
    }
    write_json(EXP / "open_images" / "metrics" / "sealed_tier_b_ab_compare_reference.json", ref)
    return ref


def stage_oi_tier_a(device: torch.device) -> dict[str, Any]:
    log("S2 OI Tier A extension on AB_COMPARE population")
    from audit_corrections.eval.thr_sweep import METHODS as _M

    assert _M == METHODS_TIER_A or set(_M) == set(METHODS_TIER_A)

    known_maps_from_cache, select_thresholds, unk_metrics_from_cache = import_thr_helpers()
    cfg, _dev, model, _oi_cfg, prototypes, head = tier_a_setup(device)

    val_ids = json.loads((AB_EXP / "data" / "common_val_image_ids.json").read_text())
    test_ids = json.loads((AB_EXP / "data" / "common_test_image_ids.json").read_text())
    known_ids = json.loads((AB_EXP / "data" / "known_val_image_ids.json").read_text())
    val_ann = bbox_csv(AB_DATA / "annotations" / "common_val_unk_bbox.csv")
    test_ann = bbox_csv(AB_DATA / "annotations" / "common_test_unk_bbox.csv")
    known_ann = bbox_csv(AB_DATA / "annotations" / "known_val_bbox.csv")
    name2lab = yaml_known_labels()
    n_classes = len(name2lab)

    t0 = time.perf_counter()
    known_cache, unkval_cache, unktest_cache = [], [], []
    for i, iid in enumerate(known_ids):
        known_cache.append(
            precompute_row(model, prototypes, head, iid, device, unk_ann=None, known_ann=known_ann.get(iid), name2lab=name2lab)
        )
        if (i + 1) % 50 == 0:
            log(f"known_val {i+1}/{len(known_ids)}")
    for i, iid in enumerate(val_ids):
        unkval_cache.append(
            precompute_row(model, prototypes, head, iid, device, unk_ann=val_ann.get(iid), known_ann=None, name2lab=name2lab)
        )
        if (i + 1) % 40 == 0:
            log(f"common_val {i+1}/{len(val_ids)}")
    elapsed_pre = time.perf_counter() - t0
    cache_path = EXP / "open_images" / "caches" / "tier_a_precompute.pt"
    assert_writable(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "meta": {
                "population": "AB_COMPARE_OI_COMMON",
                "n_known_val": len(known_cache),
                "n_common_val": len(unkval_cache),
                "elapsed_s": elapsed_pre,
                "label": "retrospective_tier_a_matched_analysis",
            },
            "known_val": known_cache,
            "common_val": unkval_cache,
        },
        cache_path,
    )

    ref_thr = {m: 0.0 for m in METHODS_TIER_A}
    ref_maps = known_maps_from_cache(known_cache, n_classes, ref_thr, DET_THR, need_75=True)
    e1_ref = ref_maps["e1"]["known_mAP50"]
    sweep_rows = []
    for thr in THR_GRID:
        thr_map = {m: float(thr) for m in METHODS_TIER_A}
        kap = known_maps_from_cache(known_cache, n_classes, thr_map, DET_THR, need_75=True)
        unk, _ = unk_metrics_from_cache(unkval_cache, thr_map, DET_THR, IOU_THR)
        for m in METHODS_TIER_A:
            sweep_rows.append(
                {
                    "method": m,
                    "known_thr": float(thr),
                    "known_mAP50": kap[m]["known_mAP50"],
                    "known_mAP75": kap[m]["known_mAP75"],
                    **{
                        k: unk[m][k]
                        for k in (
                            "unk_gt",
                            "unk_localized",
                            "a_ose_raw",
                            "missed_unknown",
                            "false_known_assignments",
                            "recall",
                            "a_ose_per_gt",
                        )
                    },
                }
            )
    chosen = select_thresholds(sweep_rows, e1_ref, DROP_TOL)
    thr_by_method = {m: chosen[m]["known_thr"] for m in METHODS_TIER_A}
    write_json(
        EXP / "open_images" / "thresholds" / "tier_a_thr_sweep_common_val.json",
        {"e1_ref_known_mAP50": e1_ref, "selection": chosen, "rows": sweep_rows},
    )

    log("S2b one-shot common_test (Tier A)")
    for i, iid in enumerate(test_ids):
        unktest_cache.append(
            precompute_row(
                model, prototypes, head, iid, device, unk_ann=test_ann.get(iid), known_ann=None, name2lab=name2lab
            )
        )
    test_m, pred_dump = unk_metrics_from_cache(unktest_cache, thr_by_method, DET_THR, IOU_THR, dump=True)
    test_kap = known_maps_from_cache(known_cache, n_classes, thr_by_method, DET_THR, need_75=True)

    matched = []
    for m in METHODS_TIER_A:
        matched.append(
            {
                "method": m,
                "tier": "A",
                "known_thr": thr_by_method[m],
                "selection_rule": chosen[m]["rule"],
                "val_known_mAP50": chosen[m]["val_known_mAP50"],
                **test_m[m],
                "known_mAP50_at_thr": test_kap[m]["known_mAP50"],
                "evidence_class": "retrospective_matched_analysis_AB_population",
            }
        )
    write_json(EXP / "open_images" / "metrics" / "tier_a_common_test.json", {"table": matched, "thr_by_method": thr_by_method})
    write_json(EXP / "open_images" / "tables" / "per_image_tier_a_test.json", pred_dump)
    csv_path = EXP / "open_images" / "tables" / "per_image_metrics.csv"
    assert_writable(csv_path)
  # flatten per-image A-OSE for bootstrap / review
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["image_id", "method", "a_ose_raw", "unk_gt", "unk_localized", "known_thr"],
        )
        w.writeheader()
        for ent in pred_dump:
            iid = ent.get("image_id")
            for m, md in (ent.get("methods") or {}).items():
                w.writerow(
                    {
                        "image_id": iid,
                        "method": m,
                        "a_ose_raw": md.get("a_ose_raw"),
                        "unk_gt": md.get("unk_gt"),
                        "unk_localized": md.get("unk_localized"),
                        "known_thr": thr_by_method.get(m),
                    }
                )

    # per-class unk (test)
    per_class: dict[str, dict] = defaultdict(lambda: {"unk_gt": 0, "a_ose_raw": 0})
    for row in pred_dump:
        for m in METHODS_TIER_A:
            pass  # pred_dump structure lacks per-class — annotate limitation

    bootstrap = bootstrap_image_level(pred_dump, METHODS_TIER_A, thr_by_method)
    write_json(EXP / "open_images" / "metrics" / "bootstrap_aose_ci.json", bootstrap)

    write_json(
        EXP / "open_images" / "reports" / "OPEN_IMAGES_TIER_A_EXTENSION.md",
        render_oi_report(matched, thr_by_method, elapsed_pre),
    )
    return {"tier_a_test": matched, "thr_by_method": thr_by_method, "elapsed_pre_s": elapsed_pre}


def load_existing_oi() -> dict[str, Any]:
    path = EXP / "open_images" / "metrics" / "tier_a_common_test.json"
    if not path.is_file():
        raise FileNotFoundError("OI metrics missing; run without --skip-oi")
    blob = json.loads(path.read_text(encoding="utf-8"))
    thr = blob.get("thr_by_method") or {r["method"]: r["known_thr"] for r in blob["table"]}
    return {"tier_a_test": blob["table"], "thr_by_method": thr, "elapsed_pre_s": None}


def bootstrap_image_level(pred_dump: list, methods: Sequence[str], thr_map: dict) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    n = len(pred_dump)
    if n < 2:
        return {"note": "insufficient images", "n": n}
    out = {}
    for m in methods:
        vals = [int(ent["methods"][m]["a_ose_raw"]) for ent in pred_dump if m in ent.get("methods", {})]
        if len(vals) != n:
            continue
        boots = []
        for _ in range(BOOTSTRAP_N):
            idx = rng.integers(0, n, size=n)
            boots.append(int(np.sum(np.array(vals)[idx])))
        boots.sort()
        out[m] = {
            "mean_a_ose": float(np.mean(vals)),
            "ci95_low": int(boots[int(0.025 * BOOTSTRAP_N)]),
            "ci95_high": int(boots[int(0.975 * BOOTSTRAP_N)]),
            "n_images": n,
            "n_resamples": BOOTSTRAP_N,
            "seed": BOOTSTRAP_SEED,
            "unit": "image",
        }
    return out


def render_oi_report(matched: list, thr_map: dict, elapsed: float) -> str:
    lines = [
        "# Open Images — Tier A retrospective (AB_COMPARE population)",
        "",
        "**Evidence type:** B — retrospective matched-method analysis on sealed AB test IDs.",
        "**Does not modify** `experiments/ab_compare_oi_common/`.",
        "",
        f"- Precompute time (known_val+common_val): {elapsed:.1f}s",
        f"- Thresholds from AB `common_val` only; test evaluated once.",
        "",
        "| method | a_ose_raw | recall | known_thr |",
        "|--------|----------:|-------:|----------:|",
    ]
    for r in sorted(matched, key=lambda x: x["a_ose_raw"]):
        lines.append(f"| {r['method']} | {r['a_ose_raw']} | {r['recall']:.4f} | {r['known_thr']:.2f} |")
    lines += [
        "",
        "Sealed Tier B confirmatory (AB): Energy 51 < E1 73 = C2_nor 73.",
        "",
    ]
    return "\n".join(lines)


@torch.no_grad()
def stage_lvis_tier_a(device: torch.device, thr_by_method: dict[str, float]) -> dict[str, Any]:
    log("S3 LVIS Tier A transfer (P7 population, frozen thr from AB common_val sweep)")
    from audit_corrections.metrics.unknown_counts import osod_unknown_counts
    from audit_corrections.scoring.score_image import score_image
    from implementation.p7.federated import select_eligible_unk_gt_boxes
    from implementation.p7.transfer_eval import TransferEvalError, _find_annotations, _xywh_to_xyxy

    root = PROJECT / "dataset" / "lvis" / "eval_materialized"
    ann_path = _find_annotations(root)
    blob = json.loads(ann_path.read_text(encoding="utf-8"))
    categories = blob.get("resolved_categories") or blob.get("categories")
    images = blob.get("images") or []
    annotations = blob.get("annotations") or []
    role_by_id = {int(c["id"]): str(c["role"]) for c in categories}
    anns_by_image: dict[int, list] = defaultdict(list)
    for a in annotations:
        anns_by_image[int(a["image_id"])].append(a)

    cfg, _d, model, _c, prototypes, head = tier_a_setup(device)
    t0 = time.perf_counter()
    metrics = {m: {"a_ose_raw": 0, "unk_gt": 0, "unk_localized": 0, "n_images": 0} for m in METHODS_TIER_A}
    per_image: list[dict] = []
    failures = []

    for k, im in enumerate(images):
        iid = int(im["id"])
        try:
            fp = resolve_lvis_image(str(im["file_name"]))
            gt_info = select_eligible_unk_gt_boxes(
                image=im,
                annotations=anns_by_image.get(iid, []),
                role_by_id=role_by_id,
                xywh_to_xyxy=_xywh_to_xyxy,
            )
            unk_gt = torch.tensor(gt_info["eligible_unk_gt_xyxy"], dtype=torch.float32).reshape(-1, 4)
            pil = Image.open(fp).convert("RGB")
            img = TF.to_tensor(pil).to(device)
            out, conf = score_image(model, img, prototypes, head)
            entry = {"image_id": iid, "methods": {}}
            for m in METHODS_TIER_A:
                u = osod_unknown_counts(
                    out["boxes"].cpu(),
                    out["scores"].cpu(),
                    out["labels"].cpu(),
                    conf[m].cpu(),
                    unk_gt,
                    det_thr=DET_THR,
                    known_thr=float(thr_by_method[m]),
                    iou_thr=IOU_THR,
                )
                for key in ("unk_gt", "unk_localized", "a_ose_raw"):
                    metrics[m][key] += int(u[key])
                metrics[m]["n_images"] += 1
                entry["methods"][m] = {kk: u[kk] for kk in ("a_ose_raw", "unk_gt", "unk_localized", "recall")}
            per_image.append(entry)
        except Exception as exc:  # noqa: BLE001
            failures.append({"image_id": iid, "error": str(exc)})
        if (k + 1) % 500 == 0:
            log(f"lvis {k+1}/{len(images)} failures={len(failures)}")
            write_json(EXP / "lvis" / "logs" / "progress.json", {"done": k + 1, "total": len(images)})

    elapsed = time.perf_counter() - t0
    p7 = json.loads((PROJECT / "experiments" / "phases" / "p7" / "P7_TRANSFER_METRICS_INNER.json").read_text())
    sealed_tb = {k: p7["methods"][k]["a_ose_raw"] for k in ("e1", "energy", "c2")}

    table = []
    for m in METHODS_TIER_A:
        gt = max(metrics[m]["unk_gt"], 1)
        table.append(
            {
                "method": m,
                "tier": "A",
                "a_ose_raw": int(metrics[m]["a_ose_raw"]),
                "unk_gt": int(metrics[m]["unk_gt"]),
                "unk_localized": int(metrics[m]["unk_localized"]),
                "recall": float(metrics[m]["unk_localized"]) / float(gt),
                "a_ose_per_gt": float(metrics[m]["a_ose_raw"]) / float(gt),
                "n_images": int(metrics[m]["n_images"]),
                "known_thr_source": "AB_COMPARE common_val Tier A sweep (this run)",
                "threshold_frozen_before_lvis": True,
                "evidence_class": "new_matched_lvis_tier_a_secondary",
                "p7_overlap_note": "Same 19809 LVIS images as sealed P7; not independent replication",
            }
        )
    n_ok = int(metrics[METHODS_TIER_A[0]]["n_images"])
    write_json(
        EXP / "lvis" / "metrics" / "tier_a_transfer.json",
        {
            "methods": table,
            "failures_n": len(failures),
            "success_n": n_ok,
            "failure_rate": len(failures) / max(len(images), 1),
        },
    )
    if len(failures) > max(10, int(0.01 * len(images))):
        raise RuntimeError(f"LVIS Tier A: too many failures ({len(failures)}/{len(images)})")
    write_json(EXP / "lvis" / "metrics" / "sealed_tier_b_p7_reference.json", {"a_ose_raw": sealed_tb, "source": "P7_TRANSFER_METRICS_INNER.json"})
    write_json(EXP / "lvis" / "tables" / "per_image_sample.json", per_image[:200])
    write_json(
        EXP / "lvis" / "metrics" / "efficiency.json",
        {"elapsed_s": elapsed, "n_images": len(images), "ms_per_image": 1000 * elapsed / max(len(images), 1)},
    )
    write_json(EXP / "lvis" / "reports" / "LVIS_TIER_A_TRANSFER.md", render_lvis_report(table, sealed_tb, elapsed))
    return {"tier_a_lvis": table, "sealed_tier_b": sealed_tb, "elapsed_s": elapsed}


def render_lvis_report(tier_a: list, sealed_tb: dict, elapsed: float) -> str:
    lines = [
        "# LVIS — Tier A transfer (P7 population)",
        "",
        "- **Tier B (sealed P7):** Energy {}, E1 {}, C2_nor {}.".format(
            sealed_tb.get("energy"), sealed_tb.get("e1"), sealed_tb.get("c2")
        ),
        "- Thresholds: frozen from AB `common_val` Tier A sweep (not tuned on LVIS).",
        f"- Inference: {elapsed/60:.1f} min on {tier_a[0]['n_images'] if tier_a else '?'} images.",
        "",
        "| Tier A method | a_ose_raw | recall |",
        "|---------------|----------:|-------:|",
    ]
    for r in sorted(tier_a, key=lambda x: x["a_ose_raw"]):
        lines.append(f"| {r['method']} | {r['a_ose_raw']} | {r['recall']:.4f} |")
    return "\n".join(lines)


def stage_combined(oi_tier_a: dict, lvis: dict, ab_ref: dict) -> None:
    rows = []
    for r in ab_ref["ranking"]["ranking"]:
        rows.append(
            {
                "dataset": "OI_AB_COMPARE",
                "method": r["method"],
                "tier": "B_or_shared",
                "a_ose_raw": r["a_ose_raw"],
                "evidence": "sealed_AB_confirmatory",
            }
        )
    for r in oi_tier_a["tier_a_test"]:
        rows.append(
            {
                "dataset": "OI_AB_COMPARE",
                "method": r["method"],
                "tier": "A",
                "a_ose_raw": r["a_ose_raw"],
                "evidence": "retrospective_tier_a",
            }
        )
    for r in lvis["tier_a_lvis"]:
        rows.append(
            {
                "dataset": "LVIS_P7_population",
                "method": r["method"],
                "tier": "A",
                "a_ose_raw": r["a_ose_raw"],
                "evidence": "new_lvis_tier_a",
            }
        )
    for meth, val in lvis["sealed_tier_b"].items():
        rows.append(
            {
                "dataset": "LVIS_P7_population",
                "method": meth,
                "tier": "B",
                "a_ose_raw": val,
                "evidence": "sealed_P7",
            }
        )
    import csv as csvmod

    out_csv = EXP / "combined" / "cross_tier_ranking.csv"
    assert_writable(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            w = csvmod.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    write_json(EXP / "combined" / "claim_evidence_matrix.json", build_claim_matrix(ab_ref, oi_tier_a, lvis))
    final = EXP / "FINAL_COMPARATIVE_REPORT.md"
    assert_writable(final)
    final.write_text(render_final_report(ab_ref, oi_tier_a, lvis) + "\n", encoding="utf-8")
    sync_comparative_evaluation(ab_ref, oi_tier_a, lvis)
    update_comparative_master_report(ab_ref, oi_tier_a, lvis)


def build_claim_matrix(ab_ref, oi_tier_a, lvis) -> dict:
    lvis_ok = bool(lvis.get("tier_a_lvis") and lvis["tier_a_lvis"][0].get("n_images", 0) > 0)
    return {
        "C2_nor_beats_energy_on_OI_AB": {
            "supported": False,
            "evidence": ab_ref["primary_claim"],
        },
        "energy_best_A_OSE_TierB_OI_AB": {"supported": True, "a_ose": 51},
        "energy_best_A_OSE_TierB_LVIS_P7": {"supported": True, "a_ose": 781},
        "tier_a_suite_extension_OI": {"supported": True, "path": "open_images/metrics/tier_a_common_test.json"},
        "tier_a_suite_lvis": {
            "supported": lvis_ok,
            "path": "lvis/metrics/tier_a_transfer.json",
        },
        "c2_full_included": {"supported": False, "reason": "RPC incompatible with AB cache"},
    }


def render_final_report(ab_ref, oi_tier_a, lvis) -> str:
    oi_rows = sorted(oi_tier_a.get("tier_a_test") or [], key=lambda r: r["a_ose_raw"])
    lvis_rows = sorted(lvis.get("tier_a_lvis") or [], key=lambda r: r["a_ose_raw"])
    lvis_ok = bool(lvis_rows and lvis_rows[0].get("n_images", 0) > 0)
    lines = [
        "# FINAL COMPARATIVE REPORT — Cross-tier matched comparison",
        "",
        "## Executive summary",
        f"- Sealed AB: Energy **{ab_ref['primary_claim']['energy_a_ose_raw']}** < E1 "
        f"**{ab_ref['primary_claim']['e1_a_ose_raw']}** ≈ C2_nor **{ab_ref['primary_claim']['c2_nor_a_ose_raw']}**.",
        "- Tier A on same AB test IDs (retrospective).",
        f"- LVIS Tier A: **{'OK' if lvis_ok else 'INCOMPLETE'}**.",
        "- C2_nor does not beat Energy on sealed Tier B evidence.",
        "",
        "### Open Images ranking (A-OSE raw, lower better)",
        "| method | tier | a_ose_raw |",
        "|--------|------|----------:|",
    ]
    for r in ab_ref["ranking"]["ranking"]:
        lines.append(f"| {r['method']} | B sealed | {r['a_ose_raw']} |")
    for r in oi_rows:
        lines.append(f"| {r['method']} | A | {r['a_ose_raw']} |")
    lines += ["", "### LVIS (P7 population)", ""]
    if lvis_ok:
        lines += ["| method | tier | a_ose_raw |", "|--------|------|----------:|"]
        for r in lvis_rows:
            lines.append(f"| {r['method']} | A | {r['a_ose_raw']} |")
        tb = lvis.get("sealed_tier_b") or {}
        lines.append(f"\nSealed Tier B P7: Energy {tb.get('energy')} · E1 {tb.get('e1')} · C2 {tb.get('c2')}")
    else:
        lines.append("_Tier A LVIS not valid — sealed P7 Tier B only._")
    return "\n".join(lines)


def update_comparative_master_report(ab_ref: dict, oi: dict, lvis: dict) -> None:
    path = PROJECT / "comparative_evaluation" / "07_final_report" / "OSD_Insight_Comparative_Research_Report.md"
    assert_writable(path)
    if "## Update — cross-tier matched comparison" in path.read_text(encoding="utf-8"):
        return
    patch = [
        "",
        "---",
        "",
        "## Update — cross-tier matched comparison (2026-11-19)",
        "",
        "**AB_COMPARE (sealed):** Energy **51** < E1 **73** = C2_nor **73**.",
        "",
        "**Tier A, same AB test (retrospective):**",
    ]
    for r in sorted(oi["tier_a_test"], key=lambda x: x["a_ose_raw"]):
        patch.append(f"- {r['method']}: A-OSE **{r['a_ose_raw']}** (thr={r['known_thr']})")
    patch.append("")
    lvis_ok = bool(lvis.get("tier_a_lvis") and lvis["tier_a_lvis"][0].get("n_images", 0) > 0)
    if lvis_ok:
        patch.append("**Tier A LVIS (P7 population, new run):**")
        for r in sorted(lvis["tier_a_lvis"], key=lambda x: x["a_ose_raw"]):
            patch.append(f"- {r['method']}: A-OSE **{r['a_ose_raw']}**")
        patch.append("Sealed Tier B P7: Energy 781 < E1 854 < C2 964.")
    else:
        patch.append("**Tier A LVIS:** pending successful GPU transfer eval.")
    patch.append("")
    with path.open("a", encoding="utf-8") as f:
        f.write("\n".join(patch))


def sync_comparative_evaluation(ab_ref, oi_tier_a, lvis) -> None:
    """Update comparative_evaluation deliverables without touching sealed experiment trees."""
    ce = PROJECT / "comparative_evaluation"
    write_json(
        ce / "03_common_oi_results" / "ab_compare_sealed_snapshot.json",
        {"reference_only": True, "primary_claim": ab_ref["primary_claim"]},
    )
    write_json(
        ce / "05_tier_a_lvis_results" / "tier_a_lvis_matched.json",
        {"methods": lvis["tier_a_lvis"], "note": "P7 population overlap; not independent"},
    )
    summary_lines = [
        "dataset,method,tier,a_ose_raw,evidence_class",
        f"OI_AB,energy,B,{ab_ref['primary_claim']['energy_a_ose_raw']},sealed_AB",
        f"OI_AB,e1,B,{ab_ref['primary_claim']['e1_a_ose_raw']},sealed_AB",
        f"OI_AB,c2_nor,B,{ab_ref['primary_claim']['c2_nor_a_ose_raw']},sealed_AB",
    ]
    for r in oi_tier_a["tier_a_test"]:
        summary_lines.append(f"OI_AB,{r['method']},A,{r['a_ose_raw']},tier_a_retro")
    for r in lvis["tier_a_lvis"]:
        summary_lines.append(f"LVIS_P7,{r['method']},A,{r['a_ose_raw']},tier_a_lvis_new")
    path = ce / "07_final_report" / "RESULTS_SUMMARY.csv"
    assert_writable(path)
    path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")


def manifest_hashes() -> None:
    m = {}
    for p in sorted(EXP.rglob("*")):
        if p.is_file() and "logs/run_cross_tier.log" not in str(p):
            try:
                m[str(p.relative_to(PROJECT))] = sha256_file(p)
            except Exception:
                pass
    write_json(EXP / "SHA256_MANIFEST.json", m)


def set_status(**kwargs) -> None:
    path = EXP / "STATUS.json"
    cur = {}
    if path.exists():
        cur = json.loads(path.read_text(encoding="utf-8"))
    cur.update(kwargs)
    cur["updated_at"] = datetime.now(timezone.utc).isoformat()
    write_json(path, cur)


def main() -> int:
    assert_ridoy()
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-lvis", action="store_true", help="OI Tier A extension only")
    ap.add_argument("--skip-oi", action="store_true", help="Reuse OI metrics; run LVIS only")
    args = ap.parse_args()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log("=== cross_tier_matched_comparison start ===")
    set_status(experiment="cross_tier_matched_comparison", status="RUNNING", skip_lvis=args.skip_lvis)
    try:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required")
        device = torch.device("cuda:0")
        log(f"device={device} {torch.cuda.get_device_name(0)}")
        if not args.skip_oi:
            stage_audit()
        else:
            log("S1 audit skipped (--skip-oi)")
        ab_ref = sealed_ab_reference()
        oi = load_existing_oi() if args.skip_oi else stage_oi_tier_a(device)
        if args.skip_lvis:
            lvis = {"tier_a_lvis": [], "sealed_tier_b": {}, "elapsed_s": 0}
        else:
            lvis = stage_lvis_tier_a(device, oi["thr_by_method"])
        stage_combined(oi, lvis, ab_ref)
        manifest_hashes()
        write_json(EXP / "EXECUTION_LOG.md", f"Completed at {datetime.now(timezone.utc).isoformat()}\n")
        lvis_ok = bool(lvis.get("tier_a_lvis") and lvis["tier_a_lvis"][0].get("n_images", 0) > 0)
        if args.skip_lvis:
            status = "COMPLETE_WITH_EXCLUSIONS"
        elif not lvis_ok:
            status = "COMPLETE_WITH_EXCLUSIONS"
        else:
            status = "COMPLETE"
        st = {"status": status, "oi_done": True, "lvis_done": lvis_ok}
        if lvis_ok:
            st["error"] = ""
        set_status(**st)
        log(f"=== {status} ===")
        return 0
    except Exception as exc:  # noqa: BLE001
        log(f"ABORTED: {exc}")
        log(traceback.format_exc())
        set_status(status="FAILED", error=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
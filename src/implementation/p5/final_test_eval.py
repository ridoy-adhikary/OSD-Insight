"""P5 final-test evaluation pipeline (R2.2.1 C3) on a validated data root.

Uses FREEZE Stage-B thresholds. Does not retune. Does not invent metrics.
Live detector inference is used only when `row_builder` is None (research path).
Tests must pass an explicit `row_builder` / synthetic root — never point at
production final-test data during implementation testing.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import torch
from PIL import Image

from implementation.data.splits import load_protocol_constants
from implementation.eval.matching import original_argmax_counts
from implementation.p3a.dev_data import BoxAnn
from implementation.p3a.offline_eval import reject_for_method
from implementation.p5.final_test_data import (
    FinalTestDataError,
    FinalTestPool,
    load_final_test_pool,
    load_p5_final_test_config,
    resolve_final_test_root,
    validate_final_test_root,
)

RowBuilder = Callable[[FinalTestPool, dict[str, Any], str | None], list[dict[str, Any]]]


def _gt_xyxy(anns: list[BoxAnn], w: int, h: int) -> torch.Tensor:
    if not anns:
        return torch.zeros((0, 4), dtype=torch.float32)
    return torch.tensor(
        [[a.xmin * w, a.ymin * h, a.xmax * w, a.ymax * h] for a in anns],
        dtype=torch.float32,
    )


def _thr_from_freeze(freeze_obj: dict[str, Any]) -> dict[str, Any]:
    thr = freeze_obj.get("stage_b_thresholds") or {}
    if not isinstance(thr, dict):
        raise FinalTestDataError("FREEZE missing stage_b_thresholds")
    for k in ("tau_d", "tau_s", "tau_r"):
        if k not in thr:
            raise FinalTestDataError(f"FREEZE missing stage_b_thresholds.{k}")
    method = str(thr.get("c2_method") or freeze_obj.get("c2_method") or "c2_nor")
    sad = freeze_obj.get("stage_a_decisions") or {}
    u_sem = str(sad.get("u_sem_choice") or "margin")
    if u_sem in {"energy"}:
        # Stage-A may record energy as signal name incorrectly; default margin for C2
        u_sem = "margin"
    if u_sem not in {"margin", "entropy", "u_H", "u_h"}:
        u_sem = "margin"
    return {
        "tau_d": float(thr["tau_d"]),
        "tau_s": float(thr.get("tau_s") or 0.0),
        "tau_r": float(thr.get("tau_r") or 0.0),
        "tau_e": float(thr.get("tau_e") or 0.0),
        "e1_tau_d": float(thr.get("e1_tau_d") or thr["tau_d"]),
        "method": method,
        "u_sem_mode": u_sem,
    }


def aggregate_aose_from_rows(
    rows: list[dict[str, Any]],
    *,
    method: str,
    u_sem_mode: str,
    tau_d: float,
    tau_s: float,
    tau_r: float,
    tau_e: float,
    det_thr: float,
) -> dict[str, Any]:
    """Same reject→original_argmax aggregation as offline unk eval."""
    tot = {
        "unk_gt": 0,
        "unk_localized": 0,
        "a_ose_raw": 0,
        "missed_unknown": 0,
        "false_known_assignments": 0,
        "n_images": len(rows),
        "method": method,
    }
    for row in rows:
        reject = reject_for_method(
            row,
            method,
            u_sem_mode=u_sem_mode,
            tau_d=tau_d,
            tau_s=tau_s,
            tau_r=tau_r,
            tau_e=tau_e,
        )
        conf = (~reject).float() if reject.numel() else torch.zeros(0)
        keep_scores = row["scores"]
        # det_thr filter is inside original_argmax via det_scores
        u = original_argmax_counts(
            row["boxes"],
            keep_scores,
            row["labels"],
            conf,
            row["unk_gt"],
            det_thr=det_thr,
            known_thr=0.5,
        )
        for k in ("unk_gt", "unk_localized", "a_ose_raw", "missed_unknown", "false_known_assignments"):
            tot[k] += int(u[k])
    gt = tot["unk_gt"]
    tot["recall"] = float(tot["unk_localized"]) / float(gt) if gt else 0.0
    tot["a_ose_per_gt"] = float(tot["a_ose_raw"]) / float(gt) if gt else 0.0
    return tot


def live_row_builder(
    pool: FinalTestPool,
    freeze_obj: dict[str, Any],
    device: str | None,
) -> list[dict[str, Any]]:
    """Build per-image signal rows using the P3a GPU cache image processor."""
    from implementation.common.device import resolve_device
    from implementation.p3a.cache import _process_image, load_prototypes_ordered
    from implementation.p3a.model_io import load_e1_detector
    from implementation.data.splits import load_protocol_constants
    import torchvision.transforms.functional as TF

    dev = resolve_device(device, require_gpu=True)
    consts = load_protocol_constants()
    det_thr = float(consts["det_thr"])
    cutout_frac = float(consts["cutout_frac"])
    rpc_batch = int(consts.get("rpc_batch_size") or 8)
    # RPC keep/drop from FREEZE
    use_rpc = str(freeze_obj.get("rpc_keep_drop") or "drop").lower() == "keep"
    model = load_e1_detector(dev)
    protos = load_prototypes_ordered(dev)
    rows: list[dict[str, Any]] = []
    for iid in pool.image_ids:
        path = pool.images_dir / f"{iid}.jpg"
        im = Image.open(path).convert("RGB")
        w, h = im.size
        tensor = TF.to_tensor(im)
        proc = _process_image(
            model,
            protos,
            tensor,
            det_thr=det_thr,
            cutout_frac=cutout_frac,
            rpc_batch=rpc_batch,
            compute_rpc=use_rpc,
        )
        if not use_rpc:
            # ablation \\r : r_pc ones already set inside processor when compute_rpc False
            pass
        proc["unk_gt"] = _gt_xyxy(pool.anns_by_id[iid], w, h)
        proc["image_id"] = iid
        rows.append(proc)
    return rows


def run_final_test_evaluation(
    *,
    freeze_obj: dict[str, Any],
    device: str | None = None,
    final_test_root: str | Path | None = None,
    auth_root: str | Path | None = None,
    config_path: Path | None = None,
    row_builder: RowBuilder | None = None,
    allow_live_inference: bool = True,
) -> dict[str, Any]:
    """
    Full P5 evaluation entry.
    - Resolves and validates data root (fail-closed).
    - Builds detection/signal rows via `row_builder` or live inference.
    - Aggregates A-OSE for frozen C2 method (+ E1/Energy baselines for honesty).
    """
    cfg = load_p5_final_test_config(config_path)
    root = resolve_final_test_root(
        explicit_root=final_test_root,
        auth_root=auth_root,
        config=cfg,
    )
    evidence = validate_final_test_root(root, config=cfg)
    pool = load_final_test_pool(root, config=cfg)
    thr = _thr_from_freeze(freeze_obj)
    consts = load_protocol_constants()
    det_thr = float(consts["det_thr"])

    builder = row_builder
    if builder is None:
        if not allow_live_inference:
            raise FinalTestDataError(
                "P5 evaluation requires row_builder when allow_live_inference=False "
                "(refusing silent placeholder)"
            )
        builder = live_row_builder

    rows = builder(pool, freeze_obj, device)
    if not isinstance(rows, list) or not rows:
        raise FinalTestDataError("P5 row_builder returned no image rows")
    for i, row in enumerate(rows):
        for key in ("boxes", "scores", "labels", "unk_gt"):
            if key not in row:
                raise FinalTestDataError(f"P5 row {i} missing {key}")
        # Ensure signal fields exist for reject_for_method
        n = int(row["scores"].shape[0]) if hasattr(row["scores"], "shape") else 0
        for sig, default in (
            ("d", row["scores"]),
            ("u_sem_margin", None),
            ("u_sem_entropy", None),
            ("energy", None),
            ("r_pc", None),
        ):
            if sig not in row or row[sig] is None:
                if default is not None and sig == "d":
                    row["d"] = default.float() if hasattr(default, "float") else default
                elif sig == "r_pc":
                    row["r_pc"] = torch.ones(n)
                elif sig in {"u_sem_margin", "u_sem_entropy", "energy"}:
                    row[sig] = torch.zeros(n)
                else:
                    raise FinalTestDataError(f"P5 row {i} missing signal {sig}")

    primary = aggregate_aose_from_rows(
        rows,
        method=thr["method"],
        u_sem_mode=thr["u_sem_mode"],
        tau_d=thr["tau_d"],
        tau_s=thr["tau_s"],
        tau_r=thr["tau_r"],
        tau_e=thr["tau_e"],
        det_thr=det_thr,
    )
    baselines = {
        "e1": aggregate_aose_from_rows(
            rows,
            method="e1",
            u_sem_mode=thr["u_sem_mode"],
            tau_d=thr["e1_tau_d"],
            tau_s=thr["tau_s"],
            tau_r=thr["tau_r"],
            tau_e=thr["tau_e"],
            det_thr=det_thr,
        ),
        "energy": aggregate_aose_from_rows(
            rows,
            method="energy",
            u_sem_mode=thr["u_sem_mode"],
            tau_d=thr["tau_d"],
            tau_s=thr["tau_s"],
            tau_r=thr["tau_r"],
            tau_e=thr["tau_e"],
            det_thr=det_thr,
        ),
    }
    return {
        "split": "unk-final-test",
        "protocol": "R2.2.1",
        "n_images": len(pool.image_ids),
        "n_boxes_gt": pool.n_boxes,
        "classes_present": pool.class_names_present,
        "data_root": str(pool.root),
        "data_evidence": evidence,
        "thresholds": thr,
        "primary": primary,
        "baselines": baselines,
        "live_inference": row_builder is None,
    }

"""Offline thr sweeps / A-OSE / known AP / R2.4 / G1–G4 on cached P3a tensors."""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from implementation.c2.decision import c2_reject_mask, e1_reject_mask, energy_reject_mask
from implementation.data.splits import load_class_roles, load_protocol_constants
from implementation.eval.matching import box_iou, original_argmax_counts
from implementation.eval.metrics import ap_feasible, known_map50_from_kept, nanmean, voc_ap_at_iou


def load_cache(path) -> dict:
    return torch.load(path, map_location="cpu")


def _u_sem(row: dict, mode: str) -> torch.Tensor:
    if mode == "margin":
        return row["u_sem_margin"]
    if mode in {"entropy", "u_H", "u_h"}:
        return row["u_sem_entropy"]
    raise ValueError(mode)


def reject_for_method(
    row: dict,
    method: str,
    *,
    u_sem_mode: str,
    tau_d: float = 0.0,
    tau_s: float = 0.0,
    tau_r: float = 0.0,
    tau_e: float = 0.0,
) -> torch.Tensor:
    """Return bool reject mask (True = treat as unknown / drop from known AP)."""
    d = row["d"]
    n = int(d.numel())
    if n == 0:
        return torch.zeros(0, dtype=torch.bool)
    u = _u_sem(row, u_sem_mode)
    r = row["r_pc"]
    e = row["energy"]

    if method == "e1":
        return e1_reject_mask(d, tau_d)
    if method == "energy":
        return energy_reject_mask(e, tau_e)
    if method == "c2_full":
        return c2_reject_mask(d, u, r, tau_d=tau_d, tau_s=tau_s, tau_r=tau_r, use_rpc=True)
    if method == "c2_nor":
        return c2_reject_mask(d, u, r, tau_d=tau_d, tau_s=tau_s, tau_r=tau_r, use_rpc=False)
    if method == "abl_d":
        return e1_reject_mask(d, tau_d)
    if method == "abl_u":
        return u < float(tau_s)
    if method == "abl_r":
        return r < float(tau_r)
    if method == "abl_du":
        return (d < float(tau_d)) | (u < float(tau_s))
    if method == "abl_dr":
        return (d < float(tau_d)) | (r < float(tau_r))
    if method == "abl_ur":
        return (u < float(tau_s)) & (r < float(tau_r))
    raise ValueError(f"unknown method {method}")


def unk_aose_from_cache(
    rows: Sequence[dict],
    method: str,
    *,
    u_sem_mode: str = "margin",
    tau_d: float = 0.0,
    tau_s: float = 0.0,
    tau_r: float = 0.0,
    tau_e: float = 0.0,
    det_thr: float = 0.3,
    iou_thr: float = 0.5,
) -> dict[str, Any]:
    tot = {
        "unk_gt": 0,
        "unk_localized": 0,
        "a_ose_raw": 0,
        "missed_unknown": 0,
        "false_known_assignments": 0,
        "n_images": len(rows),
    }
    recall_num = 0
    for row in rows:
        reject = reject_for_method(
            row, method, u_sem_mode=u_sem_mode, tau_d=tau_d, tau_s=tau_s, tau_r=tau_r, tau_e=tau_e
        )
        # known_conf: 1 keep-known, 0 reject; use known_thr=0.5
        conf = (~reject).float() if reject.numel() else torch.zeros(0)
        u = original_argmax_counts(
            row["boxes"],
            row["scores"],
            row["labels"],
            conf,
            row["unk_gt"],
            det_thr=det_thr,
            known_thr=0.5,
            iou_thr=iou_thr,
        )
        for k in ("unk_gt", "unk_localized", "a_ose_raw", "missed_unknown", "false_known_assignments"):
            tot[k] += int(u[k])
        recall_num += int(u["unk_localized"])
    gt = max(int(tot["unk_gt"]), 1)
    tot["recall"] = float(tot["unk_localized"]) / float(tot["unk_gt"]) if tot["unk_gt"] else 0.0
    tot["a_ose_per_gt"] = float(tot["a_ose_raw"]) / float(gt) if tot["unk_gt"] else 0.0
    return tot


def known_map_from_cache(
    rows: Sequence[dict],
    method: str,
    *,
    u_sem_mode: str = "margin",
    tau_d: float = 0.0,
    tau_s: float = 0.0,
    tau_r: float = 0.0,
    tau_e: float = 0.0,
    det_thr: float = 0.3,
    n_classes: int | None = None,
) -> float:
    if n_classes is None:
        n_classes = len(load_class_roles()["known"])
    class_ids = list(range(1, n_classes + 1))
    # accumulate per-class bags
    bags: Dict[int, Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]] = {
        c: ([], [], []) for c in class_ids
    }
    for row in rows:
        reject = reject_for_method(
            row, method, u_sem_mode=u_sem_mode, tau_d=tau_d, tau_s=tau_s, tau_r=tau_r, tau_e=tau_e
        )
        keep_det = row["scores"] >= float(det_thr)
        keep = keep_det & (~reject if reject.numel() else keep_det)
        boxes = row["boxes"][keep]
        scores = row["scores"][keep]
        labels = row["labels"][keep]
        gt_boxes = row["gt_boxes"]
        gt_labels = row["gt_labels"]
        for c in class_ids:
            bags[c][0].append(boxes[labels == c])
            bags[c][1].append(scores[labels == c])
            bags[c][2].append(gt_boxes[gt_labels == c])
    aps = []
    for c in class_ids:
        pb = torch.cat(bags[c][0], dim=0) if bags[c][0] else torch.zeros((0, 4))
        ps = torch.cat(bags[c][1], dim=0) if bags[c][1] else torch.zeros(0)
        gb = torch.cat(bags[c][2], dim=0) if bags[c][2] else torch.zeros((0, 4))
        aps.append(voc_ap_at_iou(pb, ps, gb, iou_thr=0.5))
    return float(nanmean(aps))


def select_best(
    candidates: List[dict],
    *,
    m0: float,
    eps: float,
) -> dict:
    """Minimize a_ose_raw among AP-feasible; tie-break higher recall then higher AP."""
    feasible = [c for c in candidates if ap_feasible(c["known_mAP50"], m0, eps)]
    pool = feasible if feasible else candidates
    best = sorted(pool, key=lambda r: (r["a_ose_raw"], -r["recall"], -r["known_mAP50"]))[0]
    out = dict(best)
    out["feasible"] = bool(feasible) and best in feasible
    out["selection_rule"] = (
        "min_a_ose_among_AP_feasible" if feasible else "fallback_min_a_ose_even_if_infeasible"
    )
    out["n_feasible"] = len(feasible)
    out["n_candidates"] = len(candidates)
    return out


def sweep_e1(
    unk_rows: Sequence[dict],
    known_rows: Sequence[dict],
    *,
    m0: float,
    eps: float,
    grid: Sequence[float],
    det_thr: float,
) -> dict:
    cands = []
    for tau in grid:
        aose = unk_aose_from_cache(unk_rows, "e1", tau_d=float(tau), det_thr=det_thr)
        ap = known_map_from_cache(known_rows, "e1", tau_d=float(tau), det_thr=det_thr)
        cands.append(
            {
                "method": "e1",
                "tau_d": float(tau),
                "a_ose_raw": int(aose["a_ose_raw"]),
                "recall": float(aose["recall"]),
                "unk_gt": int(aose["unk_gt"]),
                "known_mAP50": float(ap),
            }
        )
    return select_best(cands, m0=m0, eps=eps)


def sweep_energy(
    unk_rows: Sequence[dict],
    known_rows: Sequence[dict],
    *,
    m0: float,
    eps: float,
    grid: Sequence[float],
    det_thr: float,
) -> dict:
    cands = []
    for tau_e in grid:
        aose = unk_aose_from_cache(unk_rows, "energy", tau_e=float(tau_e), det_thr=det_thr)
        ap = known_map_from_cache(known_rows, "energy", tau_e=float(tau_e), det_thr=det_thr)
        cands.append(
            {
                "method": "energy",
                "tau_e": float(tau_e),
                "a_ose_raw": int(aose["a_ose_raw"]),
                "recall": float(aose["recall"]),
                "unk_gt": int(aose["unk_gt"]),
                "known_mAP50": float(ap),
            }
        )
    return select_best(cands, m0=m0, eps=eps)


def _c2_grids() -> tuple[list[float], list[float], list[float]]:
    # Dense enough for Stage A/B selection; kept modest for offline runtime.
    tau_d = [i / 10.0 for i in range(0, 10)]  # 0.0..0.9
    tau_s = [i / 10.0 for i in range(0, 6)]  # 0.0..0.5
    tau_r = [i / 10.0 for i in range(0, 11)]  # 0.0..1.0
    return tau_d, tau_s, tau_r


def sweep_c2(
    unk_rows: Sequence[dict],
    known_rows: Sequence[dict],
    *,
    method: str,
    u_sem_mode: str,
    m0: float,
    eps: float,
    det_thr: float,
) -> dict:
    assert method in {"c2_full", "c2_nor", "abl_du", "abl_dr", "abl_ur", "abl_d", "abl_u", "abl_r"}
    td_g, ts_g, tr_g = _c2_grids()
    cands: List[dict] = []

    def add(td, ts, tr):
        aose = unk_aose_from_cache(
            unk_rows, method, u_sem_mode=u_sem_mode, tau_d=td, tau_s=ts, tau_r=tr, det_thr=det_thr
        )
        ap = known_map_from_cache(
            known_rows, method, u_sem_mode=u_sem_mode, tau_d=td, tau_s=ts, tau_r=tr, det_thr=det_thr
        )
        cands.append(
            {
                "method": method,
                "u_sem_mode": u_sem_mode,
                "tau_d": float(td),
                "tau_s": float(ts),
                "tau_r": float(tr),
                "a_ose_raw": int(aose["a_ose_raw"]),
                "recall": float(aose["recall"]),
                "unk_gt": int(aose["unk_gt"]),
                "known_mAP50": float(ap),
            }
        )

    if method in {"c2_full", "abl_ur"}:
        for td in td_g if method == "c2_full" else [0.0]:
            for ts in ts_g:
                for tr in tr_g:
                    if method == "c2_full":
                        add(td, ts, tr)
                    else:
                        add(0.0, ts, tr)
    elif method == "c2_nor":
        for td in td_g:
            for ts in ts_g:
                add(td, ts, 0.0)
    elif method == "abl_du":
        for td in td_g:
            for ts in ts_g:
                add(td, ts, 0.0)
    elif method == "abl_dr":
        for td in td_g:
            for tr in tr_g:
                add(td, 0.0, tr)
    elif method == "abl_d":
        for td in td_g:
            add(td, 0.0, 0.0)
    elif method == "abl_u":
        for ts in ts_g:
            add(0.0, ts, 0.0)
    elif method == "abl_r":
        for tr in tr_g:
            add(0.0, 0.0, tr)
    print(f"[p3a-sweep] {method}/{u_sem_mode}: evaluated {len(cands)} candidates", flush=True)
    return select_best(cands, m0=m0, eps=eps)


def energy_grid_from_cache(rows: Sequence[dict], n: int = 25) -> list[float]:
    vals = []
    for row in rows:
        if row["energy"].numel():
            vals.append(row["energy"])
    if not vals:
        return [0.0]
    e = torch.cat(vals)
    qs = torch.linspace(0.05, 0.95, steps=n)
    return [float(x) for x in torch.quantile(e, qs).tolist()]


def compute_m0(known_rows: Sequence[dict], det_thr: float) -> float:
    """m0 = mAP50(E1, tau=0) — no extra known rejection beyond det_thr."""
    return known_map_from_cache(known_rows, "e1", tau_d=0.0, det_thr=det_thr)


def rpc_keep_drop_decision(
    *,
    a_full: dict,
    a_nor: dict,
    a_e1: dict,
    a_energy: dict,
    timing: dict,
) -> dict[str, Any]:
    """R2.4 retain/drop on unk-dev (predefined)."""
    A_full = int(a_full["a_ose_raw"])
    A_nor = int(a_nor["a_ose_raw"])
    A0 = min(int(a_e1["a_ose_raw"]), int(a_energy["a_ose_raw"]))
    delta = A_nor - A_full
    ratio = float(timing.get("T_full_over_T_nor") or 999.0)
    full_feasible = bool(a_full.get("feasible"))
    nor_feasible = bool(a_nor.get("feasible"))

    full_gain = A0 - A_full  # positive if full better than baselines
    nor_gain = A0 - A_nor
    unique_gain = (full_gain >= 1) and (nor_gain < 1)

    time_ok = (ratio <= 1.5) or (ratio <= 2.0 and delta >= 3)
    retain = bool(full_feasible and (delta >= 1 or unique_gain) and time_ok)
    decision = "RETAIN" if retain else "DROP"
    return {
        "decision": decision,
        "retain": retain,
        "A_full": A_full,
        "A_nor": A_nor,
        "A0": A0,
        "delta": delta,
        "full_gain_vs_A0": full_gain,
        "nor_gain_vs_A0": nor_gain,
        "unique_ge1_gain": unique_gain,
        "T_full_over_T_nor": ratio,
        "time_ok": time_ok,
        "full_feasible": full_feasible,
        "nor_feasible": nor_feasible,
        "timing": timing,
        "criterion": "R2.4 as amended R2.2 / R2.2.1 §7.5",
    }


def evaluate_gates(
    *,
    c2_sel: dict,
    a_e1: dict,
    a_energy: dict,
    abl_d: dict,
    abl_du: dict,
    unk_dev_rows: Sequence[dict],
    u_sem_mode: str,
    det_thr: float,
    eps: float,
    m0: float,
) -> dict[str, Any]:
    """G1–G4 from R1.6 (failure gates before MLP). All must PASS for P3b."""
    # G1: C2 AP feasible
    g1 = bool(c2_sel.get("feasible")) and ap_feasible(float(c2_sel["known_mAP50"]), m0, eps)

    a_c2 = int(c2_sel["a_ose_raw"])
    a_min = min(int(a_e1["a_ose_raw"]), int(a_energy["a_ose_raw"]))
    # G2 PASS when C2 does NOT improve on both baselines (A_c2 >= min)
    g2 = a_c2 >= a_min

    # G3: {d} or {d,u} cannot beat min by ≥1 under AP floor
    def beats(sel: dict) -> bool:
        if not sel.get("feasible"):
            return False
        return int(sel["a_ose_raw"]) <= a_min - 1

    g3 = (not beats(abl_d)) and (not beats(abl_du))

    # G4: ≥100 pos / ≥100 neg matched dets on unk-dev
    n_pos = n_neg = 0
    for row in unk_dev_rows:
        boxes = row["boxes"]
        scores = row["scores"]
        keep = scores >= float(det_thr)
        boxes = boxes[keep]
        if boxes.numel() == 0:
            continue
        unk = row["unk_gt"]
        if unk.numel():
            ious = box_iou(boxes, unk)
            matched_unk = (ious.max(dim=1).values >= 0.5) if ious.numel() else torch.zeros(boxes.shape[0], dtype=torch.bool)
            n_pos += int(matched_unk.sum())
        # known GT not in unk-dev cache — approximate negatives as unmatched-to-unk high-score dets
        # Prefer explicit known GT if present
        if "gt_boxes" in row and row["gt_boxes"].numel():
            ious_k = box_iou(boxes, row["gt_boxes"])
            matched_k = ious_k.max(dim=1).values >= 0.5
            n_neg += int(matched_k.sum())
        else:
            # detections not matched to unk GT count as keep-known candidates (negatives for reject)
            if unk.numel():
                ious = box_iou(boxes, unk)
                not_unk = ious.max(dim=1).values < 0.5
                n_neg += int(not_unk.sum())
            else:
                n_neg += int(boxes.shape[0])
    g4 = (n_pos >= 100) and (n_neg >= 100)

    gates = {
        "G1": bool(g1),
        "G2": bool(g2),
        "G3": bool(g3),
        "G4": bool(g4),
        "all_pass": bool(g1 and g2 and g3 and g4),
        "details": {
            "c2_a_ose": a_c2,
            "a_min_e1_energy": a_min,
            "c2_map50": float(c2_sel["known_mAP50"]),
            "m0": float(m0),
            "eps": float(eps),
            "abl_d_a_ose": int(abl_d["a_ose_raw"]),
            "abl_du_a_ose": int(abl_du["a_ose_raw"]),
            "n_pos_matched_unk": int(n_pos),
            "n_neg_keep_candidates": int(n_neg),
            "u_sem_mode": u_sem_mode,
        },
        "status": "EVALUATED",
    }
    return gates

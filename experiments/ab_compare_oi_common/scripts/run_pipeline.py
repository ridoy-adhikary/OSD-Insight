#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""AB_COMPARE_OI_COMMON Option A — detachable end-to-end pipeline (no training).

Writes ONLY under experiments/ab_compare_oi_common/ and dataset/ab_compare_oi_common/.
Survives laptop/SSH disconnect when launched via start_detached.sh.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time
import traceback
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor

RIDOY = "/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python"
PROJECT = Path(__file__).resolve().parents[3]
EXP = PROJECT / "experiments" / "ab_compare_oi_common"
DATA = PROJECT / "dataset" / "ab_compare_oi_common"
OI = PROJECT / "dataset" / "open_images_v7"
LOG = EXP / "logs" / "run_pipeline.log"
STATUS = EXP / "STATUS.json"
STAGE = EXP / "logs" / "stage.json"

sys.path.insert(0, str(PROJECT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from firewall import assert_writable  # noqa: E402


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


def set_status(**kwargs) -> None:
    cur = {}
    if STATUS.exists():
        try:
            cur = json.loads(STATUS.read_text(encoding="utf-8"))
        except Exception:
            cur = {}
    cur.update(kwargs)
    cur["updated_at"] = datetime.now(timezone.utc).isoformat()
    write_json(STATUS, cur)


def set_stage(name: str, **extra) -> None:
    write_json(STAGE, {"stage": name, "ts": datetime.now(timezone.utc).isoformat(), **extra})


def assert_ridoy() -> None:
    if "ridoy" not in Path(sys.executable).resolve().as_posix():
        raise SystemExit(f"ridoy required, got {sys.executable}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# -------------------- S3 download / materialize --------------------

def _find_local(image_id: str, split: str) -> Path | None:
    split_name = "validation" if split in {"val", "validation"} else split
    cands = [
        DATA / "images" / split_name / f"{image_id}.jpg",
        OI / "images" / split_name / f"{image_id}.jpg",
        OI / "images" / "train" / f"{image_id}.jpg",
        OI / "images" / "validation" / f"{image_id}.jpg",
        OI / "images" / "test" / f"{image_id}.jpg",
    ]
    for c in cands:
        if c.exists() and c.stat().st_size > 0:
            return c
    return None


def stage_download(workers: int = 8) -> dict[str, Any]:
    set_stage("S3_download")
    # import OI helpers
    sys.path.insert(0, str(OI))
    from download import download_file, image_url  # type: ignore

    plan = list(csv.DictReader((DATA / "manifests" / "download_plan.csv").open()))
    have = miss = linked = failed = 0
    todo: list[tuple[str, str, Path]] = []
    for row in plan:
        iid, split = row["ImageID"], row["split"]
        split_name = "validation" if split in {"val", "validation"} else split
        dest = DATA / "images" / split_name / f"{iid}.jpg"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            have += 1
            continue
        src = _find_local(iid, split_name)
        if src is not None and src.resolve() != dest.resolve():
            if dest.exists() or dest.is_symlink():
                dest.unlink()
            try:
                os.symlink(src.resolve(), dest)
                linked += 1
                have += 1
                continue
            except OSError:
                pass
            # fallback copy via hardlink/copy
            import shutil

            shutil.copy2(src, dest)
            linked += 1
            have += 1
            continue
        todo.append((iid, split_name, dest))

    log(f"download plan={len(plan)} local/symlink_ok={have} to_download={len(todo)}")

    def one(item):
        iid, split_name, dest = item
        url = image_url(split_name, iid)
        download_file(url, dest)
        return iid

    fail_ids = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(one, t): t[0] for t in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            iid = futs[fut]
            try:
                fut.result()
                have += 1
            except Exception as exc:  # noqa: BLE001
                failed += 1
                fail_ids.append({"ImageID": iid, "error": str(exc)})
                log(f"FAIL {iid}: {exc}")
            if n % 25 == 0 or n == len(todo):
                log(f"download progress {n}/{len(todo)} ok_total={have} fail={failed}")

    summary = {
        "plan": len(plan),
        "present": have,
        "linked_or_copied": linked,
        "downloaded_attempts": len(todo),
        "failed": failed,
        "fail_ids": fail_ids[:50],
    }
    write_json(DATA / "manifests" / "download_result.json", summary)
    if failed and failed > max(5, int(0.05 * len(plan))):
        raise RuntimeError(f"too many download failures: {failed}/{len(plan)}")
    return summary


def resolve_image(image_id: str) -> Path:
    for split in ("validation", "test", "train"):
        p = DATA / "images" / split / f"{image_id}.jpg"
        if p.exists() and p.stat().st_size > 0:
            return p
    found = _find_local(image_id, "validation")
    if found:
        return found
    raise FileNotFoundError(image_id)


def load_bbox_csv(path: Path) -> dict[str, list[dict]]:
    by: dict[str, list[dict]] = defaultdict(list)
    with path.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by[row["ImageID"]].append(row)
    return by


def gt_xyxy(rows: list[dict], w: int, h: int) -> torch.Tensor:
    if not rows:
        return torch.zeros((0, 4), dtype=torch.float32)
    boxes = []
    for r in rows:
        boxes.append(
            [
                float(r["XMin"]) * w,
                float(r["YMin"]) * h,
                float(r["XMax"]) * w,
                float(r["YMax"]) * h,
            ]
        )
    return torch.tensor(boxes, dtype=torch.float32)


def known_name_to_label() -> dict[str, int]:
    import yaml

    cfg = yaml.safe_load((EXP / "config" / "ab_classes.yaml").read_text())
    return {n: i + 1 for i, n in enumerate(cfg["known"])}


# -------------------- S5 cache --------------------

@torch.no_grad()
def build_cache(
    *,
    name: str,
    image_ids: list[str],
    unk_anns: dict[str, list[dict]] | None,
    known_anns: dict[str, list[dict]] | None,
    out_path: Path,
    device: torch.device,
    det_thr: float = 0.05,
) -> dict[str, Any]:
    from implementation.c2.signals import (
        detector_score,
        energy_score,
        prototype_cosine_scores,
        select_u_sem,
    )
    from implementation.p3a.cache import load_prototypes_ordered
    from implementation.p3a.model_io import detect, extract_roi_features, load_e1_detector

    set_stage("S5_cache", cache=name)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    model = load_e1_detector(device)
    protos = load_prototypes_ordered(device)
    name2lab = known_name_to_label()
    rows = []
    skipped_bad: list[str] = []
    for k, iid in enumerate(image_ids):
        path = resolve_image(iid)
        try:
            pil = Image.open(path).convert("RGB")
        except Exception as exc:  # noqa: BLE001 — skip corrupt downloads; do not abort whole run
            skipped_bad.append(iid)
            log(f"[warn] skip unreadable image {iid}: {exc}")
            continue
        img = to_tensor(pil)
        _, h, w = img.shape
        det = detect(model, img, score_thresh=det_thr)
        boxes, scores, labels = det["boxes"], det["scores"], det["labels"]
        n = int(boxes.shape[0])
        if n == 0:
            payload = {
                "boxes": boxes.cpu(),
                "scores": scores.cpu(),
                "labels": labels.cpu(),
                "d": torch.zeros(0),
                "u_sem_margin": torch.zeros(0),
                "u_sem_entropy": torch.zeros(0),
                "energy": torch.zeros(0),
                "r_pc": torch.zeros(0),
                "n_det": 0,
            }
        else:
            d = detector_score(scores)
            feats = extract_roi_features(model, [img.to(device)], [boxes])[0]
            logits = model.roi_heads.box_predictor.cls_score(feats)
            energy = energy_score(logits)
            proto_scores = prototype_cosine_scores(feats, protos)
            u_m = select_u_sem(proto_scores, mode="margin")
            u_h = select_u_sem(proto_scores, mode="entropy")
            # c2_nor ignores r_pc; set ones for compatibility with offline_eval
            r_pc = torch.ones(n, device=device)
            payload = {
                "boxes": boxes.detach().cpu(),
                "scores": scores.detach().cpu(),
                "labels": labels.detach().cpu(),
                "d": d.detach().cpu(),
                "u_sem_margin": u_m.detach().cpu(),
                "u_sem_entropy": u_h.detach().cpu(),
                "energy": energy.detach().cpu(),
                "r_pc": r_pc.detach().cpu(),
                "n_det": n,
            }
        payload["image_id"] = iid
        payload["hw"] = (int(h), int(w))
        if unk_anns is not None:
            payload["unk_gt"] = gt_xyxy(unk_anns.get(iid, []), w, h)
        else:
            payload["unk_gt"] = torch.zeros((0, 4))
        if known_anns is not None:
            krows = known_anns.get(iid, [])
            gboxes, glabs = [], []
            for r in krows:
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
            payload["gt_boxes"] = (
                torch.tensor(gboxes, dtype=torch.float32) if gboxes else torch.zeros((0, 4))
            )
            payload["gt_labels"] = (
                torch.tensor(glabs, dtype=torch.int64) if glabs else torch.zeros(0, dtype=torch.int64)
            )
        else:
            payload["gt_boxes"] = torch.zeros((0, 4))
            payload["gt_labels"] = torch.zeros(0, dtype=torch.int64)
        rows.append(payload)
        if (k + 1) % 20 == 0 or (k + 1) == len(image_ids):
            log(f"cache {name} {k+1}/{len(image_ids)}")

    elapsed = time.perf_counter() - t0
    peak = None
    if device.type == "cuda":
        peak = float(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
    meta = {
        "cache": name,
        "n_images": len(rows),
        "n_requested": len(image_ids),
        "skipped_unreadable": skipped_bad,
        "det_thr": det_thr,
        "elapsed_s": elapsed,
        "ms_per_image": 1000.0 * elapsed / max(len(rows), 1),
        "peak_vram_mb": peak,
        "device": str(device),
        "compute_rpc": False,
        "note": "r_pc≡1; primary methods are e1/energy/c2_nor (c2_nor ignores r_pc)",
    }
    assert_writable(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"meta": meta, "rows": rows}, out_path)
    write_json(out_path.with_suffix(".meta.json"), meta)
    return meta


def _strip(sel: dict) -> dict:
    return {k: v for k, v in sel.items() if not isinstance(v, torch.Tensor)}


def stage_eval(device: torch.device) -> dict[str, Any]:
    from implementation.p3a.offline_eval import (
        compute_m0,
        energy_grid_from_cache,
        load_cache,
        sweep_c2,
        sweep_e1,
        sweep_energy,
        unk_aose_from_cache,
        known_map_from_cache,
    )

    set_stage("S5_S8_eval")
    cache_dir = EXP / "caches"
    paths = {
        "common_val": cache_dir / "common_val.pt",
        "common_test": cache_dir / "common_test.pt",
        "known_val": cache_dir / "known_val.pt",
    }
    val_ids = json.loads((EXP / "data" / "common_val_image_ids.json").read_text())
    test_ids = json.loads((EXP / "data" / "common_test_image_ids.json").read_text())
    known_ids = json.loads((EXP / "data" / "known_val_image_ids.json").read_text())
    val_ann = load_bbox_csv(DATA / "annotations" / "common_val_unk_bbox.csv")
    test_ann = load_bbox_csv(DATA / "annotations" / "common_test_unk_bbox.csv")
    known_ann = load_bbox_csv(DATA / "annotations" / "known_val_bbox.csv")

    if not paths["common_val"].exists():
        build_cache(
            name="common_val",
            image_ids=list(val_ids),
            unk_anns=val_ann,
            known_anns=None,
            out_path=paths["common_val"],
            device=device,
        )
    if not paths["known_val"].exists():
        build_cache(
            name="known_val",
            image_ids=list(known_ids),
            unk_anns=None,
            known_anns=known_ann,
            out_path=paths["known_val"],
            device=device,
        )
    if not paths["common_test"].exists():
        build_cache(
            name="common_test",
            image_ids=list(test_ids),
            unk_anns=test_ann,
            known_anns=None,
            out_path=paths["common_test"],
            device=device,
        )

    det_thr = 0.3
    eps = 0.05
    unk_val = load_cache(paths["common_val"])["rows"]
    unk_test = load_cache(paths["common_test"])["rows"]
    known = load_cache(paths["known_val"])["rows"]
    m0 = compute_m0(known, det_thr)
    e_grid = energy_grid_from_cache(unk_val, n=25)
    e1_grid = [i / 20.0 for i in range(0, 20)]

    set_stage("S6_thr_sweep")
    e1 = sweep_e1(unk_val, known, m0=m0, eps=eps, grid=e1_grid, det_thr=det_thr)
    energy = sweep_energy(unk_val, known, m0=m0, eps=eps, grid=e_grid, det_thr=det_thr)
    c2 = sweep_c2(
        unk_val, known, method="c2_nor", u_sem_mode="margin", m0=m0, eps=eps, det_thr=det_thr
    )
    e2 = sweep_c2(
        unk_val, known, method="abl_u", u_sem_mode="margin", m0=m0, eps=eps, det_thr=det_thr
    )

    freeze = {
        "experiment": "AB_COMPARE_OI_COMMON",
        "option": "A",
        "det_thr": det_thr,
        "eps": eps,
        "m0_known_mAP50": m0,
        "u_sem_mode": "margin",
        "matching": "original_argmax",
        "methods": {
            "e1": _strip(e1),
            "energy": _strip(energy),
            "e2_usem": _strip(e2),
            "c2_nor": _strip(c2),
        },
        "notes": [
            "NEW freeze — does not replace experiments/FREEZE.json",
            "E4/E5 deferred in this detached run (need reliability/calib features); primary claim is E1 vs Energy vs C2_nor",
            "e2_usem = abl_u (u_sem threshold) as Tier-A semantic proxy",
        ],
    }
    write_json(EXP / "thresholds" / "AB_COMPARE_FREEZE.json", freeze)
    write_json(EXP / "thresholds" / "thr_sweep_common_val.json", freeze["methods"])
    write_json(EXP / "metrics" / "common_val_by_method.json", freeze["methods"])

    set_stage("S7_test_once")
    test_metrics = {}
    for key, sel, method in [
        ("e1", e1, "e1"),
        ("energy", energy, "energy"),
        ("e2_usem", e2, "abl_u"),
        ("c2_nor", c2, "c2_nor"),
    ]:
        kwargs = {
            "u_sem_mode": "margin",
            "tau_d": float(sel.get("tau_d") or 0.0),
            "tau_s": float(sel.get("tau_s") or 0.0),
            "tau_r": float(sel.get("tau_r") or 0.0),
            "tau_e": float(sel.get("tau_e") or 0.0),
            "det_thr": det_thr,
        }
        aose = unk_aose_from_cache(unk_test, method, **kwargs)
        # known AP on known_val at frozen thr (sanity; not retuned)
        ap = known_map_from_cache(known, method, **kwargs)
        test_metrics[key] = {
            **{k: aose[k] for k in aose},
            "known_mAP50_at_frozen_thr_on_known_val": float(ap),
            "thresholds": {k: kwargs[k] for k in ("tau_d", "tau_s", "tau_r", "tau_e")},
            "feasible_on_val": bool(sel.get("feasible")),
        }

    ranking = sorted(
        [
            {
                "method": m,
                "a_ose_raw": int(v["a_ose_raw"]),
                "a_ose_per_gt": float(v["a_ose_per_gt"]),
                "recall": float(v["recall"]),
                "known_mAP50_known_val": float(v["known_mAP50_at_frozen_thr_on_known_val"]),
            }
            for m, v in test_metrics.items()
        ],
        key=lambda r: (r["a_ose_raw"], -r["recall"]),
    )
    write_json(EXP / "metrics" / "common_test_by_method.json", test_metrics)
    write_json(EXP / "metrics" / "ranking_table.json", {"ranking": ranking, "primary": "a_ose_raw"})

    # primary claim
    c2_a = test_metrics["c2_nor"]["a_ose_raw"]
    e1_a = test_metrics["e1"]["a_ose_raw"]
    en_a = test_metrics["energy"]["a_ose_raw"]
    claim = {
        "question": "Does C2_nor strictly lower A-OSE raw vs both E1 and Energy on common_test?",
        "c2_nor_a_ose_raw": c2_a,
        "e1_a_ose_raw": e1_a,
        "energy_a_ose_raw": en_a,
        "c2_nor_wins": bool(c2_a < e1_a and c2_a < en_a),
    }
    write_json(EXP / "metrics" / "primary_claim.json", claim)
    return {"freeze": freeze, "test": test_metrics, "ranking": ranking, "claim": claim}


def stage_report(result: dict[str, Any]) -> None:
    set_stage("S10_report")
    claim = result["claim"]
    ranking = result["ranking"]
    lines = [
        "# AB_COMPARE_OI_COMMON — Option A Report",
        "",
        f"- Generated: `{datetime.now(timezone.utc).isoformat()}`",
        "- Env: conda `ridoy`",
        "- Detector: `checkpoints/e1_baseline.pt` (read-only)",
        "- Matching: `original_argmax`",
        "- Writes: only under `experiments/ab_compare_oi_common/` + `dataset/ab_compare_oi_common/`",
        "- Seals: FREEZE / P5 / P7 / Tier A **untouched**",
        "",
        "## Primary claim",
        "",
        f"- Question: {claim['question']}",
        f"- E1 A-OSE raw: **{claim['e1_a_ose_raw']}**",
        f"- Energy A-OSE raw: **{claim['energy_a_ose_raw']}**",
        f"- C2_nor A-OSE raw: **{claim['c2_nor_a_ose_raw']}**",
        f"- C2_nor wins vs both: **{claim['c2_nor_wins']}**",
        "",
        "## Ranking (common_test, lower A-OSE better)",
        "",
        "| rank | method | a_ose_raw | a_ose/gt | recall | known_mAP50 (known_val@frozen) |",
        "|-----:|--------|----------:|---------:|-------:|-------------------------------:|",
    ]
    for i, r in enumerate(ranking, 1):
        lines.append(
            f"| {i} | {r['method']} | {r['a_ose_raw']} | {r['a_ose_per_gt']:.4f} | "
            f"{r['recall']:.4f} | {r['known_mAP50_known_val']:.4f} |"
        )
    lines += [
        "",
        "## Limitations",
        "",
        "- Detached overnight run focuses on **E1 / Energy / e2_usem / C2_nor**.",
        "- E4 / E5 full reliability+calib paths not re-run here (`r_pc≡1`).",
        "- Population is new Option A unknowns; do not overwrite sealed P5/P7 numbers.",
        "",
    ]
    report = EXP / "reports" / "AB_COMPARE_REPORT.md"
    assert_writable(report)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # hashes of new artifacts
    manifest = {}
    for p in sorted(EXP.rglob("*")):
        if p.is_file() and p.name not in {"run_pipeline.log"}:
            try:
                manifest[str(p.relative_to(PROJECT))] = sha256_file(p)
            except Exception:
                pass
    write_json(EXP / "SHA256_MANIFEST.json", manifest)


def main() -> int:
    assert_ridoy()
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log("=== AB_COMPARE_OI_COMMON detached pipeline start ===")
    set_status(
        experiment="AB_COMPARE_OI_COMMON",
        status="RUNNING",
        execution_allowed=True,
        dataset_option="A",
        notes="User-authorized Option A; detached nohup run (laptop may disconnect)",
        plan_doc="archive/github_layout_20261119/docs/AB_COMPARE_OI_COMMON_PLAN.md",
        protections={
            "tier_a_results_readonly": True,
            "freeze_json_immutable": True,
            "p5_sealed_no_reopen": True,
            "p7_sealed_no_reopen": True,
            "no_detector_training": True,
            "writes_only_under_this_tree": True,
        },
        pid=os.getpid(),
        log=str(LOG),
    )
    try:
        # leakage gate
        audit = json.loads((EXP / "data" / "LEAKAGE_AUDIT.json").read_text())
        if not audit.get("ok"):
            raise RuntimeError("LEAKAGE_AUDIT failed")
        set_stage("S2_leakage_ok")

        dl = stage_download()
        log(f"download done: {dl}")

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for AB compare inference")
        device = torch.device("cuda:0")
        log(f"device={device} name={torch.cuda.get_device_name(0)}")

        result = stage_eval(device)
        stage_report(result)
        set_status(status="COMPLETE", execution_allowed=True, claim=result["claim"])
        set_stage("S11_COMPLETE")
        log("=== COMPLETE ===")
        return 0
    except Exception as exc:  # noqa: BLE001
        log(f"ABORTED: {exc}")
        log(traceback.format_exc())
        set_status(status="ABORTED", error=str(exc))
        set_stage("ABORTED", error=str(exc))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Consume authorized P7 grant and run frozen LVIS transfer on eval_materialized.

Host-TTY / unsandboxed only (requires CUDA). No retries. No P8. No FREEZE/Tier A edits.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]  # research_tier_b
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))

from gated_auto.lib.auth import load_auth, verify_manifest_digest  # noqa: E402
from gated_auto.lib.controller_core import (  # noqa: E402
    ControllerLock,
    preflight_or_stop,
    recover,
    run_phase_research,
    try_enter_phase,
)
from gated_auto.lib.state import load_state, save_state, set_mode  # noqa: E402
from gated_auto.lib.audit import audit  # noqa: E402
from gated_auto.lib.freeze import freeze_payload_digest, load_freeze  # noqa: E402

EVAL_ROOT = (ROOT / "datasets" / "lvis_p7" / "eval_materialized").resolve()
OUT_DIR = ROOT / "experiments" / "p7"
REPORTS = ROOT / "gated_auto" / "reports"

EXPECTED = {
    "freeze_file": "862d2ac8a9c6053d3d1ee58d2b8c0d064cbabd21201add149ba3933fabd809c4",
    "freeze_digest": "c49fee8f80a4e99c4a151ec272c8e07bfc6035010d9cdd071019420981f14c85",
    "e1": "029c7c7606b81cf88ce9942aa9960c99a86ed551e9c47193249ceef2f2b111f9",
    "eval_ann": "4d8da238ae56747ca97d7dfeb3c59d2b91a1ac6ae68afc9d2bd9a5603741b189",
    "mapping_meta": "d716ea428cb0ef9973c5dc2b36aa93661948b61f7a6ab24c3cfadfed13a1098a",
    "grant_instance_id": "44f687ab-901d-47e1-b289-bfe561bf4be9",
}


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(obj: Any) -> Any:
    import torch

    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().tolist()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return obj.hex()
    return str(obj)


def pre_exec_verify() -> dict[str, Any]:
    import torch

    errors: list[str] = []
    entry_path = "consume_enter"
    rec = load_auth("P7")
    gid = rec.get("grant_instance_id")
    status = rec.get("status")
    # Overnight may have consumed with research disabled → ACTIVE orphan.
    # Same grant may resume via recover()+run_phase_research (not a new grant).
    if status == "AUTHORIZED":
        entry_path = "consume_enter"
    elif (
        status == "ACTIVE"
        and gid == EXPECTED["grant_instance_id"]
        and rec.get("consumed_at")
        and rec.get("allow_lvis_dataset_access") is True
    ):
        entry_path = "recover_active"
        st = load_state()
        if st.get("grant_instance_id") != gid:
            errors.append("controller grant_instance_id mismatch for ACTIVE recovery")
        if st.get("active_phase") != "P7":
            errors.append("controller active_phase is not P7 for ACTIVE recovery")
        if st.get("phase_status", {}).get("P7") != "IN_PROGRESS":
            errors.append("P7 phase_status is not IN_PROGRESS for ACTIVE recovery")
    else:
        errors.append(f"P7 status={status} (need AUTHORIZED or recoverable ACTIVE)")
    if gid != EXPECTED["grant_instance_id"]:
        errors.append(f"grant_instance_id mismatch: {gid}")
    if rec.get("allow_lvis_dataset_access") is not True:
        errors.append("allow_lvis_dataset_access not True")
    root = Path(str(rec.get("lvis_access_root") or ""))
    if root.resolve() != EVAL_ROOT:
        errors.append(f"lvis_access_root mismatch: {root} != {EVAL_ROOT}")
    if not verify_manifest_digest():
        errors.append("MANIFEST_DIGEST_BAD")

    metrics_path = OUT_DIR / "P7_TRANSFER_METRICS.json"
    if metrics_path.exists():
        errors.append("P7_TRANSFER_METRICS.json already exists — refuse scientific rerun")

    ff = sha_file(ROOT / "FREEZE.json")
    if ff != EXPECTED["freeze_file"]:
        errors.append("FREEZE file hash mismatch")
    fr = load_freeze()
    fd = freeze_payload_digest(fr)
    if fd != EXPECTED["freeze_digest"]:
        errors.append("FREEZE digest mismatch")
    e1 = (fr.get("code_hashes") or {}).get("e1")
    if e1 != EXPECTED["e1"]:
        errors.append("E1 checkpoint hash mismatch")
    ann = EVAL_ROOT / "annotations" / "lvis_v1_val.json"
    if sha_file(ann) != EXPECTED["eval_ann"]:
        errors.append("eval_materialized annotations hash mismatch")
    rc = json.loads((ROOT / "datasets/lvis_p7/resolved_categories.json").read_text())
    if rc.get("sha256") != EXPECTED["mapping_meta"]:
        errors.append("resolved_categories meta sha mismatch")

    if not torch.cuda.is_available():
        errors.append("torch.cuda.is_available() is False — refuse agent-sandbox / no-GPU run")
    else:
        torch.cuda.set_device(0)
        if torch.cuda.device_count() < 1:
            errors.append("no CUDA devices")

    return {
        "ok": not errors,
        "errors": errors,
        "entry_path": entry_path,
        "grant_instance_id": gid,
        "auth_status": status,
        "cuda_device": "cuda:0",
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "eval_root": str(EVAL_ROOT),
        "hashes": {
            "freeze_file": ff,
            "freeze_digest": fd,
            "e1": e1,
            "eval_ann": sha_file(ann),
            "mapping_meta": rc.get("sha256"),
        },
    }


def write_json(path: Path, payload: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(jsonable(payload), indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha_file(path)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_path = OUT_DIR / "P7_EXECUTION_LOG.txt"
    started = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    t0 = time.time()

    def log(msg: str) -> None:
        line = f"[{time.strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    log(f"P7 execution start {started}")
    log(f"cwd={os.getcwd()} eval_root={EVAL_ROOT}")

    try:
        with ControllerLock():
            ok, reason = preflight_or_stop()
            if not ok:
                log(f"PREFLIGHT_FAIL {reason}")
                return 2

            verify = pre_exec_verify()
            write_json(OUT_DIR / "P7_PRE_EXEC_VERIFY.json", verify)
            if not verify["ok"]:
                log(f"VERIFY_FAIL {verify['errors']}")
                return 3

            log(
                f"grant_id={verify['grant_instance_id']} entry_path={verify['entry_path']} "
                f"gpu={verify['gpu_name']} device=cuda:0"
            )
            audit(
                "P7_EXECUTION_START",
                phase="P7",
                grant_instance_id=verify["grant_instance_id"],
                eval_root=str(EVAL_ROOT),
                device="cuda:0",
                entry_path=verify["entry_path"],
                auth_status=verify.get("auth_status"),
            )

            if verify["entry_path"] == "consume_enter":
                entered = try_enter_phase("P7", allow_research_tasks=True)
            elif verify["entry_path"] == "recover_active":
                recov = recover()
                write_json(OUT_DIR / "P7_CONTROLLER_RECOVER.json", recov)
                if not recov.get("ok") or recov.get("outcome") != "RECOVERED_ACTIVE":
                    log(f"RECOVER_FAIL {recov}")
                    return 4
                log(f"RECOVERED_ACTIVE grant={verify['grant_instance_id']}")
                entered = run_phase_research(
                    "P7", grant_instance_id=verify["grant_instance_id"]
                )
            else:
                log(f"UNKNOWN_ENTRY_PATH {verify['entry_path']}")
                return 4
            write_json(OUT_DIR / "P7_CONTROLLER_ENTER.json", entered)
            if not entered.get("ok") or entered.get("outcome") != "PHASE_COMPLETE":
                log(f"ENTER_OR_RUN_FAIL {entered}")
                return 4

            # run_audited_task nests research dict under task["result"]
            task = entered.get("task") or {}
            research_result = None
            if isinstance(task, dict):
                research_result = task.get("result")
                if not isinstance(research_result, dict):
                    research_result = task
            if isinstance(research_result, dict) and research_result.get("status") == "FULL_OK":
                write_json(OUT_DIR / "P7_TRANSFER_METRICS.json", research_result)
                metrics = research_result.get("metrics") or {}
                write_json(OUT_DIR / "P7_TRANSFER_METRICS_INNER.json", metrics)
            else:
                log(f"MISSING_FULL_OK_METRICS keys={list(research_result) if isinstance(research_result, dict) else type(research_result)}")
                return 5

            elapsed = time.time() - t0
            st = load_state()
            set_mode(
                st,
                "PAUSED_BLOCKED",
                last_outcome="P7_COMPLETE_AWAITING_HUMAN",
                stop_reason="P7 finished; P8 NOT authorized",
            )
            st["active_phase"] = None
            st["grant_instance_id"] = None
            st["active_task_id"] = None
            save_state(st)

            summary = {
                "ok": True,
                "started_at": started,
                "elapsed_seconds": elapsed,
                "grant_instance_id": verify["grant_instance_id"],
                "eval_root": str(EVAL_ROOT),
                "device": "cuda:0",
                "gpu_name": verify["gpu_name"],
                "controller_outcome": entered.get("outcome"),
                "n_images": (research_result.get("metrics") or research_result).get("n_images")
                or (research_result.get("metrics") or {}).get("n_images_evaluated"),
                "p7_auth_after": load_auth("P7").get("status"),
                "phase_status_p7": load_state().get("phase_status", {}).get("P7"),
                "p8_entered": False,
            }
            write_json(OUT_DIR / "P7_EXECUTION_SUMMARY.json", summary)
            log(f"DONE elapsed_s={elapsed:.1f} summary_ok={summary['ok']}")
            audit(
                "P7_EXECUTION_END",
                phase="P7",
                grant_instance_id=verify["grant_instance_id"],
                elapsed_seconds=elapsed,
                ok=summary["ok"],
            )
            return 0
    except Exception as exc:  # noqa: BLE001
        log(f"FATAL {exc}\n{traceback.format_exc()}")
        write_json(
            OUT_DIR / "P7_EXECUTION_FATAL.json",
            {"error": str(exc), "traceback": traceback.format_exc()},
        )
        try:
            st = load_state()
            set_mode(
                st,
                "STOPPED_ERROR",
                last_outcome="STOPPED_ERROR",
                stop_reason=str(exc)[:500],
            )
            save_state(st)
        except Exception:
            pass
        return 10


if __name__ == "__main__":
    raise SystemExit(main())

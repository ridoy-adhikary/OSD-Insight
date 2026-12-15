#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Detached P7 post-execution audit + reporting (CPU-only; no inference/grant/P8).

Writes only under:
  - research_tier_b/experiments/p7/post_execution_audit/
  - research_tier_b/gated_auto/reports/ (new audit/seal docs)
  - research_tier_b/reporting/p7/ (consolidated report + manuscript notes)

Never modifies FREEZE, Tier A seals, P3a/P5/P6, controller auth, or
P7_TRANSFER_METRICS*.json / scientific inputs.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[3]
ROOT = PROJECT / "research_tier_b"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))

OUT = ROOT / "experiments" / "p7" / "post_execution_audit"
REPORTS = ROOT / "gated_auto" / "reports"
REPORTING = ROOT / "reporting" / "p7"
EVAL = ROOT / "datasets" / "lvis_p7" / "eval_materialized"
EXP = ROOT / "experiments" / "p7"

EXPECTED = {
    "freeze_file": "862d2ac8a9c6053d3d1ee58d2b8c0d064cbabd21201add149ba3933fabd809c4",
    "freeze_digest": "c49fee8f80a4e99c4a151ec272c8e07bfc6035010d9cdd071019420981f14c85",
    "e1": "029c7c7606b81cf88ce9942aa9960c99a86ed551e9c47193249ceef2f2b111f9",
    "eval_ann": "4d8da238ae56747ca97d7dfeb3c59d2b91a1ac6ae68afc9d2bd9a5603741b189",
    "mapping_meta": "d716ea428cb0ef9973c5dc2b36aa93661948b61f7a6ab24c3cfadfed13a1098a",
    "grant_id": "44f687ab-901d-47e1-b289-bfe561bf4be9",
    "n_images": 19809,
    "n_annotations": 244707,
}

STARTED = datetime.now().astimezone().isoformat(timespec="seconds")
T0 = time.time()


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha_file(path)


def write_text(path: Path, text: str) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return sha_file(path)


def log(msg: str, log_path: Path) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%dT%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    REPORTING.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "workflow.log"
    marker = OUT / "COMPLETION_MARKER.json"
    exit_path = OUT / "EXIT_CODE.txt"
    status_path = OUT / "STATUS.json"

    write_json(
        status_path,
        {
            "state": "RUNNING",
            "started_at": STARTED,
            "pid": os.getpid(),
            "ppid": os.getppid(),
            "gpu_requested": False,
        },
    )
    log(f"P7 post-execution audit workflow start pid={os.getpid()} ppid={os.getppid()}", log_path)

    checks: dict[str, Any] = {"ok": True, "failures": [], "warnings": [], "sections": {}}
    hashes: dict[str, str] = {}

    try:
        # --- Refuse inference / grant / GPU ---
        if (EXP / "P7_TRANSFER_METRICS.json").exists():
            log("Confirmed P7_TRANSFER_METRICS.json present — will NOT rerun inference", log_path)
        else:
            checks["failures"].append("MISSING_P7_TRANSFER_METRICS")
            checks["ok"] = False

        # --- Load artifacts (read-only) ---
        summary = json.loads((EXP / "P7_EXECUTION_SUMMARY.json").read_text())
        metrics_outer = json.loads((EXP / "P7_TRANSFER_METRICS.json").read_text())
        metrics = json.loads((EXP / "P7_TRANSFER_METRICS_INNER.json").read_text())
        pre = json.loads((EXP / "P7_PRE_EXEC_VERIFY.json").read_text())

        for p in [
            EXP / "P7_EXECUTION_SUMMARY.json",
            EXP / "P7_TRANSFER_METRICS.json",
            EXP / "P7_TRANSFER_METRICS_INNER.json",
            EXP / "P7_PRE_EXEC_VERIFY.json",
            EXP / "nohup_p7_20261107T224420.log",
        ]:
            if p.exists():
                hashes[str(p.relative_to(PROJECT))] = sha_file(p)

        # --- Auth / controller lifecycle (read-only) ---
        from gated_auto.lib.auth import load_auth, validate_authorized_for_entry, verify_manifest_digest
        from gated_auto.lib.state import load_state

        auth = load_auth("P7")
        st = load_state()
        aok, areason, _ = validate_authorized_for_entry("P7")
        auth_section = {
            "status": auth.get("status"),
            "grant_instance_id": auth.get("grant_instance_id"),
            "expected_grant": EXPECTED["grant_id"],
            "grant_match": auth.get("grant_instance_id") == EXPECTED["grant_id"],
            "authorized_at": auth.get("authorized_at"),
            "consumed_at": auth.get("consumed_at"),
            "revoked_at": auth.get("revoked_at"),
            "entry_now": {"ok": aok, "reason": areason},
            "controller_mode": st.get("mode"),
            "last_outcome": st.get("last_outcome"),
            "stop_reason": st.get("stop_reason"),
            "phase_status_p7": (st.get("phase_status") or {}).get("P7"),
            "active_phase": st.get("active_phase"),
            "p8_entered_summary": summary.get("p8_entered"),
            "manifest_digest_ok": verify_manifest_digest(),
        }
        if auth.get("status") != "CLOSED":
            checks["failures"].append(f"AUTH_STATUS_{auth.get('status')}")
            checks["ok"] = False
        if auth.get("grant_instance_id") != EXPECTED["grant_id"]:
            checks["failures"].append("GRANT_ID_MISMATCH")
            checks["ok"] = False
        if st.get("mode") != "PAUSED_BLOCKED":
            checks["warnings"].append(f"CONTROLLER_MODE_{st.get('mode')}")
        if (st.get("phase_status") or {}).get("P7") != "COMPLETE":
            checks["failures"].append("P7_PHASE_NOT_COMPLETE")
            checks["ok"] = False
        if summary.get("p8_entered") is not False:
            checks["failures"].append("P8_ENTERED_FLAG")
            checks["ok"] = False
        checks["sections"]["authorization"] = auth_section

        # Audit log events for grant
        audit_hits = []
        audit_path = ROOT / "gated_auto" / "logs" / "audit.jsonl"
        for line in audit_path.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            if e.get("grant_instance_id") == EXPECTED["grant_id"]:
                audit_hits.append(
                    {
                        "ts": e.get("ts"),
                        "event": e.get("event"),
                        "exit_status": e.get("exit_status"),
                    }
                )
        events = [h["event"] for h in audit_hits]
        for need in ("GRANT", "CONSUME", "TASK_START", "TASK_END", "CLOSE"):
            if need not in events:
                checks["failures"].append(f"AUDIT_MISSING_{need}")
                checks["ok"] = False
        task_ends = [h for h in audit_hits if h["event"] == "TASK_END"]
        if not task_ends or task_ends[-1].get("exit_status") != "SUCCESS":
            checks["failures"].append("AUDIT_TASK_END_NOT_SUCCESS")
            checks["ok"] = False
        checks["sections"]["audit"] = {"n_events": len(audit_hits), "events": audit_hits}

        # --- Seals: FREEZE / E1 / mapping / eval ann ---
        from gated_auto.lib.freeze import freeze_payload_digest, load_freeze

        fr = load_freeze()
        rc = json.loads((ROOT / "datasets/lvis_p7/resolved_categories.json").read_text())
        seals = {
            "freeze_file": sha_file(ROOT / "FREEZE.json"),
            "freeze_digest": freeze_payload_digest(fr),
            "e1": (fr.get("code_hashes") or {}).get("e1"),
            "eval_ann": sha_file(EVAL / "annotations" / "lvis_v1_val.json"),
            "mapping_meta": rc.get("sha256"),
            "mapping_file": sha_file(ROOT / "datasets/lvis_p7/resolved_categories.json"),
        }
        seal_match = {
            k: seals[k] == EXPECTED[k]
            for k in ("freeze_file", "freeze_digest", "e1", "eval_ann", "mapping_meta")
        }
        if not all(seal_match.values()):
            checks["failures"].append("SEAL_MISMATCH")
            checks["ok"] = False
        # Metrics claim same hashes
        if metrics.get("freeze_file_sha256") != EXPECTED["freeze_file"]:
            checks["failures"].append("METRICS_FREEZE_HASH_DRIFT")
            checks["ok"] = False
        if metrics.get("checkpoint_sha256") != EXPECTED["e1"]:
            checks["failures"].append("METRICS_E1_HASH_DRIFT")
            checks["ok"] = False
        if metrics.get("annotations_sha256") != EXPECTED["eval_ann"]:
            checks["failures"].append("METRICS_ANN_HASH_DRIFT")
            checks["ok"] = False
        checks["sections"]["seals"] = {"values": seals, "match": seal_match}
        hashes["research_tier_b/FREEZE.json"] = seals["freeze_file"]
        hashes["research_tier_b/datasets/lvis_p7/eval_materialized/annotations/lvis_v1_val.json"] = seals[
            "eval_ann"
        ]

        # --- Tier A 87/87 ---
        from gated_auto.lib.tier_a import verify_hashes

        tok, tn, tbad = verify_hashes()
        tier = {"ok_count": tok, "n": tn, "bad": tbad[:10], "pass": tok == tn == 87}
        if not tier["pass"]:
            checks["failures"].append(f"TIER_A_{tok}/{tn}")
            checks["ok"] = False
        checks["sections"]["tier_a"] = tier

        # --- P3a / P5 / P6 phase completeness (controller) + auth CLOSED ---
        prior = {
            "P3a": (st.get("phase_status") or {}).get("P3a"),
            "P5": (st.get("phase_status") or {}).get("P5"),
            "P6": (st.get("phase_status") or {}).get("P6"),
            "P3a_auth": load_auth("P3a").get("status"),
            "P5_auth": load_auth("P5").get("status"),
            "P6_auth": load_auth("P6").get("status"),
            "final_test_completed": st.get("final_test_completed"),
        }
        for ph, expect in (("P3a", "COMPLETE"), ("P5", "COMPLETE"), ("P6", "COMPLETE")):
            if prior[ph] != expect:
                checks["failures"].append(f"{ph}_PHASE_{prior[ph]}")
                checks["ok"] = False
        checks["sections"]["prior_phases"] = prior

        # --- Dataset coverage re-validate (CPU; no detector) ---
        from implementation.p7.runner import verify_lvis_root
        from implementation.p7.materialize_eval import validate_materialized_root_schema_only

        log("Running verify_lvis_root + schema validation (CPU)", log_path)
        ev = verify_lvis_root(EVAL)
        schema = validate_materialized_root_schema_only(EVAL)
        coverage = {
            "verify_ok": ev.get("ok"),
            "n_image_refs": ev.get("n_image_refs"),
            "n_image_refs_resolved": ev.get("n_image_refs_resolved"),
            "coverage": f"{ev.get('n_image_refs_resolved')}/{ev.get('n_image_refs')}",
            "schema_ok": schema.get("ok"),
            "schema_n_images": schema.get("n_images"),
            "schema_n_annotations": schema.get("n_annotations"),
            "metrics_n_images": metrics.get("n_images_evaluated"),
            "metrics_n_annotations": metrics.get("n_annotations"),
            "expected_images": EXPECTED["n_images"],
            "expected_annotations": EXPECTED["n_annotations"],
        }
        if not (
            ev.get("ok")
            and ev.get("n_image_refs") == EXPECTED["n_images"]
            and ev.get("n_image_refs_resolved") == EXPECTED["n_images"]
            and schema.get("n_images") == EXPECTED["n_images"]
            and schema.get("n_annotations") == EXPECTED["n_annotations"]
            and metrics.get("n_images_evaluated") == EXPECTED["n_images"]
            and metrics.get("n_annotations") == EXPECTED["n_annotations"]
        ):
            checks["failures"].append("COVERAGE_MISMATCH")
            checks["ok"] = False
        checks["sections"]["coverage"] = coverage

        # Mapping / federated consistency from metrics + resolved_categories
        mapping_section = {
            "federated_required": metrics.get("federated_required"),
            "eligibility_status_counts": metrics.get("eligibility_status_counts"),
            "excluded_categories": metrics.get("excluded_categories"),
            "door_excluded_metric_flag": metrics.get("door_excluded"),
            "recalibration": metrics.get("recalibration"),
            "per_class_unk_gt": metrics.get("per_class_unk_gt"),
            "residual_fn_risk_note": metrics.get("residual_fn_risk_note"),
            "mapping_meta_sha": rc.get("sha256"),
        }
        if metrics.get("recalibration") is not False:
            checks["failures"].append("RECALIBRATION_TRUE")
            checks["ok"] = False
        if metrics.get("door_excluded") is not True:
            # Protocol intent: Door excluded from LVIS unk metrics (D2). Record discrepancy.
            checks["warnings"].append(
                "DOOR_EXCLUDED_FLAG_FALSE_IN_METRICS — record only; do not auto-repair"
            )
        checks["sections"]["mapping_federated"] = mapping_section

        # Metrics integrity
        methods = metrics.get("methods") or {}
        metrics_section = {
            "outer_status": metrics_outer.get("status"),
            "scientific_evidence": metrics.get("scientific_evidence"),
            "software_test_only": metrics.get("software_test_only"),
            "inference_failures_n": len(metrics.get("inference_failures") or []),
            "skipped_images_n": len(metrics.get("skipped_images") or []),
            "methods": methods,
            "summary_ok": summary.get("ok"),
            "summary_elapsed_s": summary.get("elapsed_seconds"),
            "summary_grant": summary.get("grant_instance_id"),
        }
        if metrics_outer.get("status") != "FULL_OK":
            checks["failures"].append(f"OUTER_STATUS_{metrics_outer.get('status')}")
            checks["ok"] = False
        if metrics.get("scientific_evidence") is not True:
            checks["failures"].append("SCIENTIFIC_EVIDENCE_FALSE")
            checks["ok"] = False
        if metrics.get("software_test_only") is not False:
            checks["failures"].append("SOFTWARE_TEST_ONLY_TRUE")
            checks["ok"] = False
        if summary.get("grant_instance_id") != EXPECTED["grant_id"]:
            checks["failures"].append("SUMMARY_GRANT_MISMATCH")
            checks["ok"] = False
        checks["sections"]["metrics"] = metrics_section

        # --- Write independent audit report ---
        verdict = "PASS" if checks["ok"] else "FAIL"
        elapsed = time.time() - T0
        audit_md = f"""# P7 Post-Execution Independent Audit

**Started:** {STARTED}
**Finished:** {datetime.now().astimezone().isoformat(timespec="seconds")}
**Elapsed_s:** {elapsed:.1f}
**PID:** {os.getpid()}
**Verdict:** **{verdict}**

## Scope

- Read-only verification of completed P7 scientific run (grant `{EXPECTED["grant_id"]}`).
- **No** inference rerun, **no** new grant, **no** P8, **no** controller/auth mutation.
- **No** modification of FREEZE, Tier A, P3a/P5/P6, or P7 metrics artifacts.

## Results summary

| Check | Result |
|-------|--------|
| Images evaluated | {metrics.get("n_images_evaluated")} / {EXPECTED["n_images"]} |
| Annotations | {metrics.get("n_annotations")} / {EXPECTED["n_annotations"]} |
| Live coverage recheck | {coverage.get("coverage")} |
| Tier A | {tok}/{tn} |
| FREEZE/E1/ann/mapping seals | {"PASS" if all(seal_match.values()) else "FAIL"} |
| Auth lifecycle | status={auth.get("status")} CLOSED expected |
| TASK_END SUCCESS | {"yes" if task_ends and task_ends[-1].get("exit_status")=="SUCCESS" else "no"} |
| P8 entered | {summary.get("p8_entered")} |
| Controller | mode={st.get("mode")} outcome={st.get("last_outcome")} |

## Failures

{json.dumps(checks["failures"], indent=2)}

## Warnings (recorded, not auto-repaired)

{json.dumps(checks["warnings"], indent=2)}

## Method metrics (from frozen transfer artifact; not recomputed)

```json
{json.dumps(methods, indent=2)}
```

## Per-class unknown GT counts

```json
{json.dumps(metrics.get("per_class_unk_gt"), indent=2)}
```

## Eligibility / federated counts

```json
{json.dumps(metrics.get("eligibility_status_counts"), indent=2)}
```

## Authorization / audit

```json
{json.dumps(auth_section, indent=2)}
```

## Seals

```json
{json.dumps({"values": seals, "match": seal_match}, indent=2)}
```

## Controller left unchanged

Post-P7 safe state preserved as found: `{st.get("mode")}` / `{st.get("stop_reason")}`.

## Verdict

**{verdict}**
"""
        audit_path = REPORTS / "P7_POST_EXECUTION_INDEPENDENT_AUDIT.md"
        audit_sha = write_text(audit_path, audit_md)
        hashes[str(audit_path.relative_to(PROJECT))] = audit_sha
        write_json(OUT / "checks.json", checks)
        hashes[str((OUT / "checks.json").relative_to(PROJECT))] = sha_file(OUT / "checks.json")

        # --- Reporting seal (does not modify scientific results) ---
        seal_payload = {
            "schema": "p7_reporting_seal_v1",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "scientific_artifacts_untouched": True,
            "grant_instance_id": EXPECTED["grant_id"],
            "audit_verdict": verdict,
            "audit_report": str(audit_path.relative_to(PROJECT)),
            "audit_report_sha256": audit_sha,
            "scientific_artifact_sha256": {
                "P7_TRANSFER_METRICS.json": hashes.get(
                    "research_tier_b/experiments/p7/P7_TRANSFER_METRICS.json"
                ),
                "P7_TRANSFER_METRICS_INNER.json": hashes.get(
                    "research_tier_b/experiments/p7/P7_TRANSFER_METRICS_INNER.json"
                ),
                "P7_EXECUTION_SUMMARY.json": hashes.get(
                    "research_tier_b/experiments/p7/P7_EXECUTION_SUMMARY.json"
                ),
            },
            "integrity": {
                "tier_a": f"{tok}/{tn}",
                "freeze_file": seals["freeze_file"],
                "freeze_digest": seals["freeze_digest"],
                "e1": seals["e1"],
                "eval_ann": seals["eval_ann"],
                "mapping_meta": seals["mapping_meta"],
            },
            "counts": {
                "n_images": metrics.get("n_images_evaluated"),
                "n_annotations": metrics.get("n_annotations"),
            },
            "p8_entered": False,
            "inference_rerun": False,
        }
        seal_path = REPORTS / "P7_REPORTING_SEAL.json"
        if verdict == "PASS":
            seal_sha = write_json(seal_path, seal_payload)
            hashes[str(seal_path.relative_to(PROJECT))] = seal_sha
            seal_note = REPORTS / "P7_REPORTING_SEAL.md"
            seal_md = f"""# P7 Reporting Seal

**Status:** ISSUED (audit PASS)
**Grant:** `{EXPECTED["grant_id"]}`
**Seal JSON SHA-256:** `{seal_sha}`
**Audit report SHA-256:** `{audit_sha}`

This seal certifies that the post-execution independent audit passed and that
scientific metric files were hashed as found. It does **not** modify those files.
P8 is not authorized by this seal.
"""
            hashes[str(seal_note.relative_to(PROJECT))] = write_text(seal_note, seal_md)
        else:
            write_json(OUT / "P7_REPORTING_SEAL_WITHHELD.json", seal_payload)
            checks["warnings"].append("REPORTING_SEAL_WITHHELD_DUE_TO_AUDIT_FAIL")

        # --- Consolidated research report + manuscript notes ---
        research_md = f"""# P7 Consolidated Research Report (LVIS Frozen Transfer)

**Grant:** `{EXPECTED["grant_id"]}`
**Eval root:** `research_tier_b/datasets/lvis_p7/eval_materialized`
**Device:** cuda:0 (NVIDIA RTX A4000)
**Runtime:** {summary.get("elapsed_seconds"):.1f} s
**Audit verdict:** {verdict}

## Protocol

Frozen Stage-B thresholds from FREEZE; E1 checkpoint sealed; no LVIS recalibration;
Door policy per protocol notes; federated / non-exhaustive handling per eligibility counts.

## Dataset

- Images evaluated: **{metrics.get("n_images_evaluated")}**
- Annotations: **{metrics.get("n_annotations")}**
- Coverage recheck: **{coverage.get("coverage")}**

## Primary transfer metrics (A-OSE family)

| Method | a_ose_per_gt | a_ose_raw | unk_gt | unk_localized | recall |
|--------|--------------|-----------|--------|---------------|--------|
| e1 | {methods.get("e1", {}).get("a_ose_per_gt")} | {methods.get("e1", {}).get("a_ose_raw")} | {methods.get("e1", {}).get("unk_gt")} | {methods.get("e1", {}).get("unk_localized")} | {methods.get("e1", {}).get("recall")} |
| energy | {methods.get("energy", {}).get("a_ose_per_gt")} | {methods.get("energy", {}).get("a_ose_raw")} | {methods.get("energy", {}).get("unk_gt")} | {methods.get("energy", {}).get("unk_localized")} | {methods.get("energy", {}).get("recall")} |
| c2_nor | {methods.get("c2", {}).get("a_ose_per_gt")} | {methods.get("c2", {}).get("a_ose_raw")} | {methods.get("c2", {}).get("unk_gt")} | {methods.get("c2", {}).get("unk_localized")} | {methods.get("c2", {}).get("recall")} |

## Integrity

- Tier A: {tok}/{tn}
- FREEZE file: `{seals["freeze_file"]}`
- E1: `{seals["e1"]}`
- Eval ann: `{seals["eval_ann"]}`

## Limitations

- Residual FN risk (non-exhaustive absents): {metrics.get("residual_fn_risk_note")}
- Warnings from audit: {checks["warnings"]}
- Metric field `door_excluded={metrics.get("door_excluded")}` (see audit warning if not True)

## Provenance

Scientific metrics SHA-256:
- INNER: `{hashes.get("research_tier_b/experiments/p7/P7_TRANSFER_METRICS_INNER.json")}`
- OUTER: `{hashes.get("research_tier_b/experiments/p7/P7_TRANSFER_METRICS.json")}`
- SUMMARY: `{hashes.get("research_tier_b/experiments/p7/P7_EXECUTION_SUMMARY.json")}`
"""
        research_path = REPORTING / "P7_CONSOLIDATED_RESEARCH_REPORT.md"
        hashes[str(research_path.relative_to(PROJECT))] = write_text(research_path, research_md)

        manuscript = f"""# P7 Manuscript Notes (draft; not a submission)

## One-sentence result

On LVIS v1 val transfer ({EXPECTED["n_images"]} images) with frozen Open Images Stage-B thresholds,
condition-aware / energy / E1 unknown-object scoring yielded A-OSE-per-GT of
{methods.get("e1", {}).get("a_ose_per_gt"):.4f} (e1),
{methods.get("energy", {}).get("a_ose_per_gt"):.4f} (energy),
{methods.get("c2", {}).get("a_ose_per_gt"):.4f} (c2_nor),
with unknown localization recall {methods.get("e1", {}).get("recall"):.4f}.

## Claims to keep bounded

- Novelty limited to condition-aware calibration context (project lock).
- No LVIS threshold retune.
- Federated / non-exhaustive unknowns limit FN accounting (cite residual note).

## Tables to lift

1. Method A-OSE table from consolidated report.
2. Per-class `per_class_unk_gt` histogram (top classes).
3. Eligibility status counts.

## Do not claim

- P8 results
- Exhaustive unknown recall without caveats
- Door-excluded metrics if audit warning remains unresolved in prose

## Audit

Independent audit verdict: **{verdict}** (`P7_POST_EXECUTION_INDEPENDENT_AUDIT.md`).
"""
        ms_path = REPORTING / "P7_MANUSCRIPT_NOTES.md"
        hashes[str(ms_path.relative_to(PROJECT))] = write_text(ms_path, manuscript)

        # Manifest of all new outputs
        man_path = OUT / "SHA256_MANIFEST.json"
        write_json(man_path, hashes)
        # include manifest self-hash after
        hashes[str(man_path.relative_to(PROJECT))] = sha_file(man_path)
        write_json(man_path, hashes)

        ended = datetime.now().astimezone().isoformat(timespec="seconds")
        completion = {
            "state": "COMPLETE",
            "verdict": verdict,
            "ok": checks["ok"],
            "started_at": STARTED,
            "ended_at": ended,
            "elapsed_seconds": elapsed,
            "pid": os.getpid(),
            "exit_code": 0 if checks["ok"] else 2,
            "audit_report": str(audit_path.relative_to(PROJECT)),
            "audit_report_sha256": audit_sha,
            "reporting_seal": str(seal_path.relative_to(PROJECT)) if verdict == "PASS" else None,
            "reporting_dir": str(REPORTING.relative_to(PROJECT)),
            "failures": checks["failures"],
            "warnings": checks["warnings"],
            "controller_mode_unchanged_expected": "PAUSED_BLOCKED",
            "inference_rerun": False,
            "p8_entered": False,
        }
        write_json(marker, completion)
        write_json(status_path, completion)
        write_text(exit_path, str(completion["exit_code"]))
        log(f"COMPLETE verdict={verdict} exit={completion['exit_code']}", log_path)
        return int(completion["exit_code"])

    except Exception as exc:  # noqa: BLE001
        tb = traceback.format_exc()
        log(f"FATAL {exc}\n{tb}", log_path)
        fail = {
            "state": "FAILED",
            "verdict": "FAIL",
            "ok": False,
            "started_at": STARTED,
            "ended_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "elapsed_seconds": time.time() - T0,
            "pid": os.getpid(),
            "exit_code": 10,
            "error": str(exc),
            "traceback": tb,
        }
        write_json(marker, fail)
        write_json(status_path, fail)
        write_text(exit_path, "10")
        return 10


if __name__ == "__main__":
    raise SystemExit(main())

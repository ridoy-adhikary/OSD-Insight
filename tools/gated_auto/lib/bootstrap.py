from __future__ import annotations

import json

from .auth import default_auth_record, save_auth, save_manifest
from .canonical import digest_record
from .paths import (
    AUTH_DIR,
    CONFIG_DIR,
    LOGS_DIR,
    PHASE_CEILINGS_H,
    PHASES,
    REPORTS_DIR,
    SPECIAL_GRANTS,
    STATE_DIR,
    CHECKPOINTS_DIR,
    LOCKS_DIR,
)
from .state import DEFAULT_STATE, save_state


def bootstrap_unauthorized() -> None:
    for d in (AUTH_DIR, CONFIG_DIR, STATE_DIR, CHECKPOINTS_DIR, LOCKS_DIR, LOGS_DIR, REPORTS_DIR):
        d.mkdir(parents=True, exist_ok=True)

    digests = {}
    for phase in PHASES + SPECIAL_GRANTS:
        rec = default_auth_record(phase)
        rec["runtime_ceiling_hours"] = PHASE_CEILINGS_H.get(phase)
        if phase == "P5":
            rec["oneshot_final_test"] = True
            rec["allow_final_test_eval"] = False
            rec["final_test_data_root"] = None
        if phase == "P6":
            # Efficiency — never LVIS
            rec["allow_lvis_dataset_access"] = False
            rec["allow_p6_without_p5"] = False
            rec["scope_notes"] = "Efficiency evaluation (ms/image + peak VRAM); no LVIS."
        if phase == "P7":
            # LVIS frozen transfer — enable only at human grant
            rec["allow_lvis_dataset_access"] = False
            rec["lvis_access_root"] = None
            rec["require_lvis_access_evidence"] = True
            rec["lvis_network_probe_sufficient"] = False
            rec["scope_notes"] = "LVIS frozen transfer; Door excluded; no recalibration."
        if phase == "P5_E4_BUGFIX":
            rec["not_in_overnight_chain"] = True
            rec["ordinary_retry"] = False
            rec["allow_final_test_bugfix_rerun"] = False
        if phase == "P3b":
            rec["conditional_execution"] = {
                "rule": "run_only_if_every_G1_G4_pass",
                "on_gate_failure": "SUPERSEDED_NOT_REQUIRED",
                "consume_auth_if_gates_fail": False,
                "reuse_after_superseded": False,
            }
        save_auth(rec)
        digests[phase] = digest_record(rec)

    manifest = {
        "manifest_version": "1.2-mode-b-final",
        "mode": "OVERNIGHT_AUTONOMOUS_GATED",
        "protocol": "R2.2.1",
        "auto_grant_on_phase_complete": False,
        "allow_p6_without_p5": False,
        "session_wall_clock_max_hours": 72,
        "session_reserve_hours": 4,
        "session_reserve_allows_research": False,
        "tier_a_os_enforced_readonly": True,
        "mtime_establishes_auth": False,
        "phases": PHASES,
        "phase_record_digests": digests,
        "entries": {p: {"auth_file": f"auth/{p}.json", "required": True} for p in PHASES},
    }
    manifest["entries"]["P3b"]["required"] = "conditional_all_G1_G4_pass"
    manifest["entries"]["P3b"]["if_gates_fail"] = "SUPERSEDED_NOT_REQUIRED"
    save_manifest(manifest)

    st = json.loads(json.dumps(DEFAULT_STATE))
    st["mode"] = "IDLE"
    st["final_test_completed"] = False
    save_state(st)

    (CONFIG_DIR / "runtime_limits.yaml").write_text(
        "\n".join(
            [
                "session_wall_clock_max_hours: 72",
                "session_reserve_hours: 4",
                "session_reserve_allows_research: false",
                "phase_ceiling_hours:",
                "  P2: 5",
                "  P3a: 20",
                "  P3b: 10",
                "  P4: 3",
                "  P5: 6",
                "  P6: 12",
                "  P7: 12",
                "task_retries: 3",
                "heartbeat_stale_minutes: 15",
                "gpu_monitor_interval_seconds: 30",
                "gpu_monitor_max_consecutive_failures: 3",
                "gpu_monitor_fail_closed: true",
                "overnight_poll_seconds: 60",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (CONFIG_DIR / "protocol_lock.yaml").write_text(
        "protocol: R2.2.1\n"
        "design: research_tier_b/research_plan/GATED_AUTO_MODE_CONTROLLER_DESIGN.md\n"
        "manifest_proposal: research_tier_b/research_plan/PROPOSED_AUTHORIZATION_MANIFEST_MODE_B.md\n"
        "tier_a_csv: research_tier_b/TIER_A_FILE_HASHES.csv\n",
        encoding="utf-8",
    )
    (CONFIG_DIR / "forbidden_paths.yaml").write_text(
        "source: research_tier_b/TIER_A_FILE_HASHES.csv\n"
        "exact_path_shield: true\n"
        "os_enforced_readonly: true\n"
        "auto_restore: false\n",
        encoding="utf-8",
    )
    (CONFIG_DIR / "phase_graph.yaml").write_text(
        "order: [P2, P3a, P3b, P4, P5, P6, P7]\n"
        "p8_included: false\n"
        "allow_p6_without_p5: false\n"
        "mode_b_auto_transition: true\n"
        "auto_grant: false\n"
        "p5_requires_valid_freeze_digest: true\n"
        "p5_oneshot_final_test: true\n"
        "p5_require_allow_final_test_eval: true\n"
        "p5_require_final_test_data_root: true\n"
        "p6_role: efficiency\n"
        "p6_require_allow_lvis_dataset_access: false\n"
        "p7_role: lvis_frozen_transfer\n"
        "p7_require_allow_lvis_dataset_access: true\n"
        "p7_require_lvis_local_readable_root: true\n"
        "p7_require_p5_complete: true\n"
        "p7_require_freeze_integrity: true\n"
        "task_audit_events: [TASK_START, TASK_END, GPU_MONITOR_SAMPLE, GPU_MONITOR_FAIL, OVERNIGHT_START, OVERNIGHT_TICK, OVERNIGHT_STOP]\n",
        encoding="utf-8",
    )
    # freeze_schema.yaml is static design config; write if missing (never delete).
    freeze_schema = CONFIG_DIR / "freeze_schema.yaml"
    if not freeze_schema.exists():
        freeze_schema.write_text(
            "protocol: R2.2.1\n"
            "digest_file: research_tier_b/FREEZE.sha256\n"
            "freeze_file: research_tier_b/FREEZE.json\n"
            "required_fields:\n"
            "  - protocol\n"
            "  - freeze_version\n"
            "  - stage_b_thresholds\n"
            "  - epsilon\n"
            "  - m0\n"
            "  - ap_procedure_version\n"
            "  - stage_a_decisions\n"
            "  - rpc_keep_drop\n"
            "  - excluded_image_ids\n"
            "  - gate_outcomes\n"
            "  - code_hashes\n"
            "required_stage_b_threshold_keys: [tau_d, tau_s, tau_r]\n"
            "required_stage_a_decision_keys:\n"
            "  - u_sem_choice\n"
            "  - rpc_decision\n"
            "  - delta\n"
            "  - latency_ms_per_image\n"
            "  - peak_vram_mb\n"
            "oneshot_final_test: true\n"
            "require_allow_final_test_eval: true\n",
            encoding="utf-8",
        )

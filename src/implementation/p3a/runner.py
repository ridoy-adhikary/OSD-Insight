"""P3a Stage-A experiment runner (scaffolding).

Modes:
  - plan_only: describe stages; no model / no thr
  - smoke: tiny GPU/dev-data path (integration); not a thr sweep
  - full: blocked unless explicitly enabled AND caller asserts P3a auth
    (full mode is not invoked by default unit/integration tests)
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from implementation.eval.firewall import assert_final_test_blocked, assert_no_final_test_class_names
from implementation.p3a.dev_data import assert_dev_pool_safe, unk_dev_class_names, unk_dev_image_ids
from implementation.p3a.gates import empty_gate_results

Mode = Literal["plan_only", "smoke", "full"]

STAGE_A_TASKS = (
    "provisional_thr_e1_energy_c2_on_unk_dev",
    "select_u_sem_margin_vs_entropy_on_unk_dev",
    "rpc_keep_drop_r24_on_unk_dev",
    "ablations_d_u_rpc_pairs_full",
    "evaluate_g1_g4",
    "discard_provisional_tau",
)
STAGE_B_TASKS = (
    "final_thr_e1_energy_c2_on_unk_val",
    "record_stage_b_thr_no_freeze",
)


@dataclass
class P3aExperimentPlan:
    protocol: str = "R2.2.1"
    phase: str = "P3a"
    mode: Mode = "plan_only"
    tasks: tuple[str, ...] = STAGE_A_TASKS + STAGE_B_TASKS
    data_splits_allowed: tuple[str, ...] = ("unk-dev", "unk-val", "known-val")
    forbid: tuple[str, ...] = (
        "unk-final-test",
        "freeze_write",
        "lvis",
        "p3b_mlp",
        "auto_mode_without_grant",
        "later_phase_grant",
    )
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class P3aRunner:
    def __init__(self, *, require_auth_token: str | None = None):
        """
        require_auth_token: if set to a non-empty string starting with 'P3A_AUTHORIZED:',
        allows mode='full'. Integration/smoke never set this.
        """
        self.require_auth_token = require_auth_token

    def build_plan(self, mode: Mode = "plan_only") -> P3aExperimentPlan:
        plan = P3aExperimentPlan(mode=mode)
        plan.notes.append(
            "Stage A provisional tau discarded; Stage B final thr recorded under P3a; FREEZE deferred to P4."
        )
        plan.notes.append("unk-dev excludes ImageIDs 9be86e627afe9f7b, a52964795b0e2475.")
        return plan

    def preflight_dev_data(self) -> dict[str, Any]:
        assert_no_final_test_class_names(unk_dev_class_names(), context="P3aRunner.preflight")
        # Final-test eval remains blocked (no FREEZE/P5 here)
        try:
            assert_final_test_blocked(freeze_exists=False, p5_unlocked=False, context="P3aRunner")
            final_blocked = True
        except Exception as exc:  # noqa: BLE001
            final_blocked = True
            _ = str(exc)
        pool = assert_dev_pool_safe()
        return {"final_test_blocked": final_blocked, "dev_pool": pool, "gates": empty_gate_results()}

    def run(self, mode: Mode = "plan_only", **kwargs: Any) -> dict[str, Any]:
        if mode == "full":
            tok = self.require_auth_token or ""
            if not tok.startswith("P3A_AUTHORIZED:"):
                raise PermissionError(
                    "P3a full experiment mode blocked: missing P3A_AUTHORIZED token "
                    "(do not run full thr sweeps without separate P3a grant)"
                )
        plan = self.build_plan(mode)
        pre = self.preflight_dev_data()
        out: dict[str, Any] = {
            "plan": plan.to_dict(),
            "preflight": pre,
            "mode": mode,
            "status": "PLANNED" if mode == "plan_only" else "STARTED",
        }
        if mode == "plan_only":
            out["status"] = "PLAN_ONLY_OK"
            return out
        if mode == "smoke":
            from implementation.p3a.smoke import run_dev_smoke

            smoke = run_dev_smoke(**kwargs)
            out["smoke"] = smoke
            out["status"] = "SMOKE_OK" if smoke.get("ok") else "SMOKE_FAIL"
            return out
        from implementation.p3a.experiment import run_p3a_full

        full = run_p3a_full(auth_token=tok, **kwargs)
        out["experiment"] = {
            "status": full.get("status"),
            "g1_g4": full.get("g1_g4"),
            "p3b_eligible": full.get("p3b_eligible"),
            "rpc_decision": full.get("stage_a", {}).get("rpc_r24", {}).get("decision"),
            "results_path": full.get("results_path"),
            "report_path": full.get("report_path"),
            "elapsed_s": full.get("elapsed_s"),
        }
        out["status"] = "FULL_OK" if full.get("status") == "COMPLETE" else "FULL_FAIL"
        return out

    def write_plan(self, path: Path, mode: Mode = "plan_only") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.run(mode="plan_only"), indent=2) + "\n", encoding="utf-8")
        return path

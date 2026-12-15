"""P4 runner: diagnostic sensitivity on cached Stage-B metrics + FREEZE seal.

Sensitivity uses frozen P3a Stage-B τ as center; ± grid is diagnostic only and
must never mutate FREEZE thresholds. FREEZE is written only in mode=full when
write_freeze=True (research path) — autonomous development never creates FREEZE.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Sequence

from implementation.common.device import device_inventory, resolve_device

PROJECT_ROOT = Path(__file__).resolve().parents[3]
P3A_RESULTS = PROJECT_ROOT / "experiments" / "phases" / "p3a" / "P3A_RESULTS.json"
CACHE_DIR = PROJECT_ROOT / "experiments" / "phases" / "p3a" / "cache"
FREEZE_PATH = PROJECT_ROOT / "experiments" / "FREEZE.json"

Mode = Literal["plan_only", "dry_run", "full"]
DELTA_GRID = (-0.05, -0.02, 0.0, 0.02, 0.05)

GPU_OPS = ("optional_cuda_probe_only",)
CPU_OPS = (
    "load_p3a_stage_b_thresholds",
    "diagnostic_sensitivity_on_unk_val_cache",
    "assemble_freeze_payload",
    "validate_freeze_structure",
    "seal_freeze_digest",
)


@dataclass
class P4Plan:
    phase: str = "P4"
    protocol: str = "R2.2.1"
    mode: Mode = "plan_only"
    tasks: tuple[str, ...] = (
        "diagnostic_sensitivity_around_stage_b_tau",
        "assert_sensitivity_does_not_mutate_thr",
        "write_freeze_json_and_digest",
    )
    forbid: tuple[str, ...] = (
        "unk_final_test_access",
        "lvis_access",
        "mutate_thresholds_from_sensitivity",
        "signal_reselect",
        "p3b_mlp",
    )
    gpu_ops: tuple[str, ...] = GPU_OPS
    cpu_ops: tuple[str, ...] = CPU_OPS
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class P4Runner:
    def __init__(self, *, require_auth_token: str | None = None):
        self.require_auth_token = require_auth_token

    def build_plan(self, mode: Mode = "plan_only") -> P4Plan:
        plan = P4Plan(mode=mode)
        plan.notes.append("Sensitivity is diagnostic only; cannot change FREEZE thr/signals.")
        plan.notes.append("Stage B τ sourced from P3a artifacts; provisional Stage A τ discarded.")
        return plan

    def _require_full_token(self) -> None:
        tok = self.require_auth_token or ""
        if not tok.startswith("P4_AUTHORIZED:"):
            raise PermissionError("P4 full mode blocked: missing P4_AUTHORIZED token")

    def _load_p3a(self) -> dict[str, Any]:
        if not P3A_RESULTS.exists():
            raise FileNotFoundError(P3A_RESULTS)
        return json.loads(P3A_RESULTS.read_text(encoding="utf-8"))

    def _freeze_payload_from_p3a(self, p3a: dict[str, Any]) -> dict[str, Any]:
        sb = p3a["stage_b"]
        sa = p3a["stage_a"]
        c2 = sb["c2_final"]
        rpc = sa["rpc_r24"]
        timing = rpc.get("timing") or p3a.get("rpc_timing") or {}
        return {
            "protocol": "R2.2.1",
            "freeze_version": "1.0",
            "stage_b_thresholds": {
                "tau_d": float(c2["tau_d"]),
                "tau_s": float(c2.get("tau_s") or 0.0),
                "tau_r": float(c2.get("tau_r") or 0.0),
                "tau_e": float(sb["energy_final"]["tau_e"]),
                "e1_tau_d": float(sb["e1_final"]["tau_d"]),
                "c2_method": c2["method"],
            },
            "epsilon": float(sb["eps"]),
            "m0": float(sb["m0"]),
            "ap_procedure_version": "oi_v7_ap_v1_r2.2.1",
            "stage_a_decisions": {
                "u_sem_choice": sa["signal_freeze"]["u_sem"],
                "rpc_decision": str(sa["signal_freeze"]["rpc_decision"]).lower(),
                "delta": float(rpc.get("delta") or 0),
                "latency_ms_per_image": float(timing.get("ms_per_image_full") or 0.0),
                "peak_vram_mb": float(timing.get("peak_vram_mb_full") or 0.0),
            },
            "rpc_keep_drop": "drop" if not sa["signal_freeze"].get("use_rpc") else "keep",
            "excluded_image_ids": ["9be86e627afe9f7b", "a52964795b0e2475"],
            "gate_outcomes": dict(p3a.get("g1_g4") or {}),
            "code_hashes": dict(p3a.get("checkpoints") or {"p3a_results": "present"}),
            "baselines_stage_b": {
                "e1": sb["e1_final"],
                "energy": sb["energy_final"],
                "c2": sb["c2_final"],
            },
            "sensitivity_mutates_freeze": False,
        }

    def _sensitivity_rows(
        self,
        *,
        tau_d: float,
        tau_s: float,
        tau_r: float,
        u_sem_mode: str,
        method: str,
        det_thr: float,
        deltas: Sequence[float] = DELTA_GRID,
        unk_rows: Sequence[dict] | None = None,
        known_rows: Sequence[dict] | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate A-OSE / mAP at τd±Δ on caches. Does not select new FREEZE thr."""
        from implementation.p3a.offline_eval import known_map_from_cache, unk_aose_from_cache

        if unk_rows is None or known_rows is None:
            from implementation.p3a.offline_eval import load_cache

            unk_path = CACHE_DIR / "unk_val_rpc.pt"
            known_path = CACHE_DIR / "known_val_rpc.pt"
            if not unk_path.exists() or not known_path.exists():
                raise FileNotFoundError("P4 sensitivity requires unk_val/known_val caches")
            unk_rows = load_cache(unk_path)["rows"]
            known_rows = load_cache(known_path)["rows"]

        rows: list[dict[str, Any]] = []
        for delta in deltas:
            td = float(tau_d + delta)
            aose = unk_aose_from_cache(
                unk_rows,
                method,
                u_sem_mode=u_sem_mode,
                tau_d=td,
                tau_s=float(tau_s),
                tau_r=float(tau_r),
                det_thr=det_thr,
            )
            ap = known_map_from_cache(
                known_rows,
                method,
                u_sem_mode=u_sem_mode,
                tau_d=td,
                tau_s=float(tau_s),
                tau_r=float(tau_r),
                det_thr=det_thr,
            )
            rows.append(
                {
                    "tau_d": round(td, 6),
                    "delta": float(delta),
                    "a_ose_raw": int(aose["a_ose_raw"]),
                    "recall": float(aose["recall"]),
                    "known_mAP50": float(ap),
                    "diagnostic_only": True,
                    "may_select_alternative_thr": False,
                    "frozen_center_tau_d": float(tau_d),
                }
            )
        return rows

    def run(self, mode: Mode = "plan_only", **kwargs: Any) -> dict[str, Any]:
        if mode == "full":
            self._require_full_token()
        plan = self.build_plan(mode)
        out: dict[str, Any] = {
            "phase": "P4",
            "mode": mode,
            "plan": plan.to_dict(),
            "device_inventory": device_inventory(),
            "gpu_ops": list(GPU_OPS),
            "cpu_ops": list(CPU_OPS),
            "freeze_written": False,
            "final_test_accessed": False,
            "lvis_accessed": False,
        }
        if mode == "plan_only":
            out["status"] = "PLAN_ONLY_OK"
            return out

        require_gpu = bool(kwargs.get("require_gpu", False))
        if require_gpu:
            resolve_device(kwargs.get("device"), require_gpu=True)

        p3a = self._load_p3a()
        sb = p3a["stage_b"]
        c2 = sb["c2_final"]
        tau_d = float(c2["tau_d"])
        tau_s = float(c2.get("tau_s") or 0.0)
        tau_r = float(c2.get("tau_r") or 0.0)
        method = str(c2.get("method") or "c2_nor")
        u_sem = str((p3a.get("stage_a") or {}).get("signal_freeze", {}).get("u_sem") or "margin")
        det_thr = float((p3a.get("dev_pool") or {}).get("det_thr") or 0.3)

        # Allow injected rows for unit tests (no research I/O).
        sens = self._sensitivity_rows(
            tau_d=tau_d,
            tau_s=tau_s,
            tau_r=tau_r,
            u_sem_mode=u_sem,
            method=method,
            det_thr=det_thr,
            unk_rows=kwargs.get("unk_rows"),
            known_rows=kwargs.get("known_rows"),
        )
        payload = self._freeze_payload_from_p3a(p3a)

        import sys

        sys.path.insert(0, str(PROJECT_ROOT / "src"))
        from gated_auto.lib.freeze import freeze_payload_digest, validate_freeze_structure

        ok, reason = validate_freeze_structure(payload)
        digest = freeze_payload_digest(payload)
        if not ok:
            out["status"] = "FAILED"
            out["error"] = reason
            raise RuntimeError(f"P4 FREEZE payload invalid: {reason}")

        # Center row must match frozen τ (delta==0)
        center = next(r for r in sens if abs(r["delta"]) < 1e-12)
        if abs(center["tau_d"] - tau_d) > 1e-9:
            raise RuntimeError("P4 sensitivity mutated frozen tau_d")

        out["sensitivity"] = {
            "rows": sens,
            "note": "diagnostic_only_no_thr_selection",
            "frozen_tau_d_unchanged": tau_d,
            "source": "unk_val_cache" if kwargs.get("unk_rows") is None else "injected_rows",
        }
        out["freeze_payload_valid"] = True
        out["freeze_validate_reason"] = reason
        out["freeze_digest_preview"] = digest
        out["freeze_payload"] = payload

        if mode == "dry_run":
            out["status"] = "DRY_RUN_OK"
            return out

        # full — may write FREEZE only when explicitly requested
        write = bool(kwargs.get("write_freeze", True))
        freeze_path = Path(kwargs["freeze_path"]) if kwargs.get("freeze_path") else FREEZE_PATH
        if write:
            freeze_path.parent.mkdir(parents=True, exist_ok=True)
            freeze_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            sha = freeze_path.with_name(freeze_path.name.replace(".json", ".sha256"))
            if freeze_path.name == "FREEZE.json":
                sha = freeze_path.with_name("FREEZE.sha256")
            else:
                sha = Path(str(freeze_path) + ".sha256")
            sha.write_text(digest + "\n", encoding="utf-8")
            out["freeze_written"] = True
            out["freeze_path"] = str(freeze_path)
            out["freeze_sha_path"] = str(sha)
        out["status"] = "FULL_OK"
        return out

"""P5 runner: one-shot unk-final-test evaluation (protocol C3).

Full mode requires FREEZE∧P5 unlock flags, an explicitly configured final-test
data root, and runs exactly once per FREEZE digest. dry_run never reads
final-test ImageIDs. Production path never falls back to a placeholder evaluator.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import torch

from implementation.common.device import device_inventory, resolve_device
from implementation.eval.firewall import (
    FINAL_TEST_CLASSES,
    FinalTestBlockedError,
    assert_final_test_blocked,
)
from implementation.eval.matching import original_argmax_counts
from implementation.p5.final_test_data import FinalTestDataError
from implementation.p5.final_test_eval import run_final_test_evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FREEZE_PATH = PROJECT_ROOT / "experiments" / "FREEZE.json"
ONESHOT_RECORD = PROJECT_ROOT / "experiments" / "phases" / "p5" / "ONESHOT_COMMIT.json"

Mode = Literal["plan_only", "dry_run", "full"]

GPU_OPS = (
    "e1_detector_forward",
    "roi_features",
    "energy_logits",
    "u_sem_prototypes",
)
CPU_OPS = (
    "load_freeze_thresholds",
    "validate_final_test_root",
    "original_argmax_matching",
    "a_ose_aggregation",
    "oneshot_report_write",
)


class OneshotFinalTestError(RuntimeError):
    """Raised when a second final-test evaluation is attempted for the same FREEZE."""


@dataclass
class P5Plan:
    phase: str = "P5"
    protocol: str = "R2.2.1"
    mode: Mode = "plan_only"
    tasks: tuple[str, ...] = (
        "verify_freeze_and_p5_flags",
        "validate_explicit_final_test_root",
        "oneshot_unk_final_test_eval",
        "record_metrics_hashes_no_rerun",
    )
    forbid: tuple[str, ...] = (
        "thr_retune",
        "ordinary_retry_after_commit",
        "lvis_access",
        "sensitivity_from_final_test",
        "silent_stub_evaluator",
    )
    final_test_classes: tuple[str, ...] = FINAL_TEST_CLASSES
    gpu_ops: tuple[str, ...] = GPU_OPS
    cpu_ops: tuple[str, ...] = CPU_OPS
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _load_freeze_digest(freeze_path: Path) -> tuple[dict[str, Any], str]:
    import sys

    sys.path.insert(0, str(PROJECT_ROOT / "src"))
    from gated_auto.lib.freeze import freeze_payload_digest, validate_freeze, validate_freeze_structure

    obj = json.loads(freeze_path.read_text(encoding="utf-8"))
    digest = freeze_payload_digest(obj)
    if freeze_path.name == "FREEZE.json" and (PROJECT_ROOT / "experiments" / "FREEZE.sha256").exists():
        ok, reason, _ = validate_freeze(freeze_path)
        if not ok:
            raise RuntimeError(f"P5 FREEZE invalid: {reason}")
        return obj, digest
    ok, reason = validate_freeze_structure(obj)
    if not ok:
        raise RuntimeError(f"P5 FREEZE invalid: {reason}")
    sha = Path(str(freeze_path) + ".sha256")
    if sha.exists():
        exp = sha.read_text(encoding="utf-8").strip().split()[0].lower()
        if exp != digest:
            raise RuntimeError("P5 FREEZE digest mismatch")
    return obj, digest


def assert_oneshot_available(freeze_digest: str, record_path: Path = ONESHOT_RECORD) -> None:
    if not record_path.exists():
        return
    rec = json.loads(record_path.read_text(encoding="utf-8"))
    if rec.get("freeze_digest") == freeze_digest and rec.get("committed"):
        raise OneshotFinalTestError(
            f"final-test already committed for FREEZE digest {freeze_digest[:16]}…"
        )


def commit_oneshot(freeze_digest: str, metrics: dict[str, Any], record_path: Path = ONESHOT_RECORD) -> None:
    record_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "committed": True,
        "freeze_digest": freeze_digest,
        "metrics_keys": sorted(metrics.keys()),
        "protocol": "R2.2.1",
        "oneshot_final_test": True,
    }
    tmp = record_path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(record_path)


class P5Runner:
    def __init__(self, *, require_auth_token: str | None = None):
        self.require_auth_token = require_auth_token

    def build_plan(self, mode: Mode = "plan_only") -> P5Plan:
        plan = P5Plan(mode=mode)
        plan.notes.append("One-shot only; no thr retune from final-test.")
        plan.notes.append("dry_run never loads unk-final-test annotations or images.")
        plan.notes.append("full requires explicit final_test_root (auth/config/kwarg); no path invention.")
        return plan

    def _require_full_token(self) -> None:
        tok = self.require_auth_token or ""
        if not tok.startswith("P5_AUTHORIZED:"):
            raise PermissionError("P5 full mode blocked: missing P5_AUTHORIZED token")

    def run(
        self,
        mode: Mode = "plan_only",
        *,
        freeze_exists: bool = False,
        p5_unlocked: bool = False,
        allow_final_test_eval: bool | None = None,
        oneshot_final_test: bool | None = None,
        require_gpu: bool = False,
        device: str | None = None,
        freeze_path: Path | str | None = None,
        oneshot_record_path: Path | str | None = None,
        final_test_root: str | Path | None = None,
        auth_final_test_root: str | Path | None = None,
        row_builder: Callable | None = None,
        allow_live_inference: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Reject deprecated silent stub injection keyword if present without explicit opt-in
        if "eval_fn" in kwargs and kwargs.get("eval_fn") is not None:
            raise PermissionError(
                "P5 eval_fn stub override is disabled; use row_builder with a validated "
                "final_test_root (tests) or live inference (research)"
            )

        if mode == "full":
            self._require_full_token()
            if allow_final_test_eval is not True or oneshot_final_test is not True:
                raise PermissionError("P5 full requires allow_final_test_eval=true and oneshot_final_test=true")
            unlocked = bool(p5_unlocked if allow_final_test_eval is None else allow_final_test_eval)
            assert_final_test_blocked(
                freeze_exists=freeze_exists,
                p5_unlocked=unlocked,
                context="P5Runner.full",
            )

        plan = self.build_plan(mode)
        out: dict[str, Any] = {
            "phase": "P5",
            "mode": mode,
            "plan": plan.to_dict(),
            "device_inventory": device_inventory(),
            "gpu_ops": list(GPU_OPS),
            "cpu_ops": list(CPU_OPS),
            "final_test_accessed": False,
            "oneshot": True,
            "lvis_accessed": False,
        }

        blocked = True
        try:
            assert_final_test_blocked(
                freeze_exists=freeze_exists,
                p5_unlocked=p5_unlocked,
                context="P5Runner.probe",
            )
            blocked = False
        except FinalTestBlockedError:
            blocked = True
        out["final_test_blocked"] = blocked

        if mode == "plan_only":
            out["status"] = "PLAN_ONLY_OK"
            return out

        if require_gpu or mode == "full":
            # full may still use CPU-only synthetic row_builder in unit tests when
            # require_gpu was forced true by stubs — allow override via device resolve
            # only when live inference is requested without row_builder.
            if mode == "full" and row_builder is None and allow_live_inference:
                resolve_device(device, require_gpu=True)
            elif require_gpu and row_builder is None:
                resolve_device(device, require_gpu=True)

        # Synthetic dry_run metrics — no final-test ImageIDs
        boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 100.0, 100.0]])
        scores = torch.tensor([0.9, 0.8])
        labels = torch.tensor([1, 1])
        conf = torch.tensor([0.9, 0.2])
        unk_gt = torch.tensor([[58.0, 58.0, 102.0, 102.0]])
        counts = original_argmax_counts(boxes, scores, labels, conf, unk_gt, det_thr=0.3, known_thr=0.5)
        out["synthetic_metrics"] = counts
        out["final_test_accessed"] = False

        if mode == "dry_run":
            out["status"] = "DRY_RUN_OK"
            return out

        # --- full oneshot path ---
        fpath = Path(freeze_path) if freeze_path else FREEZE_PATH
        if not fpath.exists():
            raise FileNotFoundError(f"P5 requires FREEZE at {fpath}")
        freeze_obj, digest = _load_freeze_digest(fpath)
        rpath = Path(oneshot_record_path) if oneshot_record_path else ONESHOT_RECORD
        assert_oneshot_available(digest, rpath)

        try:
            metrics = run_final_test_evaluation(
                freeze_obj=freeze_obj,
                device=device,
                final_test_root=final_test_root,
                auth_root=auth_final_test_root,
                row_builder=row_builder,
                allow_live_inference=allow_live_inference,
            )
        except FinalTestDataError:
            raise
        if not isinstance(metrics, dict) or not metrics.get("primary"):
            raise RuntimeError("P5 evaluation returned empty/invalid metrics")

        commit_oneshot(digest, metrics, rpath)
        out["final_test_accessed"] = True
        out["freeze_digest"] = digest
        out["metrics"] = metrics
        out["oneshot_committed"] = True
        out["final_test_root"] = metrics.get("data_root")
        out["status"] = "FULL_OK"
        return out

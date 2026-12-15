"""P6 runner: efficiency measurement (ms/image + peak VRAM + CPU/RAM) — no LVIS.

dry_run validates schema using frozen P3a rpc_timing reference (no new GPU workload).
full remasures via measure_efficiency on cuda:0 when research is authorized.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal

import torch

from implementation.common.device import DEFAULT_DEVICE, device_inventory, resolve_device

PROJECT_ROOT = Path(__file__).resolve().parents[3]
P3A_RESULTS = PROJECT_ROOT / "experiments" / "phases" / "p3a" / "P3A_RESULTS.json"
P6_OUT_DIR = PROJECT_ROOT / "experiments" / "phases" / "p6"
FREEZE_PATH = PROJECT_ROOT / "experiments" / "FREEZE.json"

Mode = Literal["plan_only", "dry_run", "full"]

GPU_OPS = (
    "detector_forward_timed",
    "roi_features_timed",
    "per_det_rpc_timed_optional",
    "peak_vram_via_torch",
)
CPU_OPS = (
    "aggregate_ms_per_image",
    "efficiency_report_write",
    "forbid_approx_one_pass_claims",
    "psutil_cpu_rss_optional",
)


@dataclass
class P6Plan:
    phase: str = "P6"
    protocol: str = "R2.2.1"
    mode: Mode = "plan_only"
    tasks: tuple[str, ...] = (
        "measure_ms_per_image_cuda0",
        "measure_peak_vram",
        "measure_throughput",
        "measure_cpu_ram_if_available",
        "write_efficiency_report",
    )
    forbid: tuple[str, ...] = (
        "approx_one_extra_image_pass_claim",
        "unk_final_test_access",
        "thr_retune",
        "lvis_access",
    )
    device: str = DEFAULT_DEVICE
    gpu_ops: tuple[str, ...] = GPU_OPS
    cpu_ops: tuple[str, ...] = CPU_OPS
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class P6Runner:
    def __init__(self, *, require_auth_token: str | None = None):
        self.require_auth_token = require_auth_token

    def build_plan(self, mode: Mode = "plan_only") -> P6Plan:
        plan = P6Plan(mode=mode)
        plan.notes.append("Measured runtime/VRAM only; no asymptotic hand-waves.")
        plan.notes.append("Single GPU cuda:0 by design. LVIS forbidden on P6.")
        plan.notes.append("Methods: e1 / energy / c2_nor / c2_full on unk-dev.")
        return plan

    def _require_full_token(self) -> None:
        tok = self.require_auth_token or ""
        if not tok.startswith("P6_AUTHORIZED:"):
            raise PermissionError("P6 full mode blocked: missing P6_AUTHORIZED token")

    def _reference_from_p3a(self) -> dict[str, Any]:
        if not P3A_RESULTS.exists():
            raise FileNotFoundError(P3A_RESULTS)
        blob = json.loads(P3A_RESULTS.read_text(encoding="utf-8"))
        timing = dict(blob.get("rpc_timing") or {})
        timing["source"] = "p3a_rpc_timing_reference"
        timing["remeasured"] = False
        return timing

    def _measure(
        self,
        device: torch.device,
        n_images: int,
        measure_fn: Callable | None,
        *,
        n_reps: int,
        n_warmup: int,
    ) -> dict[str, Any]:
        if measure_fn is not None:
            return measure_fn(device=device, n_images=n_images)
        from implementation.p6.measure import measure_efficiency

        timing = measure_efficiency(
            device=device,
            n_images=n_images,
            n_reps=n_reps,
            n_warmup=n_warmup,
        )
        return timing

    def _write_artifacts(self, efficiency: dict[str, Any], meta: dict[str, Any]) -> dict[str, str]:
        P6_OUT_DIR.mkdir(parents=True, exist_ok=True)
        metrics_path = P6_OUT_DIR / "P6_EFFICIENCY_METRICS.json"
        env_path = P6_OUT_DIR / "P6_ENV.json"
        payload = {
            "phase": "P6",
            "protocol": "R2.2.1",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "efficiency": efficiency,
            "meta": meta,
        }
        metrics_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        env_path.write_text(json.dumps(meta.get("environment") or {}, indent=2) + "\n", encoding="utf-8")
        return {
            "metrics": str(metrics_path),
            "env": str(env_path),
            "metrics_sha256": hashlib.sha256(metrics_path.read_bytes()).hexdigest(),
            "env_sha256": hashlib.sha256(env_path.read_bytes()).hexdigest(),
        }

    def run(
        self,
        mode: Mode = "plan_only",
        *,
        require_gpu: bool = False,
        device: str | None = None,
        n_images: int = 30,
        n_reps: int = 5,
        n_warmup: int = 1,
        measure_fn: Callable | None = None,
        write_artifacts: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        if mode == "full":
            self._require_full_token()
            require_gpu = True
        plan = self.build_plan(mode)
        out: dict[str, Any] = {
            "phase": "P6",
            "mode": mode,
            "plan": plan.to_dict(),
            "device_inventory": device_inventory(),
            "gpu_ops": list(GPU_OPS),
            "cpu_ops": list(CPU_OPS),
            "claims_forbidden": ["approximately one additional image pass", "≈+1 pass"],
            "final_test_accessed": False,
            "lvis_accessed": False,
            "allow_lvis": False,
        }
        if mode == "plan_only":
            out["status"] = "PLAN_ONLY_OK"
            return out

        ref = self._reference_from_p3a()
        out["p3a_reference_timing"] = ref

        if mode == "dry_run":
            # Schema validation only — optional tiny cuda probe when require_gpu
            if require_gpu:
                dev = resolve_device(device, require_gpu=True)
                t0 = time.perf_counter()
                x = torch.randn(64, 64, device=dev)
                y = x @ x
                torch.cuda.synchronize()
                out["probe"] = {
                    "device": str(dev),
                    "matmul_ms": (time.perf_counter() - t0) * 1000.0,
                    "result_norm": float(y.norm().detach().cpu()),
                }
            out["efficiency"] = {
                "ms_per_image_full": ref.get("ms_per_image_full"),
                "ms_per_image_nor": ref.get("ms_per_image_nor"),
                "peak_vram_mb_full": ref.get("peak_vram_mb_full"),
                "T_full_over_T_nor": ref.get("T_full_over_T_nor"),
                "source": "dry_run_reference_only",
                "remeasured": False,
            }
            out["status"] = "DRY_RUN_OK"
            return out

        # full — genuine remasurement (or injected measure_fn for tests)
        dev = resolve_device(device, require_gpu=True)
        timing = self._measure(
            dev, int(n_images), measure_fn, n_reps=int(n_reps), n_warmup=int(n_warmup)
        )
        required = ("ms_per_image_full", "peak_vram_mb_full")
        for k in required:
            if k not in timing:
                raise RuntimeError(f"P6 timing missing field {k}")

        env: dict[str, Any] = {
            "device_inventory": device_inventory(),
            "torch_version": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": str(dev),
        }
        if FREEZE_PATH.exists():
            env["freeze_sha256"] = hashlib.sha256(FREEZE_PATH.read_bytes()).hexdigest()
        if P3A_RESULTS.exists():
            env["p3a_sha256"] = hashlib.sha256(P3A_RESULTS.read_bytes()).hexdigest()
        try:
            import subprocess

            smi = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,driver_version,memory.total",
                    "--format=csv",
                ],
                text=True,
                timeout=10,
            )
            env["nvidia_smi"] = smi.strip()
        except Exception as exc:  # noqa: BLE001
            env["nvidia_smi_error"] = str(exc)

        out["efficiency"] = timing
        out["environment"] = env
        if write_artifacts and measure_fn is None:
            out["artifacts"] = self._write_artifacts(
                timing, {"environment": env, "n_images": n_images, "n_reps": n_reps, "n_warmup": n_warmup}
            )
        out["status"] = "FULL_OK"
        return out

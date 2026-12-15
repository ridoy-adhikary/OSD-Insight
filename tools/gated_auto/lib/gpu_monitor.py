"""Append-only GPU sampling for audited tasks (continuous + start/end).

Fail-closed when monitoring is required: never silently treat CPU as OK.
Samples append to logs/gpu_monitor.jsonl.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .paths import LOGS_DIR

# Defaults (overridable via ContinuousGpuMonitor / runtime_limits)
DEFAULT_INTERVAL_S = 30.0
DEFAULT_MAX_CONSECUTIVE_FAILURES = 3


class GpuMonitorError(RuntimeError):
    """Raised when required GPU monitoring cannot obtain valid GPU status."""


def _parse_float(value: str) -> float | None:
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


def sample_once() -> dict[str, Any]:
    """Capture one nvidia-smi snapshot. Does not append to disk."""
    row: dict[str, Any] = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "gpus": [],
        "ok": False,
        "available": False,
    }
    if not shutil.which("nvidia-smi"):
        row["error"] = "nvidia-smi_missing"
        row["warning"] = "nvidia-smi_missing"
        return row
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=10,
        )
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            entry = {
                "index": parts[0],
                "name": parts[1],
                "util": parts[2],
                "utilization_gpu": _parse_float(parts[2]),
                "mem_used": parts[3],
                "memory_used_mb": _parse_float(parts[3]),
                "mem_total": parts[4],
                "memory_total_mb": _parse_float(parts[4]),
                "temperature_c": _parse_float(parts[5]) if len(parts) >= 6 else None,
            }
            row["gpus"].append(entry)
        if not row["gpus"]:
            row["error"] = "no_gpus_reported"
            return row
        row["ok"] = True
        row["available"] = True
        row["gpu_count"] = len(row["gpus"])
    except Exception as exc:  # noqa: BLE001
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row


def append_sample(**meta: Any) -> dict[str, Any]:
    """Sample once and append to gpu_monitor.jsonl (append-only)."""
    path = LOGS_DIR / "gpu_monitor.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    row = sample_once()
    for k, v in meta.items():
        if v is not None:
            row[k] = v
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()
    return row


def assert_sample_ok(row: dict[str, Any], *, context: str) -> None:
    """Fail-closed check: require usable GPU inventory (no CPU fallback)."""
    if not row.get("ok") or not row.get("available") or not row.get("gpus"):
        err = row.get("error") or row.get("warning") or "gpu_sample_invalid"
        raise GpuMonitorError(f"GPU monitor fail-closed ({context}): {err}")


class ContinuousGpuMonitor:
    """
    Periodic GPU sampling for the lifetime of one audited task.

    - start(): immediate TASK_START sample (fail-closed if invalid)
    - background thread writes PERIODIC samples every interval_s
    - stop(): stops thread; optional TASK_END sample left to caller
    - consecutive sample failures → GpuMonitorError (fail-closed)
    """

    def __init__(
        self,
        *,
        phase: str,
        task_id: str,
        interval_s: float = DEFAULT_INTERVAL_S,
        max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
        fail_closed: bool = True,
        on_sample: Callable[[dict[str, Any]], None] | None = None,
        on_fail: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.phase = phase
        self.task_id = task_id
        self.interval_s = float(interval_s)
        self.max_consecutive_failures = int(max_consecutive_failures)
        self.fail_closed = bool(fail_closed)
        self.on_sample = on_sample
        self.on_fail = on_fail
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._consecutive_failures = 0
        self._fatal: str | None = None
        self._sample_count = 0
        self._start_row: dict[str, Any] | None = None
        self.started_at: float | None = None

    @property
    def sample_count(self) -> int:
        return self._sample_count

    @property
    def start_row(self) -> dict[str, Any] | None:
        return self._start_row

    def _record_success(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._consecutive_failures = 0
            self._sample_count += 1
        if self.on_sample:
            self.on_sample(row)

    def _record_failure(self, row: dict[str, Any], *, when: str) -> None:
        err = row.get("error") or row.get("warning") or "unknown"
        with self._lock:
            self._consecutive_failures += 1
            n = self._consecutive_failures
            if self.fail_closed and n >= self.max_consecutive_failures:
                self._fatal = f"{when}: {err} (consecutive={n})"
        if self.on_fail:
            self.on_fail({"when": when, "error": err, "sample": row, "consecutive": n})

    def raise_if_failed(self) -> None:
        with self._lock:
            fatal = self._fatal
        if fatal:
            raise GpuMonitorError(f"GPU monitor fail-closed: {fatal}")

    def sample(self, when: str) -> dict[str, Any]:
        row = append_sample(phase=self.phase, task_id=self.task_id, when=when)
        if row.get("ok") and row.get("available") and row.get("gpus"):
            self._record_success(row)
        else:
            self._record_failure(row, when=when)
        return row

    def start(self) -> dict[str, Any]:
        if self._thread and self._thread.is_alive():
            raise GpuMonitorError("GPU monitor already running")
        self.started_at = time.time()
        row = self.sample("TASK_START")
        self._start_row = row
        if self.fail_closed:
            try:
                assert_sample_ok(row, context="TASK_START")
            except GpuMonitorError:
                # Already counted as failure; promote immediately
                with self._lock:
                    self._fatal = row.get("error") or "TASK_START_invalid"
                raise
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name=f"gpu-mon-{self.task_id}",
            daemon=True,
        )
        self._thread.start()
        return row

    def _loop(self) -> None:
        # Wait full interval before first PERIODIC sample (START already taken).
        while not self._stop.wait(self.interval_s):
            try:
                self.sample("PERIODIC")
            except Exception as exc:  # noqa: BLE001 — never kill process from thread
                with self._lock:
                    self._consecutive_failures += 1
                    self._fatal = f"PERIODIC_exception: {type(exc).__name__}: {exc}"
            if self._fatal and self.fail_closed:
                break

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=max(2.0, self.interval_s + 1.0))
        self.raise_if_failed()
        return {
            "ok": True,
            "sample_count": self._sample_count,
            "interval_s": self.interval_s,
            "elapsed_s": (time.time() - self.started_at) if self.started_at else None,
        }

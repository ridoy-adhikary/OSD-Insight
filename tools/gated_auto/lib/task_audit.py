"""Append-only TASK_START / TASK_END audit helpers for research tasks."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from typing import Any, Callable

from .audit import audit, read_audit_events
from .gpu_monitor import (
    DEFAULT_INTERVAL_S,
    DEFAULT_MAX_CONSECUTIVE_FAILURES,
    ContinuousGpuMonitor,
    GpuMonitorError,
)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _audit_gpu_sample(row: dict[str, Any], *, phase: str, task_id: str, when: str) -> None:
    audit("GPU_MONITOR_SAMPLE", phase=phase, task_id=task_id, when=when, sample=row)


def _audit_gpu_fail(*, phase: str, task_id: str, when: str, error: str, consecutive: int | None = None) -> None:
    payload: dict[str, Any] = {
        "phase": phase,
        "task_id": task_id,
        "when": when,
        "error": error,
    }
    if consecutive is not None:
        payload["consecutive"] = consecutive
    audit("GPU_MONITOR_FAIL", **payload)


def task_start(
    *,
    phase: str,
    task_id: str,
    grant_instance_id: str | None,
    artifact_refs: list[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> str:
    started = _now()
    audit(
        "TASK_START",
        phase=phase,
        task_id=task_id,
        grant_instance_id=grant_instance_id,
        started_at=started,
        artifact_refs=list(artifact_refs or []),
        meta=meta or {},
    )
    return started


def task_end(
    *,
    phase: str,
    task_id: str,
    grant_instance_id: str | None,
    exit_status: str,
    started_at: str | None = None,
    artifact_refs: list[str] | None = None,
    error: str | None = None,
    meta: dict[str, Any] | None = None,
) -> str:
    ended = _now()
    payload: dict[str, Any] = {
        "phase": phase,
        "task_id": task_id,
        "grant_instance_id": grant_instance_id,
        "exit_status": exit_status,
        "ended_at": ended,
        "artifact_refs": list(artifact_refs or []),
        "meta": meta or {},
    }
    if started_at:
        payload["started_at"] = started_at
    if error:
        payload["error"] = error
    audit("TASK_END", **payload)
    return ended


def has_task_end(task_id: str) -> bool:
    for e in read_audit_events("TASK_END"):
        if e.get("task_id") == task_id:
            return True
    return False


def close_interrupted_task(
    *,
    phase: str,
    task_id: str,
    grant_instance_id: str | None,
    reason: str = "INTERRUPTED_RECOVERED",
) -> None:
    if has_task_end(task_id):
        return
    task_end(
        phase=phase,
        task_id=task_id,
        grant_instance_id=grant_instance_id,
        exit_status=reason,
        error=reason,
    )


def _run_with_monitor_watch(
    fn: Callable[[], Any],
    mon: ContinuousGpuMonitor,
    *,
    poll_s: float = 0.5,
) -> Any:
    """Run fn in a worker thread while the main thread watches the GPU monitor."""
    box: dict[str, Any] = {}

    def worker() -> None:
        try:
            box["result"] = fn()
        except BaseException as exc:  # noqa: BLE001
            box["exc"] = exc

    t = threading.Thread(target=worker, name=f"task-fn-{mon.task_id}", daemon=False)
    t.start()
    while t.is_alive():
        t.join(timeout=poll_s)
        mon.raise_if_failed()
    if "exc" in box:
        raise box["exc"]
    return box.get("result")


def run_audited_task(
    *,
    phase: str,
    grant_instance_id: str | None,
    fn: Callable[[], Any],
    task_id: str | None = None,
    artifact_refs: list[str] | None = None,
    meta: dict[str, Any] | None = None,
    gpu_monitor: bool = True,
    gpu_interval_s: float = DEFAULT_INTERVAL_S,
    gpu_max_consecutive_failures: int = DEFAULT_MAX_CONSECUTIVE_FAILURES,
    gpu_fail_closed: bool = True,
) -> dict[str, Any]:
    """
    Execute a research task callable with TASK_START/TASK_END bracketing.

    When gpu_monitor=True (default):
      - continuous PERIODIC samples while the task runs
      - TASK_START / TASK_END bracket samples
      - fail-closed if monitoring cannot see GPUs (no silent CPU fallback)
    """
    tid = task_id or f"{phase}-{uuid.uuid4()}"
    meta_in = dict(meta or {})
    mon: ContinuousGpuMonitor | None = None
    gpu_start: dict[str, Any] | None = None
    gpu_stats: dict[str, Any] | None = None

    if gpu_monitor:
        def _on_sample(row: dict[str, Any]) -> None:
            _audit_gpu_sample(row, phase=phase, task_id=tid, when=str(row.get("when") or "PERIODIC"))

        def _on_fail(info: dict[str, Any]) -> None:
            _audit_gpu_fail(
                phase=phase,
                task_id=tid,
                when=str(info.get("when") or "UNKNOWN"),
                error=str(info.get("error") or "unknown"),
                consecutive=info.get("consecutive"),
            )

        mon = ContinuousGpuMonitor(
            phase=phase,
            task_id=tid,
            interval_s=gpu_interval_s,
            max_consecutive_failures=gpu_max_consecutive_failures,
            fail_closed=gpu_fail_closed,
            on_sample=_on_sample,
            on_fail=_on_fail,
        )
        try:
            start_row = mon.start()
            gpu_start = {"ok": True, "sample": start_row}
            meta_in["gpu_monitor_start_ok"] = True
            meta_in["gpu_monitor_interval_s"] = gpu_interval_s
        except GpuMonitorError as exc:
            gpu_start = {"ok": False, "error": str(exc)}
            meta_in["gpu_monitor_start_ok"] = False
            started = task_start(
                phase=phase,
                task_id=tid,
                grant_instance_id=grant_instance_id,
                artifact_refs=artifact_refs,
                meta=meta_in,
            )
            task_end(
                phase=phase,
                task_id=tid,
                grant_instance_id=grant_instance_id,
                exit_status="FAILED",
                started_at=started,
                artifact_refs=artifact_refs,
                error=str(exc),
                meta={"gpu_monitor_start": gpu_start},
            )
            raise

    started = task_start(
        phase=phase,
        task_id=tid,
        grant_instance_id=grant_instance_id,
        artifact_refs=artifact_refs,
        meta=meta_in,
    )
    try:
        if mon is not None:
            result = _run_with_monitor_watch(fn, mon)
        else:
            result = fn()
    except BaseException as exc:  # noqa: BLE001 — record then re-raise
        status = "INTERRUPTED" if isinstance(exc, KeyboardInterrupt) else "FAILED"
        if isinstance(exc, GpuMonitorError):
            status = "FAILED"
        end_meta: dict[str, Any] = {"traceback": traceback.format_exc()[-2000:]}
        if mon is not None:
            try:
                end_row = mon.sample("TASK_END_FAIL")
                end_meta["gpu_monitor_end"] = {"ok": bool(end_row.get("ok")), "sample": end_row}
            except Exception as gexc:  # noqa: BLE001
                end_meta["gpu_monitor_end"] = {"ok": False, "error": str(gexc)}
            try:
                mon.stop()
            except GpuMonitorError:
                pass
            except Exception:  # noqa: BLE001
                pass
        task_end(
            phase=phase,
            task_id=tid,
            grant_instance_id=grant_instance_id,
            exit_status=status,
            started_at=started,
            artifact_refs=artifact_refs,
            error=f"{type(exc).__name__}: {exc}",
            meta=end_meta,
        )
        raise

    refs = list(artifact_refs or [])
    if isinstance(result, dict) and result.get("artifact_refs"):
        refs = list(result["artifact_refs"])
    end_meta_ok: dict[str, Any] = {
        "result_keys": sorted(result.keys()) if isinstance(result, dict) else [],
    }
    gpu_end: dict[str, Any] | None = None
    if mon is not None:
        try:
            end_row = mon.sample("TASK_END")
            gpu_end = {"ok": bool(end_row.get("ok")), "sample": end_row}
            if gpu_fail_closed:
                from .gpu_monitor import assert_sample_ok

                assert_sample_ok(end_row, context="TASK_END")
        except GpuMonitorError as exc:
            end_meta_ok["gpu_monitor_end"] = {"ok": False, "error": str(exc)}
            try:
                mon.stop()
            except Exception:  # noqa: BLE001
                pass
            task_end(
                phase=phase,
                task_id=tid,
                grant_instance_id=grant_instance_id,
                exit_status="FAILED",
                started_at=started,
                artifact_refs=refs,
                error=str(exc),
                meta=end_meta_ok,
            )
            raise
        try:
            gpu_stats = mon.stop()
        except GpuMonitorError as exc:
            end_meta_ok["gpu_monitor_stats"] = {"ok": False, "error": str(exc)}
            task_end(
                phase=phase,
                task_id=tid,
                grant_instance_id=grant_instance_id,
                exit_status="FAILED",
                started_at=started,
                artifact_refs=refs,
                error=str(exc),
                meta=end_meta_ok,
            )
            raise
        end_meta_ok["gpu_monitor_end"] = gpu_end
        end_meta_ok["gpu_monitor_start"] = gpu_start
        end_meta_ok["gpu_monitor_stats"] = gpu_stats

    task_end(
        phase=phase,
        task_id=tid,
        grant_instance_id=grant_instance_id,
        exit_status="SUCCESS",
        started_at=started,
        artifact_refs=refs,
        meta=end_meta_ok,
    )
    return {
        "task_id": tid,
        "exit_status": "SUCCESS",
        "result": result,
        "gpu_monitor_start": gpu_start,
        "gpu_monitor_end": gpu_end,
        "gpu_monitor_stats": gpu_stats,
    }

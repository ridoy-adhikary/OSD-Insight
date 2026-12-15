#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Infra validation only: continuous GPU sampling + overnight heartbeat.

Does NOT grant auth, start P4+, create FREEZE, or touch final-test/LVIS data.
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gated_auto.lib.paths import LOGS_DIR, REPORTS_DIR  # noqa: E402
from gated_auto.lib.task_audit import run_audited_task  # noqa: E402


def main() -> int:
    task_id = f"INFRA-GPU-SIM-{uuid.uuid4().hex[:8]}"
    interval = 5.0
    duration = 22.0
    marker = time.strftime("%Y-%m-%dT%H:%M:%S")

    def workload():
        time.sleep(duration)
        return {"ok": True, "simulated": True, "duration_s": duration}

    out = run_audited_task(
        phase="INFRA",
        grant_instance_id=None,
        fn=workload,
        task_id=task_id,
        gpu_monitor=True,
        gpu_interval_s=interval,
        gpu_fail_closed=True,
        meta={"infra_validation": True, "marker": marker},
    )

    path = LOGS_DIR / "gpu_monitor.jsonl"
    rows = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("task_id") == task_id:
                rows.append(obj)

    whens = [r.get("when") for r in rows]
    periodic = [r for r in rows if r.get("when") == "PERIODIC"]
    report = {
        "task_id": task_id,
        "exit_status": out.get("exit_status"),
        "sample_count_task": len(rows),
        "periodic_count": len(periodic),
        "whens": whens,
        "gpu_monitor_stats": out.get("gpu_monitor_stats"),
        "first_periodic": periodic[0] if periodic else None,
        "require": {
            "has_start": "TASK_START" in whens,
            "has_end": "TASK_END" in whens,
            "has_periodic": len(periodic) >= 1,
            "all_ok": all(r.get("ok") for r in rows),
            "has_temp": all(
                (g.get("temperature_c") is not None)
                for r in rows
                for g in (r.get("gpus") or [])
            ),
        },
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "INFRA_GPU_CONTINUOUS_VALIDATION.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    ok = (
        report["require"]["has_start"]
        and report["require"]["has_end"]
        and report["require"]["has_periodic"]
        and report["require"]["all_ok"]
        and out.get("exit_status") == "SUCCESS"
    )
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())

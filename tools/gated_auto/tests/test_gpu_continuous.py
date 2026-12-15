#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Continuous GPU monitor + fail-closed behavior."""
from __future__ import annotations

import sys
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gated_auto.lib.gpu_monitor import ContinuousGpuMonitor, GpuMonitorError  # noqa: E402
from gated_auto.lib.task_audit import run_audited_task  # noqa: E402


def _ok_sample(**extra):
    row = {
        "ts": "t",
        "ok": True,
        "available": True,
        "gpus": [
            {
                "index": "0",
                "name": "Fake",
                "util": "10",
                "utilization_gpu": 10.0,
                "mem_used": "100",
                "memory_used_mb": 100.0,
                "mem_total": "16000",
                "memory_total_mb": 16000.0,
                "temperature_c": 40.0,
            }
        ],
        "gpu_count": 1,
    }
    row.update(extra)
    return row


class TestContinuousGpuMonitor(unittest.TestCase):
    def test_periodic_samples_during_task(self):
        samples = []

        def fake_append(**meta):
            row = _ok_sample(**meta)
            samples.append(row)
            return row

        with mock.patch("gated_auto.lib.gpu_monitor.append_sample", side_effect=fake_append):
            out = run_audited_task(
                phase="P4",
                grant_instance_id="gid-gpu-cont",
                fn=lambda: time.sleep(0.35) or {"ok": True},
                task_id="P4-gpu-cont-unit",
                gpu_monitor=True,
                gpu_interval_s=0.1,
                gpu_fail_closed=True,
            )
        self.assertEqual(out["exit_status"], "SUCCESS")
        whens = [s.get("when") for s in samples]
        self.assertIn("TASK_START", whens)
        self.assertIn("TASK_END", whens)
        self.assertTrue(any(w == "PERIODIC" for w in whens), msg=whens)
        self.assertGreaterEqual(out["gpu_monitor_stats"]["sample_count"], 2)

    def test_fail_closed_on_start(self):
        def bad_append(**meta):
            return {
                "ts": "t",
                "ok": False,
                "available": False,
                "gpus": [],
                "error": "nvidia-smi_missing",
                **meta,
            }

        with mock.patch("gated_auto.lib.gpu_monitor.append_sample", side_effect=bad_append):
            with self.assertRaises(GpuMonitorError):
                run_audited_task(
                    phase="P4",
                    grant_instance_id="gid-gpu-fail",
                    fn=lambda: {"ok": True},
                    task_id="P4-gpu-fail-unit",
                    gpu_monitor=True,
                    gpu_fail_closed=True,
                )

    def test_consecutive_periodic_failures_abort(self):
        n = {"i": 0}

        def flaky(**meta):
            n["i"] += 1
            when = meta.get("when")
            if when == "TASK_START":
                return _ok_sample(**meta)
            # PERIODIC / END fail
            return {
                "ts": "t",
                "ok": False,
                "available": False,
                "gpus": [],
                "error": "boom",
                **meta,
            }

        with mock.patch("gated_auto.lib.gpu_monitor.append_sample", side_effect=flaky):
            with self.assertRaises(GpuMonitorError):
                run_audited_task(
                    phase="P4",
                    grant_instance_id="gid-gpu-consec",
                    fn=lambda: time.sleep(0.45) or {"ok": True},
                    task_id="P4-gpu-consec-unit",
                    gpu_monitor=True,
                    gpu_interval_s=0.1,
                    gpu_max_consecutive_failures=2,
                    gpu_fail_closed=True,
                )

    def test_monitor_stop_start_lifecycle(self):
        with mock.patch(
            "gated_auto.lib.gpu_monitor.append_sample",
            side_effect=lambda **m: _ok_sample(**m),
        ):
            mon = ContinuousGpuMonitor(
                phase="P4",
                task_id="life",
                interval_s=0.05,
                fail_closed=True,
            )
            mon.start()
            time.sleep(0.18)
            stats = mon.stop()
        self.assertGreaterEqual(stats["sample_count"], 2)


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))

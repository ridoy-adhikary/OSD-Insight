#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Unit/integration tests for P4–P7 runners + dispatch (no experiments / no FREEZE write)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))

from implementation.common.device import CudaRequiredError, resolve_device  # noqa: E402
from implementation.p4.runner import FREEZE_PATH, P4Runner  # noqa: E402
from implementation.p5.runner import P5Runner  # noqa: E402
from implementation.p6.runner import P6Runner  # noqa: E402
from implementation.p7.runner import P7Runner, assert_lvis_access_blocked  # noqa: E402
from gated_auto.tasks import stubs  # noqa: E402


class TestDeviceGuards(unittest.TestCase):
    def test_require_gpu_rejects_cpu_spec(self):
        with self.assertRaises(CudaRequiredError):
            resolve_device("cpu", require_gpu=True)

    def test_require_gpu_no_silent_fallback_when_cuda_false(self):
        with mock.patch("implementation.common.device.torch.cuda.is_available", return_value=False):
            with self.assertRaises(CudaRequiredError):
                resolve_device("cuda:0", require_gpu=True)


class TestP4Runner(unittest.TestCase):
    def test_plan_only(self):
        out = P4Runner().run(mode="plan_only")
        self.assertEqual(out["status"], "PLAN_ONLY_OK")
        self.assertFalse(out["freeze_written"])
        self.assertIn("diagnostic_sensitivity_around_stage_b_tau", out["plan"]["tasks"])

    def test_full_blocked_without_token(self):
        with self.assertRaises(PermissionError):
            P4Runner().run(mode="full")

    def test_dry_run_validates_freeze_without_writing(self):
        existed = FREEZE_PATH.exists()
        out = P4Runner().run(mode="dry_run", require_gpu=False)
        self.assertEqual(out["status"], "DRY_RUN_OK")
        self.assertTrue(out["freeze_payload_valid"], msg=out.get("freeze_validate_reason"))
        self.assertFalse(out["freeze_written"])
        self.assertEqual(FREEZE_PATH.exists(), existed)
        self.assertTrue(all(r["may_select_alternative_thr"] is False for r in out["sensitivity"]["rows"]))


class TestP5Runner(unittest.TestCase):
    def test_plan_only_firewall_blocked(self):
        out = P5Runner().run(mode="plan_only")
        self.assertEqual(out["status"], "PLAN_ONLY_OK")
        self.assertTrue(out["final_test_blocked"])
        self.assertFalse(out["final_test_accessed"])

    def test_full_blocked_without_token(self):
        with self.assertRaises(PermissionError):
            P5Runner().run(mode="full", freeze_exists=True, p5_unlocked=True)

    def test_dry_run_synthetic_no_final_test_io(self):
        out = P5Runner().run(mode="dry_run", require_gpu=False)
        self.assertEqual(out["status"], "DRY_RUN_OK")
        self.assertFalse(out["final_test_accessed"])
        self.assertIn("synthetic_metrics", out)


class TestP6Runner(unittest.TestCase):
    def test_plan_only(self):
        out = P6Runner().run(mode="plan_only")
        self.assertEqual(out["status"], "PLAN_ONLY_OK")
        self.assertIn("approx_one_extra_image_pass_claim", out["plan"]["forbid"])

    def test_full_blocked_without_token(self):
        with self.assertRaises(PermissionError):
            P6Runner().run(mode="full")

    def test_dry_run_without_gpu_ok(self):
        out = P6Runner().run(mode="dry_run", require_gpu=False)
        self.assertEqual(out["status"], "DRY_RUN_OK")
        self.assertFalse(out["lvis_accessed"])
        self.assertFalse(out["final_test_accessed"])


class TestP7Runner(unittest.TestCase):
    def test_plan_only_lvis_blocked(self):
        out = P7Runner().run(mode="plan_only")
        self.assertEqual(out["status"], "PLAN_ONLY_OK")
        self.assertTrue(out["lvis_access_blocked"])
        self.assertFalse(out["lvis_accessed"])

    def test_full_blocked_without_token(self):
        with self.assertRaises(PermissionError):
            P7Runner().run(mode="full", allow_lvis=True, lvis_root="/tmp")

    def test_assert_lvis_blocked_by_default(self):
        with self.assertRaises(PermissionError):
            assert_lvis_access_blocked(allow_lvis=False, lvis_root=None)

    def test_dry_run(self):
        out = P7Runner().run(mode="dry_run", require_gpu=False)
        self.assertEqual(out["status"], "DRY_RUN_OK")
        self.assertFalse(out["lvis_accessed"])
        self.assertFalse(out["recalibration"])


class TestStubDispatch(unittest.TestCase):
    def test_unknown_phase_raises(self):
        with self.assertRaises(RuntimeError):
            stubs.run_phase_task("P8")

    def test_p3b_raises(self):
        with self.assertRaises(RuntimeError):
            stubs.run_phase_task("P3b")

    def test_dispatch_maps_exist(self):
        # Ensure callables resolve without executing full
        self.assertTrue(callable(stubs._run_p4))
        self.assertTrue(callable(stubs._run_p5))
        self.assertTrue(callable(stubs._run_p6))
        self.assertTrue(callable(stubs._run_p7))


class TestGpuMonitorLifecycle(unittest.TestCase):
    def test_run_audited_task_records_gpu_samples(self):
        from gated_auto.lib.task_audit import run_audited_task

        def fake_append(**meta):
            return {
                "ts": "t",
                "ok": True,
                "available": True,
                "gpus": [
                    {
                        "index": "0",
                        "util": "1",
                        "mem_used": "2",
                        "mem_total": "3",
                        "temperature_c": 40.0,
                    }
                ],
                "gpu_count": 1,
                **meta,
            }

        with mock.patch("gated_auto.lib.gpu_monitor.append_sample", side_effect=fake_append):
            out = run_audited_task(
                phase="P4",
                grant_instance_id="test-gid",
                fn=lambda: {"ok": True},
                task_id=f"P4-test-gpu-{id(self)}",
                gpu_monitor=True,
                gpu_interval_s=60.0,
            )
        self.assertEqual(out["exit_status"], "SUCCESS")
        self.assertTrue(out["gpu_monitor_start"]["ok"])
        self.assertTrue(out["gpu_monitor_end"]["ok"])

    def test_gpu_monitor_failure_fail_closed_aborts_task(self):
        from gated_auto.lib.gpu_monitor import GpuMonitorError
        from gated_auto.lib.task_audit import run_audited_task

        def bad_append(**meta):
            return {
                "ts": "t",
                "ok": False,
                "available": False,
                "gpus": [],
                "error": "nvidia-smi boom",
                **meta,
            }

        with mock.patch("gated_auto.lib.gpu_monitor.append_sample", side_effect=bad_append):
            with self.assertRaises(GpuMonitorError):
                run_audited_task(
                    phase="P4",
                    grant_instance_id="test-gid",
                    fn=lambda: {"ok": True},
                    task_id=f"P4-test-gpu-fail-{id(self)}",
                    gpu_monitor=True,
                    gpu_fail_closed=True,
                )


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    summary = {
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "ok": result.wasSuccessful(),
    }
    print(json.dumps(summary, indent=2))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

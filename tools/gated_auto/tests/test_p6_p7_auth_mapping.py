#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Regression: R2.2.1 P6=efficiency / P7=LVIS authorization mapping."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gated_auto.lib.auth import grant_phase, load_auth  # noqa: E402
from gated_auto.lib.boundary import prereqs_ok  # noqa: E402
from gated_auto.lib.controller_core import try_enter_phase  # noqa: E402
from gated_auto.lib.phase_guards import (  # noqa: E402
    check_p6_efficiency_auth_flags,
    check_p7_lvis_auth_flags,
)
from gated_auto.lib.state import load_state, save_state  # noqa: E402
from gated_auto.tests.test_controller import reset_controller  # noqa: E402


class TestMappingRegression(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def _ready(self, *, p5="COMPLETE", p6="NOT_STARTED", p7="NOT_STARTED"):
        st = load_state()
        st["phase_status"] = {
            "P2": "COMPLETE",
            "P3a": "COMPLETE",
            "P3b": "NOT_REQUIRED",
            "P4": "COMPLETE",
            "P5": p5,
            "P6": p6,
            "P7": p7,
        }
        save_state(st)
        return st

    def test_unauthorized_p7_before_p5(self):
        st = self._ready(p5="NOT_STARTED", p6="COMPLETE")
        with mock.patch("gated_auto.lib.phase_guards.check_freeze_integrity", return_value=(True, "OK")):
            pok, reason = prereqs_ok("P7", st)
        self.assertFalse(pok)
        self.assertEqual(reason, "P5_INCOMPLETE")

    def test_p6_before_p5_blocked(self):
        st = self._ready(p5="NOT_STARTED")
        pok, reason = prereqs_ok("P6", st)
        self.assertFalse(pok)
        self.assertEqual(reason, "P5_INCOMPLETE")

    def test_wrong_lvis_on_p6_blocked_at_entry(self):
        self._ready(p5="COMPLETE")
        with tempfile.TemporaryDirectory() as td:
            Path(td, "f.bin").write_bytes(b"x")
            grant_phase(
                "P6",
                "I AUTHORIZE PHASE P6 BAD LVIS MAPPING",
                extra={"allow_lvis_dataset_access": True, "lvis_access_root": td},
            )
            out = try_enter_phase("P6", allow_research_tasks=False)
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "P6_MUST_NOT_ALLOW_LVIS")

    def test_missing_lvis_auth_on_p7_blocked(self):
        self._ready(p5="COMPLETE", p6="COMPLETE")
        with mock.patch("gated_auto.lib.phase_guards.check_freeze_integrity", return_value=(True, "OK")):
            grant_phase("P7", "I AUTHORIZE PHASE P7 NO LVIS FLAG", extra={"allow_lvis_dataset_access": False})
            out = try_enter_phase("P7", allow_research_tasks=False)
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "P7_ALLOW_LVIS_FALSE")

    def test_p7_missing_root_blocked(self):
        self._ready(p5="COMPLETE", p6="COMPLETE")
        with mock.patch("gated_auto.lib.phase_guards.check_freeze_integrity", return_value=(True, "OK")):
            grant_phase(
                "P7",
                "I AUTHORIZE PHASE P7 NO ROOT",
                extra={
                    "allow_lvis_dataset_access": True,
                    "lvis_access_root": None,
                    "require_lvis_access_evidence": True,
                    "lvis_network_probe_sufficient": False,
                },
            )
            out = try_enter_phase("P7", allow_research_tasks=False)
        self.assertFalse(out["ok"])
        self.assertEqual(out["outcome"], "BLOCKED_EXTERNAL_ACCESS")
        self.assertEqual(out["reason"], "NO_LVIS_ROOT")

    def test_bootstrap_schema_roles(self):
        # After reset, P6 must not require LVIS true; P7 must carry LVIS schema fields
        p6 = load_auth("P6")
        p7 = load_auth("P7")
        self.assertEqual(p6["status"], "UNAUTHORIZED")
        self.assertIs(p6.get("allow_lvis_dataset_access"), False)
        self.assertIn("allow_lvis_dataset_access", p7)
        self.assertIn("lvis_access_root", p7)
        self.assertTrue(p7.get("require_lvis_access_evidence"))
        ok6, _ = check_p6_efficiency_auth_flags(p6)
        self.assertTrue(ok6)
        ok7, reason7 = check_p7_lvis_auth_flags(p7)
        self.assertFalse(ok7)  # default False until grant
        self.assertEqual(reason7, "P7_ALLOW_LVIS_FALSE")


def main() -> int:
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    print(
        json.dumps(
            {
                "tests_run": result.testsRun,
                "failures": len(result.failures),
                "errors": len(result.errors),
                "ok": result.wasSuccessful(),
            },
            indent=2,
        )
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

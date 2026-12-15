#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Controller phase completion + scaffold rejection (no overnight research)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gated_auto.lib.controller_core import (  # noqa: E402
    _assert_research_result_ok,
    complete_phase_after_research,
    run_phase_research,
)
from gated_auto.lib.state import load_state, save_state  # noqa: E402


class TestScaffoldRejection(unittest.TestCase):
    def test_rejects_scaffold_status(self):
        with self.assertRaises(RuntimeError):
            _assert_research_result_ok("P5", {"status": "FULL_SCAFFOLD_OK_NO_FINAL_TEST_IO"})
        _assert_research_result_ok("P4", {"status": "FULL_OK"})


class TestCompletePhase(unittest.TestCase):
    def test_complete_clears_active(self):
        st = load_state()
        snap = json.loads(json.dumps(st))
        try:
            st["active_phase"] = "P4"
            st["active_task_id"] = "t1"
            st["grant_instance_id"] = "gid"
            st["phase_status"]["P4"] = "IN_PROGRESS"
            save_state(st)
            with mock.patch("gated_auto.lib.controller_core.authlib.close_phase_grant", return_value={}):
                complete_phase_after_research("P4")
            st2 = load_state()
            self.assertIsNone(st2["active_phase"])
            self.assertIsNone(st2["active_task_id"])
            self.assertEqual(st2["phase_status"]["P4"], "COMPLETE")
            self.assertEqual(st2["mode"], "PAUSED_BOUNDARY")
        finally:
            # restore production paused state
            snap["phase_status"]["P4"] = "NOT_STARTED"
            snap["mode"] = "PAUSED_BLOCKED"
            snap["active_phase"] = None
            snap["active_task_id"] = None
            snap["grant_instance_id"] = None
            save_state(snap)


class TestRunPhaseResearchRejectsScaffold(unittest.TestCase):
    def test_scaffold_does_not_complete(self):
        st = load_state()
        snap = json.loads(json.dumps(st))
        try:
            st["active_phase"] = "P6"
            save_state(st)
            with mock.patch(
                "gated_auto.tasks.stubs.run_phase_task",
                return_value={"status": "FULL_SCAFFOLD_OK_NO_WORKLOAD"},
            ):
                with mock.patch("gated_auto.lib.controller_core.run_audited_task") as rat:
                    def _side(**kwargs):
                        # emulate audited wrapper calling fn
                        return {
                            "task_id": "x",
                            "exit_status": "FAILED",
                            "result": kwargs["fn"](),
                        }

                    rat.side_effect = _side
                    # Actually run_phase_research calls fn inside run_audited_task;
                    # simpler: patch run_audited_task to invoke fn
                    def invoke(**kwargs):
                        try:
                            res = kwargs["fn"]()
                            return {"task_id": "x", "exit_status": "SUCCESS", "result": res}
                        except Exception:
                            raise

                    rat.side_effect = invoke
                    out = run_phase_research("P6", grant_instance_id="g")
            self.assertFalse(out["ok"])
            self.assertEqual(out["outcome"], "STOPPED_ERROR")
            st2 = load_state()
            self.assertNotEqual(st2.get("phase_status", {}).get("P6"), "COMPLETE")
        finally:
            snap["mode"] = "PAUSED_BLOCKED"
            snap["active_phase"] = None
            snap["active_task_id"] = None
            snap["phase_status"]["P6"] = "NOT_STARTED"
            save_state(snap)


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))

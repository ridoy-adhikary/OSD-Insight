#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Overnight loop helpers — no grants, no research execution."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from gated_auto.lib.overnight import overnight_tick  # noqa: E402
from gated_auto.lib.runtime import (  # noqa: E402
    in_session_reserve,
    session_elapsed_hours,
    session_wall_exceeded,
)
from gated_auto.lib.state import load_state, save_state  # noqa: E402


class TestSessionLimits(unittest.TestCase):
    def test_reserve_and_max(self):
        st = {
            "session_started_at": "2026-11-01T00:00:00",
        }
        # 70h later → in reserve (72-4=68)
        now = __import__("datetime").datetime(2026, 11, 3, 22, 0, 0).timestamp()  # 70h
        self.assertTrue(in_session_reserve(st, now=now))
        self.assertFalse(session_wall_exceeded(st, now=now))
        now72 = __import__("datetime").datetime(2026, 11, 4, 0, 0, 0).timestamp()
        self.assertTrue(session_wall_exceeded(st, now=now72))
        self.assertGreaterEqual(session_elapsed_hours(st, now=now72), 72.0)


class TestOvernightTickBlocked(unittest.TestCase):
    def test_tick_stays_paused_without_auth(self):
        # Do not bootstrap/wipe — operate on current controller state expectations via mocks.
        st = load_state()
        # Snapshot and restore heartbeat/mode fields we touch
        snap = json.loads(json.dumps(st))
        try:
            with mock.patch("gated_auto.lib.overnight.preflight_or_stop", return_value=(True, "OK")):
                with mock.patch(
                    "gated_auto.lib.overnight.evaluate_and_transition",
                    return_value={
                        "pass": False,
                        "outcome": "PAUSED_BLOCKED_MISSING_AUTH",
                        "reason": "UNAUTHORIZED",
                        "next": "P4",
                    },
                ) as et:
                    out = overnight_tick(allow_research_tasks=False)
            self.assertTrue(out["ok"])
            self.assertEqual(out["outcome"], "PAUSED_BLOCKED_MISSING_AUTH")
            et.assert_called_once()
            self.assertFalse(et.call_args.kwargs.get("allow_research_tasks"))
            st2 = load_state()
            self.assertEqual(st2["mode"], "PAUSED_BLOCKED")
        finally:
            # restore original state file contents
            save_state(snap)


class TestRecoverPreservesPaused(unittest.TestCase):
    def test_recover_paused_blocked(self):
        from gated_auto.lib.controller_core import recover

        st = load_state()
        snap = json.loads(json.dumps(st))
        try:
            st["mode"] = "PAUSED_BLOCKED"
            st["active_phase"] = None
            st["active_task_id"] = None
            st["stop_reason"] = "test_paused"
            save_state(st)
            with mock.patch(
                "gated_auto.lib.controller_core.preflight_or_stop",
                return_value=(True, "OK"),
            ):
                out = recover()
            self.assertEqual(out["outcome"], "PAUSED_BLOCKED")
            self.assertEqual(load_state()["mode"], "PAUSED_BLOCKED")
        finally:
            save_state(snap)


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))

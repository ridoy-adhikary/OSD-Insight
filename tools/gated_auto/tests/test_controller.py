#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Controller unit/integration tests. Temporary grants are always cleared to UNAUTHORIZED."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]  # research_tier_b
sys.path.insert(0, str(ROOT))

from gated_auto.lib.atomic_io import atomic_write_json  # noqa: E402
from gated_auto.lib.audit import read_audit_events  # noqa: E402
from gated_auto.lib.auth import (  # noqa: E402
    auth_path,
    consume_at_entry,
    grant_phase,
    load_auth,
    validate_authorized_for_entry,
)
from gated_auto.lib.bootstrap import bootstrap_unauthorized  # noqa: E402
from gated_auto.lib.boundary import evaluate_boundary, next_phase, prereqs_ok  # noqa: E402
from gated_auto.lib.controller_core import (  # noqa: E402
    ensure_idle_unauthorized_state,
    evaluate_and_transition,
    guarded_write,
    handle_p3b_gates,
    recover,
    try_enter_phase,
)
from gated_auto.lib.freeze import (  # noqa: E402
    freeze_payload_digest,
    make_valid_freeze_fixture,
    validate_freeze,
    validate_freeze_structure,
)
from gated_auto.lib.paths import PHASES, SPECIAL_GRANTS  # noqa: E402
from gated_auto.lib.phase_guards import (  # noqa: E402
    check_p5_auth_flags,
    check_p6_efficiency_auth_flags,
    check_p7_lvis_auth_flags,
)
from gated_auto.lib.runtime import RESEARCH_BUDGET_H, can_start_phase, reserve_only_allowed  # noqa: E402
from gated_auto.lib.state import load_state, save_state  # noqa: E402
from gated_auto.lib.task_audit import run_audited_task  # noqa: E402
from gated_auto.lib.tier_a import (  # noqa: E402
    assert_writable_allowed,
    load_protected_paths,
    verify_hashes,
)


def reset_controller() -> None:
    bootstrap_unauthorized()
    ensure_idle_unauthorized_state()


def _write_sealed_freeze(tdir: Path, **overrides):
    obj = make_valid_freeze_fixture(**overrides)
    fpath = tdir / "FREEZE.json"
    dpath = tdir / "FREEZE.sha256"
    fpath.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    dpath.write_text(freeze_payload_digest(obj) + "\n", encoding="utf-8")
    return obj, fpath, dpath


class TestTierA(unittest.TestCase):
    def test_hashes_87(self):
        ok, n, bad = verify_hashes()
        self.assertEqual(n, 87)
        self.assertEqual(ok, 87, msg=str(bad[:3]))

    def test_controller_path_block(self):
        rows = load_protected_paths()
        self.assertEqual(len(rows), 87)
        target = rows[0][0]
        with self.assertRaises(PermissionError):
            assert_writable_allowed(target)
        with self.assertRaises(PermissionError):
            guarded_write(target, b"should-not-write")


class TestAuthLifecycle(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def test_default_unauthorized(self):
        for p in PHASES + SPECIAL_GRANTS:
            self.assertEqual(load_auth(p)["status"], "UNAUTHORIZED")

    def test_simulated_grant_validate_and_consume(self):
        grant_phase("P2", "I AUTHORIZE PHASE P2 FOR CONTROLLER TEST ONLY")
        ok, reason, rec = validate_authorized_for_entry("P2")
        self.assertTrue(ok, reason)
        self.assertEqual(rec["status"], "AUTHORIZED")
        active = consume_at_entry("P2")
        self.assertEqual(active["status"], "ACTIVE")
        with self.assertRaises(RuntimeError):
            consume_at_entry("P2")

    def test_auth_failure_no_grant_audit(self):
        rec = load_auth("P2")
        rec["status"] = "AUTHORIZED"
        rec["grant_instance_id"] = "fake-gid-no-audit"
        rec["auth_token_sha256"] = "0" * 64
        atomic_write_json(auth_path("P2"), rec)
        ok, reason, _ = validate_authorized_for_entry("P2")
        self.assertFalse(ok)
        self.assertEqual(reason, "NO_GRANT_AUDIT")

    def test_auth_failure_digest_mismatch(self):
        grant_phase("P2", "I AUTHORIZE PHASE P2 DIGEST TEST")
        rec = load_auth("P2")
        rec["scope_notes"] = "tampered-after-grant"
        atomic_write_json(auth_path("P2"), rec)
        ok, reason, _ = validate_authorized_for_entry("P2")
        self.assertFalse(ok)
        self.assertEqual(reason, "GRANT_DIGEST_MISMATCH")


class TestBoundaryBlocked(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def test_blocked_missing_auth_for_p2(self):
        st = load_state()
        self.assertTrue(st["p1_complete"])
        decision = evaluate_boundary(st)
        self.assertFalse(decision["pass"])
        self.assertEqual(decision["outcome"], "PAUSED_BLOCKED_MISSING_AUTH")
        self.assertEqual(decision["next"], "P2")

    def test_blocked_p6_without_p5(self):
        st = load_state()
        st["phase_status"] = {
            "P2": "COMPLETE",
            "P3a": "COMPLETE",
            "P3b": "NOT_REQUIRED",
            "P4": "COMPLETE",
            "P5": "NOT_STARTED",
            "P6": "NOT_STARTED",
            "P7": "NOT_STARTED",
        }
        pok, reason = prereqs_ok("P6", st)
        self.assertFalse(pok)
        self.assertEqual(reason, "P5_INCOMPLETE")

    def test_no_auto_grant_on_transition(self):
        out = evaluate_and_transition(allow_research_tasks=False)
        self.assertFalse(out.get("pass", True) and out.get("ok", False))
        for p in PHASES:
            self.assertEqual(load_auth(p)["status"], "UNAUTHORIZED")


class TestP3bConditional(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def test_gates_fail_supersedes_unused_grant(self):
        grant_phase("P3b", "I AUTHORIZE PHASE P3b CONDITIONAL TEST")
        self.assertEqual(load_auth("P3b")["status"], "AUTHORIZED")
        out = handle_p3b_gates({"G1": True, "G2": True, "G3": False, "G4": True})
        self.assertEqual(out["outcome"], "P3B_NOT_REQUIRED")
        self.assertEqual(load_auth("P3b")["status"], "SUPERSEDED_NOT_REQUIRED")
        st = load_state()
        self.assertEqual(st["phase_status"]["P3b"], "NOT_REQUIRED")
        st["phase_status"]["P2"] = "COMPLETE"
        st["phase_status"]["P3a"] = "COMPLETE"
        self.assertEqual(next_phase(st), "P4")

    def test_gates_pass_requires_p3b(self):
        out = handle_p3b_gates({"G1": True, "G2": True, "G3": True, "G4": True})
        self.assertEqual(out["outcome"], "P3B_REQUIRED")
        self.assertEqual(load_auth("P3b")["status"], "UNAUTHORIZED")


class TestCrashRecovery(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def test_recover_active_same_grant(self):
        grant_phase("P2", "I AUTHORIZE PHASE P2 RECOVERY TEST")
        entered = try_enter_phase("P2", allow_research_tasks=False)
        self.assertTrue(entered["ok"])
        st = load_state()
        self.assertEqual(st["active_phase"], "P2")
        self.assertEqual(load_auth("P2")["status"], "ACTIVE")
        out = recover()
        self.assertTrue(out["ok"])
        self.assertEqual(out["outcome"], "RECOVERED_ACTIVE")
        self.assertEqual(out["phase"], "P2")

    def test_recover_uncertain_on_mismatch(self):
        grant_phase("P2", "I AUTHORIZE PHASE P2 UNCERTAIN TEST")
        try_enter_phase("P2", allow_research_tasks=False)
        st = load_state()
        st["grant_instance_id"] = "other-gid"
        save_state(st)
        out = recover()
        self.assertFalse(out["ok"])
        self.assertEqual(out["outcome"], "STOPPED_UNCERTAIN_RECOVERY")

    def test_recover_closes_interrupted_task(self):
        grant_phase("P2", "I AUTHORIZE PHASE P2 INTERRUPT TASK TEST")
        try_enter_phase("P2", allow_research_tasks=False)
        st = load_state()
        st["active_task_id"] = "P2-orphan-task"
        save_state(st)
        out = recover()
        self.assertTrue(out["ok"])
        ends = [e for e in read_audit_events("TASK_END") if e.get("task_id") == "P2-orphan-task"]
        self.assertTrue(ends)
        self.assertEqual(ends[-1]["exit_status"], "INTERRUPTED_RECOVERED")
        self.assertIsNone(load_state().get("active_task_id"))


class TestRuntimeLimits(unittest.TestCase):
    def test_reserve_policy(self):
        self.assertEqual(RESEARCH_BUDGET_H, 68)
        self.assertTrue(reserve_only_allowed("safe_shutdown"))
        self.assertFalse(reserve_only_allowed("training"))

    def test_exhausted_blocks(self):
        st = {"session_research_seconds": 68 * 3600}
        ok, reason = can_start_phase(st, "P2")
        self.assertFalse(ok)
        self.assertEqual(reason, "SESSION_RESEARCH_BUDGET_EXHAUSTED")


class TestEnterWithoutResearch(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def test_enter_does_not_run_research(self):
        grant_phase("P2", "I AUTHORIZE PHASE P2 NO RESEARCH TEST")
        out = try_enter_phase("P2", allow_research_tasks=False)
        self.assertEqual(out["outcome"], "PHASE_ACTIVE_RESEARCH_DISABLED")
        self.assertEqual(load_state()["phase_status"]["P2"], "IN_PROGRESS")


class TestLvisLocalOnly(unittest.TestCase):
    def test_network_probe_insufficient_missing_root(self):
        from gated_auto.lib.boundary import check_lvis_local_access

        ok, reason = check_lvis_local_access(None)
        self.assertFalse(ok)
        self.assertEqual(reason, "NO_LVIS_ROOT")

    def test_local_readable_ok(self):
        from gated_auto.lib.boundary import check_lvis_local_access

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ann.json"
            p.write_text('{"ok":1}\n', encoding="utf-8")
            ok, reason = check_lvis_local_access(td)
            self.assertTrue(ok, reason)


class TestFreezeAndP5(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def test_freeze_structure_rejects_incomplete(self):
        ok, reason = validate_freeze_structure({"protocol": "R2.2.1"})
        self.assertFalse(ok)
        self.assertTrue(reason.startswith("FREEZE_MISSING_FIELD"))

    def test_freeze_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            obj, fpath, dpath = _write_sealed_freeze(tdir)
            dpath.write_text("0" * 64 + "\n", encoding="utf-8")
            ok, reason, _ = validate_freeze(fpath, dpath)
            self.assertFalse(ok)
            self.assertEqual(reason, "FREEZE_DIGEST_MISMATCH")

    def test_p5_prereq_requires_valid_freeze(self):
        st = load_state()
        st["phase_status"]["P4"] = "COMPLETE"
        save_state(st)
        # No real FREEZE in tree → NO_FREEZE or structure fail
        pok, reason = prereqs_ok("P5", load_state())
        self.assertFalse(pok)
        self.assertIn(reason, {"NO_FREEZE", "FREEZE_DIGEST_FILE_MISSING"})

    def test_p5_prereq_passes_with_sealed_freeze(self):
        with tempfile.TemporaryDirectory() as td:
            tdir = Path(td)
            _, fpath, dpath = _write_sealed_freeze(tdir)
            st = load_state()
            st["phase_status"]["P4"] = "COMPLETE"
            st["final_test_completed"] = False
            with mock.patch("gated_auto.lib.boundary.validate_freeze") as vf:
                vf.return_value = (True, "OK", make_valid_freeze_fixture())
                pok, reason = prereqs_ok("P5", st)
            self.assertTrue(pok, reason)

    def test_p5_blocks_if_final_test_already_completed(self):
        st = load_state()
        st["phase_status"]["P4"] = "COMPLETE"
        st["final_test_completed"] = True
        with mock.patch("gated_auto.lib.boundary.validate_freeze", return_value=(True, "OK", {})):
            pok, reason = prereqs_ok("P5", st)
        self.assertFalse(pok)
        self.assertEqual(reason, "FINAL_TEST_ALREADY_COMPLETED")

    def test_p5_allow_final_test_eval_must_be_true(self):
        rec = load_auth("P5")
        self.assertIs(rec.get("allow_final_test_eval"), False)
        ok, reason = check_p5_auth_flags(rec)
        self.assertFalse(ok)
        self.assertEqual(reason, "P5_ALLOW_FINAL_TEST_EVAL_NOT_TRUE")

        rec["allow_final_test_eval"] = "true"  # malformed non-bool
        ok, reason = check_p5_auth_flags(rec)
        self.assertFalse(ok)
        self.assertEqual(reason, "P5_ALLOW_FINAL_TEST_EVAL_NOT_TRUE")

        del rec["allow_final_test_eval"]
        ok, reason = check_p5_auth_flags(rec)
        self.assertFalse(ok)
        self.assertEqual(reason, "P5_ALLOW_FINAL_TEST_EVAL_MISSING")

    def test_p5_entry_rejects_without_allow_flag(self):
        st = load_state()
        st["phase_status"]["P4"] = "COMPLETE"
        save_state(st)
        with mock.patch("gated_auto.lib.boundary.validate_freeze", return_value=(True, "OK", {})):
            grant_phase(
                "P5",
                "I AUTHORIZE PHASE P5 FLAG TEST",
                extra={
                    "allow_final_test_eval": False,
                    "oneshot_final_test": True,
                    "final_test_data_root": "/tmp/p5_synthetic_fixture_unused",
                },
            )
            out = try_enter_phase("P5", allow_research_tasks=False)
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "P5_ALLOW_FINAL_TEST_EVAL_NOT_TRUE")
        self.assertEqual(load_auth("P5")["status"], "AUTHORIZED")  # not consumed

    def test_p5_entry_rejects_without_final_test_root(self):
        st = load_state()
        st["phase_status"]["P4"] = "COMPLETE"
        save_state(st)
        with mock.patch("gated_auto.lib.boundary.validate_freeze", return_value=(True, "OK", {})):
            grant_phase(
                "P5",
                "I AUTHORIZE PHASE P5 NO ROOT TEST",
                extra={"allow_final_test_eval": True, "oneshot_final_test": True},
            )
            out = try_enter_phase("P5", allow_research_tasks=False)
        self.assertFalse(out["ok"])
        self.assertEqual(out["reason"], "P5_FINAL_TEST_DATA_ROOT_MISSING")
        self.assertEqual(load_auth("P5")["status"], "AUTHORIZED")

    def test_p5_entry_ok_with_flags_research_disabled(self):
        st = load_state()
        st["phase_status"]["P4"] = "COMPLETE"
        save_state(st)
        with mock.patch("gated_auto.lib.boundary.validate_freeze", return_value=(True, "OK", {})):
            grant_phase(
                "P5",
                "I AUTHORIZE PHASE P5 OK TEST",
                extra={
                    "allow_final_test_eval": True,
                    "oneshot_final_test": True,
                    "final_test_data_root": "/tmp/p5_synthetic_fixture_unused",
                },
            )
            out = try_enter_phase("P5", allow_research_tasks=False)
        self.assertTrue(out["ok"], out)
        self.assertEqual(out["outcome"], "PHASE_ACTIVE_RESEARCH_DISABLED")
        self.assertEqual(load_auth("P5")["status"], "ACTIVE")


class TestP6EfficiencyFlags(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def _state_ready_for_p6(self):
        st = load_state()
        st["phase_status"] = {
            "P2": "COMPLETE",
            "P3a": "COMPLETE",
            "P3b": "NOT_REQUIRED",
            "P4": "COMPLETE",
            "P5": "COMPLETE",
            "P6": "NOT_STARTED",
            "P7": "NOT_STARTED",
        }
        save_state(st)

    def test_p6_rejects_lvis_enabled_grant_shape(self):
        ok, reason = check_p6_efficiency_auth_flags({"allow_lvis_dataset_access": True})
        self.assertFalse(ok)
        self.assertEqual(reason, "P6_MUST_NOT_ALLOW_LVIS")

    def test_p6_entry_ok_without_lvis_research_disabled(self):
        self._state_ready_for_p6()
        grant_phase(
            "P6",
            "I AUTHORIZE PHASE P6 EFFICIENCY OK TEST",
            extra={"allow_lvis_dataset_access": False, "allow_p6_without_p5": False},
        )
        out = try_enter_phase("P6", allow_research_tasks=False)
        self.assertTrue(out["ok"], out)
        self.assertEqual(load_auth("P6")["status"], "ACTIVE")

    def test_p6_entry_rejects_mistaken_lvis_grant(self):
        self._state_ready_for_p6()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "x.bin").write_bytes(b"abc")
            grant_phase(
                "P6",
                "I AUTHORIZE PHASE P6 WRONG LVIS GRANT TEST",
                extra={
                    "allow_lvis_dataset_access": True,
                    "lvis_access_root": td,
                    "allow_p6_without_p5": False,
                },
            )
            out = try_enter_phase("P6", allow_research_tasks=False)
            self.assertFalse(out["ok"])
            self.assertEqual(out["reason"], "P6_MUST_NOT_ALLOW_LVIS")
            self.assertEqual(load_auth("P6")["status"], "AUTHORIZED")


class TestP7LvisFlagsAndIntegrity(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def _base_state(self):
        st = load_state()
        st["phase_status"] = {
            "P2": "COMPLETE",
            "P3a": "COMPLETE",
            "P3b": "NOT_REQUIRED",
            "P4": "COMPLETE",
            "P5": "COMPLETE",
            "P6": "COMPLETE",
            "P7": "NOT_STARTED",
        }
        return st

    def test_p7_flag_false_rejected(self):
        ok, reason = check_p7_lvis_auth_flags({"allow_lvis_dataset_access": False})
        self.assertFalse(ok)
        self.assertEqual(reason, "P7_ALLOW_LVIS_FALSE")

    def test_p7_flag_missing_rejected(self):
        ok, reason = check_p7_lvis_auth_flags({})
        self.assertFalse(ok)
        self.assertEqual(reason, "P7_ALLOW_LVIS_MISSING")

    def test_p7_prereq_requires_p5(self):
        st = self._base_state()
        st["phase_status"]["P5"] = "NOT_STARTED"
        with mock.patch("gated_auto.lib.phase_guards.check_freeze_integrity", return_value=(True, "OK")):
            pok, reason = prereqs_ok("P7", st)
        self.assertFalse(pok)
        self.assertEqual(reason, "P5_INCOMPLETE")

    def test_p7_prereq_requires_freeze(self):
        st = self._base_state()
        with mock.patch(
            "gated_auto.lib.phase_guards.check_freeze_integrity",
            return_value=(False, "P7_NO_FREEZE"),
        ):
            pok, reason = prereqs_ok("P7", st)
        self.assertFalse(pok)
        self.assertEqual(reason, "P7_NO_FREEZE")

    def test_p7_prereq_ok_with_freeze(self):
        st = self._base_state()
        with mock.patch("gated_auto.lib.phase_guards.check_freeze_integrity", return_value=(True, "OK")):
            pok, reason = prereqs_ok("P7", st)
        self.assertTrue(pok, reason)

    def test_p7_entry_requires_lvis_flag_and_root(self):
        st = self._base_state()
        save_state(st)
        with mock.patch("gated_auto.lib.phase_guards.check_freeze_integrity", return_value=(True, "OK")):
            # Missing allow_lvis
            grant_phase("P7", "I AUTHORIZE PHASE P7 LVIS FALSE TEST", extra={"allow_lvis_dataset_access": False})
            out = try_enter_phase("P7", allow_research_tasks=False)
            self.assertFalse(out["ok"])
            self.assertEqual(out["outcome"], "BLOCKED_EXTERNAL_ACCESS")
            self.assertEqual(out["reason"], "P7_ALLOW_LVIS_FALSE")
            self.assertEqual(load_auth("P7")["status"], "AUTHORIZED")

    def test_p7_entry_ok_with_lvis_root_research_disabled(self):
        st = self._base_state()
        save_state(st)
        with tempfile.TemporaryDirectory() as td:
            Path(td, "x.bin").write_bytes(b"abc")
            with mock.patch("gated_auto.lib.phase_guards.check_freeze_integrity", return_value=(True, "OK")):
                grant_phase(
                    "P7",
                    "I AUTHORIZE PHASE P7 LVIS OK TEST",
                    extra={
                        "allow_lvis_dataset_access": True,
                        "lvis_access_root": td,
                        "require_lvis_access_evidence": True,
                        "lvis_network_probe_sufficient": False,
                    },
                )
                out = try_enter_phase("P7", allow_research_tasks=False)
            self.assertTrue(out["ok"], out)
            self.assertEqual(load_auth("P7")["status"], "ACTIVE")


class TestTaskAudit(unittest.TestCase):
    def setUp(self):
        reset_controller()

    def tearDown(self):
        reset_controller()

    def test_task_success_emits_start_end(self):
        tid = f"task-success-{uuid.uuid4()}"
        out = run_audited_task(
            phase="P2",
            grant_instance_id="gid-test",
            fn=lambda: {"artifact_refs": ["a.json"]},
            task_id=tid,
        )
        self.assertEqual(out["exit_status"], "SUCCESS")
        starts = [e for e in read_audit_events("TASK_START") if e.get("task_id") == tid]
        ends = [e for e in read_audit_events("TASK_END") if e.get("task_id") == tid]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["exit_status"], "SUCCESS")
        self.assertEqual(ends[0]["grant_instance_id"], "gid-test")
        self.assertIn("started_at", starts[0])
        self.assertIn("ended_at", ends[0])
        self.assertEqual(ends[0]["artifact_refs"], ["a.json"])

    def test_task_failure_emits_failed_end(self):
        tid = f"task-fail-{uuid.uuid4()}"

        def boom():
            raise RuntimeError("simulated-fail")

        with self.assertRaises(RuntimeError):
            run_audited_task(
                phase="P2",
                grant_instance_id="gid-fail",
                fn=boom,
                task_id=tid,
            )
        ends = [e for e in read_audit_events("TASK_END") if e.get("task_id") == tid]
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]["exit_status"], "FAILED")
        self.assertIn("simulated-fail", ends[0].get("error", ""))


def main() -> int:
    reset_controller()
    suite = unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    reset_controller()
    st = load_state()
    assert st["mode"] == "IDLE", st["mode"]
    assert st.get("final_test_completed") is False
    for p in PHASES + SPECIAL_GRANTS:
        assert load_auth(p)["status"] == "UNAUTHORIZED", (p, load_auth(p)["status"])
    print(
        json.dumps(
            {
                "tests_run": result.testsRun,
                "failures": len(result.failures),
                "errors": len(result.errors),
                "ok": result.wasSuccessful(),
                "final_mode": st["mode"],
                "all_unauthorized": True,
            },
            indent=2,
        )
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())

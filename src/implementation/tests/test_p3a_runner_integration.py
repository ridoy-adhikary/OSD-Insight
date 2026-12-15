#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""P3a runner + unk-dev integration tests (no full experiments; no P3a grant)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # research_tier_b
sys.path.insert(0, str(ROOT))

from implementation.eval.firewall import FinalTestBlockedError  # noqa: E402
from implementation.p3a.dev_data import (  # noqa: E402
    assert_dev_pool_safe,
    resolve_val_image,
    unk_dev_class_names,
    unk_dev_image_ids,
)
from implementation.p3a.gates import empty_gate_results, p3b_required  # noqa: E402
from implementation.p3a.runner import P3aRunner  # noqa: E402


class TestDevDataIntegration(unittest.TestCase):
    def test_unk_dev_pool_nonempty_and_safe(self):
        ids = unk_dev_image_ids()
        self.assertGreater(len(ids), 10)
        info = assert_dev_pool_safe(ids)
        self.assertEqual(info["n_unk_dev_images"], len(ids))
        for eid in ("9be86e627afe9f7b", "a52964795b0e2475"):
            self.assertNotIn(eid, ids)
        # Images resolve on disk
        p = resolve_val_image(ids[0])
        self.assertTrue(p.exists())
        self.assertGreater(p.stat().st_size, 0)

    def test_unk_dev_classes_are_five(self):
        names = unk_dev_class_names()
        self.assertEqual(len(names), 5)
        self.assertIn("Sink", names)


class TestP3aRunnerGuards(unittest.TestCase):
    def test_plan_only(self):
        out = P3aRunner().run(mode="plan_only")
        self.assertEqual(out["status"], "PLAN_ONLY_OK")
        self.assertIn("provisional_thr_e1_energy_c2_on_unk_dev", out["plan"]["tasks"])
        self.assertTrue(out["preflight"]["final_test_blocked"])

    def test_full_blocked_without_auth_token(self):
        with self.assertRaises(PermissionError):
            P3aRunner().run(mode="full")

    def test_gates_default_not_pass(self):
        g = empty_gate_results()
        self.assertFalse(p3b_required(g))
        self.assertFalse(p3b_required({"G1": True, "G2": True, "G3": True, "G4": False}))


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

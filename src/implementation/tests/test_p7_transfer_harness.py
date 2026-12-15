#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Synthetic-only P7 transfer harness tests (NOT scientific LVIS evidence)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))

from implementation.p7.mapping_validate import (  # noqa: E402
    MappingValidationError,
    build_resolved_table_from_draft_and_lvis_cats,
    parse_draft_mapping,
    validate_annotations_against_categories,
    validate_draft_file_structure,
    validate_resolved_category_table,
)
from implementation.p7.runner import P7Runner, verify_lvis_root  # noqa: E402
from implementation.p7.transfer_eval import (  # noqa: E402
    TransferEvalError,
    default_transfer_eval,
)


def _valid_categories():
    return [
        {"id": 1, "name": "bottle", "role": "known"},
        {"id": 2, "name": "bicycle", "role": "unknown"},
        {"id": 3, "name": "door", "role": "excluded"},
    ]


def _write_synthetic_root(td: Path, *, mutate: dict | None = None) -> Path:
    cats = _valid_categories()
    images = [{"id": 1, "file_name": "img1.jpg", "width": 100, "height": 100}]
    annotations = [
        {"id": 1, "image_id": 1, "category_id": 2, "bbox": [10, 10, 20, 20]},
        {"id": 2, "image_id": 1, "category_id": 3, "bbox": [50, 50, 10, 10]},  # Door excluded
    ]
    # One high-score known-ish pred that may cause A-OSE depending on thr
    detections = {
        "1": {
            "boxes": [[10, 10, 30, 30]],
            "scores": [0.9],
            "labels": [1],
            "d": [0.9],
            "energy": [-1.0],
            "u_sem_margin": [0.5],
            "r_pc": [1.0],
        }
    }
    blob = {
        "synthetic_fixture": True,
        "software_test_only": True,
        "categories": cats,
        "images": images,
        "annotations": annotations,
        "detections": detections,
    }
    if mutate:
        blob.update(mutate)
    (td / "annotations.json").write_text(json.dumps(blob) + "\n", encoding="utf-8")
    (td / "img1.jpg").write_bytes(b"\xff\xd8\xff\xd9")
    return td


class TestMappingValidators(unittest.TestCase):
    def test_valid_known_unknown_excluded(self):
        meta = validate_resolved_category_table(_valid_categories())
        self.assertTrue(meta["ok"])
        self.assertTrue(meta["door_excluded"])

    def test_duplicate_category_ids(self):
        cats = _valid_categories() + [{"id": 1, "name": "cup", "role": "known"}]
        with self.assertRaises(MappingValidationError) as cm:
            validate_resolved_category_table(cats)
        self.assertIn("duplicate category IDs", str(cm.exception))

    def test_duplicate_category_names(self):
        cats = [
            {"id": 1, "name": "bottle", "role": "known"},
            {"id": 2, "name": "Bottle", "role": "unknown"},
            {"id": 3, "name": "door", "role": "excluded"},
        ]
        with self.assertRaises(MappingValidationError) as cm:
            validate_resolved_category_table(cats)
        self.assertIn("duplicate category names", str(cm.exception))

    def test_missing_required_known(self):
        cats = [
            {"id": 2, "name": "bicycle", "role": "unknown"},
            {"id": 3, "name": "door", "role": "excluded"},
        ]
        with self.assertRaises(MappingValidationError) as cm:
            validate_resolved_category_table(cats)
        self.assertIn("missing required known", str(cm.exception))

    def test_unknown_category_id_in_annotation(self):
        with self.assertRaises(MappingValidationError) as cm:
            validate_annotations_against_categories(
                categories=_valid_categories(),
                images=[{"id": 1, "file_name": "a.jpg"}],
                annotations=[{"id": 1, "image_id": 1, "category_id": 99, "bbox": [0, 0, 1, 1]}],
            )
        self.assertIn("unknown category_id", str(cm.exception))

    def test_conflicting_roles_door_not_excluded(self):
        cats = [
            {"id": 1, "name": "bottle", "role": "known"},
            {"id": 2, "name": "bicycle", "role": "unknown"},
            {"id": 3, "name": "door", "role": "unknown"},
        ]
        with self.assertRaises(MappingValidationError) as cm:
            validate_resolved_category_table(cats)
        self.assertIn("Door must have role=excluded", str(cm.exception))

    def test_invalid_malformed_id(self):
        with self.assertRaises(MappingValidationError):
            validate_resolved_category_table(
                [
                    {"id": "1", "name": "bottle", "role": "known"},
                    {"id": 2, "name": "bicycle", "role": "unknown"},
                    {"id": 3, "name": "door", "role": "excluded"},
                ]
            )

    def test_empty_mapping(self):
        with self.assertRaises(MappingValidationError):
            validate_resolved_category_table([])

    def test_missing_image_reference(self):
        with self.assertRaises(MappingValidationError) as cm:
            validate_annotations_against_categories(
                categories=_valid_categories(),
                images=[{"id": 1, "file_name": "a.jpg"}],
                annotations=[{"id": 1, "image_id": 7, "category_id": 2, "bbox": [0, 0, 1, 1]}],
            )
        self.assertIn("image_id", str(cm.exception))

    def test_draft_door_excluded(self):
        draft = json.loads(
            (PROJECT / "dataset" / "meta" / "phase_c0_lvis_name_mapping_draft.json").read_text(encoding="utf-8")
        )
        meta = validate_draft_file_structure(draft)
        self.assertTrue(meta["door_excluded"])
        rows = parse_draft_mapping(draft)
        door = [r for r in rows if r["oi_display_name"] == "Door"]
        self.assertEqual(door[0]["role"], "excluded")

    def test_build_resolved_conflict(self):
        draft = {
            "mapping": [
                {
                    "oi_display_name": "Bottle",
                    "role": "known",
                    "lvis_synonyms": ["bottle"],
                    "mapped": True,
                },
                {
                    "oi_display_name": "Weird",
                    "role": "unk_final",
                    "lvis_synonyms": ["bottle"],
                    "mapped": True,
                },
                {"oi_display_name": "Door", "role": "unk_final", "lvis_synonyms": [], "mapped": False},
                {
                    "oi_display_name": "Bicycle",
                    "role": "unk_final",
                    "lvis_synonyms": ["bicycle"],
                    "mapped": True,
                },
            ]
        }
        lvis_cats = [
            {"id": 1, "name": "bottle"},
            {"id": 2, "name": "bicycle"},
        ]
        with self.assertRaises(MappingValidationError):
            build_resolved_table_from_draft_and_lvis_cats(draft, lvis_cats)

    def test_optional_stress_excluded_from_runtime_table(self):
        from implementation.p7.mapping_validate import apply_approved_p7_runtime_corrections

        draft = {
            "mapping": [
                {
                    "oi_display_name": "Couch",
                    "role": "known",
                    "lvis_synonyms": ["sofa", "sofa_bed", "loveseat"],
                    "mapped": True,
                },
                {
                    "oi_display_name": "Sofa bed",
                    "role": "optional_stress",
                    "lvis_synonyms": ["sofa_bed", "sofa"],
                    "mapped": True,
                },
                {
                    "oi_display_name": "Bottle",
                    "role": "known",
                    "lvis_synonyms": ["bottle"],
                    "mapped": True,
                },
                {
                    "oi_display_name": "Bicycle",
                    "role": "unk_final",
                    "lvis_synonyms": ["bicycle"],
                    "mapped": True,
                },
                {"oi_display_name": "Door", "role": "unk_final", "lvis_synonyms": [], "mapped": False},
            ]
        }
        lvis_cats = [
            {"id": 982, "name": "sofa"},
            {"id": 301, "name": "sofa_bed"},
            {"id": 656, "name": "loveseat"},
            {"id": 1, "name": "bottle"},
            {"id": 2, "name": "bicycle"},
        ]
        # Without Couch synonym correction, sofa_bed would still be known-only (optional skipped)
        # but approved correction removes sofa_bed from Couch → 301 unmapped.
        resolved = build_resolved_table_from_draft_and_lvis_cats(
            draft, lvis_cats, apply_approved_corrections=True
        )
        by_id = {c["id"]: c for c in resolved}
        self.assertEqual(by_id[982]["role"], "known")
        self.assertEqual(by_id[982]["oi_display_name"], "Couch")
        self.assertNotIn(301, by_id)  # unmapped, not forced unknown
        self.assertTrue(all(c["role"] != "optional_stress" for c in resolved))
        # Draft file overlay copy removes sofa_bed from Couch
        corr = apply_approved_p7_runtime_corrections(draft)
        couch = next(r for r in corr["mapping"] if r["oi_display_name"] == "Couch")
        self.assertNotIn("sofa_bed", couch["lvis_synonyms"])
        self.assertIn("sofa", couch["lvis_synonyms"])


class TestTransferHarnessSynthetic(unittest.TestCase):
    def test_empty_dataset_fails(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "annotations.json").write_text(
                json.dumps(
                    {
                        "synthetic_fixture": True,
                        "software_test_only": True,
                        "categories": _valid_categories(),
                        "images": [],
                        "annotations": [],
                        "detections": {},
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(TransferEvalError) as cm:
                default_transfer_eval(p, {})
            self.assertIn("empty dataset", str(cm.exception))

    def test_missing_dataset_root(self):
        with self.assertRaises(TransferEvalError) as cm:
            default_transfer_eval("/tmp/p7_does_not_exist_xyz", {})
        self.assertIn("missing dataset root", str(cm.exception))

    def test_missing_image_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            blob = {
                "synthetic_fixture": True,
                "software_test_only": True,
                "categories": _valid_categories(),
                "images": [{"id": 1, "file_name": "missing.jpg"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [0, 0, 1, 1]}],
                "detections": {
                    "1": {
                        "boxes": [[0, 0, 1, 1]],
                        "scores": [0.9],
                        "labels": [1],
                        "d": [0.9],
                        "energy": [-1.0],
                        "u_sem_margin": [0.2],
                        "r_pc": [1.0],
                    }
                },
            }
            (p / "annotations.json").write_text(json.dumps(blob), encoding="utf-8")
            with self.assertRaises(TransferEvalError) as cm:
                default_transfer_eval(p, {})
            self.assertIn("missing image file", str(cm.exception))

    def test_invalid_checkpoint_reference(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_synthetic_root(Path(td))
            with mock.patch("implementation.p7.transfer_eval.E1_CKPT", Path("/no/such/ckpt.pt")):
                with self.assertRaises(TransferEvalError) as cm:
                    default_transfer_eval(p, {})
            self.assertIn("invalid checkpoint reference", str(cm.exception))

    def test_threshold_modification_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_synthetic_root(Path(td))
            with self.assertRaises(TransferEvalError) as cm:
                default_transfer_eval(p, {}, tau_d=0.99)
            self.assertIn("rejects threshold", str(cm.exception))

    def test_freeze_modification_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_synthetic_root(Path(td))
            with self.assertRaises(TransferEvalError):
                default_transfer_eval(p, {}, write_freeze=True)
            with self.assertRaises(TransferEvalError):
                default_transfer_eval(p, {}, mutate_freeze=True)

    def test_tier_a_write_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_synthetic_root(Path(td))
            with self.assertRaises(TransferEvalError) as cm:
                default_transfer_eval(p, {}, tier_a_write=True)
            self.assertIn("Tier-A", str(cm.exception))

    def test_p8_transition_attempt(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_synthetic_root(Path(td))
            with self.assertRaises(TransferEvalError):
                default_transfer_eval(p, {}, allow_p8=True)
            with self.assertRaises(TransferEvalError):
                default_transfer_eval(p, {}, enter_p8=True)

    def test_successful_synthetic_e2e(self):
        """SOFTWARE TEST ONLY — not scientific LVIS evidence."""
        with tempfile.TemporaryDirectory() as td:
            p = _write_synthetic_root(Path(td))
            metrics = default_transfer_eval(p, {})
            self.assertTrue(metrics["software_test_only"])
            self.assertFalse(metrics["scientific_evidence"])
            self.assertTrue(metrics["door_excluded"])
            self.assertIn("e1", metrics["methods"])
            self.assertIn("energy", metrics["methods"])
            self.assertIn("c2", metrics["methods"])
            self.assertEqual(metrics["n_images"], 1)
            self.assertEqual(metrics["per_class_unk_gt"].get("bicycle"), 1)
            # Door GT must not count as unk
            self.assertNotIn("door", metrics["per_class_unk_gt"])


class TestP7RunnerWiring(unittest.TestCase):
    def test_default_transfer_fn_wired(self):
        import torch

        with tempfile.TemporaryDirectory() as td:
            p = _write_synthetic_root(Path(td))
            with mock.patch("implementation.p7.runner.resolve_device", return_value=torch.device("cpu")):
                out = P7Runner(require_auth_token="P7_AUTHORIZED:TEST").run(
                    mode="full",
                    allow_lvis=True,
                    lvis_root=str(p),
                    require_gpu=False,
                )
            self.assertEqual(out["status"], "FULL_OK")
            self.assertEqual(out["transfer_fn"], "implementation.p7.transfer_eval.default_transfer_eval")
            self.assertTrue(out.get("software_test_only"))
            self.assertFalse(out["lvis_accessed"])  # synthetic ≠ LVIS access
            self.assertTrue(out["metrics"]["software_test_only"])

    def test_missing_auth_token(self):
        with self.assertRaises(PermissionError):
            P7Runner().run(mode="full", allow_lvis=True, lvis_root="/tmp")

    def test_missing_root_blocked(self):
        with self.assertRaises(PermissionError):
            P7Runner(require_auth_token="P7_AUTHORIZED:TEST").run(
                mode="full", allow_lvis=True, lvis_root=None
            )

    def test_incomplete_root_fails(self):
        import torch

        with tempfile.TemporaryDirectory() as td:
            Path(td, "only.txt").write_text("x", encoding="utf-8")
            self.assertFalse(verify_lvis_root(td)["ok"])
            with mock.patch("implementation.p7.runner.resolve_device", return_value=torch.device("cpu")):
                with self.assertRaises(FileNotFoundError):
                    P7Runner(require_auth_token="P7_AUTHORIZED:TEST").run(
                        mode="full", allow_lvis=True, lvis_root=td
                    )

    def test_p6_cannot_activate_p7(self):
        # P6 token must not unlock P7
        with self.assertRaises(PermissionError):
            P7Runner(require_auth_token="P6_AUTHORIZED:TEST").run(
                mode="full", allow_lvis=True, lvis_root="/tmp"
            )

    def test_non_synthetic_without_live_flag_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "lvis_v1_val.json").write_text(
                json.dumps({"images": [], "annotations": [], "categories": []}),
                encoding="utf-8",
            )
            (p / "img.jpg").write_bytes(b"\xff\xd8\xff")
            with self.assertRaises(TransferEvalError) as cm:
                default_transfer_eval(p, {})
            self.assertIn("allow_live_detector", str(cm.exception))


class TestNoGrantMutation(unittest.TestCase):
    def test_auth_files_untouched_by_import(self):
        from gated_auto.lib.auth import load_auth

        # Usable grants are AUTHORIZED/ACTIVE only.
        self.assertNotIn(load_auth("P7")["status"], {"AUTHORIZED", "ACTIVE"})
        self.assertNotIn(load_auth("P6")["status"], {"AUTHORIZED", "ACTIVE"})


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))

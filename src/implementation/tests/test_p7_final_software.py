#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""P7 final software-readiness synthetic tests (NOT scientific LVIS evidence)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))

from implementation.p7.federated import (  # noqa: E402
    FederatedAnnotationError,
    classify_category_eligibility,
    require_federated_metadata,
    select_eligible_unk_gt_boxes,
)
from implementation.p7.runner import P7Runner  # noqa: E402
from implementation.p7.transfer_eval import (  # noqa: E402
    TransferEvalError,
    default_transfer_eval,
    evaluate_live_frozen_transfer,
)


def _cats():
    return [
        {"id": 1, "name": "bottle", "role": "known"},
        {"id": 2, "name": "bicycle", "role": "unknown"},
        {"id": 3, "name": "door", "role": "excluded"},
        {"id": 4, "name": "ignored_thing", "role": "ignored"},
    ]


def _det(empty: bool = False, bad: bool = False):
    if bad:
        return {"boxes": [[0, 0, 1, 1]], "scores": [0.9]}  # missing fields
    if empty:
        return {
            "boxes": [],
            "scores": [],
            "labels": [],
            "d": [],
            "energy": [],
            "u_sem_margin": [],
            "r_pc": [],
        }
    return {
        "boxes": [[10, 10, 30, 30]],
        "scores": [0.9],
        "labels": [1],
        "d": [0.9],
        "energy": [-1.0],
        "u_sem_margin": [0.5],
        "r_pc": [1.0],
    }


def _write_live_software_root(
    td: Path,
    *,
    n_images: int = 1,
    empty_det: bool = False,
    federated: bool = True,
    mutate_blob: dict | None = None,
) -> Path:
    images = []
    annotations = []
    detections = {}
    for i in range(1, n_images + 1):
        im = {
            "id": i,
            "file_name": f"img{i}.jpg",
            "width": 100,
            "height": 100,
        }
        if federated:
            im["not_exhaustive_category_ids"] = [2] if i == 1 else []
            im["neg_category_ids"] = [1]
        images.append(im)
        annotations.append(
            {"id": i, "image_id": i, "category_id": 2, "bbox": [10, 10, 20, 20]}
        )
        if i == 1:
            annotations.append(
                {"id": 100 + i, "image_id": i, "category_id": 3, "bbox": [50, 50, 5, 5]}
            )
        detections[str(i)] = _det(empty=empty_det)
        (td / f"img{i}.jpg").write_bytes(b"\xff\xd8\xff\xd9")

    blob = {
        "exercise_live_loop": True,
        "software_test_only": True,
        "software_live_loop": True,
        "categories": _cats(),
        "images": images,
        "annotations": annotations,
        "detections": detections,
    }
    if mutate_blob:
        blob.update(mutate_blob)
    (td / "annotations.json").write_text(json.dumps(blob) + "\n", encoding="utf-8")
    return td


class TestFederatedCompleteness(unittest.TestCase):
    """SOFTWARE TEST — federated / non-exhaustive rules."""

    def test_exhaustive_known_positive(self):
        elig = classify_category_eligibility(
            category_id=1,
            role="known",
            not_exhaustive=set(),
            neg_cats=set(),
            positively_annotated=True,
        )
        self.assertTrue(elig["eligible_known_ap"])
        self.assertEqual(elig["status"], "known_positive_exhaustive")

    def test_non_exhaustive_category_absent_uncertain(self):
        elig = classify_category_eligibility(
            category_id=2,
            role="unknown",
            not_exhaustive={2},
            neg_cats=set(),
            positively_annotated=False,
        )
        self.assertFalse(elig["eligible_unk_gt"])
        self.assertEqual(elig["status"], "uncertain_non_exhaustive_absent")

    def test_unknown_positive_counts(self):
        elig = classify_category_eligibility(
            category_id=2,
            role="unknown",
            not_exhaustive={2},
            neg_cats=set(),
            positively_annotated=True,
        )
        self.assertTrue(elig["eligible_unk_gt"])

    def test_ignored_and_excluded(self):
        ex = classify_category_eligibility(
            category_id=3, role="excluded", not_exhaustive=set(), neg_cats=set(), positively_annotated=True
        )
        ig = classify_category_eligibility(
            category_id=4, role="ignored", not_exhaustive=set(), neg_cats=set(), positively_annotated=True
        )
        self.assertEqual(ex["status"], "excluded")
        self.assertEqual(ig["status"], "ignored")

    def test_uncertain_negative_known(self):
        elig = classify_category_eligibility(
            category_id=1,
            role="known",
            not_exhaustive={1},
            neg_cats=set(),
            positively_annotated=False,
        )
        self.assertEqual(elig["status"], "uncertain_negative")
        self.assertFalse(elig["eligible_known_ap"])

    def test_missing_annotation_coverage_fail_closed(self):
        with self.assertRaises(FederatedAnnotationError):
            require_federated_metadata([{"id": 1, "file_name": "a.jpg"}])

    def test_invalid_category_assignment(self):
        with self.assertRaises(FederatedAnnotationError):
            select_eligible_unk_gt_boxes(
                image={
                    "id": 1,
                    "not_exhaustive_category_ids": [],
                    "neg_category_ids": [],
                },
                annotations=[{"image_id": 1, "category_id": 99, "bbox": [0, 0, 1, 1]}],
                role_by_id={1: "known"},
                xywh_to_xyxy=lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]],
            )

    def test_mixed_exhaustive_non_exhaustive(self):
        info = select_eligible_unk_gt_boxes(
            image={
                "id": 1,
                "not_exhaustive_category_ids": [2],
                "neg_category_ids": [1],
            },
            annotations=[
                {"image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10]},
                {"image_id": 1, "category_id": 3, "bbox": [1, 1, 2, 2]},
            ],
            role_by_id={1: "known", 2: "unknown", 3: "excluded"},
            xywh_to_xyxy=lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]],
        )
        self.assertEqual(info["n_eligible_unk_gt"], 1)
        self.assertEqual(info["skipped_excluded_anns"], 1)


class TestDetectorLoopSynthetic(unittest.TestCase):
    """SOFTWARE TEST — live detector loop with injectable / fixture detections."""

    def test_successful_synthetic_inference_live_loop(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td))
            out = default_transfer_eval(p, {})
            self.assertTrue(out["software_test_only"])
            self.assertFalse(out["scientific_evidence"])
            self.assertIn("e1", out["methods"])
            self.assertIn("energy", out["methods"])
            self.assertIn("c2", out["methods"])
            self.assertGreaterEqual(out["n_images_evaluated"], 1)
            self.assertIn("eligibility_status_counts", out)

    def test_multiple_images(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td), n_images=3)
            out = default_transfer_eval(p, {})
            self.assertEqual(out["n_images_evaluated"], 3)

    def test_empty_detections(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td), empty_det=True)
            out = default_transfer_eval(p, {})
            self.assertEqual(out["methods"]["e1"]["n_images"], 1)
            self.assertEqual(out["methods"]["e1"]["unk_gt"], 1)

    def test_invalid_image(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td))
            (p / "img1.jpg").unlink()
            with self.assertRaises(TransferEvalError):
                default_transfer_eval(p, {})

    def test_missing_checkpoint(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td))
            with mock.patch("implementation.p7.transfer_eval.E1_CKPT", Path("/no/ckpt.pt")):
                with self.assertRaises(TransferEvalError) as cm:
                    default_transfer_eval(p, {})
            self.assertIn("checkpoint", str(cm.exception).lower())

    def test_incorrect_checkpoint_hash(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td))
            fake_freeze = {
                "stage_b_thresholds": {
                    "tau_d": 0.5,
                    "tau_s": 0.0,
                    "tau_r": 0.0,
                    "tau_e": -6.0,
                    "e1_tau_d": 0.55,
                    "c2_method": "c2_nor",
                },
                "code_hashes": {"e1": "0" * 64},
            }
            with mock.patch(
                "implementation.p7.transfer_eval._load_freeze_readonly",
                return_value=fake_freeze,
            ):
                with self.assertRaises(TransferEvalError) as cm:
                    default_transfer_eval(p, {})
            self.assertIn("mismatch", str(cm.exception).lower())

    def test_missing_configuration_code_hashes(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td))
            fake_freeze = {
                "stage_b_thresholds": {
                    "tau_d": 0.5,
                    "tau_s": 0.0,
                    "tau_r": 0.0,
                    "tau_e": -6.0,
                    "e1_tau_d": 0.55,
                    "c2_method": "c2_nor",
                },
                "code_hashes": {},
            }
            with mock.patch(
                "implementation.p7.transfer_eval._load_freeze_readonly",
                return_value=fake_freeze,
            ):
                with self.assertRaises(TransferEvalError) as cm:
                    default_transfer_eval(p, {})
            self.assertIn("code_hashes", str(cm.exception))

    def test_invalid_model_output(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            blob = {
                "exercise_live_loop": True,
                "software_test_only": True,
                "categories": _cats(),
                "images": [
                    {
                        "id": 1,
                        "file_name": "img1.jpg",
                        "not_exhaustive_category_ids": [],
                        "neg_category_ids": [],
                        "software_federated_exempt": True,
                    }
                ],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [0, 0, 1, 1]}],
                "detections": {"1": _det(bad=True)},
            }
            (p / "annotations.json").write_text(json.dumps(blob), encoding="utf-8")
            (p / "img1.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            with self.assertRaises(TransferEvalError):
                default_transfer_eval(p, {})

    def test_matching_and_per_class(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td), n_images=2)
            out = default_transfer_eval(p, {})
            self.assertIn("bicycle", out["per_class_unk_gt"])
            self.assertEqual(out["per_class_unk_gt"]["bicycle"], 2)
            self.assertIn("a_ose_raw", out["methods"]["e1"])
            self.assertIn("a_ose_per_gt", out["methods"]["c2"])

    def test_live_requires_federated_when_not_software(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            blob = {
                "resolved_categories": _cats(),
                "images": [{"id": 1, "file_name": "img1.jpg"}],  # missing federated keys
                "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [0, 0, 1, 1]}],
                "detections": {"1": _det()},
            }
            (p / "annotations.json").write_text(json.dumps(blob), encoding="utf-8")
            (p / "img1.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            with self.assertRaises((FederatedAnnotationError, TransferEvalError)):
                evaluate_live_frozen_transfer(
                    p,
                    {},
                    inference_fn=lambda im, path: _det(),
                    software_test=False,
                )


class TestSecurityRegression(unittest.TestCase):
    def test_missing_auth(self):
        with self.assertRaises(PermissionError):
            P7Runner().run(mode="full", allow_lvis=True, lvis_root="/tmp")

    def test_p6_grant_token_rejected(self):
        with self.assertRaises(PermissionError):
            P7Runner(require_auth_token="P6_AUTHORIZED:X").run(
                mode="full", allow_lvis=True, lvis_root="/tmp"
            )

    def test_missing_dataset_root(self):
        with self.assertRaises(TransferEvalError):
            default_transfer_eval("/tmp/no_such_p7_root", {})

    def test_threshold_freeze_tier_p8(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td))
            for kw in ({"tau_d": 0.1}, {"write_freeze": True}, {"tier_a_write": True}, {"enter_p8": True}):
                with self.assertRaises(TransferEvalError):
                    default_transfer_eval(p, {}, **kw)

    def test_runner_wires_live_software_loop(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_live_software_root(Path(td))
            with mock.patch("implementation.p7.runner.resolve_device", return_value=torch.device("cpu")):
                out = P7Runner(require_auth_token="P7_AUTHORIZED:TEST").run(
                    mode="full",
                    allow_lvis=True,
                    lvis_root=str(p),
                )
            self.assertEqual(out["status"], "FULL_OK")
            self.assertTrue(out.get("software_test_only"))
            self.assertFalse(out["lvis_accessed"])


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))

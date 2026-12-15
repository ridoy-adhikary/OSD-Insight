#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""P5 final-test loader/eval integration tests — synthetic fixtures only.

Never points at production unk-final-test data under open_images_v7_p1.
"""
from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from gated_auto.lib.freeze import freeze_payload_digest, make_valid_freeze_fixture  # noqa: E402
from implementation.eval.firewall import FINAL_TEST_CLASSES  # noqa: E402
from implementation.p5.final_test_data import (  # noqa: E402
    FinalTestDataError,
    load_final_test_pool,
    resolve_final_test_root,
    validate_final_test_root,
)
from implementation.p5.final_test_eval import run_final_test_evaluation  # noqa: E402
from implementation.p5.runner import OneshotFinalTestError, P5Runner  # noqa: E402


def _write_tiny_jpeg(path: Path) -> None:
    # Minimal JPEG (1x1) — not production final-test imagery
    path.write_bytes(
        bytes(
            [
                0xFF,
                0xD8,
                0xFF,
                0xE0,
                0x00,
                0x10,
                0x4A,
                0x46,
                0x49,
                0x46,
                0x00,
                0x01,
                0x01,
                0x00,
                0x00,
                0x01,
                0x00,
                0x01,
                0x00,
                0x00,
                0xFF,
                0xDB,
                0x00,
                0x43,
                0x00,
            ]
            + [0] * 64
            + [
                0xFF,
                0xC0,
                0x00,
                0x0B,
                0x08,
                0x00,
                0x01,
                0x00,
                0x01,
                0x01,
                0x01,
                0x11,
                0x00,
                0xFF,
                0xC4,
                0x00,
                0x14,
                0x00,
                0x01,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x00,
                0x03,
                0xFF,
                0xDA,
                0x00,
                0x08,
                0x01,
                0x01,
                0x00,
                0x00,
                0x3F,
                0x00,
                0x7F,
                0xFF,
                0xD9,
            ]
        )
    )


def _make_fixture(td: Path, *, classes=None, bad_class: str | None = None, skip_image: bool = False) -> Path:
    root = Path(td)
    ann_dir = root / "annotations"
    img_dir = root / "images" / "test"
    ann_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)
    classes = list(classes or FINAL_TEST_CLASSES)
    if bad_class:
        classes = classes + [bad_class]
    rows = []
    for i, c in enumerate(classes):
        iid = f"syn{i:04d}"
        rows.append(
            {
                "ImageID": iid,
                "DisplayName": c,
                "XMin": "0.1",
                "XMax": "0.5",
                "YMin": "0.1",
                "YMax": "0.5",
                "IsOccluded": "0",
            }
        )
        if not skip_image or i > 0:
            _write_tiny_jpeg(img_dir / f"{iid}.jpg")
        elif skip_image and i == 0:
            pass  # missing first image
    csv_path = ann_dir / "test_tier_b_unk_bbox.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["ImageID", "DisplayName", "XMin", "XMax", "YMin", "YMax", "IsOccluded"],
        )
        w.writeheader()
        w.writerows(rows)
    return root


def _freeze_with_c2() -> dict:
    obj = make_valid_freeze_fixture()
    obj["stage_b_thresholds"] = {
        "tau_d": 0.5,
        "tau_s": 0.0,
        "tau_r": 0.0,
        "tau_e": -1.0,
        "e1_tau_d": 0.55,
        "c2_method": "c2_nor",
    }
    obj["stage_a_decisions"]["u_sem_choice"] = "margin"
    obj["rpc_keep_drop"] = "drop"
    return obj


def _synthetic_row_builder(pool, freeze_obj, device):
    rows = []
    for iid in pool.image_ids:
        # One high-conf known-labeled det overlapping GT → contributes to A-OSE when not rejected
        boxes = torch.tensor([[10.0, 10.0, 50.0, 50.0]])
        scores = torch.tensor([0.9])
        labels = torch.tensor([1])
        n = 1
        rows.append(
            {
                "image_id": iid,
                "boxes": boxes,
                "scores": scores,
                "labels": labels,
                "d": scores.clone(),
                "u_sem_margin": torch.ones(n),
                "u_sem_entropy": torch.ones(n),
                "energy": torch.tensor([-5.0]),
                "r_pc": torch.ones(n),
                "unk_gt": torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
            }
        )
    return rows


class TestResolveRoot(unittest.TestCase):
    def test_missing_root_fails(self):
        with self.assertRaises(FinalTestDataError):
            resolve_final_test_root(explicit_root=None, auth_root=None, config={"data_root": None})

    def test_explicit_wins(self):
        p = resolve_final_test_root(explicit_root="/tmp/p5_fixture_x", auth_root="/other", config={"data_root": None})
        self.assertTrue(str(p).endswith("p5_fixture_x"))


class TestValidateAndLoad(unittest.TestCase):
    def test_valid_fixture(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_fixture(td)
            ev = validate_final_test_root(root)
            self.assertTrue(ev["ok"])
            pool = load_final_test_pool(root)
            self.assertEqual(len(pool.image_ids), len(FINAL_TEST_CLASSES))

    def test_missing_data(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FinalTestDataError):
                validate_final_test_root(td)

    def test_combined_csv_skips_known_role_classes(self):
        """Option B: known-role labels in combined CSV are skipped, not fatal."""
        with tempfile.TemporaryDirectory() as td:
            root = _make_fixture(td, bad_class="Bottle")
            # image for the Bottle row
            _write_tiny_jpeg(Path(td) / "images" / "test" / f"syn{len(FINAL_TEST_CLASSES):04d}.jpg")
            ev = validate_final_test_root(root)
            self.assertTrue(ev["ok"])
            pool = load_final_test_pool(root)
            self.assertEqual(len(pool.image_ids), len(FINAL_TEST_CLASSES))
            self.assertGreaterEqual(pool.n_rows_skipped_other_roles, 1)

    def test_unknown_unmapped_class_still_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_fixture(td, bad_class="NotARealClassXYZ")
            _write_tiny_jpeg(Path(td) / "images" / "test" / f"syn{len(FINAL_TEST_CLASSES):04d}.jpg")
            with self.assertRaises(FinalTestDataError):
                validate_final_test_root(root)

    def test_missing_image_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_fixture(td, skip_image=True)
            with self.assertRaises(FinalTestDataError):
                validate_final_test_root(root)


class TestEvalAndOneshot(unittest.TestCase):
    def test_eval_with_synthetic_rows(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_fixture(td)
            freeze = _freeze_with_c2()
            metrics = run_final_test_evaluation(
                freeze_obj=freeze,
                final_test_root=root,
                row_builder=_synthetic_row_builder,
                allow_live_inference=False,
            )
            self.assertIn("primary", metrics)
            self.assertEqual(metrics["n_images"], len(FINAL_TEST_CLASSES))
            self.assertFalse(metrics["live_inference"])

    def test_refuse_live_without_builder_when_disabled(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_fixture(td)
            with self.assertRaises(FinalTestDataError):
                run_final_test_evaluation(
                    freeze_obj=_freeze_with_c2(),
                    final_test_root=root,
                    row_builder=None,
                    allow_live_inference=False,
                )

    def test_runner_oneshot_and_auth_failures(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_fixture(td)
            freeze = _freeze_with_c2()
            fpath = Path(td) / "f.json"
            digest = freeze_payload_digest(freeze)
            fpath.write_text(json.dumps(freeze), encoding="utf-8")
            (Path(td) / "f.json.sha256").write_text(digest + "\n", encoding="utf-8")
            rec = Path(td) / "oneshot.json"

            # auth failure: missing flags
            with self.assertRaises(PermissionError):
                P5Runner(require_auth_token="P5_AUTHORIZED:T").run(
                    mode="full",
                    freeze_exists=True,
                    p5_unlocked=True,
                    allow_final_test_eval=False,
                    oneshot_final_test=True,
                    freeze_path=fpath,
                    final_test_root=root,
                    row_builder=_synthetic_row_builder,
                    allow_live_inference=False,
                )

            # eval_fn stub rejected
            with self.assertRaises(PermissionError):
                P5Runner(require_auth_token="P5_AUTHORIZED:T").run(
                    mode="full",
                    freeze_exists=True,
                    p5_unlocked=True,
                    allow_final_test_eval=True,
                    oneshot_final_test=True,
                    freeze_path=fpath,
                    final_test_root=root,
                    eval_fn=lambda *a, **k: {},
                )

            out = P5Runner(require_auth_token="P5_AUTHORIZED:T").run(
                mode="full",
                freeze_exists=True,
                p5_unlocked=True,
                allow_final_test_eval=True,
                oneshot_final_test=True,
                freeze_path=fpath,
                oneshot_record_path=rec,
                final_test_root=root,
                row_builder=_synthetic_row_builder,
                allow_live_inference=False,
                require_gpu=False,
            )
            self.assertEqual(out["status"], "FULL_OK")
            self.assertTrue(out["oneshot_committed"])
            self.assertTrue(out["final_test_accessed"])

            with self.assertRaises(OneshotFinalTestError):
                P5Runner(require_auth_token="P5_AUTHORIZED:T").run(
                    mode="full",
                    freeze_exists=True,
                    p5_unlocked=True,
                    allow_final_test_eval=True,
                    oneshot_final_test=True,
                    freeze_path=fpath,
                    oneshot_record_path=rec,
                    final_test_root=root,
                    row_builder=_synthetic_row_builder,
                    allow_live_inference=False,
                    require_gpu=False,
                )


class TestMissingRootOnRunner(unittest.TestCase):
    def test_full_without_root_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            freeze = _freeze_with_c2()
            fpath = Path(td) / "f.json"
            digest = freeze_payload_digest(freeze)
            fpath.write_text(json.dumps(freeze), encoding="utf-8")
            (Path(td) / "f.json.sha256").write_text(digest + "\n", encoding="utf-8")
            with self.assertRaises(FinalTestDataError):
                P5Runner(require_auth_token="P5_AUTHORIZED:T").run(
                    mode="full",
                    freeze_exists=True,
                    p5_unlocked=True,
                    allow_final_test_eval=True,
                    oneshot_final_test=True,
                    freeze_path=fpath,
                    oneshot_record_path=Path(td) / "o.json",
                    final_test_root=None,
                    auth_final_test_root=None,
                    row_builder=_synthetic_row_builder,
                    allow_live_inference=False,
                    require_gpu=False,
                )


class TestRecoveryNoCommitOnFailure(unittest.TestCase):
    def test_failed_eval_does_not_commit_oneshot(self):
        with tempfile.TemporaryDirectory() as td:
            root = _make_fixture(td)
            freeze = _freeze_with_c2()
            fpath = Path(td) / "f.json"
            digest = freeze_payload_digest(freeze)
            fpath.write_text(json.dumps(freeze), encoding="utf-8")
            (Path(td) / "f.json.sha256").write_text(digest + "\n", encoding="utf-8")
            rec = Path(td) / "oneshot.json"

            def boom(pool, freeze_obj, device):
                raise RuntimeError("synthetic eval failure")

            with self.assertRaises(RuntimeError):
                P5Runner(require_auth_token="P5_AUTHORIZED:T").run(
                    mode="full",
                    freeze_exists=True,
                    p5_unlocked=True,
                    allow_final_test_eval=True,
                    oneshot_final_test=True,
                    freeze_path=fpath,
                    oneshot_record_path=rec,
                    final_test_root=root,
                    row_builder=boom,
                    allow_live_inference=False,
                    require_gpu=False,
                )
            self.assertFalse(rec.exists())
            # recovery: retry after failure is allowed (oneshot not committed)
            out = P5Runner(require_auth_token="P5_AUTHORIZED:T").run(
                mode="full",
                freeze_exists=True,
                p5_unlocked=True,
                allow_final_test_eval=True,
                oneshot_final_test=True,
                freeze_path=fpath,
                oneshot_record_path=rec,
                final_test_root=root,
                row_builder=_synthetic_row_builder,
                allow_live_inference=False,
                require_gpu=False,
            )
            self.assertEqual(out["status"], "FULL_OK")
            self.assertTrue(rec.exists())


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))

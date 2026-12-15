#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Synthetic tests for symlink-aware verify_lvis_root (software-only; no detector)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))

from implementation.p7.runner import verify_lvis_root  # noqa: E402


def _jpg(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff\xd8\xff\xd9")


def _ann(path: Path, images: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"images": images, "annotations": [], "categories": []}),
        encoding="utf-8",
    )


class TestVerifyLvisRootSymlink(unittest.TestCase):
    def test_flat_layout_still_ok(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _ann(root / "lvis_v1_val.json", [])
            _jpg(root / "img.jpg")
            ev = verify_lvis_root(root)
            self.assertTrue(ev["ok"], ev)
            self.assertTrue(ev["has_images_candidate"])
            self.assertTrue(ev["has_annotations_candidate"])

    def test_valid_images_symlink_within_dataset_boundary(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "lvis_p7"
            eval_root = ds / "eval_materialized"
            real_images = ds / "images" / "val2017"
            eval_root.mkdir(parents=True)
            _jpg(real_images / "000000000001.jpg")
            (eval_root / "images").symlink_to(ds / "images")
            _ann(
                eval_root / "annotations" / "lvis_v1_val.json",
                [{"id": 1, "file_name": "images/val2017/000000000001.jpg"}],
            )
            (eval_root / "MATERIALIZATION_MANIFEST.json").write_text("{}", encoding="utf-8")
            ev = verify_lvis_root(eval_root)
            self.assertTrue(ev["ok"], ev)
            self.assertTrue(ev["images_is_symlink"])
            self.assertEqual(ev["n_image_refs"], 1)
            self.assertEqual(ev["n_image_refs_resolved"], 1)
            self.assertTrue(str(ev["images_resolved"]).endswith(str((ds / "images").resolve())))

    def test_broken_images_symlink_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            eval_root = Path(td) / "eval_materialized"
            eval_root.mkdir(parents=True)
            (eval_root / "images").symlink_to(Path(td) / "missing_images_target")
            _ann(eval_root / "lvis_v1_val.json", [])
            ev = verify_lvis_root(eval_root)
            self.assertFalse(ev["ok"])
            self.assertIn("BROKEN_IMAGES_SYMLINK", ev["errors"])

    def test_external_symlink_target_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            outside = Path(td) / "outside" / "images" / "val2017"
            _jpg(outside / "x.jpg")
            ds = Path(td) / "lvis_p7"
            eval_root = ds / "eval_materialized"
            eval_root.mkdir(parents=True)
            (eval_root / "images").symlink_to(Path(td) / "outside" / "images")
            _ann(
                eval_root / "annotations" / "lvis_v1_val.json",
                [{"id": 1, "file_name": "images/val2017/x.jpg"}],
            )
            (eval_root / "MATERIALIZATION_MANIFEST.json").write_text("{}", encoding="utf-8")
            ev = verify_lvis_root(eval_root)
            self.assertFalse(ev["ok"])
            self.assertIn("IMAGES_SYMLINK_OUTSIDE_BOUNDARY", ev["errors"])

    def test_missing_images_and_no_flat_jpeg_fails(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _ann(root / "lvis_v1_val.json", [])
            ev = verify_lvis_root(root)
            self.assertFalse(ev["ok"])
            self.assertFalse(ev["has_images_candidate"])

    def test_incomplete_image_ref_coverage_fails(self):
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "lvis_p7"
            eval_root = ds / "eval_materialized"
            real_images = ds / "images" / "val2017"
            eval_root.mkdir(parents=True)
            _jpg(real_images / "only_one.jpg")
            (eval_root / "images").symlink_to(ds / "images")
            _ann(
                eval_root / "annotations" / "lvis_v1_val.json",
                [
                    {"id": 1, "file_name": "images/val2017/only_one.jpg"},
                    {"id": 2, "file_name": "images/val2017/missing.jpg"},
                ],
            )
            (eval_root / "MATERIALIZATION_MANIFEST.json").write_text("{}", encoding="utf-8")
            ev = verify_lvis_root(eval_root)
            self.assertFalse(ev["ok"])
            self.assertEqual(ev["n_image_refs"], 2)
            self.assertEqual(ev["n_image_refs_resolved"], 1)
            self.assertTrue(
                any(e.startswith("INCOMPLETE_IMAGE_REF_COVERAGE") for e in ev["errors"])
            )

    def test_absolute_file_name_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            abs_jpg = root / "abs.jpg"
            _jpg(abs_jpg)
            _ann(
                root / "lvis_v1_val.json",
                [{"id": 1, "file_name": str(abs_jpg)}],
            )
            _jpg(root / "other.jpg")
            ev = verify_lvis_root(root)
            self.assertFalse(ev["ok"])
            self.assertTrue(any("ANN_IMAGE_UNSAFE_PATH" in e for e in ev["errors"]))

    def test_dotdot_file_name_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "eval_root"
            root.mkdir()
            _jpg(Path(td) / "escape.jpg")
            _ann(
                root / "lvis_v1_val.json",
                [{"id": 1, "file_name": "../escape.jpg"}],
            )
            _jpg(root / "local.jpg")
            ev = verify_lvis_root(root)
            self.assertFalse(ev["ok"])
            self.assertTrue(any("ANN_IMAGE_UNSAFE_PATH" in e for e in ev["errors"]))

    def test_invalid_root_path(self):
        ev = verify_lvis_root("/nonexistent/p7/root/path")
        self.assertFalse(ev["ok"])
        self.assertFalse(ev["exists"])


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))

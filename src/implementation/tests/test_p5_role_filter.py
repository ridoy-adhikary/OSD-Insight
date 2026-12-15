#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Synthetic tests for P5 role-filtered final-test loader (Option B).

Never opens production open_images_v7_p1 annotations/images.
"""
from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from implementation.eval.firewall import FINAL_TEST_CLASSES  # noqa: E402
from implementation.p5.final_test_data import (  # noqa: E402
    FinalTestDataError,
    load_final_test_pool,
    validate_final_test_root,
)


def _jpeg(path: Path) -> None:
    path.write_bytes(b"\xff\xd8\xff\xd9")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["ImageID", "DisplayName", "XMin", "XMax", "YMin", "YMax", "IsOccluded"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "0") for k in fields})


def _box(iid: str, name: str, **overrides) -> dict:
    row = {
        "ImageID": iid,
        "DisplayName": name,
        "XMin": "0.1",
        "XMax": "0.5",
        "YMin": "0.1",
        "YMax": "0.5",
        "IsOccluded": "0",
    }
    row.update(overrides)
    return row


def _root_with_test(
    td: Path,
    test_rows: list[dict],
    *,
    write_images: bool = True,
    missing_ids: set[str] | None = None,
    val_rows: list[dict] | None = None,
) -> Path:
    root = Path(td)
    ann = root / "annotations"
    img = root / "images" / "test"
    ann.mkdir(parents=True)
    img.mkdir(parents=True)
    _write_csv(ann / "test_tier_b_unk_bbox.csv", test_rows)
    missing_ids = missing_ids or set()
    if write_images:
        for iid in {r["ImageID"] for r in test_rows}:
            if iid in missing_ids:
                continue
            _jpeg(img / f"{iid}.jpg")
    if val_rows is not None:
        _write_csv(ann / "validation_tier_b_unk_bbox.csv", val_rows)
        vimg = root / "images" / "validation"
        vimg.mkdir(parents=True, exist_ok=True)
        for iid in {r["ImageID"] for r in val_rows}:
            _jpeg(vimg / f"{iid}.jpg")
    return root


class TestRoleFilterInclusionExclusion(unittest.TestCase):
    def test_includes_only_final_test_classes_from_combined_csv(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            # Combined P1-style extras (dev/val/known) must be excluded from pool GT
            rows += [
                _box("dev001", "Toilet"),
                _box("val001", "Camera"),
                _box("kn001", "Bottle"),
                _box("ft0", "Door"),  # second box on same final-test image
            ]
            root = _root_with_test(td, rows)
            # also create images for excluded-only ids
            for iid in ("dev001", "val001", "kn001"):
                _jpeg(root / "images" / "test" / f"{iid}.jpg")
            ev = validate_final_test_root(root)
            self.assertTrue(ev["ok"])
            self.assertGreater(ev["n_rows_skipped_other_roles"], 0)
            pool = load_final_test_pool(root)
            self.assertEqual(set(pool.class_names_present), set(FINAL_TEST_CLASSES))
            # excluded-only images must not appear
            self.assertNotIn("dev001", pool.image_ids)
            self.assertNotIn("val001", pool.image_ids)
            self.assertNotIn("kn001", pool.image_ids)
            # ft0 has two Door boxes
            self.assertEqual(len(pool.anns_by_id["ft0"]), 2)
            for iid, anns in pool.anns_by_id.items():
                for a in anns:
                    self.assertIn(a.display_name, FINAL_TEST_CLASSES)

    def test_excludes_optional_stress_and_tier_a_roles(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            rows += [_box("stress1", "Sofa bed"), _box("ta1", "Suitcase")]
            root = _root_with_test(td, rows)
            for iid in ("stress1", "ta1"):
                _jpeg(root / "images" / "test" / f"{iid}.jpg")
            pool = load_final_test_pool(root)
            self.assertNotIn("stress1", pool.image_ids)
            self.assertNotIn("ta1", pool.image_ids)


class TestUnknownAndMalformed(unittest.TestCase):
    def test_unknown_category_mapping_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            rows.append(_box("bad1", "NotARealClassXYZ"))
            root = _root_with_test(td, rows)
            _jpeg(root / "images" / "test" / "bad1.jpg")
            with self.assertRaises(FinalTestDataError) as cm:
                validate_final_test_root(root)
            self.assertIn("unknown category mapping", str(cm.exception).lower())

    def test_empty_displayname_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            rows.append(_box("bad2", ""))
            root = _root_with_test(td, rows)
            with self.assertRaises(FinalTestDataError):
                validate_final_test_root(root)

    def test_malformed_box_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            rows.append(_box("bad3", "Door", XMin="nope"))
            root = _root_with_test(td, rows)
            with self.assertRaises(FinalTestDataError) as cm:
                validate_final_test_root(root)
            self.assertIn("malformed box", str(cm.exception).lower())

    def test_degenerate_box_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            rows.append(_box("bad4", "Door", XMin="0.8", XMax="0.2"))
            root = _root_with_test(td, rows)
            with self.assertRaises(FinalTestDataError):
                validate_final_test_root(root)

    def test_known_role_bottle_is_skipped_not_error(self):
        """Bottle is a known-role class: role-filter skips it (unlike pre-Option-B)."""
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            rows.append(_box("kn2", "Bottle"))
            root = _root_with_test(td, rows)
            _jpeg(root / "images" / "test" / "kn2.jpg")
            ev = validate_final_test_root(root)
            self.assertTrue(ev["ok"])
            self.assertEqual(ev["skipped_other_roles_counts"].get("Bottle"), 1)


class TestMissingImagesAndClasses(unittest.TestCase):
    def test_missing_image_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            root = _root_with_test(td, rows, missing_ids={"ft0"})
            with self.assertRaises(FinalTestDataError) as cm:
                validate_final_test_root(root)
            self.assertIn("missing image", str(cm.exception).lower())

    def test_missing_required_final_class_fails(self):
        with tempfile.TemporaryDirectory() as td:
            # omit Guitar
            classes = [c for c in FINAL_TEST_CLASSES if c != "Guitar"]
            rows = [_box(f"ft{i}", c) for i, c in enumerate(classes)]
            root = _root_with_test(td, rows)
            with self.assertRaises(FinalTestDataError) as cm:
                validate_final_test_root(root)
            self.assertIn("missing required classes", str(cm.exception).lower())


class TestSplitLeakageAndPoolOverlap(unittest.TestCase):
    def test_overlap_with_validation_split_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            # Same ImageID appears on validation CSV (split leak)
            leak_id = "ft0"
            val_rows = [_box(leak_id, "Camera")]
            root = _root_with_test(td, rows, val_rows=val_rows)
            with self.assertRaises(FinalTestDataError) as cm:
                validate_final_test_root(root)
            self.assertIn("validation split", str(cm.exception).lower())

    def test_overlap_with_unk_dev_pool_fails(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            # Distinct val CSV id that is also selected as final-test id
            rows[0] = _box("shared_dev", "Door")
            val_rows = [_box("shared_dev", "Toilet")]  # unk-dev role
            root = _root_with_test(td, rows, val_rows=val_rows)
            with self.assertRaises(FinalTestDataError) as cm:
                validate_final_test_root(root)
            msg = str(cm.exception).lower()
            self.assertTrue("unk-dev" in msg or "validation split" in msg)

    def test_disjoint_val_pools_ok(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            val_rows = [
                _box("vdev1", "Toilet"),
                _box("vval1", "Camera"),
                _box("vftlabel", "Door"),  # final-test *label* on val image — different ID
            ]
            root = _root_with_test(td, rows, val_rows=val_rows)
            ev = validate_final_test_root(root)
            self.assertTrue(ev["ok"])
            self.assertEqual(ev["overlap_dev_pool"], [])
            self.assertEqual(ev["overlap_val_pool"], [])
            self.assertEqual(ev["overlap_validation_split_ids"], [])


class TestCategoryMappingCanonicalization(unittest.TestCase):
    def test_case_normalized_to_firewall_spelling(self):
        with tempfile.TemporaryDirectory() as td:
            rows = [_box(f"ft{i}", c) for i, c in enumerate(FINAL_TEST_CLASSES)]
            # lowercase door should map to canonical "Door"
            rows.append(_box("ftcase", "door"))
            root = _root_with_test(td, rows)
            pool = load_final_test_pool(root)
            names = {a.display_name for a in pool.anns_by_id["ftcase"]}
            self.assertEqual(names, {"Door"})


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))

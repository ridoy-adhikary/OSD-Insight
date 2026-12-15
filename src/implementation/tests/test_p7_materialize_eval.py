"""Synthetic tests for P7 eval materialization (no scientific inference)."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

from implementation.p7.materialize_eval import (
    MaterializeError,
    build_materialized_blob,
    build_role_category_table,
    harness_software_load_without_detector,
    resolve_file_name_from_coco_url,
    validate_materialized_root_schema_only,
    write_materialized_eval_root,
)
from implementation.p7.transfer_eval import evaluate_live_frozen_transfer


def _tiny_raw(*, missing_fed: bool = False, bad_url: bool = False) -> dict:
    img = {
        "id": 1,
        "coco_url": "http://images.cocodataset.org/val2017/000000000001.jpg"
        if not bad_url
        else "http://example.com/nope.jpg",
        "width": 10,
        "height": 10,
        "license": 1,
        "date_captured": None,
        "flickr_url": "",
        "not_exhaustive_category_ids": [99],
        "neg_category_ids": [98],
    }
    if missing_fed:
        del img["not_exhaustive_category_ids"]
    return {
        "info": {"description": "tiny"},
        "licenses": [],
        "images": [img],
        "annotations": [
            {
                "id": 10,
                "image_id": 1,
                "category_id": 1,
                "bbox": [1.0, 2.0, 3.0, 4.0],
                "area": 12.0,
                "segmentation": [],
            },
            {
                "id": 11,
                "image_id": 1,
                "category_id": 2,
                "bbox": [0.0, 0.0, 1.0, 1.0],
                "area": 1.0,
                "segmentation": [],
            },
        ],
        "categories": [
            {"id": 1, "name": "cat_a", "synset": "a"},
            {"id": 2, "name": "cat_b", "synset": "b"},
            {"id": 3, "name": "cat_c", "synset": "c"},
        ],
    }


def _resolved() -> dict:
    return {
        "sha256": "dummy",
        "mapping_status": "PASS",
        "door_policy": "excluded_from_LVIS_unk_metrics (D2); no direct LVIS door category",
        "categories": [
            {"id": 1, "name": "cat_a", "role": "known", "oi_display_name": "A"},
            {"id": 2, "name": "cat_b", "role": "unknown", "oi_display_name": "B"},
        ],
    }


class TestResolveFileName(unittest.TestCase):
    def test_val2017(self):
        fn, split = resolve_file_name_from_coco_url(
            "http://images.cocodataset.org/val2017/000000397133.jpg"
        )
        self.assertEqual(fn, "images/val2017/000000397133.jpg")
        self.assertEqual(split, "val2017")

    def test_train2017(self):
        fn, split = resolve_file_name_from_coco_url(
            "http://images.cocodataset.org/train2017/000000000139.jpg"
        )
        self.assertEqual(fn, "images/train2017/000000000139.jpg")
        self.assertEqual(split, "train2017")

    def test_bad_url(self):
        with self.assertRaises(MaterializeError):
            resolve_file_name_from_coco_url("not-a-url")


class TestRoleTable(unittest.TestCase):
    def test_ignored_unmapped(self):
        cats, stats = build_role_category_table(
            lvis_categories=_tiny_raw()["categories"],
            resolved_categories=_resolved()["categories"],
        )
        by_id = {c["id"]: c for c in cats}
        self.assertEqual(by_id[1]["role"], "known")
        self.assertEqual(by_id[2]["role"], "unknown")
        self.assertEqual(by_id[3]["role"], "ignored")
        self.assertEqual(stats["n_ignored_unmapped"], 1)

    def test_name_mismatch_fails(self):
        resolved = _resolved()["categories"]
        resolved = [dict(resolved[0], name="WRONG"), resolved[1]]
        with self.assertRaises(MaterializeError):
            build_role_category_table(
                lvis_categories=_tiny_raw()["categories"],
                resolved_categories=resolved,
            )

    def test_unknown_resolved_id_fails(self):
        resolved = _resolved()["categories"] + [{"id": 999, "name": "x", "role": "known"}]
        with self.assertRaises(MaterializeError):
            build_role_category_table(
                lvis_categories=_tiny_raw()["categories"],
                resolved_categories=resolved,
            )


class TestMaterializeBlob(unittest.TestCase):
    def test_missing_federated_fails(self):
        with self.assertRaises(MaterializeError):
            build_materialized_blob(
                raw=_tiny_raw(missing_fed=True),
                resolved_doc=_resolved(),
                lvis_root=Path("/tmp"),
                require_files=False,
            )

    def test_bad_url_fails(self):
        with self.assertRaises(MaterializeError):
            build_materialized_blob(
                raw=_tiny_raw(bad_url=True),
                resolved_doc=_resolved(),
                lvis_root=Path("/tmp"),
                require_files=False,
            )

    def test_missing_image_file_fails(self):
        with self.assertRaises(MaterializeError):
            build_materialized_blob(
                raw=_tiny_raw(),
                resolved_doc=_resolved(),
                lvis_root=Path("/tmp/definitely_missing_lvis_root_xyz"),
                require_files=True,
            )

    def test_duplicate_image_id_fails(self):
        raw = _tiny_raw()
        raw["images"].append(dict(raw["images"][0]))
        with self.assertRaises(MaterializeError):
            build_materialized_blob(
                raw=raw,
                resolved_doc=_resolved(),
                lvis_root=Path("/tmp"),
                require_files=False,
            )

    def test_orphan_annotation_fails(self):
        raw = _tiny_raw()
        raw["annotations"].append(
            {
                "id": 99,
                "image_id": 404,
                "category_id": 1,
                "bbox": [0, 0, 1, 1],
                "area": 1,
                "segmentation": [],
            }
        )
        with self.assertRaises(MaterializeError):
            build_materialized_blob(
                raw=raw,
                resolved_doc=_resolved(),
                lvis_root=Path("/tmp"),
                require_files=False,
            )

    def test_success_preserves_ids_and_federated(self):
        blob, stats = build_materialized_blob(
            raw=_tiny_raw(),
            resolved_doc=_resolved(),
            lvis_root=Path("/tmp"),
            require_files=False,
        )
        self.assertEqual(stats["n_images"], 1)
        self.assertEqual(blob["images"][0]["id"], 1)
        self.assertEqual(blob["images"][0]["file_name"], "images/val2017/000000000001.jpg")
        self.assertEqual(blob["images"][0]["not_exhaustive_category_ids"], [99])
        self.assertEqual(blob["images"][0]["neg_category_ids"], [98])
        self.assertEqual(blob["annotations"][0]["id"], 10)
        roles = {c["id"]: c["role"] for c in blob["resolved_categories"]}
        self.assertEqual(roles[1], "known")
        self.assertEqual(roles[3], "ignored")


class TestWriteAndHarness(unittest.TestCase):
    def test_write_validate_and_software_harness(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            lvis_root = td_path / "lvis"
            img_dir = lvis_root / "images" / "val2017"
            img_dir.mkdir(parents=True)
            # minimal jpeg bytes
            (img_dir / "000000000001.jpg").write_bytes(
                bytes.fromhex(
                    "ffd8ffe000104a46494600010100000100010000ffdb004300080606070605080707"
                    "070909080a0c140d0c0b0b0c1912130f141d1a1f1e1d1a1c1c20242e2720222c231c"
                    "1c2837292c30313434341f27393d38323c2e333432ffdb0043010909090c0b0c180d"
                    "0d1832211c2132323232323232323232323232323232323232323232323232323232"
                    "32323232323232323232323232323232323232323232ffc000110800010001030111"
                    "00021100031101ffc40014000100000000000000000000000000000000ffc4001410"
                    "01000000000000000000000000000000ffda000c0301000210031000003f00bf80ffd9"
                )
            )
            raw = _tiny_raw()
            ann_path = lvis_root / "annotations" / "lvis_v1_val.json"
            ann_path.parent.mkdir(parents=True)
            ann_path.write_text(json.dumps(raw), encoding="utf-8")
            resolved_path = lvis_root / "resolved_categories.json"
            # valid meta sha optional — materializer recomputes if present
            resolved = _resolved()
            body = {k: v for k, v in resolved.items() if k != "sha256"}
            import hashlib

            resolved["sha256"] = hashlib.sha256(
                (json.dumps(body, indent=2, sort_keys=True) + "\n").encode()
            ).hexdigest()
            resolved_path.write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")

            eval_root = lvis_root / "eval_materialized"
            result = write_materialized_eval_root(
                lvis_root=lvis_root, eval_root=eval_root, require_files=True
            )
            self.assertTrue(result["ok"])
            v = validate_materialized_root_schema_only(eval_root)
            self.assertTrue(v["ok"])
            self.assertEqual(v["n_images"], 1)

            # Harness software_test with stub inference (no detector weights path if stub provided)
            out = evaluate_live_frozen_transfer(
                eval_root,
                {},
                software_test=True,
                inference_fn=lambda rec, path: {
                    "boxes": [],
                    "scores": [],
                    "labels": [],
                    "d": [],
                    "energy": [],
                    "u_sem_margin": [],
                    "r_pc": [],
                },
            )
            self.assertTrue(out.get("software_test_only"))
            self.assertEqual(out.get("n_images"), 1)

            # Helper wrapper
            out2 = harness_software_load_without_detector(eval_root)
            self.assertTrue(out2.get("software_test_only"))


if __name__ == "__main__":
    unittest.main()

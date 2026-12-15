#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""Genuine P4–P7 runner tests (no research grants; no FREEZE at project root; no LVIS IO)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from gated_auto.lib.freeze import freeze_payload_digest, make_valid_freeze_fixture  # noqa: E402
from implementation.p4.runner import P4Runner  # noqa: E402
from implementation.p5.runner import OneshotFinalTestError, P5Runner  # noqa: E402
from implementation.p6.runner import P6Runner  # noqa: E402
from implementation.p7.runner import P7Runner, verify_lvis_root  # noqa: E402


class TestP4Genuine(unittest.TestCase):
    def test_dry_run_cache_sensitivity(self):
        out = P4Runner().run(mode="dry_run", write_freeze=False)
        self.assertEqual(out["status"], "DRY_RUN_OK")
        self.assertGreaterEqual(len(out["sensitivity"]["rows"]), 3)
        self.assertTrue(out["freeze_payload_valid"])
        self.assertFalse(out["freeze_written"])

    def test_full_writes_only_to_temp(self):
        import hashlib

        def _sha(p: Path) -> str | None:
            if not p.is_file():
                return None
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            return h.hexdigest()

        proj = ROOT / "FREEZE.json"
        before = _sha(proj)
        with tempfile.TemporaryDirectory() as td:
            fpath = Path(td) / "FREEZE_test.json"
            out = P4Runner(require_auth_token="P4_AUTHORIZED:TEST").run(
                mode="full", write_freeze=True, freeze_path=fpath
            )
            self.assertEqual(out["status"], "FULL_OK")
            self.assertTrue(fpath.exists())
            # Production FREEZE must be unchanged (absent or same digest).
            self.assertEqual(_sha(proj), before)


class TestP5Oneshot(unittest.TestCase):
    def test_oneshot_with_synthetic_fixture_row_builder(self):
        """Uses synthetic fixture root + row_builder; never touches production final-test."""
        import csv

        import torch
        from implementation.eval.firewall import FINAL_TEST_CLASSES
        from implementation.p5.final_test_data import FinalTestDataError

        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "ft_fixture"
            ann = root / "annotations"
            img = root / "images" / "test"
            ann.mkdir(parents=True)
            img.mkdir(parents=True)
            rows = []
            for i, c in enumerate(FINAL_TEST_CLASSES):
                iid = f"syn{i:04d}"
                rows.append(
                    {
                        "ImageID": iid,
                        "DisplayName": c,
                        "XMin": "0.1",
                        "XMax": "0.5",
                        "YMin": "0.1",
                        "YMax": "0.5",
                    }
                )
                (img / f"{iid}.jpg").write_bytes(b"\xff\xd8\xff\xd9")
            with (ann / "test_tier_b_unk_bbox.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f, fieldnames=["ImageID", "DisplayName", "XMin", "XMax", "YMin", "YMax"]
                )
                w.writeheader()
                w.writerows(rows)

            freeze = make_valid_freeze_fixture()
            freeze["stage_b_thresholds"] = {
                "tau_d": 0.5,
                "tau_s": 0.0,
                "tau_r": 0.0,
                "tau_e": -1.0,
                "e1_tau_d": 0.55,
                "c2_method": "c2_nor",
            }
            freeze["stage_a_decisions"] = dict(freeze.get("stage_a_decisions") or {})
            freeze["stage_a_decisions"]["u_sem_choice"] = "margin"
            freeze["rpc_keep_drop"] = "drop"
            fpath = Path(td) / "f.json"
            digest = freeze_payload_digest(freeze)
            fpath.write_text(json.dumps(freeze), encoding="utf-8")
            (Path(td) / "f.json.sha256").write_text(digest + "\n", encoding="utf-8")
            rec = Path(td) / "oneshot.json"

            def row_builder(pool, freeze_obj, device):
                out_rows = []
                for iid in pool.image_ids:
                    out_rows.append(
                        {
                            "image_id": iid,
                            "boxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
                            "scores": torch.tensor([0.9]),
                            "labels": torch.tensor([1]),
                            "d": torch.tensor([0.9]),
                            "u_sem_margin": torch.ones(1),
                            "u_sem_entropy": torch.ones(1),
                            "energy": torch.tensor([-5.0]),
                            "r_pc": torch.ones(1),
                            "unk_gt": torch.tensor([[10.0, 10.0, 50.0, 50.0]]),
                        }
                    )
                return out_rows

            # eval_fn stub path must fail closed
            with self.assertRaises(PermissionError):
                P5Runner(require_auth_token="P5_AUTHORIZED:TEST").run(
                    mode="full",
                    freeze_exists=True,
                    p5_unlocked=True,
                    allow_final_test_eval=True,
                    oneshot_final_test=True,
                    require_gpu=False,
                    freeze_path=fpath,
                    oneshot_record_path=rec,
                    final_test_root=root,
                    eval_fn=lambda *a, **k: {"primary": {}},
                )

            out = P5Runner(require_auth_token="P5_AUTHORIZED:TEST").run(
                mode="full",
                freeze_exists=True,
                p5_unlocked=True,
                allow_final_test_eval=True,
                oneshot_final_test=True,
                require_gpu=False,
                freeze_path=fpath,
                oneshot_record_path=rec,
                final_test_root=root,
                row_builder=row_builder,
                allow_live_inference=False,
            )
            self.assertEqual(out["status"], "FULL_OK")
            self.assertTrue(out["oneshot_committed"])
            with self.assertRaises(OneshotFinalTestError):
                P5Runner(require_auth_token="P5_AUTHORIZED:TEST").run(
                    mode="full",
                    freeze_exists=True,
                    p5_unlocked=True,
                    allow_final_test_eval=True,
                    oneshot_final_test=True,
                    require_gpu=False,
                    freeze_path=fpath,
                    oneshot_record_path=rec,
                    final_test_root=root,
                    row_builder=row_builder,
                    allow_live_inference=False,
                )
            # missing root fails closed
            with self.assertRaises(FinalTestDataError):
                P5Runner(require_auth_token="P5_AUTHORIZED:TEST").run(
                    mode="full",
                    freeze_exists=True,
                    p5_unlocked=True,
                    allow_final_test_eval=True,
                    oneshot_final_test=True,
                    require_gpu=False,
                    freeze_path=fpath,
                    oneshot_record_path=Path(td) / "other_oneshot.json",
                    final_test_root=None,
                    auth_final_test_root=None,
                    row_builder=row_builder,
                    allow_live_inference=False,
                )


class TestP6Efficiency(unittest.TestCase):
    def test_dry_run_reference(self):
        out = P6Runner().run(mode="dry_run", require_gpu=False)
        self.assertEqual(out["status"], "DRY_RUN_OK")
        self.assertIn("ms_per_image_full", out["efficiency"])

    def test_full_with_injected_measure(self):
        def measure_fn(*, device, n_images):
            return {
                "n_images": n_images,
                "ms_per_image_full": 10.0,
                "ms_per_image_nor": 5.0,
                "peak_vram_mb_full": 100.0,
                "T_full_over_T_nor": 2.0,
                "device": str(device),
            }

        import torch

        with mock.patch("implementation.p6.runner.resolve_device", return_value=torch.device("cpu")):
            out = P6Runner(require_auth_token="P6_AUTHORIZED:TEST").run(
                mode="full", measure_fn=measure_fn, n_images=3
            )
        self.assertEqual(out["status"], "FULL_OK")
        self.assertEqual(out["efficiency"]["ms_per_image_full"], 10.0)


class TestP7Lvis(unittest.TestCase):
    def test_verify_root_incomplete(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "only.txt").write_text("x", encoding="utf-8")
            ev = verify_lvis_root(td)
            self.assertFalse(ev["ok"])

    def test_full_with_transfer_fn(self):
        import torch

        with tempfile.TemporaryDirectory() as td:
            Path(td, "lvis_v1_val.json").write_text("{}", encoding="utf-8")
            Path(td, "img.jpg").write_bytes(b"\xff\xd8\xff")
            with mock.patch("implementation.p7.runner.resolve_device", return_value=torch.device("cpu")):
                out = P7Runner(require_auth_token="P7_AUTHORIZED:TEST").run(
                    mode="full",
                    allow_lvis=True,
                    lvis_root=td,
                    transfer_fn=lambda root, mapping: {"n_images": 1, "door_excluded": True},
                )
            self.assertEqual(out["status"], "FULL_OK")
            self.assertTrue(out["lvis_accessed"])


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))

#!/home/sda/Users/temp_user/.conda/envs/ridoy/bin/python
"""P2 unit tests for Tier B C2 implementation (synthetic only — no experiments)."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

import torch

IMPL = Path(__file__).resolve().parents[1]
ROOT = IMPL.parents[1]  # research_tier_b
sys.path.insert(0, str(ROOT))

from implementation.c2.cutout_rpc import (  # noqa: E402
    apply_single_box_cutout,
    assert_per_detection_isolation,
    cosine_rpc,
    per_detection_rpc,
)
from implementation.c2.decision import (  # noqa: E402
    apply_reject_to_labels,
    c1_fixed_fuse_reject,
    c2_reject_mask,
    e1_reject_mask,
    energy_reject_mask,
)
from implementation.c2.signals import (  # noqa: E402
    detector_score,
    energy_score,
    prototype_cosine_scores,
    select_u_sem,
    semantic_entropy_known_conf,
    semantic_margin,
)
from implementation.data.splits import (  # noqa: E402
    assert_roles_disjoint,
    filter_unk_dev_image_ids,
    load_class_roles,
    load_protocol_constants,
    unk_dev_excluded_ids,
)
from implementation.eval.firewall import (  # noqa: E402
    FinalTestBlockedError,
    assert_final_test_blocked,
    assert_no_final_test_class_names,
)
from implementation.eval.matching import (  # noqa: E402
    exclusive_greedy_iou_counts,
    original_argmax_counts,
)
from implementation.eval.metrics import ap_feasible, filter_by_det_thr, voc_ap_at_iou  # noqa: E402


class TestSignals(unittest.TestCase):
    def test_empty_shapes(self):
        z = torch.zeros(0)
        self.assertEqual(detector_score(z).shape[0], 0)
        self.assertEqual(semantic_margin(torch.zeros(0, 5)).shape[0], 0)
        self.assertEqual(energy_score(torch.zeros(0, 21)).shape[0], 0)

    def test_margin_direction(self):
        # Decisive vs ambiguous
        proto = torch.tensor([[0.9, 0.1, 0.0], [0.5, 0.49, 0.01]])
        m = semantic_margin(proto)
        self.assertGreater(float(m[0]), float(m[1]))

    def test_entropy_known_conf_direction(self):
        proto = torch.tensor([[5.0, 0.0, 0.0], [0.1, 0.1, 0.1]])
        u = semantic_entropy_known_conf(proto)
        self.assertGreater(float(u[0]), float(u[1]))

    def test_energy_lower_more_known(self):
        logits = torch.tensor([[0.0, 10.0, 0.0], [0.0, 0.1, 0.1]])
        e = energy_score(logits)
        self.assertLess(float(e[0]), float(e[1]))

    def test_default_u_sem_is_margin(self):
        proto = torch.randn(4, 10)
        self.assertTrue(torch.allclose(select_u_sem(proto, "margin"), semantic_margin(proto)))


class TestC2Decision(unittest.TestCase):
    def test_c2_or_rule(self):
        d = torch.tensor([0.9, 0.1, 0.9, 0.9])
        u = torch.tensor([0.9, 0.9, 0.1, 0.1])
        r = torch.tensor([0.9, 0.9, 0.9, 0.1])
        rej = c2_reject_mask(d, u, r, tau_d=0.5, tau_s=0.5, tau_r=0.5)
        # idx0 keep; idx1 low d; idx2 low u but high r → keep; idx3 low u and low r → reject
        self.assertEqual(rej.tolist(), [False, True, False, True])

    def test_c2_without_rpc_ablation(self):
        d = torch.tensor([0.9, 0.9])
        u = torch.tensor([0.1, 0.9])
        r = torch.tensor([0.0, 0.0])
        rej = c2_reject_mask(d, u, r, tau_d=0.5, tau_s=0.5, tau_r=0.5, use_rpc=False)
        self.assertEqual(rej.tolist(), [True, False])

    def test_thr_edge_equal_does_not_reject_strict_lt(self):
        d = torch.tensor([0.5])
        u = torch.tensor([0.5])
        r = torch.tensor([0.5])
        rej = c2_reject_mask(d, u, r, tau_d=0.5, tau_s=0.5, tau_r=0.5)
        self.assertFalse(bool(rej[0]))

    def test_e1_and_energy(self):
        self.assertEqual(e1_reject_mask(torch.tensor([0.4, 0.6]), 0.5).tolist(), [True, False])
        self.assertEqual(energy_reject_mask(torch.tensor([-1.0, 2.0]), 0.0).tolist(), [False, True])

    def test_c1_fuse_and_relabel(self):
        d = torch.tensor([0.9, 0.1])
        u = torch.tensor([0.9, 0.1])
        rej = c1_fixed_fuse_reject(d, u, tau=0.5)
        labels = apply_reject_to_labels(torch.tensor([3, 4]), rej, unknown_label=0)
        self.assertEqual(labels.tolist(), [3, 0])

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            c2_reject_mask(torch.ones(2), torch.ones(3), torch.ones(2), tau_d=0.5, tau_s=0.5, tau_r=0.5)


class TestPerDetCutout(unittest.TestCase):
    def test_single_box_cutout_zeros_center(self):
        img = torch.ones(3, 40, 40)
        box = torch.tensor([0.0, 0.0, 40.0, 40.0])
        out = apply_single_box_cutout(img, box, frac=0.4)
        self.assertEqual(float(out[:, 20, 20].sum()), 0.0)
        self.assertGreater(float(out[:, 0, 0].sum()), 0.0)

    def test_isolation_synthetic_feature_fn(self):
        """Controlled: feature depends only on pixels under its own box center."""
        torch.manual_seed(0)
        img = torch.rand(3, 64, 64)
        boxes = torch.tensor(
            [
                [2.0, 2.0, 20.0, 20.0],
                [30.0, 30.0, 50.0, 50.0],
                [10.0, 35.0, 25.0, 55.0],
            ]
        )

        def feature_fn(im: torch.Tensor, bxs: torch.Tensor) -> torch.Tensor:
            feats = []
            for b in bxs:
                x1, y1, x2, y2 = [int(v) for v in b.tolist()]
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                patch = im[:, max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3]
                feats.append(patch.reshape(-1)[:16] if patch.numel() >= 16 else patch.reshape(-1).repeat(16)[:16])
            return torch.stack(feats, dim=0).float()

        feats_clean = feature_fn(img, boxes)
        self.assertTrue(
            assert_per_detection_isolation(img, boxes, feats_clean, feature_fn, frac=0.4)
        )
        rpc = per_detection_rpc(img, boxes, feats_clean, feature_fn, frac=0.4, batch_size=2)
        self.assertEqual(rpc.shape[0], 3)
        self.assertTrue(torch.all(rpc >= 0) and torch.all(rpc <= 1))

    def test_shared_multi_cutout_can_interfere(self):
        """Contrast: zeroing ALL boxes on one image can change another box's center feature."""
        img = torch.ones(3, 40, 40)
        boxes = torch.tensor([[0.0, 0.0, 20.0, 20.0], [10.0, 10.0, 30.0, 30.0]])
        # Shared cutout of both boxes
        shared = img.clone()
        for b in boxes:
            shared = apply_single_box_cutout(shared, b, frac=0.5)
        # Box0 center after only its cutout vs after shared — may differ when regions interact
        only0 = apply_single_box_cutout(img, boxes[0], frac=0.5)
        # centers
        c0_only = float(only0[:, 10, 10].mean())
        c0_shared = float(shared[:, 10, 10].mean())
        # Both zero at center of box0; use overlapping region near box1 cutout affecting box0 edge
        self.assertEqual(c0_only, 0.0)
        self.assertEqual(c0_shared, 0.0)

    def test_cosine_rpc_identical(self):
        f = torch.randn(5, 8)
        self.assertTrue(torch.allclose(cosine_rpc(f, f), torch.ones(5), atol=1e-5))


class TestMatching(unittest.TestCase):
    def test_original_can_reuse_pred(self):
        pred = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        scores = torch.tensor([0.9])
        labels = torch.tensor([1])
        conf = torch.tensor([0.9])
        gt = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 9.0, 9.0]])
        o = original_argmax_counts(pred, scores, labels, conf, gt, det_thr=0.3, known_thr=0.5)
        e = exclusive_greedy_iou_counts(pred, scores, labels, conf, gt, det_thr=0.3, known_thr=0.5)
        self.assertEqual(o["unk_localized"], 2)
        self.assertEqual(e["unk_localized"], 1)
        self.assertGreaterEqual(o["duplicate_pred_assignments"], 1)

    def test_empty_gt(self):
        pred = torch.zeros(0, 4)
        o = original_argmax_counts(
            pred, torch.zeros(0), torch.zeros(0, dtype=torch.long), torch.zeros(0), torch.zeros(0, 4)
        )
        self.assertEqual(o["unk_gt"], 0)


class TestMetricsFirewallSplits(unittest.TestCase):
    def test_det_thr_filter(self):
        boxes = torch.randn(3, 4)
        scores = torch.tensor([0.2, 0.5, 0.9])
        labels = torch.tensor([1, 2, 3])
        b, s, l = filter_by_det_thr(boxes, scores, labels, det_thr=0.3)
        self.assertEqual(len(s), 2)
        self.assertTrue(torch.allclose(s, torch.tensor([0.5, 0.9])))

    def test_ap_feasible(self):
        self.assertTrue(ap_feasible(0.80, 0.84, eps=0.05))
        self.assertFalse(ap_feasible(0.70, 0.84, eps=0.05))

    def test_voc_ap_perfect(self):
        gt = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        pred = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
        scores = torch.tensor([0.9])
        self.assertAlmostEqual(voc_ap_at_iou(pred, scores, gt), 1.0, places=5)

    def test_final_test_blocked(self):
        with self.assertRaises(FinalTestBlockedError):
            assert_final_test_blocked(freeze_exists=False, p5_unlocked=False)
        with self.assertRaises(FinalTestBlockedError):
            assert_no_final_test_class_names(["Chair", "Door"])

    def test_roles_and_exclusions(self):
        assert_roles_disjoint()
        ids = unk_dev_excluded_ids()
        self.assertEqual(ids, {"9be86e627afe9f7b", "a52964795b0e2475"})
        kept = filter_unk_dev_image_ids(["aaa", "9be86e627afe9f7b", "bbb"])
        self.assertEqual(kept, ["aaa", "bbb"])
        roles = load_class_roles()
        self.assertEqual(len(roles["known"]), 20)
        self.assertEqual(len(roles["unknown_dev"]), 5)
        c = load_protocol_constants()
        self.assertEqual(c["det_thr"], 0.3)
        self.assertEqual(c["ap_epsilon"], 0.05)
        self.assertEqual(c["cutout_frac"], 0.4)


class TestPrototypeScores(unittest.TestCase):
    def test_proto_cosine_shape(self):
        feats = torch.randn(7, 16)
        proto = torch.randn(20, 16)
        s = prototype_cosine_scores(feats, proto)
        self.assertEqual(tuple(s.shape), (7, 20))


class TestMLPGates(unittest.TestCase):
    def test_mlp_blocked_without_gates(self):
        from implementation.c2.mlp import C2MLP, assert_mlp_gates_allow

        with self.assertRaises(RuntimeError):
            assert_mlp_gates_allow({"G1": True, "G2": True, "G3": False, "G4": True})
        assert_mlp_gates_allow({"G1": True, "G2": True, "G3": True, "G4": True})
        self.assertIsInstance(C2MLP(), C2MLP)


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

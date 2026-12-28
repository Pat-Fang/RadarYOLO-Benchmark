from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "06_scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate as E


class IouMatchingTests(unittest.TestCase):
    def test_iou_matrix_known_values_and_empty_inputs(self):
        boxes_a = np.array([[0, 0, 2, 2]], dtype=np.float32)
        boxes_b = np.array(
            [
                [1, 0, 3, 2],
                [2, 0, 4, 2],
                [0, 0, 2, 2],
            ],
            dtype=np.float32,
        )

        iou = E.iou_matrix(boxes_a, boxes_b)

        self.assertEqual(iou.shape, (1, 3))
        self.assertAlmostEqual(float(iou[0, 0]), 1.0 / 3.0, places=6)
        self.assertEqual(float(iou[0, 1]), 0.0)
        self.assertAlmostEqual(float(iou[0, 2]), 1.0, places=6)
        self.assertEqual(E.iou_matrix(np.zeros((0, 4)), boxes_b).shape, (0, 3))
        self.assertEqual(E.iou_matrix(boxes_a, np.zeros((0, 4))).shape, (1, 0))

    def test_greedy_match_uses_score_order_threshold_and_one_to_one(self):
        iou = np.array(
            [
                [0.90, 0.10, 0.00],
                [0.95, 0.00, 0.00],
                [0.00, 0.80, 0.00],
                [0.00, 0.00, 0.40],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.70, 0.90, 0.80, 1.00], dtype=np.float32)

        pred_idx, gt_idx = E.greedy_match(iou, scores, 0.5)

        self.assertEqual(pred_idx, [1, 2])
        self.assertEqual(gt_idx, [0, 1])

    def test_greedy_match_includes_exact_threshold_and_handles_empty(self):
        pred_idx, gt_idx = E.greedy_match(
            np.array([[0.5]], dtype=np.float32),
            np.array([0.1], dtype=np.float32),
            0.5,
        )
        self.assertEqual(pred_idx, [0])
        self.assertEqual(gt_idx, [0])

        pred_idx, gt_idx = E.greedy_match(
            np.zeros((0, 0), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            0.5,
        )
        self.assertEqual(pred_idx, [])
        self.assertEqual(gt_idx, [])

    def test_greedy_match_prefers_highest_iou_among_available_gts(self):
        iou = np.array(
            [
                [0.60, 0.80],
                [0.90, 0.00],
            ],
            dtype=np.float32,
        )
        scores = np.array([0.50, 0.90], dtype=np.float32)

        pred_idx, gt_idx = E.greedy_match(iou, scores, 0.5)

        self.assertEqual(pred_idx, [1, 0])
        self.assertEqual(gt_idx, [0, 1])


if __name__ == "__main__":
    unittest.main()

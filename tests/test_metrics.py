from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "06_scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import evaluate as E


def _gt_frame(scene, frame, boxes):
    return {
        "scene": scene,
        "source": "01",
        "primary_ship": "ship1",
        "split": "test",
        "frame": frame,
        "W": 10,
        "H": 10,
        "boxes": [{"xyxy": box} for box in boxes],
    }


def _pred_frame(scene, frame, boxes, scores):
    return {
        "scene": scene,
        "frame": frame,
        "boxes": boxes,
        "scores": scores,
    }


class RadarMetricsTests(unittest.TestCase):
    def test_eval_model_computes_pd_pfa_far_and_duplicate_counts(self):
        gt_frames = [
            _gt_frame("s1", 1, [[0, 0, 2, 2], [4, 4, 8, 8]]),
            _gt_frame("s1", 2, [[0, 0, 4, 4]]),
            _gt_frame("s2", 1, [[0, 0, 2, 2]]),
        ]
        frame_rows = [
            {
                "split": "test",
                "scene": "s1",
                "frame": 1,
                "gt_union_area": 20,
                "pfa_denominator": 80,
            },
            {
                "split": "test",
                "scene": "s1",
                "frame": 2,
                "gt_union_area": 16,
                "pfa_denominator": 84,
            },
            {
                "split": "test",
                "scene": "s2",
                "frame": 1,
                "gt_union_area": 4,
                "pfa_denominator": 96,
            },
        ]
        pred_frames = [
            _pred_frame(
                "s1",
                1,
                [
                    [0, 0, 2, 2],
                    [4, 4, 8, 8],
                    [0, 0, 2, 2],
                    [8, 8, 10, 10],
                ],
                [0.9, 0.8, 0.7, 0.6],
            ),
            _pred_frame(
                "s1",
                2,
                [[0, 0, 4, 4], [5, 5, 9, 9]],
                [0.2, 0.3],
            ),
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            dataset_dir = root / "03_dataset"
            manifest_dir = root / "01_manifest"
            out_dir = root / "05_eval" / "toy"
            dataset_dir.mkdir(parents=True)
            manifest_dir.mkdir(parents=True)

            (dataset_dir / "fullframe_gt.json").write_text(
                json.dumps({"frames": gt_frames}, ensure_ascii=False),
                encoding="utf-8",
            )
            with open(
                manifest_dir / "frames.csv",
                "w",
                encoding="utf-8-sig",
                newline="",
            ) as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        "split",
                        "scene",
                        "frame",
                        "gt_union_area",
                        "pfa_denominator",
                    ],
                )
                writer.writeheader()
                writer.writerows(frame_rows)

            pred_path = root / "predictions_fullframe.json"
            pred_path.write_text(
                json.dumps(
                    {"settings": {"conf": 0.25}, "frames": pred_frames},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            with patch.multiple(
                E.C,
                WORKSPACE=root,
                DATASET_DIR=dataset_dir,
                MANIFEST_DIR=manifest_dir,
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    result = E.eval_model("toy", pred_path, out_dir, split="test")

            self.assertTrue((out_dir / "metrics.json").is_file())
            self.assertTrue((out_dir / "per_frame.csv").is_file())
            self.assertTrue((out_dir / "per_scene.csv").is_file())
            self.assertTrue((out_dir / "metrics_by_conf.csv").is_file())

        self.assertEqual(result["n_frames"], 3)
        self.assertEqual(result["missing_pred_frames"], 1)
        self.assertEqual(result["n_gt_total"], 4)
        self.assertEqual(result["n_pred_total"], 6)
        self.assertEqual(result["pd_hits"], 3)
        self.assertEqual(result["tp_1to1"], 3)
        self.assertEqual(result["fp"], 2)
        self.assertEqual(result["duplicates"], 1)
        self.assertEqual(result["pfa_denominator"], 260)
        self.assertAlmostEqual(result["pd"], 3.0 / 4.0)
        self.assertAlmostEqual(result["pfa"], 2.0 / 260.0)
        self.assertAlmostEqual(result["far"], 2.0 / 3.0)


if __name__ == "__main__":
    unittest.main()

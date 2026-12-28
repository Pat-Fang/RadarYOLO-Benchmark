from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "06_scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import common as C


def _gt_row(xyxy, tid="1", box_type="ST"):
    return {
        "type": box_type,
        "tid": tid,
        "xyxy": [float(value) for value in xyxy],
        "angle_box": [0.0, 1.0, 0.0, 1.0],
        "center": None,
        "clipped": False,
    }


def _synthetic_iq():
    width, height = 20, 20
    db = np.full((width, height), 10.0, dtype=np.float32)
    db[10:12, 8:10] = 50.0
    return {"W": width, "H": height, "db": db}


class GtSelectionTests(unittest.TestCase):
    def test_single_row_and_different_ids_stay_separate(self):
        rows = [
            _gt_row([0, 0, 10, 10], tid="A"),
            _gt_row([2, 2, 8, 8], tid="B", box_type="AT"),
        ]

        selected = C.select_gt_boxes(rows)

        self.assertEqual(len(selected), 2)
        self.assertEqual({box["tid"] for box in selected}, {"A", "B"})
        self.assertTrue(all(box["sel_mode"] == "single" for box in selected))
        self.assertEqual(selected[0]["xyxy"], [0.0, 0.0, 10.0, 10.0])
        self.assertEqual(selected[1]["xyxy"], [2.0, 2.0, 8.0, 8.0])

    def test_overlapping_same_id_keeps_smallest_area(self):
        rows = [
            _gt_row([0, 0, 10, 10], tid="7"),
            _gt_row([2, 3, 6, 7], tid="7"),
        ]

        selected = C.select_gt_boxes(rows, iq=_synthetic_iq())

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["tid"], "7")
        self.assertEqual(selected[0]["sel_mode"], "min")
        self.assertEqual(selected[0]["sel_idx"], 1)
        self.assertEqual(selected[0]["n_candidates"], 2)
        self.assertEqual(selected[0]["xyxy"], [2.0, 3.0, 6.0, 7.0])

    def test_disjoint_same_id_keeps_highest_peak_echo(self):
        rows = [
            _gt_row([0, 0, 2, 2], tid="9"),
            _gt_row([10, 10, 12, 12], tid="9"),
        ]

        selected = C.select_gt_boxes(rows, iq=_synthetic_iq())

        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]["sel_mode"], "peak")
        self.assertEqual(selected[0]["sel_idx"], 1)
        self.assertEqual(selected[0]["xyxy"], [10.0, 10.0, 12.0, 12.0])
        self.assertEqual(selected[0]["peak_db"], 50.0)

    def test_unkeyed_rows_are_not_merged(self):
        rows = [
            _gt_row([0, 0, 2, 2], tid=""),
            _gt_row([3, 3, 5, 5], tid=""),
        ]

        selected = C.select_gt_boxes(rows, iq=_synthetic_iq())

        self.assertEqual(len(selected), 2)
        self.assertTrue(all(box["sel_mode"] == "single" for box in selected))

    def test_read_gt_rows_maps_angle_range_and_ignores_cdt(self):
        fieldnames = [
            "帧序号",
            "目标类型",
            "目标编号",
            "目标方位(°)",
            "目标距离(米)",
            "角度修正(°)",
            "[外接矩形]起始角度(°)",
            "[外接矩形]结束角度(°)",
            "[外接矩形]起始距离(米)",
            "[外接矩形]结束距离(米)",
        ]
        rows = [
            {
                "帧序号": "1",
                "目标类型": "ST",
                "目标编号": "42",
                "目标方位(°)": "5",
                "目标距离(米)": "101",
                "角度修正(°)": "0",
                "[外接矩形]起始角度(°)": "1",
                "[外接矩形]结束角度(°)": "3",
                "[外接矩形]起始距离(米)": "100",
                "[外接矩形]结束距离(米)": "102",
            },
            {
                "帧序号": "1",
                "目标类型": "CDT",
                "目标编号": "-1",
                "目标方位(°)": "5",
                "目标距离(米)": "101",
                "角度修正(°)": "0",
                "[外接矩形]起始角度(°)": "",
                "[外接矩形]结束角度(°)": "",
                "[外接矩形]起始距离(米)": "",
                "[外接矩形]结束距离(米)": "",
            },
            {
                "帧序号": "2",
                "目标类型": "ST",
                "目标编号": "99",
                "目标方位(°)": "5",
                "目标距离(米)": "101",
                "角度修正(°)": "0",
                "[外接矩形]起始角度(°)": "1",
                "[外接矩形]结束角度(°)": "3",
                "[外接矩形]起始距离(米)": "100",
                "[外接矩形]结束距离(米)": "102",
            },
        ]
        iq = {
            "W": 10,
            "H": 10,
            "r0": 100,
            "rlo": 99.7,
            "rhi": 105.7,
            "az_deg": np.linspace(0.0, 9.0, 10),
            "az_edges": np.linspace(-0.5, 9.5, 11),
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "CutDataTarget.csv"
            with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)

            result = C.read_gt_rows(csv_path, 1, iq)

        self.assertEqual(result["n_total"], 2)
        self.assertEqual(result["n_cdt"], 1)
        self.assertEqual(result["n_bad_box"], 0)
        self.assertEqual(len(result["marks"]), 2)
        self.assertEqual(len(result["rows"]), 1)
        self.assertEqual(result["rows"][0]["tid"], "42")
        np.testing.assert_allclose(
            result["rows"][0]["xyxy"],
            [1.5, 10.0 - (102.0 - 99.7) / 0.6, 3.5, 9.5],
            rtol=0.0,
            atol=1e-9,
        )


if __name__ == "__main__":
    unittest.main()

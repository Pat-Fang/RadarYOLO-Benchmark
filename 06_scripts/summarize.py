# -*- coding: utf-8 -*-
"""Collect per-model results into the single benchmark summary table.

Inputs per model (all relative to the workspace):
  04_models/<model>/train/train_meta.json
  04_models/<model>/val_test_metrics.json        (Ultralytics default val on test)
  04_models/<model>/predict_meta.json            (full-frame default predict)
  05_eval/<model>/metrics.json                   (Pd/Pfa/FAR + full-frame COCO)

Outputs:
  05_eval/summary_main.csv
  05_eval/summary_main.md
  05_eval/summary_all_fields.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

DEFAULT_MODELS = ["yolov8n", "yolov10n", "yolo11n", "yolo12n", "yolo26n"]


def _read_json(path: Path) -> Optional[Dict]:
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _fmt(x, nd=4):
    if x is None:
        return "NA"
    if isinstance(x, float):
        if math.isnan(x):
            return "NA"
        return ("%." + str(nd) + "f") % x
    return str(x)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    rows: List[Dict] = []
    all_fields: Dict[str, Dict] = {}
    for model in models:
        root = C.WORKSPACE / "04_models" / model
        train = _read_json(root / "train" / "train_meta.json") or {}
        val = _read_json(root / ("val_%s_metrics.json" % args.split)) or {}
        pred = _read_json(root / "predict_meta.json") or {}
        ev = _read_json(C.WORKSPACE / "05_eval" / model / "metrics.json") or {}
        speed = val.get("speed_ms_per_image", {}) or {}
        pfa = ev.get("pfa")
        row = {
            "model": model,
            "params_M": train.get("params_M", val.get("params_M")),
            "gflops_1024": train.get("gflops_1024", val.get("gflops_1024")),
            "epochs": train.get("epochs"),
            "batch": train.get("batch"),
            "imgsz": train.get("imgsz", val.get("settings", {}).get("imgsz")),
            "seed": train.get("seed"),
            "val_split": args.split,
            "precision": val.get("precision"),
            "recall": val.get("recall"),
            "f1": val.get("f1"),
            "ap50": val.get("accuracy", {}).get("ap50"),
            "map50_95": val.get("accuracy", {}).get("map50_95"),
            "pd": ev.get("pd"),
            "pfa": pfa,
            "pfa_per_million": (pfa * 1e6) if isinstance(pfa, (int, float)) and not math.isnan(pfa) else None,
            "far": ev.get("far"),
            "fp": ev.get("fp"),
            "duplicates": ev.get("duplicates"),
            "gt_total": ev.get("n_gt_total"),
            "pd_hits": ev.get("pd_hits"),
            "pfa_denominator": ev.get("pfa_denominator"),
            "pred_total": ev.get("n_pred_total"),
            "n_frames": ev.get("n_frames"),
            "inference_ms_per_tile": speed.get("inference"),
            "fps_tile": val.get("inference_fps_tile"),
            "predict_conf": pred.get("settings", {}).get("conf"),
            "predict_iou": pred.get("settings", {}).get("iou"),
            "fullframe_ap50": ev.get("fullframe_coco", {}).get("ap50"),
            "fullframe_map50_95": ev.get("fullframe_coco", {}).get("map50_95"),
            "fullframe_precision_conf": ev.get("fullframe_coco", {}).get("precision_default_conf"),
            "fullframe_recall_conf": ev.get("fullframe_coco", {}).get("recall_default_conf"),
            "fullframe_f1_conf": ev.get("fullframe_coco", {}).get("f1_default_conf"),
            "train_elapsed_sec": train.get("elapsed_sec"),
            "predict_elapsed_sec": pred.get("elapsed_sec"),
            "best_weights": train.get("best_weights"),
        }
        rows.append(row)
        all_fields[model] = {
            "train": train,
            "val": val,
            "predict": pred,
            "eval": ev,
        }

    out_dir = C.WORKSPACE / "05_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise RuntimeError("no models found")
    with open(out_dir / "summary_main.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Compact markdown table (test split).
    md_cols = [
        ("model", "Model"),
        ("params_M", "Params(M)"),
        ("gflops_1024", "GFLOPs@1024"),
        ("precision", "P"),
        ("recall", "R"),
        ("f1", "F1"),
        ("ap50", "AP@0.5"),
        ("map50_95", "mAP@0.5:0.95"),
        ("pd", "Pd"),
        ("pfa_per_million", "Pfa(×1e-6)"),
        ("far", "FAR"),
        ("fp", "FP"),
        ("duplicates", "重复框"),
        ("inference_ms_per_tile", "推理ms/tile"),
    ]
    lines = [
        "| " + " | ".join(h for _, h in md_cols) + " |",
        "|" + "|".join(["---"] * len(md_cols)) + "|",
    ]
    for r in rows:
        vals = []
        for k, _ in md_cols:
            v = r.get(k)
            if k == "pfa_per_million":
                vals.append(("%.3f" % v) if isinstance(v, (int, float)) else "NA")
            elif k in ("params_M", "gflops_1024", "inference_ms_per_tile"):
                vals.append(_fmt(v, 2))
            elif k in ("pd", "pfa", "far", "precision", "recall", "f1", "ap50", "map50_95"):
                vals.append(_fmt(v, 4))
            else:
                vals.append(_fmt(v, 0))
        lines.append("| " + " | ".join(vals) + " |")
    md = (
        "# 雷达目标 YOLO 检测基准 —— 总表（split=%s）\n\n" % args.split
        + "P/R/F1/AP/mAP 为 Ultralytics 默认 `val` 输出；Pd/Pfa/FAR 为默认整帧 `predict`"
        "（conf=0.25, iou=0.7）按雷达口径统计。Pfa 分母 = Σ(每帧 W×H − GT 并集面积)。\n\n"
        + "\n".join(lines)
        + "\n"
    )
    with open(out_dir / "summary_main.md", "w", encoding="utf-8", newline="\n") as f:
        f.write(md)
    with open(out_dir / "summary_all_fields.json", "w", encoding="utf-8") as f:
        json.dump(all_fields, f, ensure_ascii=False, indent=2)
    print(md)
    print("wrote", out_dir / "summary_main.csv")


if __name__ == "__main__":
    main()

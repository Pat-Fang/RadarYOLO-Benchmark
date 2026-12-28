# -*- coding: utf-8 -*-
"""Run Ultralytics default validation on a split (tile level) for CV metrics.

Only data/split/imgsz/batch/device/workers/project/name are set; all other
validation settings stay at Ultralytics defaults.  AP@0.5, mAP@0.5:0.95 and
P/R are the framework's own output and are the official CV numbers for the
benchmark table.

Outputs:
  04_models/<model>/val_<split>/            Ultralytics val run dir (plots, etc.)
  04_models/<model>/val_<split>_metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights", default="", help="default: 04_models/<model>/train/weights/best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="0")
    ap.add_argument("--dataset-yaml", default="")
    args = ap.parse_args()

    weights = (
        Path(args.weights)
        if args.weights
        else C.WORKSPACE / "04_models" / args.model / "train" / "weights" / "best.pt"
    ).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    dataset_yaml = Path(args.dataset_yaml) if args.dataset_yaml else C.DATASET_DIR / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise FileNotFoundError(dataset_yaml)
    model_root = C.WORKSPACE / "04_models" / args.model
    run_name = "val_%s" % args.split

    import ultralytics
    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(str(weights))
    metrics = model.val(
        data=str(dataset_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(model_root),
        name=run_name,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    results_dict = {str(k): float(v) for k, v in metrics.results_dict.items()}
    p = float(results_dict.get("metrics/precision(B)", 0.0))
    r = float(results_dict.get("metrics/recall(B)", 0.0))
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    speed = {str(k): float(v) for k, v in metrics.speed.items()} if hasattr(metrics, "speed") else {}
    fps_inference = (1000.0 / speed["inference"]) if speed.get("inference") else None

    per_iou_ap = None
    try:
        box = metrics.box
        per_iou_ap = {
            "ap50": float(box.map50),
            "map50_95": float(box.map),
            "mp": float(box.mp),
            "mr": float(box.mr),
            "maps": [float(x) for x in box.maps],
        }
    except Exception:
        pass

    params_m = None
    gflops = None
    try:
        from ultralytics.utils.torch_utils import get_flops, get_num_params

        params_m = round(get_num_params(model.model) / 1e6, 3)
        gf = get_flops(model.model, imgsz=args.imgsz)
        gflops = round(float(gf), 2) if gf else None
    except Exception:
        pass

    try:
        weights_rel = weights.relative_to(C.WORKSPACE).as_posix()
    except ValueError:
        weights_rel = weights.as_posix()
    out = {
        "model": args.model,
        "split": args.split,
        "weights": weights_rel,
        "framework": "ultralytics",
        "ultralytics_version": ultralytics.__version__,
        "settings": {
            "data": str(dataset_yaml),
            "split": args.split,
            "imgsz": args.imgsz,
            "batch": args.batch,
            "workers": args.workers,
            "device": args.device,
            "other_args": "Ultralytics val defaults unchanged",
        },
        "results_dict": results_dict,
        "precision": p,
        "recall": r,
        "f1": f1,
        "accuracy": {
            "ap50": results_dict.get("metrics/mAP50(B)"),
            "map50_95": results_dict.get("metrics/mAP50-95(B)"),
        },
        "per_iou_ap": per_iou_ap,
        "speed_ms_per_image": speed,
        "inference_fps_tile": round(fps_inference, 2) if fps_inference else None,
        "params_M": params_m,
        "gflops_1024": gflops,
        "save_dir": str((model_root / run_name).relative_to(C.WORKSPACE).as_posix()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_path = model_root / ("val_%s_metrics.json" % args.split)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

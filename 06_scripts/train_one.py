# -*- coding: utf-8 -*-
"""Train one Ultralytics YOLO model with the locked benchmark configuration.

Locked benchmark settings:
  * COCO-pretrained weights ({model}.pt), single class (nc=1), imgsz=1024,
    batch=8 (fixed, no auto batch), identical epoch count for all models,
    seed=0, all other Ultralytics training defaults unchanged.

Layout (one folder per model):
  04_models/<model>/train/            Ultralytics run dir (weights, results.csv, args.yaml, plots)
  04_models/<model>/train/train_meta.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def _parse_last_row(results_csv: Path) -> dict:
    if not results_csv.is_file():
        return {}
    rows = []
    with open(results_csv, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    if not rows:
        return {}
    return {k.strip(): v for k, v in rows[-1].items()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="e.g. yolov8n, yolov10n, yolo11n, yolo12n, yolo26n")
    ap.add_argument("--weights", default="", help="default: <model>.pt (COCO pretrained, auto-download)")
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8, help="Ultralytics default = 8")
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="train", help="run subdir name under 04_models/<model>/")
    ap.add_argument("--patience", type=int, default=None, help="do not override unless given")
    ap.add_argument("--force", action="store_true", help="allow overwriting an existing run directory")
    ap.add_argument("--resume", action="store_true", help="resume an interrupted run from weights/last.pt")
    ap.add_argument("--dataset-yaml", default="", help="default: 03_dataset/dataset.yaml")
    args = ap.parse_args()

    model_root = C.WORKSPACE / "04_models" / args.model
    run_dir = model_root / args.name
    meta_path = run_dir / "train_meta.json"
    if meta_path.exists() and not args.force:
        raise FileExistsError(
            "%s already completed (train_meta.json exists); use --force to retrain" % run_dir
        )
    if not args.resume and (run_dir / "weights" / "best.pt").exists() and not args.force:
        raise FileExistsError(
            "%s already has weights/best.pt; use --force to retrain or --resume to continue"
            % run_dir
        )
    model_root.mkdir(parents=True, exist_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    dataset_yaml = Path(args.dataset_yaml) if args.dataset_yaml else C.DATASET_DIR / "dataset.yaml"
    if not dataset_yaml.is_file():
        raise FileNotFoundError(dataset_yaml)
    weights = args.weights or ("%s.pt" % args.model)

    from ultralytics import YOLO

    t0 = time.time()
    if args.resume:
        last_ckpt = run_dir / "weights" / "last.pt"
        if not last_ckpt.is_file():
            raise FileNotFoundError("resume requested but missing: %s" % last_ckpt)
        model = YOLO(str(last_ckpt))
        model.train(resume=True)
    else:
        model = YOLO(weights)
        train_kwargs = dict(
            data=str(dataset_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            seed=args.seed,
            workers=args.workers,
            device=args.device,
            project=str(model_root),
            name=args.name,
            exist_ok=True,
            pretrained=True,
            verbose=True,
        )
        if args.patience is not None:
            train_kwargs["patience"] = args.patience
        model.train(**train_kwargs)
    trainer = model.trainer
    save_dir = Path(trainer.save_dir)
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"

    params_m = None
    gflops = None
    try:
        from ultralytics.utils.torch_utils import get_flops, get_num_params

        params_m = round(get_num_params(model.model) / 1e6, 3)
        gf = get_flops(model.model, imgsz=args.imgsz)
        gflops = round(float(gf), 2) if gf else None
    except Exception as e:  # pragma: no cover - informational only
        print("[train_one] info failed: %s" % e, flush=True)

    meta = {
        "model": args.model,
        "name": args.name,
        "resumed": bool(args.resume),
        "pretrained_weights": weights,
        "data_yaml": str(dataset_yaml),
        "epochs": args.epochs,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "seed": args.seed,
        "workers": args.workers,
        "device": args.device,
        "patience": args.patience if args.patience is not None else "default(100)",
        "other_args": "Ultralytics defaults unchanged",
        "save_dir": save_dir.relative_to(C.WORKSPACE).as_posix(),
        "best_weights": best.relative_to(C.WORKSPACE).as_posix() if best.exists() else None,
        "last_weights": last.relative_to(C.WORKSPACE).as_posix() if last.exists() else None,
        "params_M": params_m,
        "gflops_1024": gflops,
        "elapsed_sec": round(time.time() - t0, 1),
        "final_results_row": _parse_last_row(save_dir / "results.csv"),
    }
    with open(save_dir / "train_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

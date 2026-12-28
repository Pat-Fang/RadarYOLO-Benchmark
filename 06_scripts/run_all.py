# -*- coding: utf-8 -*-
"""One-command pipeline driver for the radar YOLO benchmark.

Examples:
  python 06_scripts/run_all.py preview --workers 8
  python 06_scripts/run_all.py build --workers 8
  python 06_scripts/run_all.py train --epochs 20
  python 06_scripts/run_all.py predict
  python 06_scripts/run_all.py all --epochs 20

Stages:
  preview : render numbered GT previews (IQ_2035 jet RGB) for manual review
  build   : parse IQ_2035 + render jet RGB 1024 tiles + YOLO labels + manifests
  train   : train each model (batch=8, imgsz=1024, seed=0, other Ultralytics defaults)
  predict : default val (AP/P/R) + default full-frame predict (Pd/Pfa/FAR) + evaluate
  evaluate: recompute 05_eval from saved full-frame predictions (no GPU needed)
  summary : write 05_eval/summary_main.csv / .md
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

DEFAULT_MODELS = ["yolov8n", "yolov10n", "yolo11n", "yolo12n", "yolo26n"]
SCRIPTS = Path(__file__).resolve().parent


def run(cmd: List[str]) -> None:
    print("\n>>> " + " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(C.WORKSPACE))


def pretrained_arg(model: str) -> str:
    p = C.WORKSPACE / "weights" / "pretrained" / (model + ".pt")
    return str(p) if p.is_file() else (model + ".pt")


def ensure_amp_weight() -> None:
    """check_amp() looks for <cwd>/weights/yolo26n.pt; place our copy there."""
    src = C.WORKSPACE / "weights" / "pretrained" / "yolo26n.pt"
    dst = C.WORKSPACE / "weights" / "yolo26n.pt"
    if src.is_file() and not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        print("[run_all] copied AMP check weights ->", dst)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=["preview", "build", "train", "predict", "evaluate", "summary", "all"])
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    ap.add_argument("--epochs", type=int, default=0, help="required for train/all")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--split", default="test")
    ap.add_argument("--force", action="store_true", help="retrain even if best.pt exists")
    ap.add_argument("--with-build", action="store_true", help="for stage=all: also run build")
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    py = sys.executable

    def stage_preview() -> None:
        run([py, str(SCRIPTS / "make_previews.py"), "--workers", str(args.workers)])

    def stage_build() -> None:
        run([py, str(SCRIPTS / "build_tiles.py"), "--workers", str(args.workers)])

    def stage_train() -> None:
        if args.epochs <= 0:
            raise SystemExit("--epochs must be > 0 for train/all")
        ensure_amp_weight()
        for model in models:
            model_root = C.WORKSPACE / "04_models" / model
            done = (model_root / "train" / "train_meta.json").is_file()
            if done and not args.force:
                print("[run_all] skip train %s (train_meta.json exists; use --force to retrain)" % model)
                continue
            cmd = [
                py,
                str(SCRIPTS / "train_one.py"),
                "--model", model,
                "--weights", pretrained_arg(model),
                "--epochs", str(args.epochs),
                "--batch", str(args.batch),
                "--imgsz", str(args.imgsz),
                "--seed", str(args.seed),
                "--workers", str(args.workers),
            ]
            if (model_root / "train" / "weights" / "last.pt").is_file() and not args.force:
                cmd.append("--resume")
                print("[run_all] resuming interrupted training for %s" % model)
            run(cmd)

    def stage_predict() -> None:
        for model in models:
            best = C.WORKSPACE / "04_models" / model / "train" / "weights" / "best.pt"
            if not best.is_file():
                print("[run_all] skip predict %s (missing %s)" % (model, best))
                continue
            val_json = C.WORKSPACE / "04_models" / model / ("val_%s_metrics.json" % args.split)
            if not val_json.is_file():
                run([
                    py, str(SCRIPTS / "val_one.py"),
                    "--model", model, "--split", args.split,
                    "--batch", str(args.batch), "--imgsz", str(args.imgsz),
                    "--workers", str(args.workers),
                ])
            run([
                py, str(SCRIPTS / "predict_fullframe.py"),
                "--model", model, "--split", args.split,
                "--imgsz", str(args.imgsz),
            ])
            run([py, str(SCRIPTS / "evaluate.py"), "--model", model, "--split", args.split])

    def stage_evaluate() -> None:
        for model in models:
            pred = C.WORKSPACE / "04_models" / model / "predictions_fullframe.json"
            if not pred.is_file():
                print("[run_all] skip evaluate %s (missing predictions)" % model)
                continue
            run([py, str(SCRIPTS / "evaluate.py"), "--model", model, "--split", args.split])

    def stage_summary() -> None:
        run([py, str(SCRIPTS / "summarize.py"), "--models", ",".join(models), "--split", args.split])

    if args.stage == "preview":
        stage_preview()
    elif args.stage == "build":
        stage_build()
    elif args.stage == "train":
        stage_train()
    elif args.stage == "predict":
        stage_predict()
    elif args.stage == "evaluate":
        stage_evaluate()
    elif args.stage == "summary":
        stage_summary()
    elif args.stage == "all":
        if args.with_build:
            stage_build()
        stage_train()
        stage_predict()
        stage_summary()


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Package the workspace for reproduction on another machine.

Modes:
  eval  : minimum needed to recompute every metric without GPU
          (scripts, docs, manifests, splits, full-frame GT, saved predictions,
          val metrics, eval outputs, preview index tables, checksums).
  train : eval + dataset images/labels + pretrained initial weights
          (enough to retrain on a GPU; tens of GB of PNG tiles).
  all   : train + model training outputs (best.pt, results, args, etc.)
          + numbered preview PNGs.

Example:
  python 06_scripts/pack_repro.py --mode eval
  python 06_scripts/pack_repro.py --mode train --out dist/radar_benchmark_train.zip
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from typing import Iterable, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

EVAL_PATTERNS = [
    "README.md",
    "README.en.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "requirements.txt",
    "docs/*",
    "SHA256SUMS.txt",
    "00_docs/*",
    "06_scripts/*",
    "01_manifest/*.csv",
    "01_manifest/*.json",
    "01_manifest/scene_meta/*.json",
    "02_rendered/previews/*.csv",
    "02_rendered/previews/*.json",
    "02_rendered/previews/*.md",
    "03_dataset/splits/*",
    "03_dataset/dataset.yaml",
    "03_dataset/fullframe_gt.json",
    "04_models/*/predictions_fullframe.json",
    "04_models/*/predict_meta.json",
    "04_models/*/val_*_metrics.json",
    "04_models/*/train/train_meta.json",
    "04_models/*/train/args.yaml",
    "04_models/*/train/results.csv",
    "05_eval/*.csv",
    "05_eval/*.json",
    "05_eval/*.md",
    "05_eval/*/*.csv",
    "05_eval/*/*.json",
]
PREVIEW_PNG_PATTERNS = [
    "02_rendered/previews/*.png",
]
TRAIN_EXTRA_PATTERNS = [
    "03_dataset/images/*/*.png",
    "03_dataset/labels/*/*.txt",
    "03_dataset/labels/*.cache",
    "weights/pretrained/*.pt",
    "04_models/*/train/weights/*.pt",
]


def collect(patterns: Iterable[str]) -> List[Path]:
    seen = set()
    out: List[Path] = []
    for pat in patterns:
        for p in C.WORKSPACE.glob(pat):
            if p.is_file():
                rp = p.relative_to(C.WORKSPACE).as_posix()
                if rp not in seen:
                    seen.add(rp)
                    out.append(p)
    out.sort(key=lambda p: p.relative_to(C.WORKSPACE).as_posix())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["eval", "train", "all"], default="eval")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    if args.mode == "eval":
        patterns = EVAL_PATTERNS
    elif args.mode == "train":
        patterns = EVAL_PATTERNS + TRAIN_EXTRA_PATTERNS
    else:
        patterns = EVAL_PATTERNS + TRAIN_EXTRA_PATTERNS + PREVIEW_PNG_PATTERNS + ["01_manifest/*"]
    files = collect(patterns)
    out = Path(args.out) if args.out else C.WORKSPACE / "dist" / ("radar_yolo_benchmark_%s.zip" % args.mode)
    out.parent.mkdir(parents=True, exist_ok=True)
    total = sum(p.stat().st_size for p in files)
    print("packing %d files, %.2f GB -> %s" % (len(files), total / 1e9, out), flush=True)
    stored_ext = {".png", ".jpg", ".jpeg", ".pt", ".zip", ".gz", ".npz", ".cache"}
    done = 0
    done_bytes = 0
    with zipfile.ZipFile(out, "w", allowZip64=True) as zf:
        for p in files:
            rel = p.relative_to(C.WORKSPACE).as_posix()
            comp = zipfile.ZIP_STORED if p.suffix.lower() in stored_ext else zipfile.ZIP_DEFLATED
            zf.write(p, arcname="RadarYOLO_Benchmark/" + rel, compress_type=comp, compresslevel=1 if comp == zipfile.ZIP_DEFLATED else None)
            done += 1
            done_bytes += p.stat().st_size
            if done % 5000 == 0 or done == len(files):
                print("  %d/%d files (%.2f/%.2f GB)" % (done, len(files), done_bytes / 1e9, total / 1e9), flush=True)
    print("done:", out, "size %.2f GB" % (out.stat().st_size / 1e9))


if __name__ == "__main__":
    main()

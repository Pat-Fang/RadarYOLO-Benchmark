# -*- coding: utf-8 -*-
"""Validate dataset manifests, labels, full-frame GT and (optionally) images.

Usage:
  python 06_scripts/verify_dataset.py                 # fast structural checks
  python 06_scripts/verify_dataset.py --sample-images 50   # decode N random tiles
  python 06_scripts/verify_dataset.py --all-images         # decode all 65k tiles
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample-images", type=int, default=0)
    ap.add_argument("--all-images", action="store_true")
    args = ap.parse_args()
    problems = []

    with open(C.MANIFEST_DIR / "frames.csv", encoding="utf-8-sig", newline="") as f:
        frames = list(csv.DictReader(f))
    with open(C.MANIFEST_DIR / "tiles_index.csv", encoding="utf-8-sig", newline="") as f:
        tiles = list(csv.DictReader(f))
    with open(C.DATASET_DIR / "fullframe_gt.json", encoding="utf-8") as f:
        gt = json.load(f)

    gt_total = sum(len(x["boxes"]) for x in gt["frames"])
    print(
        "frames=%d tiles=%d gt_frames=%d gt_boxes=%d"
        % (len(frames), len(tiles), len(gt["frames"]), gt_total)
    )
    if len(frames) != 20084:
        problems.append("frames != 20084")
    if len(gt["frames"]) != len(frames):
        problems.append("fullframe_gt frames != frames.csv")
    if sum(int(r["n_tiles"]) for r in frames) != len(tiles):
        problems.append("sum(n_tiles) != tiles_index rows")
    if sum(int(r["n_gt"]) for r in frames) != gt_total:
        problems.append("sum(n_gt) != fullframe_gt boxes")
    if len(set(t["tile_id"] for t in tiles)) != len(tiles):
        problems.append("duplicate tile_id")

    # Per-frame GT count consistency between frames.csv and fullframe_gt.json.
    frame_gt_count = {(x["scene"], int(x["frame"])): len(x["boxes"]) for x in gt["frames"]}
    for r in frames:
        key = (r["scene"], int(r["frame"]))
        if frame_gt_count.get(key) != int(r["n_gt"]):
            problems.append("frame n_gt mismatch: %s" % (key,))
            if len(problems) > 20:
                break

    for sp in ("train", "val", "test"):
        fs = [r for r in frames if r["split"] == sp]
        ts = [r for r in tiles if r["split"] == sp]
        n_gt = sum(int(r["n_gt"]) for r in fs)
        n_pfa = sum(int(r["pfa_denominator"]) for r in fs)
        img_dir = C.IMAGES_DIR / sp
        lbl_dir = C.LABELS_DIR / sp
        n_img = sum(1 for _ in img_dir.glob("*.png"))
        n_lbl = sum(1 for _ in lbl_dir.glob("*.txt"))
        print(
            "%s frames=%d tiles=%d gt=%d pfa_den=%d files_img=%d files_lbl=%d"
            % (sp, len(fs), len(ts), n_gt, n_pfa, n_img, n_lbl)
        )
        if len(ts) != n_img or len(ts) != n_lbl:
            problems.append("%s file count mismatch" % sp)

    # Check every tile has image + label; label format and box count.
    bad_lbl = 0
    for t in tiles:
        img_p = C.DATASET_DIR / t["image_rel"]
        lbl_p = C.DATASET_DIR / t["label_rel"]
        if not img_p.is_file() or not lbl_p.is_file():
            problems.append("missing tile file: %s" % t["tile_id"])
            continue
        lines = [ln.strip() for ln in open(lbl_p, encoding="ascii") if ln.strip()]
        if len(lines) != int(t["n_boxes"]):
            bad_lbl += 1
        for ln in lines:
            parts = ln.split()
            if len(parts) != 5 or parts[0] != "0":
                bad_lbl += 1
                continue
            vals = [float(x) for x in parts[1:]]
            if any(v < 0 or v > 1 for v in vals):
                bad_lbl += 1
    if bad_lbl:
        problems.append("bad label lines/tiles: %d" % bad_lbl)
    print("label checks done; bad=%d" % bad_lbl)

    # Full-frame GT bounds in portrait pixels: x in [0, W], y in [0, H].
    bad_gt = 0
    for fr in gt["frames"]:
        W, H = int(fr["W"]), int(fr["H"])
        for b in fr["boxes"]:
            x0, y0, x1, y1 = b["xyxy"]
            if not (0 <= x0 < x1 <= W + 1e-6 and 0 <= y0 < y1 <= H + 1e-6):
                bad_gt += 1
    if bad_gt:
        problems.append("GT boxes outside frame: %d" % bad_gt)
    print("GT bounds check done; bad=%d" % bad_gt)

    # Optional image decode checks (color RGB, 1024x1024, zero padding).
    n_check = len(tiles) if args.all_images else max(0, args.sample_images)
    if n_check:
        import cv2
        import numpy as np

        rng = random.Random(0)
        sample = tiles if args.all_images else rng.sample(tiles, min(n_check, len(tiles)))
        bad_img = 0
        for t in sample:
            im = cv2.imread(str(C.DATASET_DIR / t["image_rel"]), cv2.IMREAD_UNCHANGED)
            if im is None or im.shape != (1024, 1024, 3) or im.dtype != np.uint8:
                bad_img += 1
                continue
            W, H, y0 = int(t["W"]), int(t["H"]), int(t["y0"])
            th = min(1024, H - y0)
            pad_ok = im[:, W:, :].max() == 0
            if th < 1024:
                pad_ok = pad_ok and (im[th:, :, :].max() == 0)
            if not pad_ok:
                bad_img += 1
        print("image checks: %d sampled, bad=%d" % (len(sample), bad_img))
        if bad_img:
            problems.append("bad images: %d" % bad_img)

    if problems:
        print("PROBLEMS:")
        for p in problems:
            print(" -", p)
        raise SystemExit(1)
    print("OK: dataset verified")


if __name__ == "__main__":
    main()

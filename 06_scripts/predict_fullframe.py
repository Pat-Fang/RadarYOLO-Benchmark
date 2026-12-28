# -*- coding: utf-8 -*-
"""Run framework-default predict on all tiles of a split and stitch to frames.

Default Ultralytics predict settings (predictor.py): conf=0.25, iou=0.7,
max_det=300, agnostic_nms=False.  Only imgsz is set to 1024 to match training
(the framework default is 640).  Boxes are mapped from tile coordinates back to
full-frame portrait pixels (x = azimuth / col in [0, W], y = range top-down /
row in [0, H], far at the top), clipped to the frame, and cross-tile NMS is
applied with the framework's default iou threshold (single class,
class-agnostic).  All retained predictions are saved without any
matching/deduplication so both evaluation conventions can be applied later.

Outputs:
  04_models/<model>/predictions_fullframe.json
  04_models/<model>/predict_meta.json
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> np.ndarray:
    """Greedy NMS for (N,4) xyxy boxes.  Returns kept indices sorted by score."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    x0, y0, x1, y1 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    order = np.argsort(-scores, kind="stable")
    keep: List[int] = []
    while order.size:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx0 = np.maximum(x0[i], x0[rest])
        yy0 = np.maximum(y0[i], y0[rest])
        xx1 = np.minimum(x1[i], x1[rest])
        yy1 = np.minimum(y1[i], y1[rest])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        union = areas[i] + areas[rest] - inter
        iou = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
        order = rest[iou <= iou_thr]
    return np.array(keep, dtype=np.int64)


def load_tiles_for_split(split: str) -> List[Dict]:
    rows = []
    with open(C.MANIFEST_DIR / "tiles_index.csv", "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == split:
                rows.append(r)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="model name, e.g. yolov8n")
    ap.add_argument(
        "--weights",
        default="",
        help="default: 04_models/<model>/train/weights/best.pt",
    )
    ap.add_argument("--split", default="test")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--conf", type=float, default=0.25, help="Ultralytics default")
    ap.add_argument("--iou", type=float, default=0.7, help="Ultralytics default")
    args = ap.parse_args()

    weights = (
        Path(args.weights)
        if args.weights
        else C.WORKSPACE / "04_models" / args.model / "train" / "weights" / "best.pt"
    ).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    out_dir = C.WORKSPACE / "04_models" / args.model
    out_dir.mkdir(parents=True, exist_ok=True)

    tiles = load_tiles_for_split(args.split)
    if not tiles:
        raise RuntimeError("no tiles for split %s" % args.split)
    tile_by_id = {t["tile_id"]: t for t in tiles}
    tile_paths = [str(C.DATASET_DIR / t["image_rel"]) for t in tiles]
    if len(tile_by_id) != len(tiles):
        raise RuntimeError("duplicate tile_id in tiles_index.csv")
    # NOTE: must pass a *path* (txt list / directory) to Ultralytics predict.
    # A Python list of paths is treated by check_source() as in-memory images
    # (autocast_list decodes every path at once), which OOMs on a full split.
    # The loader also sorts the list, so results are mapped back by res.path.
    list_file = out_dir / ("predict_tiles_%s.txt" % args.split)
    list_file.write_text("\n".join(tile_paths) + "\n", encoding="utf-8")

    with open(C.DATASET_DIR / "fullframe_gt.json", "r", encoding="utf-8") as f:
        gt = json.load(f)
    frames = [fr for fr in gt["frames"] if fr["split"] == args.split]
    # Predicted boxes per (scene, frame): list of (box, score).
    preds: Dict[Tuple[str, int], List[Tuple[List[float], float]]] = {
        (fr["scene"], int(fr["frame"])): [] for fr in frames
    }
    frame_wh = {(fr["scene"], int(fr["frame"])): (int(fr["W"]), int(fr["H"])) for fr in frames}

    from ultralytics import YOLO  # local import keeps --help fast

    model = YOLO(str(weights))
    t0 = time.time()
    n_seen = 0
    skipped = 0
    vs = model.predict(
        source=str(list_file),
        imgsz=args.imgsz,
        batch=args.batch,
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        save=False,
        save_txt=False,
        save_conf=False,
        save_crop=False,
        show=False,
        verbose=False,
        stream=True,
    )
    seen_ids = set()
    for res in vs:
        tid = Path(res.path).stem
        tile = tile_by_id.get(tid)
        if tile is None:
            raise RuntimeError("unexpected tile path from predict: %s" % res.path)
        if tid in seen_ids:
            raise RuntimeError("duplicate tile result: %s" % tid)
        seen_ids.add(tid)
        n_seen += 1
        scene = tile["scene"]
        fnum = int(tile["frame"])
        y0 = int(tile["y0"])
        W, H = frame_wh[(scene, fnum)]
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            if n_seen % 1000 == 0:
                el = time.time() - t0
                print(
                    "[predict] %s %d/%d tiles elapsed=%.1fs (%.1f tiles/s)"
                    % (args.model, n_seen, len(tiles), el, n_seen / max(el, 1e-6)),
                    flush=True,
                )
            continue
        xyxy = boxes.xyxy.detach().cpu().numpy().astype(np.float32)
        confs = boxes.conf.detach().cpu().numpy().astype(np.float32)
        # Tile pixel (tx, ty) -> full-frame portrait (x=tx, y=y0+ty).
        fb = np.empty_like(xyxy)
        fb[:, 0] = xyxy[:, 0]
        fb[:, 1] = y0 + xyxy[:, 1]
        fb[:, 2] = xyxy[:, 2]
        fb[:, 3] = y0 + xyxy[:, 3]
        # Clip to full frame: x in [0, W], y in [0, H].
        fb[:, [0, 2]] = np.clip(fb[:, [0, 2]], 0.0, float(W))
        fb[:, [1, 3]] = np.clip(fb[:, [1, 3]], 0.0, float(H))
        valid = (fb[:, 2] > fb[:, 0]) & (fb[:, 3] > fb[:, 1])
        if not valid.any():
            skipped += int(len(fb))
            if n_seen % 1000 == 0:
                el = time.time() - t0
                print(
                    "[predict] %s %d/%d tiles elapsed=%.1fs (%.1f tiles/s)"
                    % (args.model, n_seen, len(tiles), el, n_seen / max(el, 1e-6)),
                    flush=True,
                )
            continue
        skipped += int((~valid).sum())
        fb, confs = fb[valid], confs[valid]
        key = (scene, fnum)
        for b, c in zip(fb, confs):
            preds[key].append(([float(v) for v in b], float(c)))
        if n_seen % 1000 == 0:
            el = time.time() - t0
            print(
                "[predict] %s %d/%d tiles elapsed=%.1fs (%.1f tiles/s)"
                % (args.model, n_seen, len(tiles), el, n_seen / max(el, 1e-6)),
                flush=True,
            )
    if n_seen != len(tiles):
        raise RuntimeError("predict returned %d results for %d tiles" % (n_seen, len(tiles)))
    if len(seen_ids) != len(tiles):
        raise RuntimeError("predict saw %d unique tiles for %d" % (len(seen_ids), len(tiles)))

    # Cross-tile NMS per frame, same default iou threshold (single class).
    out_frames = []
    n_raw = 0
    n_kept = 0
    n_frames_with_pred = 0
    for fr in frames:
        key = (fr["scene"], int(fr["frame"]))
        plist = preds[key]
        n_raw += len(plist)
        if plist:
            b = np.array([p[0] for p in plist], dtype=np.float32)
            s = np.array([p[1] for p in plist], dtype=np.float32)
            keep = nms_xyxy(b, s, args.iou)
            b = b[keep]
            s = s[keep]
            order = np.argsort(-s, kind="stable")
            b, s = b[order], s[order]
        else:
            b = np.zeros((0, 4), dtype=np.float32)
            s = np.zeros((0,), dtype=np.float32)
        n_kept += len(b)
        if len(b):
            n_frames_with_pred += 1
        out_frames.append(
            {
                "scene": fr["scene"],
                "source": fr["source"],
                "split": args.split,
                "frame": int(fr["frame"]),
                "W": int(fr["W"]),
                "H": int(fr["H"]),
                "boxes": [[round(float(v), 3) for v in row] for row in b],
                "scores": [round(float(v), 6) for v in s],
            }
        )

    try:
        weights_rel = weights.relative_to(C.WORKSPACE).as_posix()
    except ValueError:
        weights_rel = weights.as_posix()
    settings = {
        "framework": "ultralytics",
        "framework_version": __import__("ultralytics").__version__,
        "weights": weights_rel,
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "max_det": 300,
        "agnostic_nms": False,
        "batch": args.batch,
        "device": args.device,
        "cross_tile_nms_iou": args.iou,
        "conf_source": "Ultralytics default predict (predictor.py sets 0.25 when conf is None)",
        "imgsz_note": "imgsz=1024 matches training; Ultralytics default predict imgsz is 640",
    }
    out_json = out_dir / "predictions_fullframe.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "format": "radar_fullframe_preds_v1",
                "model": args.model,
                "settings": settings,
                "n_tiles": len(tiles),
                "n_frames": len(out_frames),
                "n_boxes_raw_tile": n_raw,
                "n_boxes_kept": n_kept,
                "n_frames_with_pred": n_frames_with_pred,
                "frames": out_frames,
            },
            f,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    meta = {
        "model": args.model,
        "weights": weights_rel,
        "settings": settings,
        "n_tiles": len(tiles),
        "n_frames": len(out_frames),
        "n_boxes_raw_tile": n_raw,
        "n_boxes_kept": n_kept,
        "n_frames_with_pred": n_frames_with_pred,
        "dropped_after_clip": skipped,
        "elapsed_sec": round(time.time() - t0, 1),
        "tiles_per_sec": round(n_seen / max(time.time() - t0, 1e-6), 2),
        "output": out_json.relative_to(C.WORKSPACE).as_posix(),
    }
    with open(out_dir / "predict_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Build the 1024x1024 jet-RGB radar tile dataset from IQ_2035 source data.

For every frame (same input pipeline as the reference RA figure):
  * read IQ_2035_*.dat -> db = 10*log10(I^2+Q^2+1e-12), W pulses x nbin bins,
  * per-frame vmin=p5, vmax=p99.9, matplotlib jet -> RGB, 1 cell = 1 px,
    orientation: x=azimuth (pulse columns), y=range (far at top),
  * read ST/AT boxes from CutDataTarget.csv with the reference angle/distance
    columns (all types counted; CDT is not GT; RT stays reserved),
  * select exactly one GT box per (frame, target id): different ids never
    merged; multi-row same id uses highest peak echo dB if candidates are
    pairwise disjoint, otherwise smallest clipped pixel area,
  * tile the H x W RGB frame into 1024x1024 tiles sliding along the range
    (row) axis with stride 768; columns beyond W are zero padding,
  * write one RGB PNG + YOLO label (class 0) per tile, dropping boxes with
    < 50% visible area in the tile.

Outputs:
  03_dataset/images/{train,val,test}/<tile_id>.png
  03_dataset/labels/{train,val,test}/<tile_id>.txt
  01_manifest/scene_meta/<scene>.json     (per-scene cache; also resume unit)
  01_manifest/frames.csv                  (one row per source frame)
  01_manifest/tiles_index.csv             (one row per generated tile)
  03_dataset/fullframe_gt.json            (full-frame GT in portrait pixels)
  03_dataset/dataset.yaml                 (Ultralytics dataset config)
  01_manifest/build_summary.json          (counts and validation results)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def _write_tile(
    canvas_rgb: np.ndarray,
    split: str,
    tile_id: str,
    boxes: List[Dict],
) -> Tuple[str, str]:
    """Write one RGB PNG + YOLO label.  Returns (image_rel, label_rel)."""
    img_path = C.IMAGES_DIR / split / (tile_id + ".png")
    lbl_path = C.LABELS_DIR / split / (tile_id + ".txt")
    bgr = cv2.cvtColor(canvas_rgb, cv2.COLOR_RGB2BGR)
    ok = cv2.imwrite(
        str(img_path),
        bgr,
        [int(cv2.IMWRITE_PNG_COMPRESSION), 1],
    )
    if not ok:
        raise IOError("cv2.imwrite failed: %s" % img_path)
    with open(lbl_path, "w", encoding="ascii", newline="\n") as f:
        for b in boxes:
            f.write(C.yolo_label_line(b) + "\n")
    return "images/%s/%s.png" % (split, tile_id), "labels/%s/%s.txt" % (split, tile_id)


def process_scene(task: Tuple[str, str, str, str]) -> Dict:
    """Worker: process all frames of one scene.  Returns scene metadata."""
    source_code, scene_id, scene_path_s, split = task
    scene_path = Path(scene_path_s)
    frame_dirs = C.list_frame_dirs(scene_path)
    if not frame_dirs:
        raise ValueError("no frame dirs in %s" % scene_path)

    frames_meta: List[Dict] = []
    tiles_meta: List[Dict] = []
    w_max = 0
    h_vals = set()

    for n, fdir in frame_dirs:
        dat_path = C.find_iq_dat(fdir)
        csv_path = C.find_csv(fdir)
        iq = C.read_iq_frame(dat_path)
        W, H = iq["W"], iq["H"]
        if W > C.TILE:
            raise ValueError("frame width W=%d exceeds tile %d: %s" % (W, C.TILE, dat_path))
        gt = C.read_gt_rows(csv_path, n, iq)
        selected = C.select_gt_boxes(gt["rows"], iq=iq)
        boxes_xy = [b["xyxy"] for b in selected]
        gt_union = C.union_area_boxes(boxes_xy, W, H)
        starts = C.tile_starts(H)
        rgb = C.render_jet_rgb(iq["db"], iq["vmin"], iq["vmax"])

        # Tile rows (range, far->near); cols = azimuth, padded to 1024.
        for y0 in starts:
            th = min(C.TILE, H - y0)
            canvas = np.zeros((C.TILE, C.TILE, 3), dtype=np.uint8)
            canvas[:th, :W, :] = rgb[y0 : y0 + th, :, :]
            tboxes = C.tile_boxes(selected, y0, W, H)
            tile_id = "%s__f%03d__y%05d" % (scene_id, n, y0)
            img_rel, lbl_rel = _write_tile(canvas, split, tile_id, tboxes)
            tiles_meta.append(
                {
                    "tile_id": tile_id,
                    "scene": scene_id,
                    "source": source_code,
                    "primary_ship": C.primary_ship_of(scene_id),
                    "split": split,
                    "frame": n,
                    "y0": y0,
                    "W": W,
                    "H": H,
                    "image_rel": img_rel,
                    "label_rel": lbl_rel,
                    "n_boxes": len(tboxes),
                }
            )

        frames_meta.append(
            {
                "scene": scene_id,
                "source": source_code,
                "primary_ship": C.primary_ship_of(scene_id),
                "split": split,
                "frame": n,
                "W": W,
                "H": H,
                "frame_area": W * H,
                "r0": int(iq["r0"]),
                "rlo": round(float(iq["rlo"]), 2),
                "rhi": round(float(iq["rhi"]), 2),
                "az0_deg": round(float(iq["az_deg"][0]), 4),
                "az1_deg": round(float(iq["az_deg"][-1]), 4),
                "vmin": round(float(iq["vmin"]), 3),
                "vmax": round(float(iq["vmax"]), 3),
                "n_rows": gt["n_total"],
                "n_cdt": gt["n_cdt"],
                "n_raw_gt": len(gt["rows"]),
                "n_gt": len(selected),
                "n_rows_dropped": len(gt["rows"]) - len(selected),
                "n_multi_groups": sum(
                    1 for b in selected if b["n_candidates"] > 1
                ),
                "n_sel_min": sum(1 for b in selected if b["sel_mode"] == "min"),
                "n_sel_peak": sum(1 for b in selected if b["sel_mode"] == "peak"),
                "n_sel_single": sum(1 for b in selected if b["sel_mode"] == "single"),
                "n_clipped": gt["n_clipped"],
                "n_bad_box": gt["n_bad_box"],
                "gt_union_area": gt_union,
                "pfa_denominator": W * H - gt_union,
                "n_tiles": len(starts),
                "boxes": selected,
            }
        )
        w_max = max(w_max, W)
        h_vals.add(H)

    return {
        "scene": scene_id,
        "scene_dir_name": scene_path.name,
        "source": source_code,
        "primary_ship": C.primary_ship_of(scene_id),
        "split": split,
        "n_frames": len(frames_meta),
        "n_tiles": len(tiles_meta),
        "n_gt": sum(f["n_gt"] for f in frames_meta),
        "W_max": w_max,
        "H_min": min(h_vals) if h_vals else 0,
        "H_max": max(h_vals) if h_vals else 0,
        "frames": frames_meta,
        "tiles": tiles_meta,
    }


def _load_split_rows() -> List[Dict]:
    with open(C.SPLIT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only-scenes", default="", help="comma-separated exact scene ids")
    ap.add_argument("--limit", type=int, default=0, help="process first N scenes only")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--resume", action="store_true", help="skip scenes with cached meta")
    ap.add_argument("--no-aggregate", action="store_true", help="skip writing global files")
    args = ap.parse_args()

    for d in (
        C.SCENE_META_DIR,
        C.IMAGES_DIR / "train",
        C.IMAGES_DIR / "val",
        C.IMAGES_DIR / "test",
        C.LABELS_DIR / "train",
        C.LABELS_DIR / "val",
        C.LABELS_DIR / "test",
    ):
        d.mkdir(parents=True, exist_ok=True)

    split_map = C.load_split_map()
    split_rows = _load_split_rows()
    expected = {C.normalize_scene_name(r["scene"].strip()): r for r in split_rows}

    only = {s.strip() for s in args.only_scenes.split(",") if s.strip()}
    tasks: List[Tuple[str, str, str, str]] = []
    cached: Dict[str, Dict] = {}
    all_scene_ids: List[str] = []
    for source_code, scene_id, scene_path in C.iter_scene_dirs():
        all_scene_ids.append(scene_id)
        if only and scene_id not in only:
            continue
        if scene_id not in split_map:
            raise KeyError("scene missing from split file: %s" % scene_id)
        meta_path = C.SCENE_META_DIR / (scene_id + ".json")
        if args.resume and meta_path.is_file():
            with open(meta_path, "r", encoding="utf-8") as f:
                cached[scene_id] = json.load(f)
            continue
        tasks.append((source_code, scene_id, str(scene_path), split_map[scene_id]))
    if args.limit > 0:
        tasks = tasks[: args.limit]

    t0 = time.time()
    done = 0
    total = len(tasks)
    print(
        "[build] scenes to process: %d (cached: %d, workers: %d)"
        % (total, len(cached), args.workers),
        flush=True,
    )
    metas: Dict[str, Dict] = dict(cached)

    if total and args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            fut_map = {ex.submit(process_scene, t): t for t in tasks}
            for fut in as_completed(fut_map):
                meta = fut.result()
                metas[meta["scene"]] = meta
                with open(
                    C.SCENE_META_DIR / (meta["scene"] + ".json"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    json.dump(meta, f, ensure_ascii=False)
                done += 1
                el = time.time() - t0
                print(
                    "[build] %d/%d %s frames=%d tiles=%d gt=%d elapsed=%.1fs"
                    % (
                        done,
                        total,
                        meta["scene"],
                        meta["n_frames"],
                        meta["n_tiles"],
                        meta["n_gt"],
                        el,
                    ),
                    flush=True,
                )
    else:
        for t in tasks:
            meta = process_scene(t)
            metas[meta["scene"]] = meta
            with open(C.SCENE_META_DIR / (meta["scene"] + ".json"), "w", encoding="utf-8") as f:
                json.dump(meta, f, ensure_ascii=False)
            done += 1
            print(
                "[build] %d/%d %s frames=%d tiles=%d gt=%d elapsed=%.1fs"
                % (
                    done,
                    total,
                    meta["scene"],
                    meta["n_frames"],
                    meta["n_tiles"],
                    meta["n_gt"],
                    time.time() - t0,
                ),
                flush=True,
            )

    if args.no_aggregate:
        print("[build] done (no aggregate). elapsed=%.1fs" % (time.time() - t0))
        return

    # Only aggregate when every requested scene has metadata.
    if only:
        scene_ids = [s for s in all_scene_ids if s in only]
    else:
        scene_ids = list(all_scene_ids)
    missing = [s for s in scene_ids if s not in metas]
    if missing:
        print(
            "[build] WARNING: %d scenes missing meta; not writing global files"
            % len(missing)
        )
        return

    # Aggregate per-scene metadata in deterministic scene order.
    scenes = [metas[s] for s in scene_ids]

    frames_rows = []
    tiles_rows = []
    full_frames = []
    by_split: Dict[str, Dict[str, int]] = {
        "train": {"scenes": 0, "frames": 0, "tiles": 0, "gt": 0, "nobox_frames": 0},
        "val": {"scenes": 0, "frames": 0, "tiles": 0, "gt": 0, "nobox_frames": 0},
        "test": {"scenes": 0, "frames": 0, "tiles": 0, "gt": 0, "nobox_frames": 0},
    }
    total_clipped = 0
    total_rows_dropped = 0
    total_raw_gt = 0
    total_bad = 0
    total_area = 0
    total_gt_union = 0
    total_cdt = 0
    total_multi_groups = 0
    total_sel_min = 0
    total_sel_peak = 0
    total_sel_single = 0
    gt_count_mismatches = []
    frame_count_mismatches = []
    for sc in scenes:
        sp = sc["split"]
        by_split[sp]["scenes"] += 1
        for fr in sc["frames"]:
            total_clipped += fr["n_clipped"]
            total_rows_dropped += fr["n_rows_dropped"]
            total_multi_groups += fr["n_multi_groups"]
            total_sel_min += fr["n_sel_min"]
            total_sel_peak += fr["n_sel_peak"]
            total_sel_single += fr["n_sel_single"]
            total_raw_gt += fr["n_raw_gt"]
            total_bad += fr["n_bad_box"]
            total_area += fr["frame_area"]
            total_gt_union += fr["gt_union_area"]
            total_cdt += fr["n_cdt"]
            frames_rows.append(
                {
                    "scene": fr["scene"],
                    "source": fr["source"],
                    "primary_ship": fr["primary_ship"],
                    "split": fr["split"],
                    "frame": fr["frame"],
                    "W": fr["W"],
                    "H": fr["H"],
                    "frame_area": fr["frame_area"],
                    "r0": fr["r0"],
                    "rlo": fr["rlo"],
                    "rhi": fr["rhi"],
                    "az0_deg": fr["az0_deg"],
                    "az1_deg": fr["az1_deg"],
                    "vmin": fr["vmin"],
                    "vmax": fr["vmax"],
                    "n_rows": fr["n_rows"],
                    "n_cdt": fr["n_cdt"],
                    "n_raw_gt": fr["n_raw_gt"],
                    "n_gt": fr["n_gt"],
                    "n_rows_dropped": fr["n_rows_dropped"],
                    "n_multi_groups": fr["n_multi_groups"],
                    "n_sel_min": fr["n_sel_min"],
                    "n_sel_peak": fr["n_sel_peak"],
                    "n_sel_single": fr["n_sel_single"],
                    "n_clipped": fr["n_clipped"],
                    "n_bad_box": fr["n_bad_box"],
                    "gt_union_area": fr["gt_union_area"],
                    "pfa_denominator": fr["pfa_denominator"],
                    "n_tiles": fr["n_tiles"],
                }
            )
            full_frames.append(
                {
                    "scene": fr["scene"],
                    "source": fr["source"],
                    "primary_ship": fr["primary_ship"],
                    "split": fr["split"],
                    "frame": fr["frame"],
                    "W": fr["W"],
                    "H": fr["H"],
                    "r0": fr["r0"],
                    "rlo": fr["rlo"],
                    "rhi": fr["rhi"],
                    "az0_deg": fr["az0_deg"],
                    "az1_deg": fr["az1_deg"],
                    "vmin": fr["vmin"],
                    "vmax": fr["vmax"],
                    "boxes": fr["boxes"],
                }
            )
            by_split[sp]["frames"] += 1
            by_split[sp]["gt"] += fr["n_gt"]
            by_split[sp]["tiles"] += fr["n_tiles"]
            if fr["n_gt"] == 0:
                by_split[sp]["nobox_frames"] += 1
        tiles_rows.extend(sc["tiles"])

        exp = expected.get(sc["scene"])
        if exp is not None:
            try:
                exp_frames = int(exp.get("frames", -1))
                exp_gt = int(exp.get("gt_boxes", -1))
            except (TypeError, ValueError):
                exp_frames, exp_gt = -1, -1
            if exp_frames != sc["n_frames"]:
                frame_count_mismatches.append(
                    {"scene": sc["scene"], "frames_built": sc["n_frames"], "frames_split": exp_frames}
                )
            if exp_gt != sc["n_gt"]:
                gt_count_mismatches.append(
                    {"scene": sc["scene"], "gt_built": sc["n_gt"], "gt_split_v1": exp_gt}
                )

    # Write frames.csv.
    frames_csv = C.MANIFEST_DIR / "frames.csv"
    with open(frames_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frames_rows[0].keys()))
        w.writeheader()
        w.writerows(frames_rows)

    # Write tiles_index.csv.
    tiles_csv = C.MANIFEST_DIR / "tiles_index.csv"
    with open(tiles_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(tiles_rows[0].keys()))
        w.writeheader()
        w.writerows(tiles_rows)

    # Write fullframe GT JSON (portrait pixel coordinates: x=azimuth, y=range top-down).
    gt_path = C.DATASET_DIR / "fullframe_gt.json"
    with open(gt_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "format": "radar_fullframe_gt_iq_v3_per_id",
                "orientation": "portrait: x=azimuth (pulse), y=range top-down (far at top)",
                "input": "IQ_2035 -> 10*log10(I^2+Q^2+1e-12), jet, p5..p99.9 per frame, 1 cell=1 px",
                "tile": C.TILE,
                "stride": C.STRIDE,
                "range_step": C.RANGE_STEP,
                "az_codes_per_deg": C.AZ_CODES_PER_DEG,
                "gt_percentiles": list(C.GT_PERCENTILES),
                "gt_selection_rule": "one box per (frame, target id); different ids never merged; "
                "multi-row same id: pairwise-disjoint -> highest peak echo dB, else smallest pixel area",
                "gt_min_visible": C.GT_MIN_VISIBLE,
                "frames": full_frames,
            },
            f,
            ensure_ascii=False,
        )

    # Write dataset.yaml for this workspace location.
    yaml_path = C.DATASET_DIR / "dataset.yaml"
    with open(yaml_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "# Generated by 06_scripts/build_tiles.py; regenerate after moving the workspace.\n"
            "path: %s\n"
            "train: images/train\n"
            "val: images/val\n"
            "test: images/test\n"
            "nc: 1\n"
            "names:\n"
            "  0: target\n" % C.DATASET_DIR.as_posix()
        )

    summary = {
        "input": "IQ_2035 jet RGB (reference RA method)",
        "gt_method": "CutDataTarget angle/distance columns (reference 读取标注)",
        "scenes": len(scenes),
        "frames": len(frames_rows),
        "tiles": len(tiles_rows),
        "gt_boxes": sum(len(f["boxes"]) for f in full_frames),
        "raw_gt_boxes_after_clip": total_raw_gt,
        "clipped_boxes": total_clipped,
        "rows_dropped": total_rows_dropped,
        "multirow_groups": total_multi_groups,
        "selected_min": total_sel_min,
        "selected_peak": total_sel_peak,
        "selected_single": total_sel_single,
        "cdt_rows": total_cdt,
        "bad_box_rows": total_bad,
        "frame_area_total": total_area,
        "gt_union_area_total": total_gt_union,
        "pfa_denominator_total": total_area - total_gt_union,
        "split": by_split,
        "frame_count_mismatches_vs_split_v1": frame_count_mismatches,
        "gt_count_mismatches_vs_split_v1": gt_count_mismatches,
        "W_max": max((sc["W_max"] for sc in scenes), default=0),
        "H_min": min((sc["H_min"] for sc in scenes), default=0),
        "H_max": max((sc["H_max"] for sc in scenes), default=0),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(C.MANIFEST_DIR / "build_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("[build] done in %.1fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

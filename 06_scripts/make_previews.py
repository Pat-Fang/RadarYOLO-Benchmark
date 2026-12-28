# -*- coding: utf-8 -*-
"""Render numbered GT-overlaid previews for every frame from IQ_2035 + jet RGB.

Each preview shows the 1:1 data area used for network input (x=azimuth,
y=range with far at top) plus:
  * the three-channel jet image reconstructed from IQ_2035 (same pipeline as
    the reference RA figure, validated by 06_scripts/verify_iq_render.py),
  * selected GT boxes, one per (frame, target id): thick black+green solid
    rectangles labelled `G1 <tid>` (plus `[min i/n]` or `[peak i/n]` when the
    same id had several candidate rows; see select_gt_boxes() in common.py),
  * all raw ST/AT candidate boxes: thin dashed boxes in the reference colours,
  * CDT markers: white circles with black edge (NOT GT),
  * range ticks every 200 m, azimuth ticks when the frame is wide enough,
  * a two-line header with the global number, scene, frame, split, size,
    range/azimuth span and GT counts.

Files are globally numbered 000001.. in deterministic order (subset 01 then 02,
scene name, frame number) and written to 02_rendered/previews/:
  <number>__<scene>__f<NNN>__gt<k>.png
  preview_index.csv          one row per frame
  preview_gt_details.csv     gt_selected / gt_raw / cdt detail rows
  preview_build_summary.json counts + selection stats
  PREVIEW_INDEX.md           human-readable summary

No file is written to the source dataset.  Training is NOT started here.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

_FONT_CACHE: Dict[Tuple[int, bool], ImageFont.ImageFont] = {}


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    names = (
        ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/arial.ttf"]
        if bold
        else ["C:/Windows/Fonts/arial.ttf"]
    )
    font = None
    for p in names:
        if Path(p).is_file():
            try:
                font = ImageFont.truetype(p, size)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()
    _FONT_CACHE[key] = font
    return font


def _dashed_line(draw: ImageDraw.ImageDraw, p0, p1, color, width=1, dash=5, gap=4) -> None:
    x0, y0 = p0
    x1, y1 = p1
    length = math.hypot(x1 - x0, y1 - y0)
    if length <= 0:
        return
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    d = 0.0
    while d < length:
        e = min(d + dash, length)
        draw.line(
            [(x0 + ux * d, y0 + uy * d), (x0 + ux * e, y0 + uy * e)],
            fill=color,
            width=width,
        )
        d = e + gap


def _dashed_rect(draw: ImageDraw.ImageDraw, box, color, width=1) -> None:
    x0, y0, x1, y1 = box
    _dashed_line(draw, (x0, y0), (x1, y0), color, width)
    _dashed_line(draw, (x1, y0), (x1, y1), color, width)
    _dashed_line(draw, (x1, y1), (x0, y1), color, width)
    _dashed_line(draw, (x0, y1), (x0, y0), color, width)


def _pixel_box(xyxy, x_off: int, y_off: int, W: int, H: int) -> List[int]:
    """Convert float xyxy in frame pixel edges to inclusive PIL coordinates."""
    ix0 = max(0, min(W - 1, int(math.floor(xyxy[0]))))
    ix1 = max(ix0, min(W - 1, int(math.ceil(xyxy[2])) - 1))
    iy0 = max(0, min(H - 1, int(math.floor(xyxy[1]))))
    iy1 = max(iy0, min(H - 1, int(math.ceil(xyxy[3])) - 1))
    return [x_off + ix0, y_off + iy0, x_off + ix1, y_off + iy1]


def _choose_az_ticks(a0: float, a1: float, max_ticks: int = 5) -> List[float]:
    span = a1 - a0
    if span <= 0:
        return []
    raw = span / max(max_ticks, 1)
    mag = 10.0 ** math.floor(math.log10(raw))
    step = None
    for m in (1, 2, 5, 10):
        if span / (m * mag) <= max_ticks + 0.5:
            step = m * mag
            break
    if step is None:
        step = 10 * mag
    start = math.ceil(a0 / step - 1e-9) * step
    ticks = []
    v = start
    while v <= a1 + 1e-9:
        ticks.append(v)
        v += step
    return ticks


def _draw_preview(
    rgb: np.ndarray,
    iq: Dict,
    gt: Dict,
    selected: List[Dict],
    scene: str,
    frame: int,
    split: str,
    number: int,
) -> Image.Image:
    H, W = int(rgb.shape[0]), int(rgb.shape[1])
    ML, MT, MB, MR = 66, 42, 22, 6
    canvas_w = max(ML + W + MR, 560)
    canvas_h = MT + H + MB
    img = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    img.paste(Image.fromarray(rgb, mode="RGB"), (ML, MT))
    draw = ImageDraw.Draw(img)

    # Header.
    line1 = "#%06d  %s  f%03d  [%s]" % (number, scene, frame, split)
    extra = ""
    if gt["n_clipped"]:
        extra += "  clipped=%d" % gt["n_clipped"]
    if gt["n_bad_box"]:
        extra += "  bad_box=%d" % gt["n_bad_box"]
    line2 = (
        "W=%d H=%d  r0=%d..%d m  az=%.2f..%.2f  GT=%d  raw=%d  CDT=%d%s"
        % (
            W,
            H,
            int(iq["r0"]),
            int(round(iq["rhi"])),
            float(iq["az_deg"][0]),
            float(iq["az_deg"][-1]),
            len(selected),
            len(gt["rows"]),
            gt["n_cdt"],
            extra,
        )
    )
    draw.text((6, 3), line1, fill=(0, 0, 0), font=_font(14, True))
    draw.text((6, 21), line2, fill=(0, 0, 0), font=_font(12, False))

    # Range ticks (every 200 m) along the left margin.
    r = int(math.ceil(iq["rlo"] / 200.0) * 200)
    r_end = float(iq["rhi"]) + 0.6
    while r <= r_end:
        y = MT + H - (r - float(iq["rlo"])) / C.RANGE_STEP
        if MT - 1 <= y <= MT + H + 1:
            draw.line([(ML - 5, y), (ML, y)], fill=(0, 0, 0), width=1)
            draw.text((ML - 8, y), str(int(r)), fill=(0, 0, 0), font=_font(11), anchor="rm")
        r += 200

    # Azimuth ticks along the bottom when there is enough width.
    if W >= 130:
        az0 = float(iq["az_deg"][0])
        az1 = float(iq["az_deg"][-1])
        e0 = float(iq["az_edges"][0])
        e1 = float(iq["az_edges"][-1])
        span = az1 - az0
        ticks = _choose_az_ticks(az0, az1, max_ticks=5 if W >= 300 else 3)
        use_dec = 1 if span < 20 else 0
        for a in ticks:
            x = ML + (a - e0) / (e1 - e0) * W
            if ML <= x <= ML + W:
                draw.line([(x, MT + H), (x, MT + H + 4)], fill=(0, 0, 0), width=1)
                draw.text(
                    (x, MT + H + 5),
                    ("%%.%df" % use_dec) % a,
                    fill=(0, 0, 0),
                    font=_font(11),
                    anchor="ma",
                )

    # Raw candidate boxes (dashed) + selected one-per-ID GT boxes (thick solid).
    for gi, b in enumerate(selected, 1):
        for m in b.get("members", []):
            if m["type"] == "ST":
                color = C.ST_COLOR
            elif m["type"] == "AT":
                color = C.AT_COLOR
            else:
                color = C.RT_COLOR
            _dashed_rect(draw, _pixel_box(m["xyxy"], ML, MT, W, H), color, width=1)
        box = _pixel_box(b["xyxy"], ML, MT, W, H)
        draw.rectangle(box, outline=(0, 0, 0), width=4)
        draw.rectangle(box, outline=C.GT_COLOR, width=2)

    # CDT markers (white circle, black edge) -- not GT.
    for m in gt["marks"]:
        if m["type"] == "CDT" and m.get("center") is not None:
            cx = ML + int(round(m["center"][0]))
            cy = MT + int(round(m["center"][1]))
            draw.ellipse(
                [cx - 4, cy - 4, cx + 4, cy + 4],
                fill=C.CDT_COLOR,
                outline=(0, 0, 0),
                width=1,
            )

    # Selected GT labels: "G1 <tid>" plus [min i/n] or [peak i/n] when the
    # target id had multiple candidate rows.
    fnt = _font(11, True)
    for gi, b in enumerate(selected, 1):
        box = _pixel_box(b["xyxy"], ML, MT, W, H)
        tid_txt = b.get("tid") or b.get("ids", "")
        if b.get("n_candidates", 1) > 1:
            short_mode = "peak" if b.get("sel_mode") == "peak" else "min"
            txt = "G%d %s [%s %d/%d]" % (
                gi,
                tid_txt,
                short_mode,
                int(b.get("sel_idx", 0)) + 1,
                int(b["n_candidates"]),
            )
        else:
            txt = "G%d %s" % (gi, tid_txt)
        tw = draw.textlength(txt, font=fnt)
        x = box[0] + 1
        if x + tw > canvas_w - 2:
            x = max(2, canvas_w - 2 - int(tw))
        if box[3] - box[1] >= 18:
            y = box[1] + 1
        else:
            y = max(MT - 1, box[1] - 15) if box[1] - MT >= 15 else box[1] + 1
        draw.text(
            (x, y),
            txt,
            fill=C.GT_COLOR,
            font=fnt,
            stroke_width=2,
            stroke_fill=(0, 0, 0),
        )
    return img


def process_scene_previews(task: Dict) -> Dict:
    """Worker: render all previews of one scene, return index/detail rows."""
    out_dir = Path(task["out_dir"])
    resume = bool(task.get("resume", False))
    scene = task["scene"]
    source = task["source"]
    split = task["split"]
    primary_ship = task["primary_ship"]
    index_rows: List[Dict] = []
    detail_rows: List[Dict] = []
    n_bad = 0
    n_clipped_total = 0

    for frame, fd_s, number in task["frames"]:
        fd = Path(fd_s)
        iq = C.read_iq_frame(C.find_iq_dat(fd))
        csv_path = C.find_csv(fd)
        gt = C.read_gt_rows(csv_path, frame, iq)
        selected = C.select_gt_boxes(gt["rows"], iq=iq, keep_members=True)

        gt_types = "+".join(
            sorted({t for b in selected for t in b["types"].split("+") if t})
        )
        rgb = C.render_jet_rgb(iq["db"], iq["vmin"], iq["vmax"])
        filename = "%06d__%s__f%03d__gt%d.png" % (number, scene, frame, len(selected))
        out_path = out_dir / filename
        if not (resume and out_path.is_file()):
            img = _draw_preview(rgb, iq, gt, selected, scene, frame, split, number)
            img.save(out_path, format="PNG", compress_level=1)

        n_multi = sum(1 for b in selected if b["n_candidates"] > 1)
        n_min = sum(1 for b in selected if b["sel_mode"] == "min")
        n_peak = sum(1 for b in selected if b["sel_mode"] == "peak")
        n_single = sum(1 for b in selected if b["sel_mode"] == "single")
        cross_pairs = 0
        for i in range(len(selected)):
            for j in range(i + 1, len(selected)):
                if selected[i]["tid"] != selected[j]["tid"] and C.rects_intersect(
                    selected[i]["xyxy"], selected[j]["xyxy"]
                ):
                    cross_pairs += 1

        index_rows.append(
            {
                "number": number,
                "file": filename,
                "source": source,
                "scene": scene,
                "primary_ship": primary_ship,
                "split": split,
                "frame": frame,
                "W": iq["W"],
                "H": iq["H"],
                "r0": iq["r0"],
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
                "n_multi_groups": n_multi,
                "n_sel_min": n_min,
                "n_sel_peak": n_peak,
                "n_sel_single": n_single,
                "n_cross_id_overlap_pairs": cross_pairs,
                "n_clipped": gt["n_clipped"],
                "n_bad_box": gt["n_bad_box"],
                "gt_types": gt_types,
            }
        )
        n_bad += int(gt["n_bad_box"])
        n_clipped_total += int(gt["n_clipped"])

        # Detail rows: selected GT boxes, all raw GT candidates, CDT markers.
        member_info: Dict[int, Dict] = {}
        for gi, b in enumerate(selected, 1):
            stats = b.get("member_stats", [])
            for mi, m in enumerate(b.get("members", [])):
                st = stats[mi] if mi < len(stats) else {}
                member_info[id(m)] = {
                    "group": gi,
                    "cand_idx": mi + 1,
                    "selected": int(mi == b["sel_idx"]),
                    "sel_mode": b["sel_mode"],
                    "n_candidates": b["n_candidates"],
                    "peak_db": st.get("peak_db", ""),
                    "mean_db": st.get("mean_db", ""),
                }

        for gi, b in enumerate(selected, 1):
            x0, y0, x1, y1 = b["xyxy"]
            chosen = b["members"][b["sel_idx"]]
            a1, a2, r1, r2 = chosen["angle_box"]
            detail_rows.append(
                {
                    "number": number,
                    "scene": scene,
                    "frame": frame,
                    "kind": "gt_selected",
                    "group": gi,
                    "idx": b["sel_idx"] + 1,
                    "cand_idx": b["sel_idx"] + 1,
                    "selected": 1,
                    "sel_mode": b["sel_mode"],
                    "n_candidates": b["n_candidates"],
                    "type": chosen["type"],
                    "tid": chosen["tid"],
                    "x0": round(x0, 2),
                    "y0": round(y0, 2),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "a1": round(a1, 4),
                    "a2": round(a2, 4),
                    "r1": round(r1, 2),
                    "r2": round(r2, 2),
                    "area_px": round(C.box_area(b["xyxy"]), 2),
                    "peak_db": "" if b["peak_db"] is None else b["peak_db"],
                    "mean_db": "" if b["mean_db"] is None else b["mean_db"],
                    "clipped": int(bool(chosen["clipped"])),
                }
            )
        for ri, m in enumerate(gt["rows"], 1):
            x0, y0, x1, y1 = m["xyxy"]
            a1, a2, r1, r2 = m["angle_box"]
            info = member_info.get(id(m), {})
            detail_rows.append(
                {
                    "number": number,
                    "scene": scene,
                    "frame": frame,
                    "kind": "gt_raw",
                    "group": info.get("group", ""),
                    "idx": ri,
                    "cand_idx": info.get("cand_idx", ""),
                    "selected": info.get("selected", 0),
                    "sel_mode": info.get("sel_mode", ""),
                    "n_candidates": info.get("n_candidates", 1),
                    "type": m["type"],
                    "tid": m["tid"],
                    "x0": round(x0, 2),
                    "y0": round(y0, 2),
                    "x1": round(x1, 2),
                    "y1": round(y1, 2),
                    "a1": round(a1, 4),
                    "a2": round(a2, 4),
                    "r1": round(r1, 2),
                    "r2": round(r2, 2),
                    "area_px": round(C.box_area(m["xyxy"]), 2),
                    "peak_db": info.get("peak_db", ""),
                    "mean_db": info.get("mean_db", ""),
                    "clipped": int(bool(m["clipped"])),
                }
            )
        ci = 0
        for m in gt["marks"]:
            if m["type"] == "CDT" and m.get("center") is not None:
                ci += 1
                detail_rows.append(
                    {
                        "number": number,
                        "scene": scene,
                        "frame": frame,
                        "kind": "cdt",
                        "group": "",
                        "idx": ci,
                        "cand_idx": "",
                        "selected": "",
                        "sel_mode": "",
                        "n_candidates": "",
                        "type": "CDT",
                        "tid": m["tid"],
                        "x0": round(float(m["center"][0]), 2),
                        "y0": round(float(m["center"][1]), 2),
                        "x1": "",
                        "y1": "",
                        "a1": "",
                        "a2": "",
                        "r1": "",
                        "r2": "",
                        "area_px": "",
                        "peak_db": "",
                        "mean_db": "",
                        "clipped": "",
                    }
                )

    return {
        "scene": scene,
        "index_rows": index_rows,
        "detail_rows": detail_rows,
        "n_bad_box": n_bad,
        "n_clipped": n_clipped_total,
    }


def _plan_tasks(only_scenes: set, limit_scenes: int) -> List[Dict]:
    split_map = C.load_split_map()
    tasks: List[Dict] = []
    num = 0
    for code, scene, sp in C.iter_scene_dirs():
        if only_scenes and scene not in only_scenes:
            continue
        fds = C.list_frame_dirs(sp)
        if not fds:
            continue
        frames = []
        for n, fd in fds:
            num += 1
            frames.append([n, str(fd), num])
        tasks.append(
            {
                "source": code,
                "scene": scene,
                "scene_path": str(sp),
                "split": split_map.get(scene, ""),
                "primary_ship": C.primary_ship_of(scene),
                "frames": frames,
            }
        )
        if limit_scenes > 0 and len(tasks) >= limit_scenes:
            break
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--only-scenes", default="", help="comma-separated exact scene ids")
    ap.add_argument("--limit-scenes", type=int, default=0)
    ap.add_argument(
        "--out-dir",
        default=str(C.PREVIEW_DIR),
        help="output directory (default: 02_rendered/previews)",
    )
    ap.add_argument("--resume", action="store_true", help="do not rewrite existing PNGs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    only = {s.strip() for s in args.only_scenes.split(",") if s.strip()}
    tasks = _plan_tasks(only, args.limit_scenes)
    n_frames = sum(len(t["frames"]) for t in tasks)
    print(
        "[preview] scenes=%d frames=%d workers=%d out=%s"
        % (len(tasks), n_frames, args.workers, out_dir),
        flush=True,
    )

    t0 = time.time()
    index_rows: List[Dict] = []
    detail_rows: List[Dict] = []
    n_bad = 0
    n_clipped = 0
    done_scenes = 0
    done_frames = 0

    def handle(res: Dict) -> None:
        nonlocal n_bad, n_clipped, done_scenes, done_frames
        index_rows.extend(res["index_rows"])
        detail_rows.extend(res["detail_rows"])
        n_bad += res["n_bad_box"]
        n_clipped += res["n_clipped"]
        done_scenes += 1
        done_frames += len(res["index_rows"])
        el = time.time() - t0
        eta = el / max(done_frames, 1) * (n_frames - done_frames)
        print(
            "[preview] %d/%d scenes  %d/%d frames  %.0fs elapsed  ~%.0fs left  (%s)"
            % (done_scenes, len(tasks), done_frames, n_frames, el, eta, res["scene"]),
            flush=True,
        )

    if args.workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = []
            for t in tasks:
                t2 = dict(t)
                t2["out_dir"] = str(out_dir)
                t2["resume"] = args.resume
                futs.append(ex.submit(process_scene_previews, t2))
            for fut in as_completed(futs):
                handle(fut.result())
    else:
        for t in tasks:
            t2 = dict(t)
            t2["out_dir"] = str(out_dir)
            t2["resume"] = args.resume
            handle(process_scene_previews(t2))

    index_rows.sort(key=lambda r: r["number"])
    kind_order = {"gt_selected": 0, "gt_raw": 1, "cdt": 2}
    detail_rows.sort(
        key=lambda r: (
            r["number"],
            kind_order.get(r["kind"], 9),
            r["group"] if isinstance(r["group"], int) else 999,
            r["idx"] if isinstance(r["idx"], int) else 999,
        )
    )

    index_csv = out_dir / "preview_index.csv"
    with open(index_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index_rows[0].keys()))
        w.writeheader()
        w.writerows(index_rows)
    detail_csv = out_dir / "preview_gt_details.csv"
    with open(detail_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader()
        w.writerows(detail_rows)

    with open(C.SPLIT_CSV, "r", encoding="utf-8-sig", newline="") as f:
        split_rows = list(csv.DictReader(f))
    planned_n_scenes = len(split_rows)
    planned_n_frames = sum(int(r["frames"]) for r in split_rows)
    is_partial = len(tasks) < planned_n_scenes or len(index_rows) < planned_n_frames

    frames_with_gt = sum(1 for r in index_rows if int(r["n_gt"]) > 0)
    gt_total = sum(int(r["n_gt"]) for r in index_rows)
    raw_gt_total = sum(int(r["n_raw_gt"]) for r in index_rows)
    cdt_total = sum(int(r["n_cdt"]) for r in index_rows)
    rows_dropped = sum(int(r["n_rows_dropped"]) for r in index_rows)
    multi_groups = sum(int(r["n_multi_groups"]) for r in index_rows)
    sel_min = sum(int(r["n_sel_min"]) for r in index_rows)
    sel_peak = sum(int(r["n_sel_peak"]) for r in index_rows)
    sel_single = sum(int(r["n_sel_single"]) for r in index_rows)
    cross_pairs = sum(int(r["n_cross_id_overlap_pairs"]) for r in index_rows)
    cross_frames = sum(
        1 for r in index_rows if int(r["n_cross_id_overlap_pairs"]) > 0
    )
    summary = {
        "format": "radar_iq_preview_v2_per_id_selection",
        "out_dir": str(out_dir),
        "planned_n_scenes": planned_n_scenes,
        "planned_n_frames": planned_n_frames,
        "is_partial": bool(is_partial),
        "n_scenes": len(tasks),
        "n_frames": len(index_rows),
        "n_frames_with_gt": frames_with_gt,
        "n_frames_without_gt": len(index_rows) - frames_with_gt,
        "n_raw_gt_rows": raw_gt_total,
        "n_gt_selected": gt_total,
        "n_rows_dropped": rows_dropped,
        "n_cdt_rows": cdt_total,
        "n_clipped_rows": n_clipped,
        "n_bad_box_rows": n_bad,
        "id_selection": {
            "rule": "one box per (frame, target id); different ids never merged; "
            "multi-row same id: pairwise-disjoint -> highest peak echo dB "
            "(tie mean dB, smaller area), otherwise smallest pixel area",
            "n_multirow_groups": multi_groups,
            "n_selected_single": sel_single,
            "n_selected_min": sel_min,
            "n_selected_peak": sel_peak,
            "n_cross_id_overlap_pairs": cross_pairs,
            "n_cross_id_overlap_frames": cross_frames,
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "preview_build_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    md = []
    md.append("# Numbered GT preview index (IQ_2035 -> jet RGB, per-ID selection)")
    md.append("")
    md.append("Generated by `06_scripts/make_previews.py`; input transform verified")
    md.append("pixel-exact against the 191 reference RA PNGs (see")
    md.append("`01_manifest/reference_render_check.json`).")
    md.append("")
    if is_partial:
        md.append(
            "> **Partial run**: previews exist for %d / %d scenes and %d / %d frames."
            % (len(tasks), planned_n_scenes, len(index_rows), planned_n_frames)
        )
        md.append("")
    md.append(
        "- Previews: `%d` frames (`%d` with GT, `%d` without)"
        % (len(index_rows), frames_with_gt, len(index_rows) - frames_with_gt)
    )
    md.append(
        "- GT boxes: `%d` selected one-per-(frame,target-id) from `%d` raw ST/AT rows "
        "(`%d` extra candidate rows dropped); `%d` CDT rows (not GT)"
        % (gt_total, raw_gt_total, rows_dropped, cdt_total)
    )
    md.append(
        "- Multi-row target-id groups: `%d` total; selected by smallest area=`%d`, "
        "by peak echo=`%d`; single-row boxes=`%d`"
        % (multi_groups, sel_min, sel_peak, sel_single)
    )
    md.append(
        "- Cross-id overlapping selected boxes: `%d` pairs in `%d` frames (kept as separate GT)"
        % (cross_pairs, cross_frames)
    )
    md.append("- Clipped raw GT boxes: `%d`; bad/empty geometry rows: `%d`" % (n_clipped, n_bad))
    md.append("")
    md.append("## Selection rule (2026-12-27)")
    md.append("")
    md.append("- Group raw ST/AT/RT rows by `目标编号` within each frame; **never merge different target ids**.")
    md.append("- One row in a group: keep it.")
    md.append("- Several rows, boxes pairwise disjoint: keep the box with the highest peak echo dB")
    md.append("  (tie: higher mean dB, then smaller area, then CSV row order).")
    md.append("- Several rows with any overlap: keep the smallest pixel-area box")
    md.append("  (tie: smaller max side, then CSV row order).")
    md.append("- CDT rows have no box and target id=-1; they remain point markers, not GT.")
    md.append("")
    md.append("## Reading a preview")
    md.append("")
    md.append("- File name: `<6-digit number>__<scene>__f<frame>__gt<count>.png`")
    md.append("- Thick black + green solid box: selected GT (`G1`, `G2`, ... followed by its target id)")
    md.append("- Label suffix `[min i/n]`: n candidate rows for this id overlap; candidate i (CSV order) had the smallest area and was selected")
    md.append("- Label suffix `[peak i/n]`: n candidate rows are pairwise disjoint; candidate i had the highest peak echo dB and was selected")
    md.append("- No suffix: the target id had exactly one row")
    md.append("- Thin dashed boxes: all raw ST/AT candidate rows (ST=#E64B35 red, AT=#4DBBD5 blue)")
    md.append("- White circle with black edge: CDT point (not GT)")
    md.append("- Left ticks: range in metres (every 200 m); bottom ticks: azimuth in degrees")
    md.append("- Header line 2: W x H, r0..rhi m, azimuth span, selected GT / raw boxed rows / CDT counts")
    md.append("")
    md.append("## Files")
    md.append("")
    md.append("- `preview_index.csv`: one row per frame (dimensions, range/azimuth, vmin/vmax, GT/raw/CDT counts, selection counts)")
    md.append("- `preview_gt_details.csv`: `gt_selected` (chosen box + mode), `gt_raw` (every candidate, `selected` flag, area_px, peak_db, mean_db) and `cdt` rows")
    md.append("- `preview_build_summary.json`: machine-readable summary")
    md.append("")
    md.append("## First / last entries")
    md.append("")
    for r in index_rows[:3] + index_rows[-3:]:
        md.append("- `%s`  %s f%s  GT=%s" % (r["file"], r["scene"], r["frame"], r["n_gt"]))
    md.append("")
    (out_dir / "PREVIEW_INDEX.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

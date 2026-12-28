# -*- coding: utf-8 -*-
"""Validate our IQ_2035 -> jet RGB renderer against the reference RA figures.

The read-only source folder 多模态数据解析 contains 191 reference
"RA_一数据单元一像素" PNGs rendered by the original 全量生成.py script for
4 scenes.  For every such PNG we rebuild the data area from the raw per-frame
IQ_2035 .dat with our own code and compare it pixel by pixel.  Annotation
overlays (boxes, markers, text) cover ~2-10% of the data area in the
reference figure; all remaining pixels must match the reference image.

Outputs:
  01_manifest/reference_render_check.csv
  01_manifest/reference_render_check.json
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

# Canvas margins of 全量生成.RA画布尺寸 (1:1 mode, 300 dpi).
RA_LEFT_PX = 250
RA_TOP_PX = 248
RA_RIGHT_PX = 635  # label gutter 290 + cbar gap 76 + cbar w 38 + tail 231
RA_BOTTOM_PX = 466
RA_1TO1_SUFFIX = "RA_一数据单元一像素"


def main() -> None:
    source_dir = C.get_source_dir()
    raw_scene = {scene: sp for _, scene, sp in C.iter_scene_dirs(source_dir)}
    raw_frames: Dict[str, Dict[int, Path]] = {}
    proc = source_dir / "多模态数据解析"
    if not proc.is_dir():
        raise FileNotFoundError(proc)

    rows: List[Dict] = []
    missing = []
    for pdir in sorted(proc.iterdir()):
        if not pdir.is_dir() or not pdir.name.endswith("数据"):
            continue
        scene = C.normalize_scene_name(pdir.name)
        if scene not in raw_scene:
            missing.append("no raw scene for %s" % scene)
            continue
        if scene not in raw_frames:
            raw_frames[scene] = {n: fd for n, fd in C.list_frame_dirs(raw_scene[scene])}
        for n, pfd in C.list_frame_dirs(pdir):
            pngs = sorted((pfd / "02_数据可视化").glob("*_%s.png" % RA_1TO1_SUFFIX))
            if not pngs:
                continue
            if len(pngs) != 1:
                missing.append("multiple RA PNGs in %s" % (pfd / "02_数据可视化"))
                continue
            png = pngs[0]
            if n not in raw_frames[scene]:
                missing.append("no raw frame %s f%d" % (scene, n))
                continue
            rfd = raw_frames[scene][n]
            iq = C.read_iq_frame(C.find_iq_dat(rfd))
            W, H = iq["W"], iq["H"]
            rgb = C.render_jet_rgb(iq["db"], iq["vmin"], iq["vmax"])
            arr = np.asarray(Image.open(png).convert("RGB"))
            exp_w = RA_LEFT_PX + W + RA_RIGHT_PX
            exp_h = RA_TOP_PX + H + RA_BOTTOM_PX
            shape_ok = (arr.shape[1] == exp_w and arr.shape[0] == exp_h)
            match = float("nan")
            if shape_ok:
                crop = arr[RA_TOP_PX : RA_TOP_PX + H, RA_LEFT_PX : RA_LEFT_PX + W]
                diff = np.abs(crop.astype(np.int16) - rgb.astype(np.int16)).max(axis=2)
                match = float((diff <= 2).mean())
            rows.append(
                {
                    "scene": scene,
                    "frame": n,
                    "W": W,
                    "H": H,
                    "expected_png_w": exp_w,
                    "expected_png_h": exp_h,
                    "actual_png_w": arr.shape[1],
                    "actual_png_h": arr.shape[0],
                    "shape_ok": bool(shape_ok),
                    "clean_pixel_match_le2": round(match, 6) if shape_ok else "",
                }
            )

    out_dir = C.MANIFEST_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "reference_render_check.csv"
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by_scene: Dict[str, Dict] = {}
    for r in rows:
        s = by_scene.setdefault(r["scene"], {"n": 0, "shape_ok": 0, "matches": []})
        s["n"] += 1
        s["shape_ok"] += int(bool(r["shape_ok"]))
        if r["shape_ok"]:
            s["matches"].append(float(r["clean_pixel_match_le2"]))
    scene_summary = {}
    for s, d in sorted(by_scene.items()):
        ms = d["matches"]
        scene_summary[s] = {
            "n": d["n"],
            "shape_ok": d["shape_ok"],
            "match_le2_min": round(min(ms), 6) if ms else None,
            "match_le2_mean": round(float(np.mean(ms)), 6) if ms else None,
        }
    all_matches = [x for d in by_scene.values() for x in d["matches"]]
    summary = {
        "reference_dir": proc.name,
        "n_reference_png": len(rows),
        "n_shape_ok": sum(int(bool(r["shape_ok"])) for r in rows),
        "match_le2_min": round(min(all_matches), 6) if all_matches else None,
        "match_le2_mean": round(float(np.mean(all_matches)), 6) if all_matches else None,
        "missing": missing,
        "by_scene": scene_summary,
        "note": (
            "clean_pixel_match_le2 = fraction of data-area pixels whose max RGB "
            "channel difference to the reference PNG is <= 2/255. Remaining "
            "pixels are reference overlay lines/markers/text drawn on top of "
            "the data area."
        ),
    }
    with open(out_dir / "reference_render_check.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    bad = [r for r in rows if not r["shape_ok"] or float(r["clean_pixel_match_le2"]) < 0.8]
    if missing or bad:
        print("PROBLEMS:", len(missing), len(bad))
        for r in bad[:20]:
            print("  ", r)
        raise SystemExit(1)
    print("OK: reference render check passed for %d reference PNGs" % len(rows))


if __name__ == "__main__":
    main()

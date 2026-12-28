# -*- coding: utf-8 -*-
"""Shared constants and parsers for the radar YOLO benchmark (IQ_2035 -> jet RGB).

All paths are derived from this file's location, so the workspace can be moved
or copied to another machine without editing the scripts.  Before reading the
read-only source dataset, set the RADAR_SOURCE_DIR environment variable.

Input representation follows the reference 多模态数据解析 RA script
(公共函数.读取IQ帧 / 全量生成.绘制RA):
  * IQ_2035_*.dat: W consecutive pulse blocks, each = 224-byte header followed
    by nbin float32 I/Q pairs (interleaved I, Q).  Header fields used:
    az code uint32 @ 24:28, r0 uint16 @ 114:116, nbin uint32 @ 116:120.
  * db = 10*log10(I^2 + Q^2 + 1e-12).
  * Azimuth codes (0..449999) are expanded to a continuous scan angle
    (add 450000 on a >225000 reverse jump), divided by 1250 codes/degree.
  * Range step is 0.6 m per bin; r0 is the NEAREST range in metres;
    frame extent is rlo=r0-0.3 .. rhi=r0+(nbin-0.5)*0.6.
  * Per-frame vmin = p5(db), vmax = p99.9(db); matplotlib 'jet' colormap;
    one pulse column x one range bin = one pixel.
  * Image orientation matches the reference RA figure when opened top-down:
    x = azimuth (pulse index, increasing right), y = range (far at top,
    near at bottom).  Render helper returns array shape (H, W, 3) in that
    orientation, so frame pixel boxes and YOLO labels share one convention:
    xyxy = [x0, y0, x1, y1] with x in [0, W], y in [0, H] (y top = far).
"""
from __future__ import annotations

import csv
import math
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

WORKSPACE = Path(__file__).resolve().parents[1]
SOURCE_DIR_ENV = "RADAR_SOURCE_DIR"
SOURCE_DIR_EXAMPLE = r"Y:\多模态已标注目标数据MariMM重新组织"

SPLIT_CSV = WORKSPACE / "03_dataset" / "splits" / "split_primary_ship_v1.csv"
SCENE_META_DIR = WORKSPACE / "01_manifest" / "scene_meta"
MANIFEST_DIR = WORKSPACE / "01_manifest"
DATASET_DIR = WORKSPACE / "03_dataset"
IMAGES_DIR = DATASET_DIR / "images"
LABELS_DIR = DATASET_DIR / "labels"
PREVIEW_DIR = WORKSPACE / "02_rendered" / "previews"

# Tile configuration.
TILE = 1024
STRIDE = 768
GT_MIN_VISIBLE = 0.5

# IQ_2035 / RA rendering constants (from 多模态数据解析/示例脚本/配置.py).
RANGE_STEP = 0.6          # metres per range bin
AZ_CODES_PER_DEG = 1250.0  # az code units per degree
AZ_FULL = 450000           # 360 degrees in az code units
AZ_WRAP = 225000           # reverse-jump threshold for unwrapping
IQ_HEADER = 224            # bytes per pulse header
GT_PERCENTILES = (5.0, 99.9)

# Preview colours (from 全量生成.py / 配置.py).
ST_COLOR = (230, 75, 53)      # #E64B35
AT_COLOR = (77, 187, 213)     # #4DBBD5
GT_COLOR = (0, 220, 60)
RT_COLOR = (255, 220, 0)
CDT_COLOR = (255, 255, 255)

# Source folders.
SUBSETS = {
    "01单目标数据集": "01",
    "02多目标数据集": "02",
}
FRAME_RE = re.compile(r"^(\d+)_第(\d+)帧$")
GT_TYPES = {"ST", "AT", "RT"}  # RT is future-proofing only; no RT rows today.


def get_source_dir() -> Path:
    """Resolve the read-only source dataset directory from RADAR_SOURCE_DIR."""
    raw = os.environ.get(SOURCE_DIR_ENV, "").strip()
    if not raw:
        raise RuntimeError(
            "%s is not set. Set it to the read-only source dataset directory "
            "(Windows example: %s)." % (SOURCE_DIR_ENV, SOURCE_DIR_EXAMPLE)
        )
    source_dir = Path(raw).expanduser()
    if not source_dir.is_dir():
        raise FileNotFoundError(
            "%s is not a directory: %s" % (SOURCE_DIR_ENV, source_dir)
        )
    return source_dir.resolve()


def normalize_scene_name(name: str) -> str:
    """Canonical scene id: strip '.zip' (split/stats tables) and trailing '数据'."""
    name = name.strip()
    if name.lower().endswith(".zip"):
        name = name[:-4]
    if name.endswith("数据"):
        name = name[:-2]
    return name


def primary_ship_of(scene: str) -> str:
    m = re.search(r"_AT_(\d+)", scene)
    if not m:
        raise ValueError("cannot parse primary ship from scene: %s" % scene)
    return m.group(1)


def load_split_map(split_csv: Path = SPLIT_CSV) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with open(split_csv, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            mapping[normalize_scene_name(row["scene"].strip())] = row["split"].strip()
    return mapping


def iter_scene_dirs(source_dir: Optional[Path] = None) -> Iterable[Tuple[str, str, Path]]:
    """Yield (source_code, scene_id, scene_path) for all scenes."""
    if source_dir is None:
        source_dir = get_source_dir()
    else:
        source_dir = Path(source_dir)
    for sub_name, code in SUBSETS.items():
        sub = source_dir / sub_name
        if not sub.is_dir():
            raise FileNotFoundError("source subset not found: %s" % sub)
        for p in sorted(sub.iterdir()):
            if p.is_dir():
                yield code, normalize_scene_name(p.name), p


def list_frame_dirs(scene_path: Path) -> List[Tuple[int, Path]]:
    out: List[Tuple[int, Path]] = []
    for p in scene_path.iterdir():
        if not p.is_dir():
            continue
        m = FRAME_RE.match(p.name)
        if m:
            n1, n2 = int(m.group(1)), int(m.group(2))
            if n1 != n2:
                raise ValueError("frame folder prefix/suffix mismatch: %s" % p)
            out.append((n1, p))
    out.sort(key=lambda t: t[0])
    return out


def radar_dir_of_frame(frame_dir: Path) -> Path:
    return frame_dir / "01_雷达源数据及目标标注"


def find_iq_dat(frame_dir: Path) -> Path:
    rdir = radar_dir_of_frame(frame_dir)
    files = sorted(rdir.glob("IQ_2035_*.dat"))
    if len(files) != 1:
        raise FileNotFoundError(
            "expected exactly one IQ_2035_*.dat in %s, found %d" % (rdir, len(files))
        )
    return files[0]


def find_csv(frame_dir: Path) -> Path:
    p = radar_dir_of_frame(frame_dir) / "CutDataTarget.csv"
    if not p.is_file():
        raise FileNotFoundError("missing CutDataTarget.csv: %s" % p)
    return p


def expand_az_codes(az_codes: np.ndarray) -> np.ndarray:
    """Unwrap 0..449999 azimuth codes into a continuous increasing sequence.

    Mirrors 公共函数.展开方位码: a reverse jump >225000 codes is a 360-degree
    wrap and adds 450000 codes to the step.
    """
    a = np.asarray(az_codes, dtype=np.int64)
    if a.size == 0:
        raise ValueError("empty azimuth code array")
    d = np.diff(a)
    steps = np.where(d < -AZ_WRAP, d + AZ_FULL, d)
    acc = np.empty_like(a, dtype=np.int64)
    acc[0] = a[0]
    acc[1:] = a[0] + np.cumsum(steps)
    return acc


def azimuth_edges(az_deg: np.ndarray) -> np.ndarray:
    """Pixel-edge azimuths from per-pulse angles (same rule as 绘制RA)."""
    az_deg = np.asarray(az_deg, dtype=np.float64)
    if az_deg.size < 2:
        raise ValueError("need at least 2 pulses to build azimuth edges")
    mid = (az_deg[1:] + az_deg[:-1]) / 2.0
    first = az_deg[0] - (az_deg[1] - az_deg[0]) / 2.0
    last = az_deg[-1] + (az_deg[-1] - az_deg[-2]) / 2.0
    return np.concatenate(([first], mid, [last]))


def range_extent(r0: int, nbin: int) -> Tuple[float, float]:
    """Return (rlo, rhi): pixel-edge range extent in metres."""
    rlo = float(r0) - RANGE_STEP / 2.0
    rhi = float(r0) + (nbin - 0.5) * RANGE_STEP
    return rlo, rhi


def read_iq_frame(dat_path: Path) -> Dict:
    """Load one per-frame IQ_2035 .dat and compute the dB matrix.

    Returns a dict with:
      db (float32, shape W x nbin, row=pulse, col=range near->far),
      az_codes, acc, az_deg (length W), az_edges (length W+1),
      r0 (int metres), nbin, W, H (=nbin), rlo, rhi, vmin, vmax.
    """
    dat_path = Path(dat_path)
    size = dat_path.stat().st_size
    with open(dat_path, "rb") as f:
        head = f.read(IQ_HEADER)
    if len(head) < IQ_HEADER:
        raise ValueError("IQ file shorter than header: %s" % dat_path)
    r0 = int.from_bytes(head[114:116], "little")
    nbin = int.from_bytes(head[116:120], "little")
    if r0 <= 0 or nbin <= 0:
        raise ValueError("bad IQ header r0=%d nbin=%d: %s" % (r0, nbin, dat_path))
    stride = IQ_HEADER + nbin * 8
    if size % stride != 0:
        raise ValueError(
            "IQ file size %d not divisible by stride %d (nbin=%d): %s"
            % (size, stride, nbin, dat_path)
        )
    W = size // stride
    raw = np.fromfile(dat_path, dtype=np.uint8).reshape(W, stride)

    # Header fields: validate uniformity across pulses.
    az_codes = raw[:, 24:28].copy().view("<u4").ravel().astype(np.int64)
    r0_all = raw[:, 114:116].copy().view("<u2").ravel()
    nbin_all = raw[:, 116:120].copy().view("<u4").ravel()
    if int(r0_all.min()) != int(r0_all.max()) or int(nbin_all.min()) != int(nbin_all.max()):
        raise ValueError("non-uniform r0/nbin across pulses: %s" % dat_path)

    iq = raw[:, IQ_HEADER:].view("<f4")
    I = np.ascontiguousarray(iq[:, ::2])
    Q = np.ascontiguousarray(iq[:, 1::2])
    pw = I * I + Q * Q
    db = (10.0 * np.log10(pw + np.float32(1e-12))).astype(np.float32)
    if db.shape != (W, nbin):
        raise ValueError("unexpected IQ payload shape %s: %s" % (db.shape, dat_path))

    acc = expand_az_codes(az_codes)
    az_deg = acc.astype(np.float64) / AZ_CODES_PER_DEG
    if not np.all(np.diff(az_deg) > 0):
        raise ValueError("azimuth codes are not strictly increasing: %s" % dat_path)
    edges = azimuth_edges(az_deg)
    rlo, rhi = range_extent(r0, nbin)
    vmin, vmax = np.percentile(db, GT_PERCENTILES)
    return {
        "db": db,
        "az_codes": az_codes,
        "acc": acc,
        "az_deg": az_deg,
        "az_edges": edges,
        "r0": r0,
        "nbin": nbin,
        "W": W,
        "H": nbin,
        "rlo": rlo,
        "rhi": rhi,
        "vmin": float(vmin),
        "vmax": float(vmax),
        "stride": stride,
    }


def render_jet_rgb(db: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Map dB (W x nbin, near->far) to a top-down RGB uint8 image (H, W, 3).

    Orientation: x=azimuth (pulse columns), y=range with FAR at the top, i.e.
    the reference RA figure's display orientation.  Colormap and byte mapping
    reproduce matplotlib's jet + Agg output (verified pixel-exact on clean
    pixels of the reference PNG).
    """
    from matplotlib import colormaps

    if vmax > vmin:
        norm = np.clip((db - np.float32(vmin)) * np.float32(1.0 / (vmax - vmin)), 0.0, 1.0)
    else:
        norm = np.zeros_like(db, dtype=np.float32)
    rgba = colormaps["jet"](norm, bytes=True)  # (W, H, 4) uint8
    img = rgba[:, :, :3].transpose(1, 0, 2)[::-1]
    return np.ascontiguousarray(img)


def nearest_to_start(angle: float, start: float) -> float:
    """Map an absolute angle to the branch closest to the frame start angle."""
    return start + ((angle - start + 180.0) % 360.0 - 180.0)


def read_gt_rows(csv_path: Path, frame_no: int, iq: Dict) -> Dict:
    """Read CutDataTarget.csv GT boxes in the reference RA coordinate system.

    Follows 全量生成.读取标注:
      * filter rows by frame number (per-frame CSVs contain one frame only);
      * ST/AT boxes use [外接矩形]起始/结束角度(°) via 归近起始 against the
        frame's first pulse azimuth, and 起始/结束距离(米).  The 角度修正(°)
        column applies to the centre azimuth only (same as the reference).
      * boxes are mapped to frame pixels: x along azimuth (edges from pulse
        midpoints), y down from the far range edge; then clamped to
        [0, W] x [0, H].
      * CDT rows are counted and returned as markers but are NOT GT.

    Returns dict with:
      rows: list of GT box dicts {type, tid, xyxy, angle_box, center, clipped}
      marks: list of annotation-centre dicts for every valid row (ST/AT/CDT/RT)
      n_total, n_cdt, n_clipped, n_bad_box
    """
    az0 = float(iq["az_deg"][0])
    az1 = float(iq["az_deg"][-1])
    e0 = float(iq["az_edges"][0])
    e1 = float(iq["az_edges"][-1])
    W = int(iq["W"])
    H = int(iq["H"])
    rlo, rhi = float(iq["rlo"]), float(iq["rhi"])

    def map_x(a: float) -> float:
        return (a - e0) / (e1 - e0) * W

    def map_y(r: float) -> float:
        return H - (r - rlo) / RANGE_STEP

    rows: List[Dict] = []
    marks: List[Dict] = []
    n_total = 0
    n_cdt = 0
    n_clipped = 0
    n_bad_box = 0
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            try:
                row_frame = int((r.get("帧序号") or "0").strip())
            except ValueError:
                row_frame = -1
            if row_frame != frame_no:
                continue
            n_total += 1
            typ = (r.get("目标类型") or "").strip().upper()
            tid = (r.get("目标编号") or "").strip()
            if typ == "CDT":
                n_cdt += 1

            # Centre marker (reference uses (目标方位 - 角度修正) % 360).
            center = None
            try:
                corr = float(r.get("角度修正(°)") or 0.0)
                c_az = nearest_to_start((float(r["目标方位(°)"]) - corr) % 360.0, az0)
                c_dist = float(r["目标距离(米)"])
                c_az_disp = min(max(c_az, az0), az1)
                c_dist_disp = min(max(c_dist, float(iq["r0"])),
                                  float(iq["r0"] + (H - 1) * RANGE_STEP))
                center = [map_x(c_az_disp), map_y(c_dist_disp)]
            except (KeyError, TypeError, ValueError):
                center = None
            marks.append(
                {
                    "type": typ,
                    "tid": tid,
                    "center": center,
                    "az_deg": c_az if center is not None else None,
                    "dist_m": c_dist if center is not None else None,
                }
            )

            if typ not in GT_TYPES:
                continue
            try:
                a1_raw = float(r["[外接矩形]起始角度(°)"])
                a2_raw = float(r["[外接矩形]结束角度(°)"])
                r1_raw = float(r["[外接矩形]起始距离(米)"])
                r2_raw = float(r["[外接矩形]结束距离(米)"])
            except (KeyError, TypeError, ValueError):
                n_bad_box += 1
                continue
            if not (math.isfinite(a1_raw) and math.isfinite(a2_raw)
                    and math.isfinite(r1_raw) and math.isfinite(r2_raw)):
                n_bad_box += 1
                continue

            a1 = nearest_to_start(a1_raw, az0)
            a2 = nearest_to_start(a2_raw, az0)
            if a2 < a1:
                a2 += 360.0
            if a2 <= a1 or r2_raw <= r1_raw:
                n_bad_box += 1
                continue

            # Clip to frame pixel extent (angle edges, range extent).
            c_a1 = min(max(a1, e0), e1)
            c_a2 = min(max(a2, e0), e1)
            c_r1 = min(max(r1_raw, rlo), rhi)
            c_r2 = min(max(r2_raw, rlo), rhi)
            clipped = (c_a1 != a1) or (c_a2 != a2) or (c_r1 != r1_raw) or (c_r2 != r2_raw)
            xa, xb = map_x(c_a1), map_x(c_a2)
            ya, yb = map_y(c_r2), map_y(c_r1)
            x0, x1 = min(xa, xb), max(xa, xb)
            y0, y1 = min(ya, yb), max(ya, yb)
            x0 = min(max(x0, 0.0), float(W))
            x1 = min(max(x1, 0.0), float(W))
            y0 = min(max(y0, 0.0), float(H))
            y1 = min(max(y1, 0.0), float(H))
            if x1 <= x0 or y1 <= y0:
                n_bad_box += 1
                continue
            if clipped:
                n_clipped += 1
            rows.append(
                {
                    "type": typ,
                    "tid": tid,
                    "xyxy": [x0, y0, x1, y1],
                    "angle_box": [a1, a2, r1_raw, r2_raw],
                    "center": center,
                    "clipped": bool(clipped),
                }
            )
    return {
        "rows": rows,
        "marks": marks,
        "n_total": n_total,
        "n_cdt": n_cdt,
        "n_clipped": n_clipped,
        "n_bad_box": n_bad_box,
    }


def box_area(xyxy: Sequence[float]) -> float:
    """Area of a frame-pixel box [x0, y0, x1, y1]."""
    return max(float(xyxy[2]) - float(xyxy[0]), 0.0) * max(
        float(xyxy[3]) - float(xyxy[1]), 0.0
    )


def rects_intersect(a_xyxy: Sequence[float], b_xyxy: Sequence[float]) -> bool:
    """True when two boxes overlap with positive area (touching is disjoint)."""
    return (
        min(float(a_xyxy[2]), float(b_xyxy[2]))
        > max(float(a_xyxy[0]), float(b_xyxy[0]))
        and min(float(a_xyxy[3]), float(b_xyxy[3]))
        > max(float(a_xyxy[1]), float(b_xyxy[1]))
    )


def echo_stats(iq: Dict, xyxy: Sequence[float]) -> Tuple[float, float]:
    """Return (peak dB, mean dB) of IQ echo inside one portrait frame box.

    db has shape (W pulses, H range bins near->far); portrait pixel row y=0 is
    the far edge, so pixel rows [iy0, iy1) map to range bins
    [H - iy1, H - iy0).  Pixel bounds are rounded outward to cover the box.
    """
    W, H = int(iq["W"]), int(iq["H"])
    db = iq["db"]
    x0, y0, x1, y1 = [float(v) for v in xyxy]
    ix0 = max(0, min(W - 1, int(math.floor(x0))))
    ix1 = max(ix0 + 1, min(W, int(math.ceil(x1))))
    iy0 = max(0, min(H - 1, int(math.floor(y0))))
    iy1 = max(iy0 + 1, min(H, int(math.ceil(y1))))
    sub = db[ix0:ix1, H - iy1 : H - iy0]
    if sub.size == 0:
        return float("-inf"), float("-inf")
    return float(np.max(sub)), float(np.mean(sub, dtype=np.float64))


def select_gt_boxes(
    rows: List[Dict], iq: Optional[Dict] = None, keep_members: bool = False
) -> List[Dict]:
    """Select exactly one GT box per (frame, target id) from raw ST/AT rows.

    Rationale: rows sharing 目标编号 in the same frame are multi-layer boxes of
    the same target, not separate targets; rows with different target ids are
    never merged.  Selection rule for one id group (locked 2026-12-27):
      * one row -> keep it (sel_mode='single');
      * several rows whose boxes are pairwise disjoint -> keep the row whose
        box has the highest peak echo dB (tie: higher mean dB, then smaller
        area, then original row order) (sel_mode='peak');
      * several rows with any overlap -> keep the smallest pixel area box
        (tie: smaller max side, then original row order) (sel_mode='min').

    Input boxes are clipped frame-pixel xyxy=[x0,y0,x1,y1].  Output boxes keep
    the same convention, plus selection metadata.  `iq` is required for the
    'peak' branch; without it a disjoint group falls back to 'min'.
    """
    by_key: Dict[str, List[int]] = {}
    order: List[Tuple[str, List[int]]] = []
    for i, r in enumerate(rows):
        tid = (r.get("tid") or "").strip()
        if tid in ("", "-1", "0"):
            # Defensive: unkeyed rows stay separate rather than being merged.
            order.append(("__row%d" % i, [i]))
            continue
        if tid not in by_key:
            by_key[tid] = []
            order.append((tid, by_key[tid]))
        by_key[tid].append(i)

    out: List[Dict] = []
    for _key, idxs in order:
        group = [rows[i] for i in idxs]
        n = len(group)
        stats: List[Tuple[float, float]] = []
        if n > 1 and iq is not None:
            stats = [echo_stats(iq, r["xyxy"]) for r in group]
        if n == 1:
            sel = 0
            mode = "single"
        else:
            disjoint = True
            for i in range(n):
                for j in range(i + 1, n):
                    if rects_intersect(group[i]["xyxy"], group[j]["xyxy"]):
                        disjoint = False
                        break
                if not disjoint:
                    break
            if disjoint and iq is not None:
                sel = max(
                    range(n),
                    key=lambda j: (
                        stats[j][0],
                        stats[j][1],
                        -box_area(group[j]["xyxy"]),
                    ),
                )
                mode = "peak"
            else:
                sel = min(
                    range(n),
                    key=lambda j: (
                        box_area(group[j]["xyxy"]),
                        max(
                            float(group[j]["xyxy"][2]) - float(group[j]["xyxy"][0]),
                            float(group[j]["xyxy"][3]) - float(group[j]["xyxy"][1]),
                        ),
                    ),
                )
                mode = "min"

        chosen = group[sel]
        types_all = sorted({r["type"] for r in group})
        ids_all = sorted({(r.get("tid") or "") for r in group if (r.get("tid") or "")})
        item = {
            "xyxy": [float(v) for v in chosen["xyxy"]],
            "type": chosen["type"],
            "tid": chosen.get("tid", ""),
            "types": "+".join(types_all),
            "ids": ";".join(ids_all),
            "n_src": n,
            "n_candidates": n,
            "sel_mode": mode,
            "sel_idx": sel,
            "area_px": round(box_area(chosen["xyxy"]), 3),
            "peak_db": round(stats[sel][0], 4) if stats else None,
            "mean_db": round(stats[sel][1], 4) if stats else None,
            "member_stats": [
                {"peak_db": round(p, 4), "mean_db": round(m, 4)} for p, m in stats
            ]
            if stats
            else [],
        }
        if keep_members:
            item["members"] = group
        out.append(item)

    out.sort(
        key=lambda b: (
            b["xyxy"][1],
            b["xyxy"][0],
            b["xyxy"][3],
            b["xyxy"][2],
            b["tid"],
        )
    )
    return out


def union_area_boxes(boxes_xyxy: Sequence[Sequence[float]], W: int, H: int) -> int:
    """Exact pixel area of the union of clipped frame-pixel rectangles."""
    if not boxes_xyxy:
        return 0
    mask = np.zeros((H, W), dtype=bool)
    for x0, y0, x1, y1 in boxes_xyxy:
        ix0 = max(0, min(W, int(math.floor(x0))))
        iy0 = max(0, min(H, int(math.floor(y0))))
        ix1 = max(0, min(W, int(math.ceil(x1))))
        iy1 = max(0, min(H, int(math.ceil(y1))))
        if ix1 > ix0 and iy1 > iy0:
            mask[iy0:iy1, ix0:ix1] = True
    return int(mask.sum())


def tile_starts(H: int) -> List[int]:
    """Tile origins along the range (row) axis; only this axis slides."""
    if H <= TILE:
        return [0]
    k = int(math.ceil((H - TILE) / float(STRIDE)))
    return [i * STRIDE for i in range(k + 1)]


def tile_boxes(boxes: Sequence[Dict], y_start: int, W: int, H: int) -> List[Dict]:
    """Convert full-frame boxes to YOLO labels for the tile at row y_start.

    Tile spans rows [y_start, y_start+TILE) and cols [0, TILE) of the padded
    frame (frame occupies cols [0, W), rows [0, H); rest is zero padding).
    Boxes with < GT_MIN_VISIBLE of their original area visible are dropped.
    """
    out: List[Dict] = []
    for b in boxes:
        fx0, fy0, fx1, fy1 = b["xyxy"]
        tx0 = max(0.0, min(float(TILE), fx0))
        tx1 = max(0.0, min(float(TILE), fx1))
        ty0 = max(0.0, min(float(TILE), fy0 - y_start))
        ty1 = max(0.0, min(float(TILE), fy1 - y_start))
        if tx1 <= tx0 or ty1 <= ty0:
            continue
        orig_area = max((fx1 - fx0) * (fy1 - fy0), 1e-9)
        vis_area = (tx1 - tx0) * (ty1 - ty0)
        if vis_area / orig_area < GT_MIN_VISIBLE:
            continue
        cx = (tx0 + tx1) / 2.0 / TILE
        cy = (ty0 + ty1) / 2.0 / TILE
        bw = (tx1 - tx0) / TILE
        bh = (ty1 - ty0) / TILE
        out.append(
            {
                "cx": cx,
                "cy": cy,
                "w": bw,
                "h": bh,
                "tile_xyxy": [tx0, ty0, tx1, ty1],
                "src": b,
            }
        )
    return out


def yolo_label_line(box: Dict) -> str:
    return "0 %.6f %.6f %.6f %.6f" % (box["cx"], box["cy"], box["w"], box["h"])

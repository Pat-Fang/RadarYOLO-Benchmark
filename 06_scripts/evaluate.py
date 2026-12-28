# -*- coding: utf-8 -*-
"""Evaluate full-frame predictions against selected ST/AT ground truth.

Each frame contributes one selected GT box per target ID. Different target IDs
are kept separate and are never merged.

Radar metrics (user definitions, locked benchmark protocol):
  Pd  = (# GT boxes with any prediction at IoU >= 0.5) / (# GT boxes)
        A GT is hit if ANY retained prediction overlaps it at IoU >= 0.5
        (duplicate predictions therefore do not reduce Pd).
  Pfa = (# false prediction boxes) / (sum over frames of (W*H - |union GT|))
        A prediction is a false box iff its IoU with EVERY GT box in its frame
        is < 0.5.  Duplicate boxes (IoU >= 0.5 with an already-matched GT) are
        NOT false boxes; they are counted separately.
  FAR = (# false prediction boxes) / (# frames)

CV metrics computed on the same full-frame stitched predictions:
  * COCO-style AP@0.5 and mAP@0.5:0.95 (1:1 greedy matching, duplicates are FP),
  * P / R / F1 at the default confidence threshold and across a fixed
    confidence grid.

Note: the official P/R/F1/AP/mAP in the master table come from the framework's
default `val` output (see 06_scripts/val_one.py); this script's COCO numbers
are a full-frame cross-check.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

IOU_HIT = 0.5
COCO_THRESHOLDS = [0.5 + 0.05 * i for i in range(10)]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (N,4) and (M,4) xyxy boxes."""
    if a.size == 0 or b.size == 0:
        return np.zeros((a.shape[0], b.shape[0]), dtype=np.float32)
    ix0 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy0 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix1 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy1 = np.minimum(a[:, None, 3], b[None, :, 3])
    iw = np.clip(ix1 - ix0, 0.0, None)
    ih = np.clip(iy1 - iy0, 0.0, None)
    inter = iw * ih
    aa = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    bb = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = aa[:, None] + bb[None, :] - inter
    out = np.zeros_like(inter, dtype=np.float32)
    np.divide(inter, union, out=out, where=union > 0)
    return out


def greedy_match(iou: np.ndarray, scores: np.ndarray, thr: float) -> Tuple[List[int], List[int]]:
    """Greedy score-ordered 1:1 matching.  Returns (pred_idx, gt_idx) pairs."""
    if iou.size == 0:
        return [], []
    order = np.argsort(-scores, kind="stable")
    used_gt = np.zeros(iou.shape[1], dtype=bool)
    mp, mg = [], []
    for pi in order:
        row = iou[pi]
        cand = np.where(~used_gt & (row >= thr))[0]
        if cand.size == 0:
            continue
        gi = int(cand[np.argmax(row[cand])])
        used_gt[gi] = True
        mp.append(int(pi))
        mg.append(gi)
    return mp, mg


def coco_ap(frames: List[Dict], iou_thr: float) -> Tuple[float, np.ndarray, np.ndarray]:
    """COCO 101-point AP for one class on a list of frame payloads.

    Each frame dict: {"gt": (M,4), "pred": (N,4), "score": (N,)}.
    Returns (AP, recall_points, precision_points_at_101_recalls).
    """
    total_gt = sum(len(f["gt"]) for f in frames)
    if total_gt == 0:
        return 0.0, np.zeros(101), np.zeros(101)
    records = []  # (score, is_tp)
    for f in frames:
        g, p, s = f["gt"], f["pred"], f["score"]
        if len(p) == 0:
            continue
        iou = iou_matrix(p, g)
        order = np.argsort(-s, kind="stable")
        used_gt = np.zeros(len(g), dtype=bool)
        for pi in order:
            row = iou[pi]
            cand = np.where(~used_gt & (row >= iou_thr))[0]
            if cand.size == 0:
                records.append((float(s[pi]), 0))
            else:
                gi = int(cand[np.argmax(row[cand])])
                used_gt[gi] = True
                records.append((float(s[pi]), 1))
    if not records:
        return 0.0, np.zeros(101), np.zeros(101)
    records.sort(key=lambda t: -t[0])
    tp = np.array([r[1] for r in records], dtype=np.float64)
    fp = 1.0 - tp
    ctp = np.cumsum(tp)
    cfp = np.cumsum(fp)
    rec = ctp / total_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    # Precision envelope (COCO: precision at recall r = max precision for r' >= r).
    env = np.maximum.accumulate(prec[::-1])[::-1]
    rec_thr = np.linspace(0.0, 1.0, 101)
    q = np.zeros(101)
    for i, r in enumerate(rec_thr):
        idx = np.searchsorted(rec, r, side="left")
        q[i] = env[idx] if idx < len(env) else 0.0
    return float(q.mean()), rec, prec


def eval_model(
    model: str,
    pred_json: Path,
    out_dir: Path,
    conf_default: float = 0.25,
    split: str = "test",
) -> Dict:
    with open(pred_json, "r", encoding="utf-8") as f:
        pdata = json.load(f)
    settings = pdata.get("settings", {})
    conf_default = float(settings.get("conf", conf_default))

    with open(C.DATASET_DIR / "fullframe_gt.json", "r", encoding="utf-8") as f:
        gt_data = json.load(f)
    gt_frames = [fr for fr in gt_data["frames"] if fr["split"] == split]

    pred_map = {}
    for fr in pdata.get("frames", []):
        pred_map[(fr["scene"], int(fr["frame"]))] = fr

    frames = []
    per_frame_rows = []
    missing_pred_frames = 0
    n_gt_total = 0
    n_pred_total = 0
    n_hit_total = 0
    n_fp_total = 0
    n_dup_total = 0
    n_tp_total = 0
    pfa_den_total = 0

    for fr in gt_frames:
        key = (fr["scene"], int(fr["frame"]))
        W, H = int(fr["W"]), int(fr["H"])
        gboxes = np.array([b["xyxy"] for b in fr["boxes"]], dtype=np.float32).reshape(-1, 4)
        # Clip GT to the frame for safety (portrait pixels: x in [0,W], y in [0,H]).
        gboxes[:, [0, 2]] = np.clip(gboxes[:, [0, 2]], 0, W)
        gboxes[:, [1, 3]] = np.clip(gboxes[:, [1, 3]], 0, H)
        garea = np.maximum(gboxes[:, 2] - gboxes[:, 0], 0) * np.maximum(gboxes[:, 3] - gboxes[:, 1], 0)
        frame_area = W * H
        # Exact GT union area is stored per frame (from build); fall back to sum.
        union_area = int(round(garea.sum()))
        # Use frames.csv exact union area if available (loaded below).
        pf = pred_map.get(key)
        if pf is None:
            missing_pred_frames += 1
            pboxes = np.zeros((0, 4), dtype=np.float32)
            scores = np.zeros((0,), dtype=np.float32)
        else:
            pboxes = np.array(pf.get("boxes", []), dtype=np.float32).reshape(-1, 4)
            scores = np.array(pf.get("scores", []), dtype=np.float32).reshape(-1)
            if len(scores) != len(pboxes):
                raise ValueError("boxes/scores length mismatch in %s" % (key,))
            if len(pboxes):
                pboxes[:, [0, 2]] = np.clip(pboxes[:, [0, 2]], 0, W)
                pboxes[:, [1, 3]] = np.clip(pboxes[:, [1, 3]], 0, H)
                valid = (pboxes[:, 2] > pboxes[:, 0]) & (pboxes[:, 3] > pboxes[:, 1])
                pboxes, scores = pboxes[valid], scores[valid]
        frames.append({"key": key, "gt": gboxes, "pred": pboxes, "score": scores, "union_area": union_area})
        n_gt_total += len(gboxes)
        n_pred_total += len(pboxes)
        per_frame_rows.append(
            {
                "scene": fr["scene"],
                "source": fr["source"],
                "primary_ship": fr["primary_ship"],
                "split": split,
                "frame": fr["frame"],
                "W": W,
                "H": H,
                "frame_area": frame_area,
                "n_gt": int(len(gboxes)),
                "n_pred": int(len(pboxes)),
                "pred_max_score": float(scores.max()) if len(scores) else 0.0,
            }
        )

    # Load exact per-frame union / Pfa denominators from frames.csv.
    exact = {}
    with open(C.MANIFEST_DIR / "frames.csv", "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["split"] == split:
                exact[(row["scene"], int(row["frame"]))] = (
                    int(row["gt_union_area"]),
                    int(row["pfa_denominator"]),
                )

    # Per-frame radar metrics.
    frame_coco = []
    per_frame_by_key = {}
    confs = [conf_default, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    conf_stats = {c: {"tp": 0, "fp": 0, "n_pred": 0} for c in confs}
    for i, f in enumerate(frames):
        key = f["key"]
        g, p, s = f["gt"], f["pred"], f["score"]
        if key in exact:
            union_exact, pf_den = exact[key]
        else:
            frame_area = per_frame_rows[i]["H"] * per_frame_rows[i]["W"]
            union_exact = int(f["union_area"])
            pf_den = frame_area - union_exact
        pfa_den_total += pf_den

        iou = iou_matrix(p, g)
        # Pd: each GT hit by any prediction at IoU >= 0.5.
        if len(g) and len(p):
            hits = (iou.max(axis=0) >= IOU_HIT).sum()
        else:
            hits = 0
        # 1:1 greedy matching for TP / duplicate / false split.
        mp, mg = greedy_match(iou, s, IOU_HIT)
        matched_p = set(mp)
        max_iou_pred = iou.max(axis=1) if (len(g) and len(p)) else np.zeros((len(p),), dtype=np.float32)
        fp_idx = [j for j in range(len(p)) if j not in matched_p and max_iou_pred[j] < IOU_HIT]
        dup_idx = [j for j in range(len(p)) if j not in matched_p and max_iou_pred[j] >= IOU_HIT]
        n_hit_total += int(hits)
        n_tp_total += len(mp)
        n_fp_total += len(fp_idx)
        n_dup_total += len(dup_idx)
        row = per_frame_rows[i]
        row.update(
            {
                "gt_union_area": int(union_exact),
                "pfa_denominator": int(pf_den),
                "n_gt_hit_any": int(hits),
                "gt_hit_rate": float(hits) / len(g) if len(g) else float("nan"),
                "n_tp_1to1": len(mp),
                "n_fp": len(fp_idx),
                "n_dup": len(dup_idx),
            }
        )
        per_frame_by_key[key] = row
        frame_coco.append({"gt": g, "pred": p, "score": s})
        for c in confs:
            sel = s >= c
            if sel.any():
                psel = p[sel]
                ssel = s[sel]
                iou_sel = iou_matrix(psel, g)
                mp_c, _ = greedy_match(iou_sel, ssel, IOU_HIT)
                conf_stats[c]["tp"] += len(mp_c)
                conf_stats[c]["fp"] += int(sel.sum()) - len(mp_c)
                conf_stats[c]["n_pred"] += int(sel.sum())

    # COCO-style AP on full-frame stitched predictions.
    ap_by_thr = {}
    for thr in COCO_THRESHOLDS:
        ap, _, _ = coco_ap(frame_coco, thr)
        ap_by_thr[thr] = ap
    ap50 = ap_by_thr[0.5]
    map5095 = float(np.mean(list(ap_by_thr.values())))

    # Confidence curves + P/R/F1 at default conf.
    curve_rows = []
    for c in confs:
        tp, fp = conf_stats[c]["tp"], conf_stats[c]["fp"]
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / n_gt_total if n_gt_total else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        curve_rows.append(
            {
                "conf": c,
                "n_pred": conf_stats[c]["n_pred"],
                "tp": tp,
                "fp": fp,
                "precision": prec,
                "recall": rec,
                "f1": f1,
            }
        )
    default_curve = next(r for r in curve_rows if abs(r["conf"] - conf_default) < 1e-9) if any(
        abs(r["conf"] - conf_default) < 1e-9 for r in curve_rows
    ) else None

    # Per-scene aggregation.
    scenes: Dict[str, Dict] = {}
    for row in per_frame_rows:
        sc = scenes.setdefault(
            row["scene"],
            {
                "scene": row["scene"],
                "source": row["source"],
                "primary_ship": row["primary_ship"],
                "frames": 0,
                "n_gt": 0,
                "n_gt_hit_any": 0,
                "n_pred": 0,
                "n_tp_1to1": 0,
                "n_fp": 0,
                "n_dup": 0,
                "pfa_denominator": 0,
                "gt_union_area": 0,
            },
        )
        for k in ("n_gt", "n_gt_hit_any", "n_pred", "n_tp_1to1", "n_fp", "n_dup", "pfa_denominator", "gt_union_area"):
            sc[k] += int(row[k])
        sc["frames"] += 1
    scene_rows = []
    for sc in sorted(scenes.values(), key=lambda d: d["scene"]):
        sc["pd"] = sc["n_gt_hit_any"] / sc["n_gt"] if sc["n_gt"] else float("nan")
        sc["pfa"] = sc["n_fp"] / sc["pfa_denominator"] if sc["pfa_denominator"] else float("nan")
        sc["far"] = sc["n_fp"] / sc["frames"] if sc["frames"] else float("nan")
        scene_rows.append(sc)

    n_frames = len(frames)
    pd = n_hit_total / n_gt_total if n_gt_total else float("nan")
    pfa = n_fp_total / pfa_den_total if pfa_den_total else float("nan")
    far = n_fp_total / n_frames if n_frames else float("nan")

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "per_frame.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_frame_rows[0].keys()))
        w.writeheader()
        w.writerows(per_frame_rows)
    with open(out_dir / "per_scene.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(scene_rows[0].keys()))
        w.writeheader()
        w.writerows(scene_rows)
    with open(out_dir / "metrics_by_conf.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve_rows[0].keys()))
        w.writeheader()
        w.writerows(curve_rows)

    try:
        pred_rel = pred_json.resolve().relative_to(C.WORKSPACE).as_posix()
    except ValueError:
        pred_rel = pred_json.as_posix()
    result = {
        "model": model,
        "split": split,
        "predict_settings": settings,
        "pred_json": pred_rel,
        "n_frames": n_frames,
        "missing_pred_frames": missing_pred_frames,
        "n_gt_total": n_gt_total,
        "n_pred_total": n_pred_total,
        "pd": pd,
        "pd_hits": n_hit_total,
        "pfa": pfa,
        "pfa_denominator": pfa_den_total,
        "fp": n_fp_total,
        "far": far,
        "tp_1to1": n_tp_total,
        "duplicates": n_dup_total,
        "fullframe_coco": {
            "ap50": ap50,
            "map50_95": map5095,
            "ap_by_iou": {("%.2f" % k): v for k, v in ap_by_thr.items()},
            "default_conf": conf_default,
            "precision_default_conf": default_curve["precision"] if default_curve else None,
            "recall_default_conf": default_curve["recall"] if default_curve else None,
            "f1_default_conf": default_curve["f1"] if default_curve else None,
        },
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "fullframe_coco"}, ensure_ascii=False, indent=2))
    print("fullframe_coco:", json.dumps(result["fullframe_coco"], ensure_ascii=False))
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, help="model name, e.g. yolov8n")
    ap.add_argument(
        "--pred-json",
        default="",
        help="default: 04_models/<model>/predictions_fullframe.json",
    )
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    pred_json = (
        Path(args.pred_json)
        if args.pred_json
        else C.WORKSPACE / "04_models" / args.model / "predictions_fullframe.json"
    )
    out_dir = (
        Path(args.out_dir) if args.out_dir else C.WORKSPACE / "05_eval" / args.model
    )
    eval_model(args.model, pred_json, out_dir, split=args.split)


if __name__ == "__main__":
    main()

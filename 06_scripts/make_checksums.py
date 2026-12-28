# -*- coding: utf-8 -*-
"""Create or verify SHA256SUMS files for the benchmark workspace.

Core set (default): scripts, docs, manifests, splits, GT json, per-model
predictions / val metrics / train metadata, evaluation outputs, preview index
tables, pretrained weights.  With --tiles, also hash every dataset image and
label into SHA256SUMS_tiles.txt (slow; tens of GB of PNG tiles).

Usage:
  python 06_scripts/make_checksums.py                 # write SHA256SUMS.txt
  python 06_scripts/make_checksums.py --tiles         # also SHA256SUMS_tiles.txt
  python 06_scripts/make_checksums.py --verify SHA256SUMS.txt
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path
from typing import Iterable, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

CORE_PATTERNS = [
    "README.md",
    "README.en.md",
    "LICENSE",
    "THIRD_PARTY_NOTICES.md",
    "requirements.txt",
    "docs/*",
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
    "04_models/*/train/weights/best.pt",
    "05_eval/*.csv",
    "05_eval/*.json",
    "05_eval/*.md",
    "05_eval/*/*.csv",
    "05_eval/*/*.json",
    "weights/pretrained/*.pt",
]
TILE_PATTERNS = [
    "03_dataset/images/*/*.png",
    "03_dataset/labels/*/*.txt",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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


def write_sums(path: Path, files: List[Path]) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for p in files:
            f.write("%s  %s\n" % (sha256_file(p), p.relative_to(C.WORKSPACE).as_posix()))
    print("wrote %s (%d files)" % (path, len(files)))


def verify(sums_path: Path) -> int:
    bad = 0
    n = 0
    with open(sums_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            digest, rel = line.split("  ", 1)
            p = C.WORKSPACE / rel
            n += 1
            if not p.is_file():
                print("MISSING", rel)
                bad += 1
                continue
            got = sha256_file(p)
            if got != digest:
                print("MISMATCH", rel)
                bad += 1
    print("verified %d files, %d problems" % (n, bad))
    return 1 if bad else 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tiles", action="store_true")
    ap.add_argument("--verify", default="", help="verify an existing SHA256SUMS file")
    args = ap.parse_args()
    if args.verify:
        p = Path(args.verify)
        if not p.is_absolute():
            p = C.WORKSPACE / p
        raise SystemExit(verify(p))
    write_sums(C.WORKSPACE / "SHA256SUMS.txt", collect(CORE_PATTERNS))
    if args.tiles:
        write_sums(C.WORKSPACE / "SHA256SUMS_tiles.txt", collect(TILE_PATTERNS))


if __name__ == "__main__":
    main()

# RadarYOLO Benchmark

[English](README.en.md) | [中文](README.md)

This repository provides a single-class radar target detection benchmark built
from `IQ_2035` radar data. It merges the 01 single-target and 02 multi-target
subsets, splits scenes by primary ship at 70/15/15, and compares five n-scale
YOLO models under one training and evaluation protocol. Reported metrics cover
both COCO detection scores and radar metrics Pd, Pfa, and FAR.

> Status: manuscript preparation and experiments are in progress. Dataset
> construction is complete. Model training and final test evaluation are not
> fully complete. The paper link, dataset link, and final results will be added
> at release.

## Benchmark configuration

| Item | Setting |
|---|---|
| Input source | `IQ_2035_*.dat` |
| Input transform | IQ magnitude to dB, per-frame `p5`–`p99.9` stretch, `jet` RGB |
| Orientation | Vertical image, x=azimuth, y=range (far at top, near at bottom) |
| Tiling | `1024×1024` tiles, stride `768` along range, zero padding |
| Class | Single class `target`, class ID `0` |
| GT sources | `ST ∪ AT`; `RT` reserved; `CDT` is not GT |
| GT rule | One box per target ID per frame; different IDs stay separate |
| Split | Grouped by primary ship at 70/15/15 |
| Models | `YOLOv8n`, `YOLOv10n`, `YOLO11n`, `YOLO12n`, `YOLO26n` |
| Framework | Ultralytics `8.4.155` |
| Training | COCO pretrained, `imgsz=1024`, `batch=8`, `epochs=20`, `seed=0`, defaults otherwise |
| Default prediction | `conf=0.25`, `iou=0.7`, `max_det=300`, `imgsz=1024` |

## Dataset scale

| Split | Scenes | Frames | Tiles | GT boxes |
|---|---:|---:|---:|---:|
| train | 207 | 14,108 | 46,769 | 17,889 |
| val | 45 | 3,032 | 8,579 | 3,736 |
| test | 45 | 2,944 | 9,685 | 3,817 |
| Total | 297 | 20,084 | 65,033 | 25,442 |

The raw candidates contain 25,714 boxes. The one-box-per-target-ID rule selects
25,442 GT boxes. CDT detections are markers only and do not count as GT.
Unannotated bright spots are treated as clutter, with no ignore regions.

## Input and GT rules

Each `IQ_2035_*.dat` frame contains pulse blocks with a 224-byte header and
float32 interleaved I/Q samples. The code computes
`10*log10(I² + Q² + 1e-12)` in dB, applies per-frame `p5` and `p99.9` limits,
and maps values through matplotlib's `jet` colormap. One pulse by one range bin
maps to one pixel.

GT boxes come from the angle and range columns in `CutDataTarget.csv`. Within
a frame, rows are grouped by target ID. A single-row ID keeps its box. For
overlapping multi-row boxes, the smallest-area box is selected. For disjoint
multi-row boxes, the box with the highest peak echo dB is selected. Different
target IDs remain separate.

## Metrics

- `Pd`: GT boxes with IoU >= `0.5` divided by all GT boxes. Any matching
  prediction counts.
- `Pfa`: false boxes divided by the total non-GT pixel area
  `sum(W * H - GT_union_area)`. A false box has IoU < `0.5` with every GT box.
- `FAR`: false boxes divided by frame count.
- Duplicate boxes: extra predictions with IoU >= `0.5` to a GT box that do not
  enter 1:1 greedy matching. They are reported separately and excluded from
  `Pfa`.
- COCO metrics: `P/R/F1`, `AP@0.5`, and `mAP@0.5:0.95` from Ultralytics
  default `val`. A separate `fullframe_coco` score provides a cross-check.

## Quick start

### 1. Clone

```bash
git clone https://github.com/Pat-Fang/RadarYOLO-Benchmark.git
cd RadarYOLO-Benchmark
```

### 2. Install

See `docs/ENVIRONMENT.md` for the full tested environment. The reference setup
uses Python `3.9.25`, CUDA `12.8`, PyTorch `2.8.0+cu128`, and a 16 GB NVIDIA
GPU.

```bash
conda create -n radaryolo python=3.9 -y
conda activate radaryolo
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 3. Data

Before dataset release, rebuild the processed data from the read-only raw
source. After dataset release, download the processed artifacts and skip the
build commands below. Set `RADAR_SOURCE_DIR` to the raw source directory. Never
write into the source directory.

```powershell
$env:RADAR_SOURCE_DIR = "Y:\多模态已标注目标数据MariMM重新组织"
python 06_scripts/verify_iq_render.py
python 06_scripts/build_tiles.py --workers 8
python 06_scripts/verify_dataset.py --sample-images 100
python 06_scripts/make_dataset_yaml.py
```

After moving the workspace or downloading data, run
`python 06_scripts/make_dataset_yaml.py`. Numbered preview images are optional
for audit:

```bash
python 06_scripts/make_previews.py --workers 8
```

### 4. Train and evaluate

```bash
python 06_scripts/run_all.py train --epochs 20 --workers 8
python 06_scripts/run_all.py predict --split test
python 06_scripts/run_all.py summary --split test
```

`run_all.py train` skips models with an existing `train_meta.json` and resumes
an interrupted run from `weights/last.pt`. `run_all.py predict` runs default
`val`, full-frame prediction, and metric evaluation.

To recompute metrics without a GPU, use saved `predictions_fullframe.json`
files:

```bash
python 06_scripts/run_all.py evaluate --split test
python 06_scripts/run_all.py summary --split test
```

The repository does not commit model weights. `run_all.py` uses
`weights/pretrained/<model>.pt` when present and otherwise lets Ultralytics
download the COCO pretrained weights by model name.

## Repository layout

```text
.
├── 00_docs/                implementation notes
├── 01_manifest/            compact audit summaries
├── 03_dataset/splits/      fixed scene splits
├── 05_eval/                metrics and summary tables
├── 06_scripts/             data, training, prediction, and evaluation scripts
├── docs/ENVIRONMENT.md     environment notes
├── README.md               Chinese main documentation
├── README.en.md            concise English documentation
├── LICENSE                 AGPL-3.0
├── THIRD_PARTY_NOTICES.md  third-party notices
└── requirements.txt        pinned dependencies
```

`.gitignore` excludes generated data, previews, weights, logs, and raw
predictions. See `00_docs/IMPLEMENTATION_NOTES.md` for data formats and
implementation details. Final results are written to
`05_eval/summary_main.md`.

## License and data

Repository code is licensed under `AGPL-3.0`. See `LICENSE` for the full terms
and `THIRD_PARTY_NOTICES.md` for third-party software and weight sources. The
radar dataset and model weights are not distributed in the code repository.
Their licenses will be stated separately in the dataset and artifact releases.

## Acknowledgements

This repository uses Ultralytics, PyTorch, NumPy, OpenCV, Pillow, and
Matplotlib. We thank these open-source projects.

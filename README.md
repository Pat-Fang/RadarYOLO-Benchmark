# RadarYOLO Benchmark

[中文](README.md) | [English](README.en.md)

本仓库为雷达 IQ 数据提供 YOLO 目标检测基准。任务只检测雷达目标，类别固定为 `target`。01 单目标数据与 02 多目标数据合并为一个数据集。训练集、验证集和测试集按主船号以 70/15/15 分组划分。基准比较 5 个 n 规模 YOLO 模型，并同时报告 COCO 指标与雷达指标 Pd、Pfa、FAR。

> 状态：论文准备与实验进行中。数据构建完成。模型训练和最终测试评估尚未全部完成。论文、数据集下载地址和最终结果将在发布后补充。

## 基准配置

| 项目 | 配置 |
|---|---|
| 数据源 | `IQ_2035_*.dat` |
| 输入变换 | IQ 幅度转 dB，按帧 `p5`–`p99.9` 拉伸，再映射为 `jet` RGB |
| 图像方向 | 竖图。横轴为方位，纵轴为距离，上远下近 |
| 切图 | `1024×1024` tile，沿距离方向 stride `768`，不足补 0 |
| 类别 | 单类 `target`，class `0` |
| GT 范围 | `ST ∪ AT`。`RT` 预留。`CDT` 不计 GT |
| GT 规则 | 每帧每个目标编号 1 框。不同编号不合并 |
| 数据划分 | 按主船号分组，比例 70/15/15 |
| 模型 | `YOLOv8n`、`YOLOv10n`、`YOLO11n`、`YOLO12n`、`YOLO26n` |
| 训练框架 | Ultralytics `8.4.155` |
| 训练配置 | COCO 预训练，`imgsz=1024`，`batch=8`，`epochs=20`，`seed=0`，其余默认 |
| 默认预测 | `conf=0.25`，`iou=0.7`，`max_det=300`，`imgsz=1024` |

## 数据规模

| 划分 | 场景 | 帧 | tile | GT |
|---|---:|---:|---:|---:|
| train | 207 | 14,108 | 46,769 | 17,889 |
| val | 45 | 3,032 | 8,579 | 3,736 |
| test | 45 | 2,944 | 9,685 | 3,817 |
| 合计 | 297 | 20,084 | 65,033 | 25,442 |

原始候选框共 25,714 个。按每帧每目标编号 1 框的规则选出 25,442 个 GT。CDT 仅作点迹，不计 GT。未标注亮斑按杂波处理，不设 ignore 区。

## 输入与 GT 规则

输入读取 `IQ_2035_*.dat`。每个脉冲包含 224 字节头和 float32 I/Q 数据。代码按 `10*log10(I² + Q² + 1e-12)` 计算 dB。每帧取 `p5` 和 `p99.9` 作为拉伸上下限。像素颜色由 matplotlib `jet` 色图生成。一个脉冲乘一个距离单元对应一个像素。

GT 来自 `CutDataTarget.csv` 的角度和距离字段。同一帧内按目标编号分组。单行编号直接保留。多行编号存在重叠时，保留面积最小的框。多行编号互不相交时，保留峰值回波 dB 最高的框。不同编号保持独立。

## 指标定义

- `Pd`：IoU 不低于 `0.5` 的 GT 数量除以 GT 总数。任意预测框命中即可。
- `Pfa`：假框数量除以非 GT 像素总数。假框与本帧全部 GT 的 IoU 都低于 `0.5`。
- `FAR`：假框数量除以帧数。
- 重复框：与 GT 的 IoU 不低于 `0.5`，但未进入 1:1 贪心匹配的额外预测框。重复框不计入 `Pfa`，单独报告。
- COCO 指标：使用 Ultralytics 默认 `val` 输出 `P/R/F1`、`AP@0.5`、`mAP@0.5:0.95`。整帧预测另算一份 `fullframe_coco` 作交叉校验。

## 快速开始

### 1. 获取代码

```bash
git clone https://github.com/Pat-Fang/RadarYOLO-Benchmark.git
cd RadarYOLO-Benchmark
```

### 2. 安装环境

完整环境说明见 `docs/ENVIRONMENT.md`。当前配置在 Python `3.9.25`、CUDA `12.8` 和 16 GB NVIDIA GPU 上测试。

```bash
conda create -n radaryolo python=3.9 -y
conda activate radaryolo
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

### 3. 准备数据

数据集发布前，请使用只读原始目录重建数据。数据集发布后，可直接下载预处理产物，并跳过本节构建步骤。通过环境变量 `RADAR_SOURCE_DIR` 配置数据目录。不要向源数据目录写入文件。

PowerShell：

```powershell
$env:RADAR_SOURCE_DIR = "Y:\多模态已标注目标数据MariMM重新组织"
python 06_scripts/verify_iq_render.py
python 06_scripts/build_tiles.py --workers 8
python 06_scripts/verify_dataset.py --sample-images 100
python 06_scripts/make_dataset_yaml.py
```

Bash：

```bash
export RADAR_SOURCE_DIR="/path/to/raw/radar/data"
python 06_scripts/verify_iq_render.py
python 06_scripts/build_tiles.py --workers 8
python 06_scripts/verify_dataset.py --sample-images 100
python 06_scripts/make_dataset_yaml.py
```

移动工作区或下载数据后，运行 `python 06_scripts/make_dataset_yaml.py`。完整预览图不是必需产物。需要人工复核时，运行 `python 06_scripts/make_previews.py --workers 8`。

### 4. 训练与评估

```bash
python 06_scripts/run_all.py train --epochs 20 --workers 8
python 06_scripts/run_all.py predict --split test
python 06_scripts/run_all.py summary --split test
```

`run_all.py train` 会跳过存在 `train_meta.json` 的模型。训练中断后，再次运行同一命令即可从 `weights/last.pt` 恢复。`run_all.py predict` 依次完成默认 `val`、整帧预测和指标计算。

没有 GPU 时，可在已有 `predictions_fullframe.json` 的情况下复算指标：

```bash
python 06_scripts/run_all.py evaluate --split test
python 06_scripts/run_all.py summary --split test
```

当前仓库不提交模型权重。`run_all.py` 优先读取 `weights/pretrained/<model>.pt`。文件不存在时，Ultralytics 按模型名下载 COCO 预训练权重。

## 仓库结构

```text
.
├── 00_docs/                实现记录
├── 01_manifest/            小型审计摘要
├── 03_dataset/splits/      固定数据划分
├── 05_eval/                指标与总表
├── 06_scripts/             数据处理、训练、预测和评估脚本
├── docs/ENVIRONMENT.md     环境说明
├── README.md               中文主文档
├── README.en.md            英文简版
├── LICENSE                 AGPL-3.0
├── THIRD_PARTY_NOTICES.md  第三方声明
└── requirements.txt        固定依赖版本
```

大文件由 `.gitignore` 排除，包括图像、标签、预览图、权重、日志和逐帧预测。数据格式与实现细节见 `00_docs/IMPLEMENTATION_NOTES.md`。训练与评估完成后，脚本生成 `05_eval/summary_main.md` 总表。

## 许可与数据

本仓库代码采用 `AGPL-3.0` 许可。完整条款见 `LICENSE`。第三方软件和权重来源见 `THIRD_PARTY_NOTICES.md`。数据集和模型权重不随代码仓库分发。它们的许可随发布档案单独说明。

## 致谢

本仓库使用 Ultralytics、PyTorch、NumPy、OpenCV、Pillow 和 Matplotlib。感谢以上开源项目。

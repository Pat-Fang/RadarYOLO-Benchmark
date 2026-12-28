# Environment

## Tested configuration

| Component | Version or hardware |
|---|---|
| Operating system | Windows 11 |
| Python | 3.9.25 |
| GPU | NVIDIA GeForce RTX 3080 Laptop GPU, 16 GB |
| NVIDIA driver | 621.40 |
| CUDA runtime for PyTorch | 12.8 |
| PyTorch | 2.8.0+cu128 |
| TorchVision | 0.23.0+cu128 |
| Ultralytics | 8.4.155 |
| NumPy | 2.0.2 |
| OpenCV | 5.0.0.93 |
| Pillow | 11.3.0 |
| Matplotlib | 3.9.4 |
| PyYAML | 6.0.3 |

The reference training run uses an NVIDIA GPU with 16 GB of memory. The main
configuration uses `imgsz=1024`, `batch=8`, and five n-scale YOLO models.
Other CUDA 12.8 compatible NVIDIA GPUs may work. They have not been validated
for this benchmark.

Computing Pd, Pfa, and FAR from saved full-frame predictions does not require
a GPU.

## Fresh installation

Create a Python 3.9 environment and activate it:

```bash
conda create -n radaryolo python=3.9 -y
conda activate radaryolo
```

Install the CUDA 12.8 PyTorch wheels first:

```bash
pip install torch==2.8.0+cu128 torchvision==0.23.0+cu128 --index-url https://download.pytorch.org/whl/cu128
```

Install the remaining pinned dependencies:

```bash
pip install -r requirements.txt
```

Verify CUDA availability:

```bash
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
```

The output should report a CUDA build of PyTorch, `True`, and the NVIDIA GPU
name.

## Source data path

Scripts that read the raw radar source require the read-only
`RADAR_SOURCE_DIR` environment variable. The repository has no default source
path.

PowerShell example:

```powershell
$env:RADAR_SOURCE_DIR = "Y:\多模态已标注目标数据MariMM重新组织"
```

Bash example:

```bash
export RADAR_SOURCE_DIR="/path/to/raw/radar/data"
```

The source and expected directory layout are documented in
`00_docs/IMPLEMENTATION_NOTES.md`.

## Pretrained weights

Repository commits do not include model weights. During training,
`06_scripts/run_all.py` uses `weights/pretrained/<model>.pt` when the file
exists. Otherwise, Ultralytics downloads the COCO pretrained weights by model
name.

# Third-Party Notices

This repository is licensed under the GNU Affero General Public License
version 3.0 (`AGPL-3.0`). See `LICENSE` for the full license text.

## Ultralytics

- Project: Ultralytics YOLO
- Version used: `8.4.155`
- Source: <https://github.com/ultralytics/ultralytics>
- License: AGPL-3.0, with a separate commercial license option from
  Ultralytics

The scripts in `06_scripts/` import Ultralytics for training, validation, and
prediction. The repository does not include Ultralytics source code.

## PyTorch and TorchVision

- Projects: PyTorch and TorchVision
- Versions used: `2.8.0+cu128` and `0.23.0+cu128`
- Sources: <https://github.com/pytorch/pytorch> and
  <https://github.com/pytorch/vision>
- License: BSD-style licenses

## Other Python dependencies

- NumPy: BSD-3-Clause
- OpenCV: Apache-2.0
- Pillow: HPND
- Matplotlib: Matplotlib License based on PSF terms
- PyYAML: MIT

Each package retains its own license and copyright notices when installed
from its upstream distribution.

## COCO pretrained weights

Training starts from COCO pretrained YOLO weights obtained from Ultralytics.
This repository does not commit pretrained weights or trained checkpoints.
Users obtain pretrained weights from upstream sources and remain subject to
the applicable Ultralytics and upstream terms.

## Dataset and annotations

The radar dataset, rendered images, labels, previews, and annotations are not
distributed under the code repository's AGPL-3.0 license. Dataset licensing
and access terms must be stated separately in the dataset archive and
accompanying dataset card.

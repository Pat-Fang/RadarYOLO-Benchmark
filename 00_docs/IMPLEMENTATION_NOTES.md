# 实施记录（IQ_2035 → jet RGB 输入版）

本文件记录当前数据构建、GT 口径、训练与评估实现及复现注意事项。复现时以当前脚本和 `01_manifest/build_summary.json` 为准。

## 1. 输入方式：IQ_2035 → jet RGB（参考 RA 图）

本基准使用 `IQ_2035` 复数据 + `jet` 伪彩，处理链与参考图 `多模态数据解析/..._RA_一数据单元一像素.png` 及示例脚本 `公共函数.读取IQ帧`、`全量生成.绘制RA` 一致。源数据中的 `IF_2015` 灰度数据不参与构建：

- 每帧 `IQ_2035_*.dat`：W 个脉冲块，每块 224 B 头 + `nbin` 个 float32 的 I/Q 交叉数据（payload 从字节 224 开始）。
- 头字段：az code `u4` @24:28，r0 `u2` @114:116，nbin `u4` @116:120（每帧内逐脉冲校验一致）。
- `db = 10*log10(I² + Q² + 1e-12)`（float32），形状 W × nbin，raw 第 0 列 = 最近距离。
- 方位码 `展开方位码`：反向跳变 >225000 码视为跨 360°，步长补 450000 码；展开后除以 1250 码/° 得连续方位角，要求严格递增。
- 距离步进 `0.6 m/bin`；`r0` 为最近距离；帧显示范围 `rlo = r0 − 0.3`，`rhi = r0 + (nbin − 0.5) × 0.6`；方位像素边界由脉冲角度中点/两端半格构成（同 `绘制RA` 的 `边界`）。
- 每帧 `vmin = p5(db)`、`vmax = p99.9(db)`，matplotlib `jet` 色图（`colormaps["jet"](norm, bytes=True)`）→ uint8 RGB；1 脉冲 × 1 距离单元 = 1 像素。
- 输出图像方向与参考图一致（PNG 打开后）：x=方位（脉冲列向右递增），y=距离（上=远、下=近）。实现中数组形状为 `(H, W, 3)`，即 `db.T` 后翻转纵轴。

覆盖检查：扫描全部 297 个场景、20,084 帧，每帧的 `01_雷达源数据及目标标注/` 下都恰有 1 个 `IQ_2035_*.dat`（missing=0，multi=0）。

## 2. 与 191 张参考 RA PNG 的逐像素校验

`06_scripts/verify_iq_render.py` 对 `多模态数据解析` 中 4 个示例场景的全部 191 张 `*_RA_一数据单元一像素.png` 逐帧重渲染并比对（输出 `01_manifest/reference_render_check.csv/.json`）：

- 191/191 画布尺寸符合参考常数：宽 = `250 + W + 635`，高 = `248 + H + 466`（1:1 模式，300 dpi）。
- 取数据区 `[248:248+H, 250:250+W]` 与我们的 RGB 渲染逐像素比较；参考图上的框线、标记、文字叠加像素之外的干净像素最大通道差 ≤2/255 的比例：均值 **91.94%**，最低 **86.98%**；其余像素为参考图的叠加元素（不是渲染差异）。
- 示例帧 `20260724091846_2035_AT_413512840_1` f001：W=141、nbin=2171、r0=3313、az=358.1296–368.1400°、vmin=18.814、vmax=77.371 dB；`jet(bytes=True)` 与参考图干净像素完全一致（差 0）。

## 3. GT 口径（参考 `读取标注`）

- 从每帧 `CutDataTarget.csv` 按 `帧序号` 过滤；`目标类型` ST/AT/RT 为候选 GT（当前无 RT），CDT 只作点迹、不计 GT；`目标编号` 保留。
- 外接矩形取 `[外接矩形]起始角度(°)` / `结束角度(°)` 与 `起始距离(米)` / `结束距离(米)`；角度经 `归近起始` 映到离本帧起始方位最近的一圈（`a2<a1` 时加 360°）。与参考脚本一致：`角度修正(°)` **只用于中心方位** `(目标方位−角度修正)%360`，不作用于外接矩形角度。
- 像素映射：x 按方位像素边界线性映射 `[0, W]`，y 按距离范围 `rlo..rhi` 映射为 `y = H − (r−rlo)/0.6`（上=远）；裁剪到 `[0,W]×[0,H]`。参考脚本仅绘制时把框夹到脉冲/距离中心（[az0,az_last]、[r0, r0+(nbin−1)·0.6]）；本实现为了 YOLO 标签直接裁剪到像素边界，差 ≤0.5 像素，对可见比例 <0.5 的 tile 内框按既定规则丢弃。
- **GT 选框规则（2026-12-27 锁定）**：同一帧内按 `目标编号` 分组，**每个目标编号恰好保留 1 个 GT 框，不同编号绝不合并**。
  - 组内 1 行：原样保留（`single`）。
  - 组内多行且各候选框**两两不相交**：取框内**峰值回波 dB 最高**的一行（`peak`；并列依次比均值 dB 高、像素面积小、CSV 行序）。
  - 组内多行且存在重叠：取**裁剪后像素面积最小**的一行（`min`；并列比最大边短、CSV 行序）。
  - CDT 行没有外接矩形且 `目标编号=-1`，仍只作点迹、不算 GT；`990000xxx` 等非 AIS 编号的 ST/AT 同样按编号一框。
  - 全量统计（20,084 帧、25,714 个带框行、25,442 个（帧,编号）组合）：同帧同编号多行共 263 组/535 行（259 组 2 行，1 组 3 行，1 组 4 行，2 组 5 行；262 组 ST、1 组 AT）；其中候选框关系为 60 组基本包含、28 组重叠过半、83 组部分重叠、92 组完全不重叠。

## 4. 坐标系、切图与数据集

- 竖图：W=脉冲/方位（39–952），H=距离 bin（582–12,379，上=远）。
- 切图：tile 1024×1024，沿距离（行）方向滑窗，stride 768；方位 W≤952 不滑窗，列 `W..1023` 补 0；行不足 1024 的底部补 0。tile_id 命名 `<scene>__f<NNN>__y<y0>`（y0 为距顶行偏移）；图像为 jet RGB PNG（无坐标轴/文字/框/色条），标签为 class 0 YOLO 格式（基于 1024×1024 归一化）。
- `fullframe_gt.json` 格式为 `radar_fullframe_gt_iq_v3_per_id`：`boxes[].xyxy = [x0,y0,x1,y1]` 为竖图像素坐标（x∈[0,W]，y∈[0,H] 上远下近）；保留每帧 W/H/r0/rlo/rhi/az0/az1/vmin/vmax 与按目标编号选出的框（含 `type/tid/types/ids/n_candidates/sel_mode/sel_idx/area_px/peak_db/mean_db`）。
- `predict_fullframe.py` 与 `evaluate.py` 已改为竖图坐标：tile 框映射 `x=tx, y=y0+ty`，裁剪到 `[0,W]×[0,H]`；其余 Pd/Pfa/FAR/重复框/COCO 口径不变。
- 数据统计（按目标编号选出的 GT 数、各 split 帧/tile/GT/Pfa 分母）以 `01_manifest/build_summary.json` 为准。已运行 `build_tiles.py --workers 8` 完成全量构建（297 场景、20,084 帧、65,033 tiles、GT 25,442；train/val/test 帧 14,108/3,032/2,944、tiles 46,769/8,579/9,685、GT 17,889/3,736/3,817；耗时 2,068.9 s；`verify_dataset.py --sample-images 100` 通过：帧/tile/标签/GT 边界/抽样图像均无问题）。`split_primary_ship_v1.csv` 的 `gt_boxes` 列为历史参考统计，不用于训练/评估分母。

## 5. 带编号 preview 文件夹

- 输出：`02_rendered/previews/`，文件 `<6位全局编号>__<scene>__f<NNN>__gt<k>.png`，编号顺序为 01 子集 → 02 子集、场景名、帧号（全量 000001–020084）。
- 每张：1:1 jet RGB 数据区（同训练输入），粗黑+绿实线框=按目标编号选出的 GT（`G1 <目标编号>`；多候选同编号标签带 `[min i/n]` 或 `[peak i/n]`），细虚线=全部原始 ST/AT 候选框（ST `#E64B35` 红，AT `#4DBBD5` 蓝），白色黑边圆点=CDT（非 GT），左侧 200 m 距离刻度、底部方位刻度，顶部两行表头（编号、场景、帧、split、W/H、r0..rhi、方位范围、GT/raw/CDT 计数与裁剪/异常计数）。
- 索引：`preview_index.csv`（每帧一行，含 `n_gt/n_raw_gt/n_rows_dropped/n_multi_groups/n_sel_min/n_sel_peak/n_sel_single/n_cross_id_overlap_pairs`）、`preview_gt_details.csv`（`gt_selected` / `gt_raw` / `cdt` 行：像素坐标 + 角度/距离 + 分组、候选序号、是否选中、选框模式与回波 dB）、`preview_build_summary.json`、`PREVIEW_INDEX.md`。
- 生成过程用 8 进程逐场景读取源 IQ 文件；可加 `--resume` 跳过已存在 PNG。全量 20,084 张约 20+ GB（1:1 RGB PNG，无压缩损失）。
- **当前状态（2026-12-27）**：已按当前口径全量生成 **297 / 297 个场景、20,084 / 20,084 帧**（全局编号 000001–020084 连续，约 17 GB），全部 20,084 张 PNG 通过完整性读取、RGB 模式与尺寸校验。统计：18,393 帧有 GT、1,691 帧无 GT；原始 ST/AT 行 25,714 → 选中 GT 25,442（丢弃 272 行）；同编号多候选组 263 个（`min` 171、`peak` 92，`single` 25,179）；跨编号重叠保持为独立 GT 的框对 434 对 / 352 帧；CDT 47,685 行（非 GT）；裁剪 2 行、无效几何 0 行；耗时 1,959.6 s。`preview_build_summary.json` 中 `is_partial=false`；`preview_index.csv` / `preview_gt_details.csv` / `PREVIEW_INDEX.md` 已按全量 20,084 帧生成。
- **预览复核与训练门禁**：全量预览已完成人工复核，进入数据集构建与训练；训练状态见第 6 节。

## 6. 模型、训练与评估

- 模型与配置：YOLOv8n / YOLOv10n / YOLO11n / YOLO12n / YOLO26n，Ultralytics 8.4.155，COCO 预训练（`weights/pretrained/`），nc=1，imgsz=1024，batch=8，seed=0，workers=8，epochs=20，其余默认；`run_all.py train --epochs 20` 依次训练。**训练状态（截至 2026-12-28）**：yolov8n、yolov10n、yolo11n 已完成；yolo12n 已训练 10/20 epoch 并保存 `last.pt`；yolo26n 未开始。恢复命令：`python 06_scripts/run_all.py train --epochs 20 --workers 8`（已完成模型自动跳过，yolo12n 检测到 `last.pt` 自动 `--resume`）。
- 预测：`predict_fullframe.py` 仍把 tile 路径写成 txt 列表传给 `model.predict(source=<txt>)`（不要传 Python path list：Ultralytics `check_source` 会当内存图像解码导致 OOM；loader 会排序，结果按 `res.path` 回查 tile）；默认 conf=0.25、iou=0.7、max_det=300、agnostic_nms=False，imgsz=1024；跨 tile NMS iou=0.7。
- val：`val_one.py` 用 Ultralytics 默认 val（split=test，imgsz=1024，batch=8）输出 P/R/F1/AP@0.5/mAP@0.5:0.95。
- 评估：`evaluate.py` 在竖图整帧坐标计算 Pd/Pfa/FAR/重复框与 fullframe_coco 交叉检查；`summarize.py` 汇总 `05_eval/summary_main.{csv,md}`。

## 7. 可复现性

- 脚本全部通过 `Path(__file__).resolve().parents[1]` 定位工作区，不写死本机绝对路径。读取源数据前必须设置环境变量 `RADAR_SOURCE_DIR`。未设置时，脚本给出明确错误和 Windows 路径示例（只读）。
- `verify_iq_render.py` 固定了与参考 RA 图的像素级校验；`verify_dataset.py --sample-images N` 检查文件数、标签格式/范围、GT 边界、RGB 图像尺寸与零填充；`make_checksums.py` 生成/校验 SHA256；`pack_repro.py` 的 `eval` 模式包含预览索引 CSV/JSON/MD（不含预览 PNG），`all` 模式包含编号预览 PNG。
- 仅复算指标：需要 `03_dataset/fullframe_gt.json`、`01_manifest/frames.csv`、`04_models/*/predictions_fullframe.json`、`06_scripts`，无需 GPU 和原始数据。
- 重训：另需 `03_dataset/images|labels`、`weights/pretrained` 和 CUDA 环境（`requirements.txt` / `docs/ENVIRONMENT.md`）。移动工作区后，先运行 `make_dataset_yaml.py`。

## 8. 仓库与复现约定

- 仓库只提交代码、配置、文档、测试和必要的轻量审计摘要。
- 原始数据、`03_dataset/images|labels`、`03_dataset/fullframe_gt.json`、`01_manifest/frames.csv`、`01_manifest/tiles_index.csv`、`02_rendered/`、`04_models/`、`weights/`、日志和本机环境快照不提交。
- 原始数据目录只读，通过 `RADAR_SOURCE_DIR` 指定；`env_snapshot.txt`、`requirements-lock.txt` 等本机文件不进入版本控制。

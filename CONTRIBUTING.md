# 贡献指南

感谢参与 RadarYOLO Benchmark。项目处于论文准备与实验阶段，请保持数据划分、GT 选框规则和评估口径稳定。

## 基本约定

- 不直接向 `main` 推送。所有修改从 `main` 创建分支，通过 Pull Request 合并。
- 每个 PR 聚焦一个主题，说明变更内容、验证结果和是否影响基准协议。
- 不提交原始雷达数据、渲染图像、标签、模型权重、逐帧预测、日志、`env_snapshot.txt`、本机环境快照或任何密钥。
- 数据路径统一通过环境变量 `RADAR_SOURCE_DIR` 注入，不在代码中写入本机绝对路径。
- 修改 GT 选框、IoU 匹配或 `Pd`/`Pfa`/`FAR` 计算时，必须同步更新单元测试和相关文档。
- 贡献代码按仓库的 `AGPL-3.0` 许可提交。第三方依赖和权重来源见 `THIRD_PARTY_NOTICES.md`。

## 开发流程

```bash
git switch main
git pull --ff-only
git switch -c feat/short-description
```

完成修改后运行最小验证：

```bash
python -m compileall -q 06_scripts tests
python -m unittest discover -s tests -v
```

如果本地只运行 CPU 单元测试，安装测试依赖即可：

```bash
pip install numpy==2.0.2
```

提交并推送分支：

```bash
git add <changed-files>
git commit -m "feat: describe the change"
git push -u origin feat/short-description
```

然后在 GitHub 创建 Pull Request，填写模板并等待 CI 与代码所有者审核。分支命名建议使用 `feat/`、`fix/`、`docs/`、`test/` 或 `chore/` 前缀。

## Pull Request 要求

- CI 的 CPU 测试必须通过。
- 至少一名代码所有者审核通过后才能合并。
- 合并方式使用 Pull Request，不直接推送或强制推送到 `main`。
- 涉及实验协议、数据划分或指标定义的改动，需要在 PR 中明确说明并更新 `README.md`、`README.en.md` 和 `00_docs/IMPLEMENTATION_NOTES.md`（如适用）。

## 环境与复现

完整 GPU 环境、Python 和 CUDA 版本要求见 `docs/ENVIRONMENT.md`。原始数据只读，重建数据集前先设置 `RADAR_SOURCE_DIR`。

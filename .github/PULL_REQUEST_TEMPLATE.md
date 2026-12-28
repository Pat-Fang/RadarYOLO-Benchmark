## 变更内容

-

## 关联 Issue

Closes #

## 验证

- [ ] `python -m compileall -q 06_scripts tests`
- [ ] `python -m unittest discover -s tests -v`
- [ ] 如涉及数据或训练流程，已说明复现命令；未运行的部分已注明原因

## 检查清单

- [ ] 未提交原始数据、图像、标签、模型权重、逐帧预测、日志、本机快照或密钥
- [ ] 未改变基准协议；如改变，已在 PR 中说明并更新文档和测试
- [ ] 已更新相关文档（如 `README.md`、`README.en.md`、`00_docs/IMPLEMENTATION_NOTES.md`）
- [ ] 已确认代码许可为 `AGPL-3.0`，第三方依赖或权重来源符合 `THIRD_PARTY_NOTICES.md`

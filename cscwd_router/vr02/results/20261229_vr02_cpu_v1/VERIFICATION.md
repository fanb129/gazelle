# VR-02 验证记录

## 原始执行 · `b8ab86c`

- 已运行：`/opt/anaconda3/bin/python -m unittest discover -s cscwd_router/vr02 -p 'test_vr02.py' -v`。
- 结果：7 tests / OK。覆盖同帧重新排序、缺失和歧义身份、先平滑后裁剪、未来输入不改变过去输出、断帧重置、人物间状态隔离、状态正确与定位命中分离、分数同值组、重入窗口及未恢复计数。
- 完整运行：`run.py --output-dir cscwd_router/vr02/results/20261229_vr02_cpu_v1`，exit 0；原输出见 `run_output.txt`。
- 独立复算：`audit.py cscwd_router/vr02/results/20261229_vr02_cpu_v1`，exit 0；11 项状态规则、95,934 个时间动作及每方法 251 个事件全部一致。
- 已核对保存的执行源码/协议/输入 SHA，图表已目视检查；最后检查 Markdown 链接与空白。
- 数值边界复查：从保存系数恢复 scikit-learn pipeline 与直接线性计算的 train 分数完全一致，固定阈值选中 11,320 个 train 查询（VR-01 使用 floor(N*0.5)，并非 11,321）。本轮 test 仍精确选中 13,836 个查询；没有调整阈值或模型。

## Master 验收修订

- `execution.json` 和原始 `run.py` 的 SHA 对应提交 `b8ab86c`。原始快照包含执行时的 28 份文件与 7 份只读输入的校验记录。修订保留原始执行记录、阈值、A/B 结果 JSON、逐条决策、事件和图表。
- A 仅在有未报点查询的 128 个视频片段上重采样。其余 3 个片段分子、分母均为零。补入这 3 个片段并按 131 簇复核，主要状态错误率的 95% 区间从 [8.03%, 15.51%] 变为 [8.12%, 15.67%]，验收结论不变。B 使用 131 个片段，其中 96 个有重入事件。
- 从 `A_results.json` 恢复 CSV 的 `risk_ci95` 和 `coverage_ci95`。11 条规则逐项核对通过。全部暂缓时没有状态输出，风险及其区间留空。增加 CSV 回归测试后 8 项测试通过。
- [audit.py](../../audit.py) 按原生人物轨迹重建 251 个画内重入窗口，复算全部 95,934 个决策，原有审核字段不变。对 B3 未恢复的 89 个窗口检查所有原始坐标（画内、L2 ≤ 0.1），65 个有正确坐标但均未获准输出，24 个没有正确坐标。见 [independent_audit.json](independent_audit.json) 的 `b3_unrecovered_posthoc`。该分组使用真实标注，不参与阈值选择、预测或原验收门槛。

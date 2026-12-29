# VR-02 验证记录

- 已运行：`/opt/anaconda3/bin/python -m unittest discover -s cscwd_router/vr02 -p 'test_vr02.py' -v`。
- 结果：7 tests / OK。覆盖同帧重新排序、缺失和歧义身份、先平滑后裁剪、未来输入不改变过去输出、断帧重置、人物间状态隔离、状态正确与定位命中分离、分数同值组、重入窗口及未恢复计数。
- 完整运行：`run.py --output-dir cscwd_router/vr02/results/20261229_vr02_cpu_v1`，exit 0；原输出见 `run_output.txt`。
- 独立复算：`audit.py cscwd_router/vr02/results/20261229_vr02_cpu_v1`，exit 0；11 项状态规则、95,934 个时间动作及每方法 251 个事件全部一致。
- 已核对保存的执行源码/协议/输入 SHA，图表已目视检查；最后检查 Markdown 链接与空白。
- 数值边界复查：从保存系数恢复 scikit-learn pipeline 与直接线性计算的 train 分数完全一致，固定阈值选中 11,320 个 train 查询（VR-01 使用 floor(N*0.5)，并非 11,321）。本轮 test 仍精确选中 13,836 个查询；没有调整阈值或模型。

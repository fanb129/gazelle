# 比较与复现口径

## 数据与选模

- GS 稿件由 [结果来源](../../icassp2027/RESULT_PROVENANCE.md) 定位。原始检查点和预处理逐表核对。切勿套用后来的 GR 协议。
- SR/GR 采用官方 train/test。GF 按完整 test Min L2，VAT 按 rate-6 test L2 选取，平局看 AUC、再取较早轮次。选中后以 rate-1 完整 test 报告同一权重的全部指标。具体以该轮日志为准。
- GF 完整评估为 4,782 个人物查询。VAT rate-6 为 5,461 个，完整为 31,978 个，含 20,655 个画内与 11,323 个画外。定位只在真值画内计算，不按预测画内筛选。AP 使用全部有效查询的连续分数。
- [SR 的 L 迁移](../../cscwd_router/results/E2TL_GFL_TO_VATL_REVIEW.md) 使用 GF support 3 轮和任务 4 轮收口的权重。VAT 第 1 轮被选中。[后续 Pareto 排查](../../cscwd_router/results/VATL_EPOCH_SELECTION_REVIEW.md) 是补充分析，不能改写主表。K50 是正式配置，K100 是同权重预算对照。早期搜索和试验性阈值按各自记录解释。
- [GR 训练及选模](../../cscwd_router/results/gazespot_router_v1/FINAL_REVIEW_20261221.md) 的选中轮次按 1 起算。B/L 各自固定 GF→VAT 链，B/C 共用同一任务权重。GF 与 VAT 不能交换初始化，旧 VAT 只用于 A 参照。

## 计算与时间

| 报告 | 口径 | 适用范围 |
|---|---|---|
| GS-03 | [旧计时](../../rebuttal/results/p0/complexity_latency.json) 的 GF 基线 448²、GazeSpot 512²，B1 18.3657 与 22.82 ms | 给出当时系统量级，未隔离分辨率差异 |
| SR-01 | 表 II 的 K100 对 K50，B8 为整批前向。多人共享另看 SR-02 | 区分官方模型参照与自身 K100 参照 |
| GR-03 | 512²、每图一人、RTX 3090、FP16 autocast，warmup 50、延迟 200、吞吐 500、5 repeats，正反序分进程 | 聚合两序中位数的几何平均，峰值取最大 allocated。前向含路由和恢复，不含预处理及 H2D |
| [VR-01](../handoffs/ch05_feasibility.md) | 已完成离线等覆盖及 train 固定阈值两套表，新增在线耗时未测 | 不能用导出时间或离线拟合估计增量。端到端首结果 P95 未测 |
| [VR-02](../handoffs/ch05_vr02.md) | B3 固定 train 阈值。A 只统计未报点，区间按 128 个片段重采样。B 按 131 个片段配对，统计同一人物画外转画内后首次正确报点的帧数 | 同时报告未恢复率。配对延迟只在共同恢复的事件上计算。缓存使用平滑标注头框，无法据此推断在线时延或遮挡恢复 |
| VD-01（暂缓） | 待测从输入到达到首个结果及复核完成的时间 | 同预算、到达序列和截止时间，包含排队，另列过期与丢帧 |

GR 精度 FP32。计量以矩阵/卷积 MACs 为主，1 MAC 按 2 FLOPs 折算，计数范围看 [完整报告](../../cscwd_router/results/gazespot_router_v1/FINAL_REVIEW_20261221.md)。旧 profiler 与新计量不可直接相减。加速比取基线耗时除以候选耗时。时延百分比与吞吐百分比分开。

## 复现定位

先从 [索引](INDEX.md) 找原运行。读取同目录 manifest、summary、RESULT_PROVENANCE 与 evaluation 中对应变体，检查报告来源、选中权重 SHA 和数据范围。报告中绝对路径是当时服务器地址。主仓库保留小结果，真实数据和大型权重另存。新运行用独立 run_id，已有任务未收口先核实交接。

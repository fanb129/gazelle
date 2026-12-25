# 第 4 章交接 · 整理机制与完整模型验证

**状态**　GR-01、GR-02、GR-03 完成。B 的 GPU3 补测和 L 的独立复核已有审计。所有旧跑卡提示均属历史，本任务无需等待 GPU。

**输入**　[本章档案](../../thesis/chapters/04_router.md) · [SR](../works/spatial_router.md) · [GR](../works/gazespot_router.md) · [实测报告](../../cscwd_router/results/gazespot_router_v1/FINAL_REVIEW_20261221.md) · [B 补测](../../cscwd_router/results/gazespot_router_v1/B_GPU3_GF_B1_REVIEW_20261225.md)

## 下一项交付

1. 确定正文三组表。机制与多人用 SR，完整 B/L 的质量权衡用 GR，计算与实测单列。每行标明模型、数据、预算和参照。原论文表号和学位论文章节号分开。
2. 推荐以 L K50 为定位优先例子。呈现 GF 持平量级、VAT L2 改善、AP 下降与峰值显存变化。B 作为较小骨干，不能只挑有利基准。
3. A/C 表示系统更换。B/C 使用同权重。B1 和 B8 各自描述。L 的同卡复核与 B 的跨卡补测都单列，保留原表。无需重建 GPU 监控。
4. 若需在 **完整 GR** 上主张多人共享或条件化因素的效果，先列出缺失的 GR 对照和工作量。已有 SR 消融可用作机制证据。

**验收**　任一数字可追溯至单一权重与运行。不能从 B8 推导实时性，不能把 K100 作为天然上限。将后两点传给 [第 5 章](ch05_feasibility.md)。

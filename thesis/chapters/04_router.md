# 第 4 章 · 空间稀疏路由与完整模型扩展

[目录](../OUTLINE.md) · [SR](../../research/works/spatial_router.md) · [GR](../../research/works/gazespot_router.md) · [交接](../../research/handoffs/ch04_router.md)

**问题**　深层计算是否能集中在对目标人物有用的位置，同时维持完整网格解码能力？将空间路由加入第 3 章模型后，定位、画内外判别和时间成本如何改变？

## 两层证据

1. **方法机制**　从编码器中层选点，按人物条件打分、共享预算并恢复网格。用 SR-01/02 的 raw-concat 对照解释条件化和多人共享，见 [CSCWD 第 3–6 页](../../cscwd_router/latex/ieee_template/IEEEtran/cscwdV1.pdf)。
2. **第三章模型上的验证**　把恢复的网格交给 HCSG、SASA 和原解码器。用 GR-01/02 的 A、B、C 同时回答整体方案与同权重预算的差别。两项配置的 VAT 适配策略也有差异，不能用 SR 与 GR 的绝对差直接归因某个模块。

## 图表安排

- 框架图保留稠密前段、人物路由、稀疏后段、网格恢复和第 3 章模块。另附逐块空间 token 数或保留区域可视化。
- SR 表展示不同条件与共享策略的覆盖率、定位和空间输入量。引文标签注明原方法。
- GR 主表列两骨干、两数据集、三变体，保留 AUC、GF Avg/Min L2、VAT L2/AP。推荐 L K50 作主例，B 保留精度回退。
- GR 效率表分别列 MACs、参数、B1、B8、峰值 allocated。原测量与复核并列。报告 [B 跨卡波动](../../cscwd_router/results/gazespot_router_v1/B_GPU3_GF_B1_REVIEW_20261225.md) 及 [L 同卡复核](../../cscwd_router/results/gazespot_router_v1/L_GF_B1_RECHECK_REVIEW_20261221.md)。

**待补**　如需把条件化收益推广到完整模型，优先考虑固定完整架构和 K50 的条件化与无人物打分对照。若主张 GR 多人共享效果，需在 GR 上重验。当前已完成数据足以讨论单帧计算取舍。第 5 章视频预实验沿用完整 K50。VR-01 中支持度未验证额外的可靠性收益，独立于本章计算结论。

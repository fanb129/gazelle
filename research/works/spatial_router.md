# SR · 人物条件空间稀疏路由

CSCWD 的主问题是如何让同一场景中多个人物共用有限的深层空间计算。依据 [最终稿](../../cscwd_router/latex/ieee_template/IEEEtran/cscwdV1.pdf) 第 3 页图 2、第 4 页优化、第 5–6 页实验。单帧 RGB 加一个或多个头框，VAT 逐帧执行。

## 方法和代码

1. 冻结 DINOv3-B/L 全网格前段，先获取中间特征。四层特征直接拼接与投影，`spatial_prior=none`、`fusion=raw_concat`。以 [原配置说明](../../cscwd_router/README.md) 和 [与扩展的对照](../../cscwd_router/results/gazespot_router_v1/README.md) 核对。
2. [router.py](../../gazelle/routing/router.py) 第 151–212 行按头框池化外观，结合场景和相对几何打分。多人按位置取最大支持度，头部和 escape 位置在预算内优先选择。Top-K 实际保留数由预算确定。
3. [backbone.py](../../gazelle/routing/backbone.py) 第 99、148 行执行稠密前段和稀疏后段。对选中位置 gather，保留前缀 token 和对应位置编码。后段特征 scatter 回原位，其余位置来自中层，恢复解码网格。
4. [losses.py](../../gazelle/routing/losses.py) 第 10 行定义覆盖目标。支持度训练与最终热图解码有不同目的。GF 学习路由、任务适配，迁移到 VAT 的原流程先冻结 Router 再联合更新。按版本核对 [迁移记录](../../cscwd_router/results/E2TL_GFL_TO_VATL_REVIEW.md)。

## 可以支撑的贡献

- K100 与 K50 用同一选中权重评估。512²、patch 16 时深层空间位置从 1024 降至 512，前段和解码仍有成本。第 5 页表 II 同列精度、计算和 B1/B8。
- [条件化消融](../../cscwd_router/results/W7D_ABLATION_REVIEW.md) 显示 full 相对 scene-only 的 GF 点覆盖率从 90.27% 到 94.58%，GF Avg L2 接近。覆盖改善和定位改善分别论证。表 III 含不同优先规则的对照，按 [表源](../../cscwd_router/latex/ieee_template/IEEEtran/tables/03_condition_ablation.tex) 区分。
- [表 IV](../../cscwd_router/latex/ieee_template/IEEEtran/tables/04_multi_query.tex) 在 5,182 个多查询帧上比较。3 人独立与共享分别占 1536、512 个后段空间输入，L2 为 0.1124、0.1125。实际延迟见 [W10](../../cscwd_router/results/W10_MULTI_EFFICIENCY_REVIEW.md)，共享 K50 相对独立 K50 有收益，相对共享 K100 未显示稳定加速。

## 适用边界

Gaze-LLE 已能共享场景编码。此处研究共享的稀疏后段和人物相关位置选择。`cscwd_v0`、`cscwd_v1` 的时序模型、早期 `experiments/coverage_router` 以及完整 GR 扩展都不能填入 CSCWD 投稿主表。原研究的多人消融可以解释机制，迁移到 GR 后仍需对应证据。

## 早期路由探索（2026 年 8 月）

当时使用 DINOv3 ViT-B/16、`none/raw_concat`，在第 6 个 block 后选点。K25 联合训练未达到目标，随后改为冻结骨干与已学路由、适配解码器。留出集上的未训练路由、等训练预算稠密模型与多种子对照用于分析机制。早期 VAT 迁移的定位损失说明高覆盖率无法保证解码质量。

GazeFollow 全量训练使用提交 `efa15f7`、seed 3106，固定轮次后每个检查点只测一次。K50 与 matched dense 的 AUC 分别为 0.956462、0.957264，Avg L2 为 0.104375、0.102592。这套协议与后来的 SR、GR 选模方式不同。旧版的三种子分析也不能作为新版稳定性证据。

- 仓库内的 [历史证据汇总](../../cscwd_router/results/WRITING_EVIDENCE_20261122.json) 保存数值、源文件位置和校验信息。本地原始结果在 `experiments/coverage_router/gf_fulltrain_official_test_seed3106/`，用 `comparison.json` 和 `pipeline_complete.json` 核对。
- 旧进度快照和离线写作材料中提到的两份根目录文档已退役。需要原始方案或命令时，按历史文件名从 Git 读取 `4457bf9:COVERAGE_AWARE_ROUTING_IDEA_PROGRESS.md` 和 `4457bf9:COVERAGE_AWARE_ROUTING_IMPLEMENTATION.md`。当前任务只看 [第 4 章交接](../handoffs/ch04_router.md)。

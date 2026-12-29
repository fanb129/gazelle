# GR · 完整 GazeSpot 加入空间路由

**定位**　学位论文第 4 章承接第 3 章的扩展实验。代码与 CSCWD 共用 `cscwd_router`，运行入口为 `gazespot_*`，原始小结果单列在 [gazespot_router_v1](../../cscwd_router/results/gazespot_router_v1/)。已完成两种骨干的 seed0 主实验和补测。

## 先读哪份记录

- [最终汇总](../../cscwd_router/results/gazespot_router_v1/FINAL_REVIEW_20261221.md) 第 7–16 行确定对照与执行版本，精度见完整 test 表，复杂度及实测时间分别报告。
- [机器记录](../../cscwd_router/results/gazespot_router_v1/FINAL_RESULTS_20261221.json) 追查未舍入数值、配置、权重和 SHA。文件名沿用 12 月 21 日，后续 GPU3 补测另有 [独立审核](../../cscwd_router/results/gazespot_router_v1/B_GPU3_GF_B1_REVIEW_20261225.md)。
- [模型入口](../../cscwd_router/code/stag/gazespot_model.py) 第 17–38 行要求 `ggsf/sasa`，第 92 行实现 GF→VAT。[评估入口](../../cscwd_router/code/stag/gazespot_evaluation.py) 第 48 行决定三路模型，第 59、97、155 行分别为精度、复杂度、基准计时。

## 运行与控制变量

| 编号 | 骨干 | 执行提交 | run_id | GF / VAT 选中轮次 |
|---|---|---|---|---|
| GR-01 | ViT-B/16 | `247c7d9` | `20261217_v1` | 4 / 2 |
| GR-02 | ViT-L/16 | `8560767` | `20261219_vitl_v1` | 3 / 1 |

四层网格、头部空间门、SASA、投影与解码器都保留。骨干冻结，GF 先训练 Router，再固定 Router 适配任务模块。VAT 继承本次 GF 的共享参数，新增画内外分支，8 轮均固定 Router。历史 VAT 权重仅用于 A。

| 变体 | 定义 | 适合回答 |
|---|---|---|
| A dense | 历史完整 GazeSpot，无路由 | 原系统参照 |
| B K100 | 新训练权重，带 Router，全部空间位置进入后段 | 与 C 隔离同权重推理预算影响 |
| C K50 | 和 B 同一权重，保留一半空间位置 | 与 A 比完整方案，与 B 比推理预算 |

A/C 同时改变了适配过程与模型路径。B 的权重经历稀疏适配，不能充当重新训练的稠密基线。旧投稿数字与 A 复评分开。

## 解读

ViT-L 的 C 相对 A，GF Avg L2 增加 0.36%，VAT L2 下降 3.04%，VAT AP 下降 2.04 个百分点，矩阵与卷积 MACs 减少约 26.13%。B8 加速约 1.25×。分配显存略升。B1 的 B/C 近持平，不能由批量加速推出首帧延迟达标。ViT-B 的 GF Avg L2 与 VAT L2 相对 A 分别增加 1.20%、1.35%。这些是一次种子的观测。

**给第 5 章**　两种骨干在 VAT 上的 B 平均 L2 都比 C 高。[VR-01](../handoffs/ch05_feasibility.md) 已用 C 验证可靠性，新增 Router 特征未验证稳定收益，底座保留 K50。B/C 逐人复核暂缓。

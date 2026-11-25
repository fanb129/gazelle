# 图表语义 ID、正文落点与证据来源

更新：2026-11-26。语义 ID 保持稳定；最终显示图号／表号由英文排版顺序确定。正文暂写“图〈FIG_ROUTING_OVERVIEW〉”等占位引用。下表中的拟用编号只用于讨论，不代表已生成或已人工确认的终图。

本文档中的相对源路径均以本目录为基准。`../../results/` 指向 `cscwd_router/results/`，`../figures/` 指向 `cscwd_router/latex/figures/`。

## 图

| 语义 ID | 暂定标题 | 拟用显示号 | 正文位置 | 源文件与状态 |
|---|---|---|---|---|
| FIG_ROUTING_OVERVIEW | 人物条件化空间路由与共享稀疏执行框架 | 图 1 | 引言方法概述段；方法总览及共享执行小节 | 图会话输出根 `../figures/method_design/`，当前只有目录说明；本表下方提供绘制需求 |
| FIG_QUERY_UNION | 查询人物变化、空间 support 与多人 max-union 的真实实例 | 图 2，或并入定性图的机制面板 | 方法多人流程；实验多人／定性分析 | `../figures/final_inframe3_seed0/vat_multi_00_mechanism.png` 及同名 SVG；案例与选择依据 `../../results/QUALITATIVE_FIGURES.md` |
| FIG_QUALITATIVE | GazeFollow 与 VAT 的人物条件、实际保留区域及预测热图 | 图 3，或与 FIG_QUERY_UNION 合并为图 2 | 实验定性分析 | `../figures/final_inframe3_seed0/gazefollow_comparison.png`、`vat_comparison.png` 及对应 SVG；保留较低与较高误差案例 |

### FIG_ROUTING_OVERVIEW：供方法图会话读取的明确需求

图的主问题是“人物查询如何改变后续实际执行的位置”。主流程为：RGB → 共享全图编码前段 → 中层人物 support → max-union → 固定预算 Top-K → 一条共享稀疏编码后段 → 完整网格回填 → 多层拼接／投影 → 逐人热图／in-out。

绘制以下接口和数量关系：

1. 输入为单张 RGB 和头框集合。support 同时接收共享中层场景网格、从该网格池化的头部外观、头框坐标及相对几何。用雪花表示 DINOv3 冻结；无需独立头部图像编码器。
2. 各人物先分别得到空间 softmax 分布，再逐位置 max。max 后不重新归一化。头部和 escape 优先项位于同一预算内，之后只画一次 Top-K。
3. 512×512 输入对应 32×32、1024 个空间 patch；K50 后段只画 512 个空间 patch。5 个特殊 token 单独标识，不计入 K；所选 patch 和原位置／RoPE 一起传递。
4. 全图前段和稀疏后段均为每图一条路径。人物数 N 增加时，support 与逐人解码随查询增加，后段空间预算 K 固定。用小面板对比单人选择与多人共同选择，避免画成逐人 Top-K 后取集合并集。
5. 深层选中激活放回原位置；未选位置从路由层激活连线回填，再归一化。四层特征来自同一次编码的不同深度，直接 concat 后投影；ViT-B 路由点 5、取层 2/5/8/11，ViT-L 路由点 11、取层 5/11/17/23，均为 0-based。

拟用图注：**人物条件化空间路由。** 共享全图编码前段提供场景特征和人物头部外观，路由器结合相对空间线索预测逐人 support。多个人物的分布经逐位置最大值聚合，在共同预算下选择进入共享深层编码的位置。深层激活与路由层回填特征恢复完整网格，再由沿用的多层解码配置输出逐人预测。

图内标签建议：`Shared dense prefix`、`Person-conditioned support`、`Max-union`、`Fixed-budget Top-K`、`Shared sparse suffix`、`Intermediate fill`、`Raw concat + projection`、`Per-person decoder`。图内模块编号使用面板 a/b/c；最终显示“图 1”等由排版管理。

本条为文字交接，未向其他会话发送消息。AI 草案、人工 PPT 和最终导出图分别由图会话登记，中文稿不把目录占位当作终图。

## 表

| 语义 ID | 暂定标题／核心内容 | 六页排版候选 | 正文位置 | 原始证据入口 |
|---|---|---|---|---|
| TAB_MAIN | GazeFollow 与 VAT 的主性能比较 | 表 1 | 实验主结果 | `../CORE_DRAFT_ZH.md` 素材表 1；`../../results/SOTA_LANDSCAPE_20261124.md`；本文精度见下表 |
| TAB_EFFICIENCY | 同权重 K100/K50 的完整前向效率与计算量 | 表 2，合并素材表 2、3 | 实验效率 | 四份效率原始 JSON ＋ `../../results/cpu_macs_seed0/summary.json`，具体路径见下表 |
| TAB_BUDGET_QUALITY | 同权重 K100/K50 的定位质量 | 表 2 的质量面板或紧邻正文 | 实验质量与成本权衡 | `../../results/final_k100_seed0/{gazefollow,vat}/{vitb,vitl}/summary.json`，共四个文件 |
| TAB_CONDITION_ABLATION | 固定 K50 下人物条件打分的组件消融 | 表 3 | 实验消融 | `../../results/final_ablation_seed0/summary.json`、`../../results/W7D_ABLATION_REVIEW.md`；正文仅取三个已完成条件 |
| TAB_MULTI_QUERY | 真实同帧多人查询的质量与自身策略计时 | 表 4 | 实验多人查询 | `../../results/final_multi_seed0/summary.json` ＋ `../../results/self_multi_timing_seed0/summary.json`；解释见 `../../results/W10_MULTI_EFFICIENCY_REVIEW.md` |
| TAB_GOO_ZERO_SHOT | GOO-Real 无目标域微调的跨数据集评测 | 表 5 | 实验泛化 | `../../results/gooreal_zero_shot_seed0/summary.json` 及四个模型子目录的 `summary.json`；协议 `../../GOOREAL_PROTOCOL.md` |

### 主模型与效率的原始 JSON

| 配置 | K50 原始主结果 | K100/K50 效率 |
|---|---|---|
| GF-B | `../../results/testselected_k050_seed0/gazefollow/vitb/summary.json` | `../../results/efficiency_dinov3_seed0_20261124/gazefollow/vitb/summary.json` |
| GF-L | `../../results/testselected_k050_seed0/gazefollow/vitl/interrupted_summary.json` | `../../results/efficiency_dinov3_seed0_20261124/gazefollow/vitl/summary.json` |
| VAT-B | `../../results/vat_from_gfb_router_k050_joint_seed0/summary.json` | `../../results/efficiency_dinov3_seed0_20261124_vatfix/vat/vitb/summary.json` |
| VAT-L | `../../results/vat_from_gfl_router_k050_joint_seed0/summary.json` | `../../results/efficiency_dinov3_vatl_seed0_20261124/vat/vitl/summary.json` |

主结果也保存在各效率汇总的 `source_metrics` 以及 K100 精度汇总的 `K50_saved` 中。GF-L 使用实际 support 3＋decoder 4 轮的收口记录，训练协议在实验章节展开。

### 结果表述的证据池

引言 v2 已删除逐项数字，将结果段压缩为定位竞争力、相对自身全 token 路径的计算量与批量推理收益，以及人物条件和多人共享机制的优势。下列具体数值保留为实验章节的证据入口；单查询 batch 8 的收益、batch 1 的有限收益和多人计时分别展开。

| 结果证据 | 来源与具体口径 |
|---|---|
| K50 后半段保留 512/1024 个空间 patch | 四份效率 JSON 对应单元的逐 block trace；共享交接和 `gazelle/routing/backbone.py` |
| 四组常规 MACs 降低 25.7%–26.2% | `../../results/cpu_macs_seed0/summary.json`：单图单查询，Conv/Linear/attention 矩阵乘法；不含 norm、RoPE、softmax、Top-K 和搬运 |
| batch 8 加速 1.25–1.31 倍，batch 1 收益较小 | 四份效率 JSON 的 `efficiency["8"/"1"].k50_speedup_vs_k100`；RTX 3090，FP16，每图单查询，完整前向 |
| GF Avg L2 增加约 0.001，VAT L2 略低 | 四份 K100 精度 JSON 的 `K50_saved` 与 `K100`；相同选中权重，FP32；GF 差值 B/L 为 +0.001066/+0.000966 |
| 人物条件提高 GT 点覆盖，最终定位接近 | 条件消融 full 相对 scene-only 的 GF/VAT 覆盖增加 4.30/1.38 个百分点；AUC/AP 并非一致提高 |

### 六页组织的讨论方案

建议先合并素材表 2、3，将 batch 1/8 的完整前向时间、加速比和 GMACs 集中在一张效率表；K100 精度作为同表质量面板或短段落。正文保留主性能、条件消融、多人和 GOO 的主要结论。主表按输入与训练设置分组保留近期强方法；具体行数在实验章节讨论后确定。

方法总图可将 max-union 画为子面板；真实机制图与 GF/VAT 定性图可合并为一张紧凑结果图，保留不同查询、实际保留区域与较高误差案例。该方案仅供讨论，当前未裁剪或改写原图，也未确定最终显示编号。

# 图表语义 ID、正文落点与证据来源

更新：2026-11-26。语义 ID 保持稳定；最终显示图号／表号由英文排版顺序确定。正文暂写“图〈FIG_ROUTING_OVERVIEW〉”等占位引用。下表中的拟用编号只用于讨论，不代表已生成或已人工确认的终图。

本文档中的相对源路径均以本目录为基准。`../../results/` 指向 `cscwd_router/results/`，`../figures/` 指向 `cscwd_router/latex/figures/`。

## 图

| 语义 ID | 暂定标题 | 拟用显示号 | 正文位置 | 源文件与状态 |
|---|---|---|---|---|
| FIG_ROUTING_OVERVIEW | 人物条件化空间路由与共享稀疏执行框架 | 图 1 | 引言方法概述段；方法总览、Router、共享执行及回填 | 当前草案 `../figures/method_design/ai_drafts/fig_framework_v07.png`；双栏约 178×119 mm；Draft；稳定 LaTeX ID 为 `fig:framework` |
| FIG_QUERY_UNION | 查询人物变化、空间 support 与多人 max-union 的真实实例 | 图 2，或并入定性图的机制面板 | 方法多人流程；实验多人／定性分析 | `../figures/final_inframe3_seed0/vat_multi_00_mechanism.png` 及同名 SVG；案例与选择依据 `../../results/QUALITATIVE_FIGURES.md` |
| FIG_QUALITATIVE | GazeFollow 与 VAT 的人物条件、实际保留区域及预测热图 | 图 3，或与 FIG_QUERY_UNION 合并为图 2 | 实验定性分析 | `../figures/final_inframe3_seed0/gazefollow_comparison.png`、`vat_comparison.png` 及对应 SVG；保留较低与较高误差案例 |

### FIG_ROUTING_OVERVIEW：v07 图文对应

当前依据为用户指定的 v07，以及图会话的 `../figures/method_design/FIGURE_PLAN.md`、`FIGURE_CAPTIONS.md`。该图为 AI Draft，图内已标注 Draft；方法文字按其机制与实际实现对齐，人工重绘及最终图状态由图会话登记。

主流程为：RGB → 共享全图编码前段 → 中层人物 support → max-union → 固定预算 Top-K → 共享稀疏编码后段 → 原位回填并归一化 → 四层网格按人物复制 → 拼接／投影 → 头框嵌入及逐人解码。

| 图面板 | 对应方法小节 | 机制和符号 |
|---|---|---|
| (a) Shared encoding and person-conditioned routing | 3.1 任务定义与总体框架；3.4 共享稀疏编码、网格恢复与逐人解码 | 归一化中层特征 F5 供 Router；原始 block-5 激活独立送入回填；S 同时用于 gather 与 scatter；四层网格先 repeat per person，再 concat／projection、头框嵌入与 decoder |
| (b) Person-conditioned routing | 3.2 人物条件化空间支持分布；3.3 固定预算下的多人聚合与选择 | 三路条件 → 共享参数预测器 → 逐人空间 softmax → pointwise max → head／fixed escape 优先项 → 一次 Top-K → 共同 S |
| (c) Scatter, then normalize | 3.4 的回填公式 | 选中位置用深层激活，其他位置用原始路由层激活；先恢复 T，再做 F=LN(T) |

图内 B 配置：0-based blocks 0–5 为全图前段、6–11 为稀疏后段，输出层 2/5/8/11；图外用一般路由点 r 写公式，并交代 L 配置为 r=11、输出层 5/11/17/23。

数量约定：512×512 输入、32×32 网格、1024 个空间 patch；K50 的整数预算 K=512，另保留 5 个特殊 token。图 (b) 底部的独立 3×512 与共享 512 表示后段空间槽位；实际速度使用实验计时结果。逐人 support、projection 和 decoder 随查询执行，共享的是图像编码前段与固定空间预算的后段。

符号约定：正文用索引集合 \(\mathcal S\) 对应图内 `Indices S`，用 \(m_{\mathcal S}(p)=\mathbf 1[p\in\mathcal S]\) 表示其网格 mask，对应图内 `Shared mask S`。\(T^{(r)}\) 为原始路由层激活，\(F^{(r)}=\mathrm{LN}(T^{(r)})\) 为送入 Router 的中层特征。

图注候选沿用图会话 v07 的三面板说明，方法章讨论后再同步最终文字；完整中英候选图注见 `../figures/method_design/FIGURE_CAPTIONS.md`。中文会话只维护本映射及正文，不修改图会话资产或发送跨会话消息。

### 方法公式与实现来源

以下为方法 v1 的稳定语义 ID；1–8 为当前中文显示编号，英文排版时按引用顺序管理。实现路径以仓库根目录为基准。

| 公式语义 ID | 当前编号／正文位置 | 对应实现 |
|---|---|---|
| EQ_HEAD_GEOMETRY | （1），§3.2：头区池化及六维相对几何 | `gazelle/routing/router.py` 的 `_head_masks`、`_geometry` 和 `forward` |
| EQ_PERSON_SUPPORT | （2），§3.2：三路加性融合、tanh、共享打分及空间 softmax | 同文件的 `scene_projection`、`head_projection`、`geometry_projection`、`score_head` |
| EQ_SHARED_SELECTION | （3），§3.3：人物 max、预算内优先项与一次 Top-K | 同文件 `forward`；λh=3、λe=2；`_escape_mask` 沿展平网格选 8 个固定位置 |
| EQ_GRID_RECONSTRUCTION | （4），§3.4：原始激活回填后 LN | `gazelle/routing/backbone.py` 的 `forward_suffix`、`scatter_patch_tokens`；同一索引用于 RoPE／patch gather 及 scatter |
| EQ_PERSON_DECODING | （5），§3.4：按人物复制后的拼接、投影与解码 | `gazelle/model.py` 的 `forward_from_features`；`repeat_tensors` 在 concat／`linear` 之前；当前 raw_concat、无额外空间门控 |
| EQ_SOFT_COVERAGE | （6），§3.5：画内目标邻域软覆盖 | `gazelle/routing/losses.py` 的 `coverage_router_loss`；area 下采样、峰值 0.05 阈值、soft 概率质量与 log 下限；hard coverage 只作指标 |
| EQ_SUPPORT_REGULARIZATION | （7），§3.5：有效支持比例与路由目标 | 同一损失函数；max-union 只在该正则中归一化，逐图熵指数／P 后平方约束；当前额外 entropy_weight=0 |
| EQ_TASK_OBJECTIVE | （8），§3.5：热图／in-out 任务损失及阶段使用 | `cscwd_router/code/stag/dinov3_engine.py` 的 `configure_stage`／`train_epoch`；`dinov3_transfer.py` 的 `configure`／`train_epoch` |

训练配方入口：`../../results/testselected_k050_seed0/gazefollow/{vitb,vitl}/`、`../../results/vat_from_gfb_router_k050_joint_seed0/manifest.json` 和 `../../results/vat_from_gfl_router_k050_joint_seed0/manifest.json`。方法正文说明阶段与损失；实际轮数、预算日程、初始化和选模在实验设置展开，GF-L 仍按实际 support3＋decoder4 的收口记录。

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

当前 v07 方法总图已将 Router／max-union 和回填分别放入 (b)、(c) 子面板；真实机制图与 GF/VAT 定性图仍可合并为一张紧凑结果图，保留不同查询、实际保留区域与较高误差案例。结果图合并方案继续讨论，最终显示编号由排版确定。

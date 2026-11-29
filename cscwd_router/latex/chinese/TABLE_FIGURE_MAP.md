# 图表语义 ID、正文落点与证据来源

更新：2026-11-30。语义 ID 保持稳定；最终显示图号／表号由英文排版顺序确定。正文暂写“图〈FIG_ROUTING_OVERVIEW〉”等占位引用。实验 v3 的补充消融来源及继承记录见下文；图资产状态沿用原记录。

本文档中的相对源路径均以本目录为基准。`../../results/` 指向 `cscwd_router/results/`，`../figures/` 指向 `cscwd_router/latex/figures/`。

## 图

| 语义 ID | 暂定标题 | 拟用显示号 | 正文位置 | 源文件与状态 |
|---|---|---|---|---|
| FIG_ROUTING_OVERVIEW | 人物条件化空间路由与共享稀疏执行框架 | 图 1 | 引言方法概述段；方法总览、Router、共享执行及回填 | 当前草案 `../figures/method_design/ai_drafts/fig_framework_v07.png`；双栏约 178×119 mm；Draft；稳定 LaTeX ID 为 `fig:framework` |
| FIG_QUERY_UNION | 查询人物变化、空间 support 与多人 max-union 的真实实例 | 图 2 | 实验 §4.5：多人共同预算与定性分析，正文已有中文图注 | `../figures/final_inframe3_seed0/vat_multi_00_mechanism.png` 及同名 SVG；真实 VAT-B 前向；中文图注 Discussing，图资产保持原状态 |
| FIG_QUALITATIVE | GazeFollow 与 VAT 的人物条件、实际保留区域及预测热图 | 备选，当前不另编号 | 主文当前只用 FIG_QUERY_UNION | `../figures/final_inframe3_seed0/gazefollow_comparison.png`、`vat_comparison.png` 及对应 SVG；作为已有补充素材保留 |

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
| TAB_MAIN | 传统方法、基础模型方法与 2026 年代表性方法比较 | 表 1，16 行 | §4.2 | 素材表 1、GazeLLE 正式 Table 3、ViTGaze 官方表、TextGaze 及 GazeHRNet 正式主表；输入标记随原文 |
| TAB_EFFICIENCY | 同权重 K100/K50 的定位质量、完整前向时间与计算量 | 表 2，8 行 | §4.3 | 四份效率 JSON、`../../results/cpu_macs_seed0/summary.json`，以及四份 K100 精度 JSON |
| TAB_BUDGET_QUALITY | 同权重 K100/K50 的定位质量 | 已并入表 2，不单独编号 | §4.3 | `../../results/final_k100_seed0/{gazefollow,vat}/{vitb,vitl}/summary.json`，共四个文件 |
| TAB_CONDITION_ABLATION | 固定 K50 下 Router 人物条件与头部优先项的消融 | 表 3，4 行 | §4.4 | 旧汇总三个 completed 条件＋新增 unconditional GF/VAT 两份 summary；来源见“补充消融来源与继承”；完整保留 AUC／距离／AP／覆盖率 |
| TAB_MULTI_QUERY | 同帧多人独立与共享 K50 的定位及空间预算 | 表 4，6 行 | §4.5 | `../../results/final_multi_seed0/summary.json` 的 independent／union；不列计时 |
| TAB_GOO_ZERO_SHOT | GOO-Real 无目标域微调的跨数据集评测 | 证据池保留，当前不入主文 | — | `../../results/gooreal_zero_shot_seed0/summary.json`；协议 `../../GOOREAL_PROTOCOL.md` |

### 主模型与效率的原始 JSON

| 配置 | K50 原始主结果 | K100/K50 效率 |
|---|---|---|
| GF-B | `../../results/testselected_k050_seed0/gazefollow/vitb/summary.json` | `../../results/efficiency_dinov3_seed0_20261124/gazefollow/vitb/summary.json` |
| GF-L | `../../results/testselected_k050_seed0/gazefollow/vitl/interrupted_summary.json` | `../../results/efficiency_dinov3_seed0_20261124/gazefollow/vitl/summary.json` |
| VAT-B | `../../results/vat_from_gfb_router_k050_joint_seed0/summary.json` | `../../results/efficiency_dinov3_seed0_20261124_vatfix/vat/vitb/summary.json` |
| VAT-L | `../../results/vat_from_gfl_router_k050_joint_seed0/summary.json` | `../../results/efficiency_dinov3_vatl_seed0_20261124/vat/vitl/summary.json` |

主结果也保存在各效率汇总的 `source_metrics` 以及 K100 精度汇总的 `K50_saved` 中。GF-L 使用实际 support 3＋decoder 4 轮的收口记录，训练协议在实验章节展开。

### 当前实验表的来源与具体口径

- **主表范围（v2）**：用户要求参考素材表补回传统方法及有竞争力的2026年方法，现为16行：Chong2018/2020、Fang2021、ESCNet、Jin2022、PDP、Tafasca2023、Sharingan、ViTGaze、GazeLLE B/L、TextGaze B/L、GazeHRNet、本文B/L。主表改为跨路线的代表性精度比较，列明I／D／P／E／T输入线索，保留六项指标。Mi、OmniGF仍在相关工作，PaGE维持不入本表；素材和全量文献调查原样保留。
- **文献数值**：传统7行、Sharingan与GazeLLE采用正式主文 `../reading_gazelle/gazelle_cvpr2025_main.pdf` Table 3 的汇总口径；[ViTGaze 官方表](https://github.com/hustvl/ViTGaze)、[TextGaze正式Table 1](https://ijcai.org/proceedings/2026/177)、[GazeHRNet正式Table 1](https://www.mdpi.com/1424-8220/26/15/4799)。16行的六个数值列与 `../CORE_DRAFT_ZH.md` 对应行一致；GazeHRNet由头框派生相对几何，原文是RGB-only，输入列为I。本文行采用四个选中模型全量FP32值，主表取三位小数。
- **训练日程**：GF B/L 的 `manifest.json` recipe 与 `cscwd_router/code/stag/dinov3_run.py::stage_keep` 对照。支持学习预算为 K25、3 轮；解码适配为 K100→K75→K50，之后保持 K50，实际 B 5／L 4 轮。测试始终 K50。VAT 两个迁移 manifest 对应全部 K50、8 轮、首轮固定 Router。已有任务 decoder 初始化的具体工件路径与 SHA 保存在各 manifest。
- **结果溯源（工作备注，v2按用户要求从正文删除选模段落）**：GF 使用完整 4,782 查询 test 的 Min L2，B/L 选解码第 5/2 轮；VAT 每 6 帧 test 的 L2 选模，两者选第 1 轮，最终在完整 31,978 查询上评价（20,655 画内）。精度为 seed0 单次 FP32；不平均多 seed，也不换用其他轮次的 AP。2026-11-27回传的AP专项B/L新增8轮均未超过原模型，最终采用parent，权重与逐查询预测保持原值，VAT AP继续为B 0.8831826381014405、L 0.8915918880146028。主模型训练配方仍为原GF→VAT；MLP专项的LR1e-2及有效batch变化只见 `../../results/W20_OVERNIGHT_REVIEW.md`，不替换正文训练设置。
- **效率统计**：四份效率汇总的 `efficiency[batch].variants[k100/k50].latency_ms_geomean`，以两种执行顺序的延迟中位数取几何平均；相应比值在 `k50_speedup_vs_k100`。50 次预热、每轮 200 次延迟计时、5 轮；每图 1 查询。GF-B、GF-L、VAT-L 在 GPU0，VAT-B 在 GPU1，均为 RTX 3090，各配置内同卡对照。表中毫秒为整个 batch，非逐图摊分时间。MACs 为完整单图单查询路径中 Conv／Linear／QK／AV 运算量，1 MAC=2 FLOPs；实际计时另包含非矩阵算子与搬运。
- **条件消融（v3）**：旧 `final_ablation_seed0/summary.json` 只取三个 completed 条件：scene-only 屏蔽头部外观、四维绝对头框及六维相对几何；scene+geometry 保留绝对框和相对几何；完整配置再加入外观，三者均保留head priority。新增unconditional同时关闭上述人物打分输入及head priority。四者均保留固定escape和decoder真实头框提示，统一K50；覆盖率取 `routing_gt_point_coverage` 并转为百分比。
- **多人质量**：`final_multi_seed0/summary.json::quality[N][independent/union]`。固定共同 5,182 帧、seed0 嵌套人物次序，N=1/2/3 对应 5,182/10,364/15,546 查询与 3,306/6,643/9,952 画内查询。空间槽位为独立 512N／共享 512；不能直接换算成端到端加速。多人计时与官方对照仍留原报告，本轮主文只说明预算共享与定位。
- **真实图来源**：`../../results/final_visualizations_inframe3_seed0/manifest.json` 记录 VAT-B 选中 checkpoint、GT、原始 RGB 和数组；`../../results/QUALITATIVE_FIGURES.md` 记录选择规则。多人机制图要求三名 GT 均画内，从 seed0 固定的 16 个候选按 support JS 差异选例，作为机制示例；量化表仍包含画外查询。图片中的三组共享预测及真实 p(in) 保留，不重绘或更换预测内容。

### 补充消融来源与继承（实验 v3）

| 数据／记录 | 原始来源 | 本稿用途 |
|---|---|---|
| 旧三个条件 | `../../results/final_ablation_seed0/summary.json`，仅 `completed=true` 行 | scene-only、scene+geometry、full的整套GF／VAT指标保持原值 |
| 新无人物条件GF-B | `../../results/overnight_20261126/unconditional/gazefollow/vitb/summary.json` 的 `metrics` | AUC／Avg L2／Min L2及覆盖率；4,782查询 |
| 新无人物条件VAT-B | `../../results/overnight_20261126/unconditional/vat/vitb/summary.json` 的 `metrics` | 完整逐帧31,978查询、20,655画内，AUC／L2／AP及覆盖率；不取rate6选模指标 |
| 支持学习继承 | `../../results/overnight_20261126/unconditional/inherited_support.json` | 继承3轮support、重新适配decoder5轮、迁移VAT8轮 |
| 差值与审阅 | `../../results/overnight_review_20261127.json` 的 `full_minus_unconditional`；`../../results/W20_OVERNIGHT_REVIEW.md` | 按未舍入值计算差值与百分点，核对主模型仍采用原权重 |

训练来源：新配置复用旧scene-only的3轮support权重；head priority仅影响离散选择，原support阶段的可微损失由相同软场景分布计算，因此保留已有场景打分权重。GF由该support checkpoint中尚未稀疏适配的原decoder重新训练5轮，按K100→K75→K50适配，并非接着已适配scene-only decoder追加训练。新GF报告的 `training_epochs.support=0` 表示本次未重复support学习，已有3轮来自继承。VAT继承新GF模型再训练8轮，首轮固定Router；所有阶段骨干冻结。

原始选模沿用同一协议：新GF按完整test Min L2选择第5轮；新VAT按rate6 test L2选择第1轮，最终完整逐帧评价。每行所有指标来自同一选中模型。完整继承路径和SHA由inherited记录及两份summary保留；正文只写理解对照所需的训练安排。

差值口径：`full_minus_unconditional`中GF AUC为+0.0006115150490645371、Avg L2为−0.0009216661074703814、Min L2为−0.0003652693516494679、覆盖率为+0.04061913059220201；VAT AUC为−0.0019041923326703625、L2为+0.0013201931616143026、AP为+0.01154812754494361、覆盖率为+0.004066811909949175。AP和覆盖率的百分点均先乘100，再四舍五入。新对照同时移除学习打分人物条件与head priority，整体差值不单独归因为头部外观；旧三个保留head priority的条件用于学习打分输入比较。

### 结果表述的证据池

引言 v2 已删除逐项数字，将结果段压缩为定位竞争力、相对自身全 token 路径的计算量与批量推理收益，以及人物条件和多人共享机制的优势。下列具体数值作为实验正文证据；单查询 batch 8 的收益与 batch 1 的有限收益在同表展开，多人正文只讨论预算共享及定位。

| 结果证据 | 来源与具体口径 |
|---|---|
| K50 后半段保留 512/1024 个空间 patch | 四份效率 JSON 对应单元的逐 block trace；共享交接和 `gazelle/routing/backbone.py` |
| 四组常规 MACs 降低 25.7%–26.2% | `../../results/cpu_macs_seed0/summary.json`：单图单查询，Conv/Linear/attention 矩阵乘法；不含 norm、RoPE、softmax、Top-K 和搬运 |
| batch 8 加速 1.25–1.31 倍，batch 1 收益较小 | 四份效率 JSON 的 `efficiency["8"/"1"].k50_speedup_vs_k100`；RTX 3090，FP16，每图单查询，完整前向 |
| GF Avg L2 增加约 0.001，VAT L2 略低 | 四份 K100 精度 JSON 的 `K50_saved` 与 `K100`；相同选中权重，FP32；GF 差值 B/L 为 +0.001066/+0.000966；VAT AP 的变化在同表保留 |
| 人物条件提高 GT 点覆盖，最终定位接近 | 条件消融 full 相对 scene-only 的 GF/VAT 覆盖增加 4.30/1.38 个百分点；AUC/AP 并非一致提高 |
| 完整去除Router人物条件后的比较 | full相对unconditional：GF AUC+0.000612、Avg／Min L2降低0.000922／0.000365、覆盖+4.06个百分点；VAT AP+1.15个百分点、覆盖+0.41个百分点，unconditional AUC高0.001904且L2低0.001320 |

### 摘要与结论的证据对应

摘要v2按用户要求以定性文字概括定位质量、计算开销与批量推理收益，不再列出具体数字、骨干规模和测速配置。定位与计算收益仍由 `TAB_MAIN`、`TAB_EFFICIENCY` 及四份 `final_k100_seed0` 原始结果支撑；具体MACs下降、加速范围和RTX3090／FP16／batch配置保留在实验正文及本映射。人物条件的目标位置覆盖来自四行 `TAB_CONDITION_ABLATION`；多人定位保持来自 `TAB_MULTI_QUERY`，不据此主张稳定多人加速。

结论沿用相同证据，概括计算与定位权衡，并说明人物条件对最终定位／AP的影响随数据集和指标变化。摘要、结论不新增实验指标、引用键或图表ID。用户要求删除的主表来源汇总句已从正文caption移除，具体文献来源仍保留在本映射。

### 当前六页组织

完整中文初稿已补齐单段摘要、5个关键词与单段结论。实验v3保留五小节、四张表，§4.4为四行人物条件消融；主表16行，其他表数据保持原值。§4.5维持相对逐人K50的固定总预算定位对照。GOO与多人计时保留原始证据，不单列主文小节。英文会话后续按相同语义ID同步摘要、结论及实验修订；前三章沿用阶段确认版本。

当前 v07 方法总图已将 Router／max-union 和回填分别放入 (b)、(c) 子面板；实验使用已有真实三人机制图为图 2 候选，GF/VAT 单人对比暂作备选。中文正文及图注 Discussing，最终显示编号和栏宽由英文排版确定。

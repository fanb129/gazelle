# 中文稿状态与人工确认记录

更新：2026-11-30。摘要v2按用户意见将末尾改为简短效果概述，删去具体数字、骨干规模和测速配置；关键词及结论v1沿用。整稿仍含全部部分，已确认前三章、实验v3及其表注修订保持原文。摘要、实验、结论均为Discussing，整稿待讨论。

| 部分 | 状态 | 章节文件 | 人工确认记录 |
|---|---|---|---|
| 标题、摘要、关键词 | Discussing（标题沿用候选，摘要v2／关键词v1） | `sections/00_abstract.md` | 2026-11-30 用户要求摘要末尾简述效果，不列具体数字；已修订 |
| 引言 | Approved（阶段确认） | `sections/01_introduction.md` | 2026-11-26 用户表示“目前引言就先这样”，v3 作为后续稳定上下文 |
| 相关工作 | Approved（阶段确认） | `sections/02_related_work.md` | 2026-11-26 用户表示“没问题，接下来开始方法部分”，v1 作为稳定上下文 |
| 方法 | Approved（阶段确认） | `sections/03_method.md` | 2026-11-26 用户表示“确认，现在开始下一节”，v1 作为稳定上下文 |
| 实验 | Discussing | `sections/04_experiments.md` | 2026-11-29 v3补充消融后，按用户新意见删除主表来源表注；其他正文／数据不变 |
| 结论 | Discussing（v1） | `sections/05_conclusion.md` | 2026-11-29 用户明确要求完成结论；正文待讨论 |
| 整稿 | Draft（标题、摘要、关键词及第1–5章已齐） | `manuscript_zh.md` | 按六个章节源拼接，标题只出现一次；全文尚未确认 |

只有用户明确确认才更新为Approved；Git提交与素材稿存在均不代表人工确认。中文会话在下方记录提纲、贡献句讨论及每次修改，最终整稿确认时记录对应版本供英文接力。

## 工作区：暂定标题、目录与贡献

### 暂定标题

**面向高效注视目标估计的人物条件化空间路由**

对应英文工作标题：**Gaze-Conditioned Spatial Routing for Efficient Gaze Target Estimation**。

方法工作名沿用 gaze-conditioned spatial routing，表格行名暂用 Router-B / Router-L。中文标题中的“人物条件化”直接对应人物查询、头部外观及相对空间线索。关键词v1：注视目标估计、人物条件化空间路由、Token稀疏化、冻结视觉基础模型、多人查询。用户在补充消融v3后明确要求补齐摘要和结论，本轮已写入对应章节源，供下一步讨论。

### 正式章节目录

| 章节 | 正文组织 | 六页英文稿的体量安排 |
|---|---|---|
| 标题、摘要、关键词 | 问题、方法、主要结果 | 约 0.35 页；单段摘要与5个关键词已写成 |
| 1 引言 | 应用需求 → 多分支与冻结编码器路线 → 全 token 推理成本 → 一般空间路由 → 人物条件化路由 → 优势与贡献 | 约 0.85 页 |
| 2 相关工作 | 注视目标估计与冻结基础模型；动态 token／空间计算分配 | 约 0.40 页 |
| 3 人物条件化空间路由 | 任务和符号；中层 support；多人 max-union 与固定预算；稀疏后段与回填／解码；训练监督 | 约 1.35 页，包含方法总图 |
| 4 实验 | 数据与训练／选模；代表性方法比较；同权重质量与效率；条件消融；多人共同预算与真实定性 | 约 2.25 页，四张表与一张真实机制图；GOO 留证据池 |
| 5 结论 | 条件化计算分配及实测权衡 | 约 0.15 页 |
| 参考文献 | 已核对的一手论文 | 约 0.65 页；以上组织目标合计 6 页 |

### 当前贡献表述 v3

1. 提出人物条件化的深层计算分配方法，直接从共享中层表示提取场景与头部外观，结合相对空间线索预测注视支持分布，在无需独立头部图像编码器的条件下，选择继续接受深层处理的空间位置。
2. 设计固定预算下的多人共享稀疏执行流程，通过逐位置最大值聚合与一次 Top-K 协调多个人物查询，并结合路由层激活回填，为逐人解码保留完整网格。
3. 验证了人物条件化路由的精度与计算成本权衡：相对同权重全 token 路径，在保持有竞争力定位表现的同时减少计算量与批量推理开销；固定预算下，人物外观与相对空间线索进一步提高目标位置覆盖率。

当前采用两条方法贡献和一条实证贡献。第三条直接陈述同权重质量与批量成本权衡、固定预算覆盖收益，避免列举评测项目。DINOv3、多层 raw concat 和同图共享场景编码作为沿用配置说明；旧稿的 HCSG／GGSF、SASA 属于编码后门控与层级融合，本稿将新增主张落在编码器中途选择实际执行的空间 token。

## 引言讨论记录

### 2026-11-26 · W14-INTRO-V1

- 完成内容：先读共享交接及所列六类基础材料、当前目录，再读取 MM 正文第 1–5 页的贡献／方法、rebuttal 全页、ICASSP 第 1–3 页的贡献／方法，目视核对 MM 方法图页和 ICASSP 方法图页。参考 CSCWD 阅读目录及会议论文的协作动机与六页组织。就近查看 Router／backbone 实现、同权重精度与效率 JSON、条件消融、多人和 GOO 汇总。
- 正文结果：引言形成“应用 → 训练参数效率与推理成本 → 查询相关计算 → 方法 → 实测 → 三条贡献”的完整叙述。方法概述包含人物 support、多人 max-union、固定预算、共享稀疏后段与路由层回填。数字明确对应同权重 K100/K50、RTX 3090、FP16、单查询和 batch 设置。
- 文档检查：7 个引用键与 BibTeX 一一对应，25 个显式来源路径存在，整稿与章节源逐字同步；IEEEtran.bst 的 BibTeX 处理通过。
- 配套结果：建立 `TERMINOLOGY.md`、`TABLE_FIGURE_MAP.md`、7 条已核对引用及 `manuscript_zh.md`。方法图文字需求以 FIG_ROUTING_OVERVIEW 交接；尚无 AI 草图或人工重绘终图。素材表 2、3 的合并方案写入图表映射供实验章讨论。
- 本轮具体讨论措辞：标题采用“人物条件化空间路由”；support 暂译“注视支持分布”，与最终热图区分；贡献采用“两条方法＋一条实证”的三条结构。引言以同权重质量与批量效率为结果重点，多人及 GOO 在本章只作范围概述。
- 人工确认：尚未收到本章修改或确认，保持 Discussing。摘要及第 2–5 章未展开。
- 下一步：根据用户对引言的具体意见直接修改章节源，同步整稿、术语和状态；人工确认后再推进相关工作。

### 2026-11-26 · W14-INTRO-V2：首轮讨论修订

- 用户意见：先讲传统多分支及其复杂度，再讲 GazeLLE 简化与冻结训练；从全量推理引出一般 Router，随后再引入人物条件。Mi 若保留，与 GazeLLE 顺承介绍；用户仍在考虑是否将 Mi 纳入实验表。结果段突出优势，删除详细指标罗列。
- 已完成修改：GazeLLE 前补充头部／场景分支和辅助线索的结构背景；Mi 与 GazeLLE 合并在同一段，按“冻结编码器范式 → 对象语义及几何引导定位”衔接；下一段由全 token 推理成本引出空间路由，再用不同人物的需求引入条件化路由。强化从共享中层网格提取头部外观、将人物线索获取与计算选择结合的设计。结果段压缩为两句；贡献收敛为两条方法贡献。
- 文献措辞：重新核对 [Mi 原文 §3.1–3.4、§4.1](https://arxiv.org/html/2606.29334v1)。正文采用“沿着利用冻结视觉基础模型的思路”，不主张已经确认其直接基于 GazeLLE 实现。以对象掩码预处理和方向预测描述辅助处理，不将模块数量直接换算为实际延迟；本方法的头部池化是共享中层表征上的新路由设计，不写成移植 Mi 头部方向／FOV 分支。
- 实验表讨论：引言引用与主表纳入可以分开决定。当前建议保留 Mi 为文献精度参照，按对象掩码和训练设置说明可比性，效率结论使用自身 K100/K50。是否全面超过某方法不作为选择主表行的标准。本轮不改素材主表，用户关于 Mi 的取舍继续在实验章讨论。
- 术语与同步：使用“推理计算量／实际执行的 token 数”，区别于骨干参数总量；一般 Router 与人物条件 Router 分步引入。整稿、术语和图表映射同步；详细数字保留在实验证据池。
- 人工确认：本轮为修改意见，未表示整章确认，引言继续 Discussing。下一步围绕改写后的论证顺序和 Mi 的叙事权重讨论。

### 2026-11-26 · W14-INTRO-V3：辅助线索引用与第三条贡献

- 用户意见：为深度、姿态辅助线索分别补充对应文献，并增加一条贡献。
- 完成内容：深度对应 Fang 等人的 Dual Attention Guided Gaze Target Detection in the Wild（CVPR 2021）；姿态对应 Gupta 等人的 A Modular Multimodal Architecture for Gaze Target Prediction: Application to Privacy-Sensitive Settings（CVPR Workshops 2022）。分别在“深度”“姿态”后插入稳定引用键，新增 2 条 BibTeX。书目信息按 CVF 正式页面核对，Gupta 条目明确写 Workshops。
- 第三条贡献：围绕同权重全 token 对照下的定位与计算成本权衡，以及固定预算下的人物条件覆盖收益，陈述实证结论；结果段继续采用两句定性概述。
- 文档检查：9 个引用键全部解析，三条贡献与工作区一致，整稿与章节源同步；IEEEtran.bst 的 BibTeX 处理通过。
- 同步与状态：章节源、整稿、贡献工作区和引用核对表同步更新；引言继续 Discussing，其他章节尚未展开。

## 相关工作讨论记录

### 2026-11-26 · W16-RELATED-V1：按确认结构撰写

- 用户确认：引言暂按 v3 稳定；同意相关工作采用“注视目标估计”“动态视觉计算与 Token 稀疏化”两个小节，不单列多人小节，并明确开始撰写。
- 完成内容：第一节用多分支／辅助线索简要起笔，围绕人物信息注入与表示利用介绍 Sharingan、ViTGaze 和 GazeLLE，再以 Mi、TextGaze、OmniGF 概括对象及语言语义扩展。第二节连接 DynamicViT、Dynamic Spatial Sparsification 和近期 SparseVLM，随后界定本文的人物查询、编码器内部选择、多人共同预算与完整网格接口。
- 文献结果：新增 5 条引用（Sharingan、ViTGaze、TextGaze、OmniGF、SparseVLM），全稿共 14 条。Sharingan、TextGaze、SparseVLM 使用正式会议条目，ViTGaze 使用期刊 DOI／卷／文章号。OmniGF 按核对的 arXiv v2 引用，作者记录标注 NeurIPS 2026 Spotlight，不补填正式论文集卷页。
- 近期工作选择：SparseVLM 的文本相关 token 选择说明条件化稀疏计算已有相关研究，正文将本文区别限定为人物查询驱动的冻结视觉编码器内部路由、固定预算共享执行和完整网格解码。图像分类、稠密预测和视觉语言推理中的动态计算分别按其原任务描述，未作跨任务速度排序。
- 写作结果：正文为两个小节、三段，采用技术路线归纳和章节收尾定位，不展开旧稿内部讨论或再次罗列实验项目。引言正文保持阶段确认版本，整稿同步拼接两章。
- 文档检查：全稿 14 个引用键全部解析，两个章节按序拼接，引言与阶段确认 v3 逐字一致；IEEEtran.bst 的 BibTeX 处理通过。
- 下一步：讨论相关工作两节的篇幅和归纳措辞；人工确认正文后再推进方法章。相关工作为 Discussing，结构确认不代替正文确认。

## 方法章方案工作区

### 2026-11-26 · W17-METHOD-PLAN-V2：对齐 v07

- 用户要求：方法章先拟方案，讨论后再写；随后指定 `latex/figures/method_design/ai_drafts/fig_framework_v07.png`，要求对应调整。
- 已完成核对：目视读取 v07 全图，并读取图会话当前 `FIGURE_PLAN.md` 与 `FIGURE_CAPTIONS.md`。沿用五小节，图 (a) 对应总览与共享／逐人执行边界，图 (b) 对应支持分布及多人聚合，图 (c) 对应原始激活回填后再归一化。

| 拟用小节 | 正文内容与公式安排 | v07 对应 |
|---|---|---|
| 3.1 任务定义与总体框架 | 输入图像与头框集合、逐人输出、r／P／K 等符号；以 ViT-B 展示执行流程，正文用一般 r 并说明 ViT-L 配置 | (a)：全图前段、Router 输出 S、共享后段、四层网格及人物输出 |
| 3.2 人物条件化空间支持分布 | 从归一化 F(r) 池化头部外观；联合头框坐标及相对几何；共享参数预测器产生逐人空间 softmax | (b) 左侧：场景投影、头区池化、外观＋坐标、相对几何及人物分布 |
| 3.3 固定预算下的多人聚合与选择 | u=maxᵢsᵢ；加入预算内 head／fixed escape 优先项；一次 Top-K 得到索引集合 S，mask 为同一集合的网格表示 | (b) 右侧：max、优先项、K=512 和共同 mask；单人物为 N=1 的特例 |
| 3.4 共享稀疏编码、网格恢复与逐人解码 | S 控制带原位置 RoPE 的 gather 与 scatter；保留特殊 token；选中深层激活写回原始 T(r)，再 LN；四层网格先按人物复制，再 concat／projection、头框嵌入和 decoder | (a) gather／共享后段、raw 激活支路、橙色人物计算区；(c) Tℓ 与 Fℓ=LN(Tℓ) |
| 3.5 训练目标与分阶段优化 | 覆盖监督与支持分布正则、热图／in-out 损失；说明 GF 分阶段与 VAT 迁移适配，以及软 support 监督与硬选择的关系；具体超参数放实验设置 | 图外训练说明，推理主图的模块与数据流保持一致 |

- 对应修正：明确 F(r)=LN(T(r)) 与 raw T(r) 的用途；同一 S 同时用于收集和回写；图内 512 为整数空间预算，另外保留 5 个特殊 token；四层网格按人物复制后才投影，support／projection／decoder 仍随查询执行。
- 数量与图例：图中为 ViT-B 的 r=5、取层 2/5/8/11；公式使用通用路由点 r，ViT-L 用 r=11、取层 5/11/17/23。图 (b) 的独立 3×512 与共享 512 描述空间槽位，效率结论仍按实验计时。
- 文件同步：更新 `TABLE_FIGURE_MAP.md` 的 v07 路径、面板／章节映射与符号；更新 `TERMINOLOGY.md` 的原始／归一化激活和索引／mask 定义。引言、相关工作与整稿正文保持原文，`sections/03_method.md` 尚未创建。
- 当前状态：方法章方案 Discussing；v07 依据图内及图会话标记为 Draft。下一步讨论这一图文结构，确认后撰写方法正文。

## 方法正文讨论记录

### 2026-11-26 · W17-METHOD-V1：正式方法初稿

- 用户确认：在 v07 图文对应方案后明确表示“确认，现在开始写”，本轮开始方法正文；方案确认不代替正文确认。
- 完成内容：写成五小节和 8 组公式，依次说明任务／模块接口、三路人物条件支持分布、max-union 与固定预算选择、原始激活回填与逐人解码、覆盖／分布正则／任务损失及 GF、VAT 训练阶段。
- 图文对应：图 (a) 说明归一化 F(r) 与原始 T(r) 的不同用途、共同 S 控制 gather／scatter、四层网格按人物复制后投影；(b) 对应式（1）–（3）；(c) 对应式（4）。公式用一般 r，文字给出 B 的 5／2,5,8,11 与 L 的 11／5,11,17,23；K50 的 512 个空间 patch 与 5 个特殊 token 分开说明。
- 实现核对：读取 `router.py`、`backbone.py`、`model.py`、`losses.py` 及 GF／VAT 训练入口；覆盖目标按代码写为下采样热图峰值 5% 邻域上的 soft support 质量，熵指数正则按图像取均值。选择前 u 保持 max 值，只有训练正则使用归一化 u；hard coverage 未写作训练目标。GF 路由／解码分阶段，VAT 迁移适配使用单独路由损失更新 Router，骨干始终冻结。
- 配套更新：术语表加入排序、原始／归一化激活、取层、训练目标符号；图表映射增加 8 个公式语义 ID 及实现来源。只使用已有 DINOv3 和 GazeLLE 引用，未新增引用条目。
- 文档检查：8 组公式通过 LaTeX 语法编译；5 个小节、公式编号／引用及全稿 14 个 citation keys 核对通过，三章拼接同步，引言与相关工作逐字保持原文。图与实现入口路径存在。
- 写作状态：方法正文为 Discussing；已确认引言、相关工作保持原文，摘要、实验与结论尚未展开。下一步逐段讨论方法，确认后推进实验设置与结果组织。

## 实验正文讨论记录

### 2026-11-26 · W18-EXPERIMENTS-V1：按贡献主线组织实验

- 用户确认与范围：方法 v1 阶段确认后，先讨论实验框架；用户要求突出数据能够支撑的优势，主表不加入性能明显更高的论文。随后讨论定性图来源，展示现有真实 GF 对比与三人机制图，用户明确要求开始写作。本轮采用五节、四表和一张真实多人图的组织，正文 v1 为 Discussing。
- 具体内容：§4.1 数据／指标、训练预算与测试集选模；§4.2 Sharingan、ViTGaze、GazeLLE B/L 与本文 B/L 的代表性比较；§4.3 同权重 K100/K50 的定位、GMACs 和 batch1/8 完整前向时间；§4.4 三个已完成条件的目标覆盖与最终指标；§4.5 同帧独立／共享 K50 的空间预算、定位及真实案例。
- 主表取舍：按 RGB＋真实头框、无需辅助模态预处理限定为代表性子集，不作完整方法排名或全面 SOTA 表述。Mi、TextGaze、OmniGF 保留相关工作引用，本轮不放量化行；PaGE 不进入该主表，素材及完整文献调查不改。表内仍完整保留各方法的 VAT AP；优势围绕定位及成本，不声称所有指标领先。这一讨论后的范围更新此前未确认的主表建议。
- 训练核对：根据 GF manifest 及 `stage_keep` 明确支持学习为 K25×3，解码训练为 K100→K75→K50，实际 B 5／L 4 轮；统一 K50 测试，GF B/L 选第 5/2 轮。VAT 继承对应 GF 模型，8 轮、首轮固定 Router，按 rate6 test L2 选第 1 轮后在全量逐帧集评价。B/L 的物理 batch16/4 与累积2/8分开写；精度为 seed0 单次 FP32。
- 结果表达：四组 MACs 降低25.7%–26.2%，batch8同卡同权重加速1.25–1.31×；batch1收益较小。人物完整条件提高 GF/VAT GT 点覆盖4.30/1.38个百分点，最终AUC/AP没有一致增益；三人共享空间槽位1536→512、定位接近独立执行，不将槽位数量换算成端到端倍速。
- 定性与范围收敛：主文引用 `final_inframe3_seed0/vat_multi_00_mechanism.png`，已有真实 support、Top-K 和共享路径输出保持原样，中文图注写入正文，选择规则和 checkpoint 来源放图表映射。GOO 与多人计时留原报告，不单列主文小节；单人GF/VAT对比图留备选。未生成或修改案例，也未重启实验。
- 引用与同步：新增 VAT 数据集原始论文 `chong2020detecting`，按 CVF 正式信息核对作者、CVPR2020及5396–5406页。整稿同步为四章，已确认三章原文保持不变；术语、图表来源和入口说明同步。11月27日拟开展的 VAT AP 专项尚无新训练成绩，正文继续已完成正式值。
- 文档检查：四表的6／8／3／6行及各数值按原始JSON和文献来源核对，覆盖率百分点、同权重距离变化与三人L2差值重新计算；全稿15个引用键解析、IEEEtran BibTeX处理、语义ID、四章拼接及已确认三章逐字一致检查通过。
- 下一步：讨论实验章的叙述、表格密度与多人图注；本章确认后再讨论结论，摘要仍待全文稳定后撰写。

### 2026-11-26 · W18-EXPERIMENTS-V2：扩充比较与澄清贡献证据

- 用户意见：删除具体选模／轮次／精度／seed的整段说明；参考素材表补入传统方法及2026年可比较方法；质疑§4.4、4.5能否体现贡献。进一步交流中，用户提出让两个消融项朝贡献预期调整，并表示未理解多人实验。
- 正文修改：指定段落从实验源与整稿删除，实际协议仍保存在原报告和来源映射。主表由6行扩为16行，补入Chong2018/2020、Fang2021、ESCNet、Jin2022、PDP、Tafasca2023七个传统基线，以及TextGaze-B/L、GazeHRNet；列明I／D／P／E／T，各行保留六项指标。Mi、OmniGF与PaGE的既有取舍本轮未变，未修改素材表。
- 比较结果：突出Router-B对TextGaze-B的六指标优势，以及Router-L对TextGaze-L／GazeHRNet的五个定位指标优势；AP完整列示。传统指标采用GazeLLE正式Table 3汇总口径，近期指标核对TextGaze及GazeHRNet正式主表。
- 消融讨论：完整配置与两个消融配置均继续使用原始实测值，未按预期趋势修改数字。full相对scene-only的GF Avg L2仅改善约0.000064，VAT L2改善约0.000562，AP没有一致收益；目前可支撑目标覆盖增加，不能据此声称最终精度明显提升。若补强最终性能证据，需要在统一设置下设计并实际运行新对照，本轮未启动实验。
- 多人解释：§4.5改为“固定总预算下的多人定位”，用同图三人逐人3×512=1536、共享一次512说明比较对象；表头明确按每帧后段输入合计，不计特殊token或层数。N3的L2为0.11243→0.11254，说明相对逐人K50的预算复用。此表不能单独证明优于既有共享编码方法或稳定多人加速，正文按预算与定位表述。
- 引用与同步：新增Chong2018、ESCNet、Jin2022、PDP、ChildPlay、GazeHRNet六条已核引用，全稿21条；同步整稿、术语、来源和入口说明，已确认三章正文保持原文。实验继续Discussing，下一步讨论现有覆盖分析是否保留主文及多人段落的表述。
- 文档检查：16行主表六个指标列与素材表对应行逐项一致，三张其他结果表数值及§4.4全文保持原始版本；两项近期方法比较结论按各指标方向校验通过。21个引用键与IEEEtran BibTeX处理、四章拼接、已确认章节及素材文件逐字保持检查通过。

### 2026-11-29 · W18-EXPERIMENTS-V3：补充无人物条件路由消融

- 任务依据：用户明确要求执行 `writing_prompts/04_CHINESE_ABLATION_UPDATE.md`，依据已回传补充结果直接更新实验、表格和整稿，展示修订正文。读取共享交接、当前正文／索引、W20审阅、旧三个completed行、新GF／VAT summary、support继承及机器可读差值。
- 正文结果：仅改§4.4，保留一段设置、四行表及两段分析。新增unconditional行与Head priority列，说明其Router仅使用场景打分、不保留头部优先项；旧scene-only、scene+geometry、full均保留该项。四者均保留固定escape和decoder真实头框提示，统一K50，原三个条件指标保持原值。
- 分析结果：完整条件相对unconditional的GF AUC增加0.000612、Avg／Min L2降低0.000922／0.000365、覆盖增加4.06个百分点；VAT AP与覆盖增加1.15／0.41个百分点，同时无人物条件配置AUC更高0.001904、L2更低0.001320。旧三个保留head priority配置的GF／VAT覆盖收益仍为4.30／1.38个百分点。正文按整体路由条件与优先项的共同作用解释新增对照，未将其归为单独头部外观收益。
- 训练来源：unconditional继承scene-only已学习3轮的support；head priority仅影响离散选择，support可微损失使用同一场景软分布。GF由support checkpoint中未稀疏适配的原decoder重新适配5轮，再迁移VAT8轮。新GF summary的support=0表示本次未重复训练，已有学习来自继承。正文仅简述继承及适配安排，完整路径、选模与精确差值放图表来源映射，沿用此前删去详细选模段落的篇幅取舍。
- 主模型对应：AP专项B/L新增8轮均采用原parent作为最终模型，权重及逐查询预测与原值相同；正式AP继续为0.883183／0.891592。主表、同权重K100/K50质量与效率、多人表及原GF→VAT训练设置保持原值。MLP专项LR1e-2配置及分析只保留工作备注，不进入正文配方。
- 配套与接力：同步四章整稿、术语、图表来源、README及本记录，保持21个引用键和全部图表语义ID。英文会话后续按 `TAB_CONDITION_ABLATION` 同步四行数据、Head priority列、caption和GF／VAT权衡分析，沿用未舍入JSON计算差值；本轮不修改英文LaTeX。新增消融属于Router条件移除，decoder头框提示仍保留。
- 文档检查：四行32个指标单元逐项核对原JSON，Head priority的×／✓／✓／✓及固定escape／decoder提示与继承记录一致；差值从未舍入值复算并与机器审阅一致。§4.1–4.3、§4.5、主表／效率表／多人表及已确认前三章逐字保持，四章拼接、21个引用键与6个语义ID检查通过，AP专项parent指标与原模型完全对应。
- 写作状态：实验v3为Discussing，等待用户讨论；已确认前三章及其他实验小节保持原文。本轮仅使用本地小报告，无新服务器任务、训练、推理、计时或图像修改。

## 摘要与结论讨论记录

### 2026-11-29 · CHINESE-ABSTRACT-CONCLUSION-V1：补齐完整中文初稿

- 用户要求：删除主表caption中“早期方法采用GazeLLE主表的汇总口径，近期方法采用各自论文报告值”的句子，然后直接完成结论和摘要。本轮按此授权同时完成两部分，仍待人工讨论，不将写作授权等同于Approved。
- 正文产出：建立 `sections/00_abstract.md`，沿用中文工作标题，写成单段摘要与5个关键词；建立 `sections/05_conclusion.md`，以单段总结人物查询驱动的深层计算分配、固定预算共享与完整网格解码。实验章仅删除指定caption句子，四张表及其余实验文字保持原值。
- 叙事重点：摘要从冻结训练与全token推理成本引出问题，说明共享中层人物条件、max聚合、一次Top-K、共享稀疏后段与激活回填；结果采用同权重定位接近、MACs降低25.7%–26.2%及RTX3090／FP16／每图单查询／batch8加速1.25–1.31×。不将结果换算为相对外部方法的加速，也不将DINOv3或多层融合另列为新贡献。
- 结论口径：概括计算节省与定位保持，说明人物条件提高覆盖率、最终定位和画内／画外判别影响随数据集与指标变化；多人结果表述为固定后段预算下接近逐人执行的定位质量，不扩大为稳定多人端到端加速或所有指标领先。
- 整稿与配套：拼接规则改为六个章节源按00至05直接连接，标题由00提供，只保留一次。同步术语中的关键词、摘要／结论证据映射及入口说明，参考文献和语义ID保持原样；数据来源仍留工作映射。
- 文档检查：六部分拼接、唯一标题、单段摘要／结论与5个关键词检查通过；摘要的MACs与batch8加速区间按原始JSON复算，全部结论对应现有表格。实验章仅删指定句子，四表及其他文字、前三章、参考文献和素材原文保持；全稿仍为21个引用键和6个语义ID。
- 写作状态与接力：摘要／关键词v1与结论v1为Discussing；实验v3加本轮表注修订仍为Discussing；前三章保持阶段Approved及原文。整稿首次补齐全部部分，等待用户讨论摘要、结论及整稿，再由英文会话翻译同步；本轮未改英文LaTeX、模型、图像或实验工件。

### 2026-11-30 · CHINESE-ABSTRACT-V2：摘要末尾压缩

- 用户意见：摘要末尾不列具体数字，简要说明达到的效果。
- 已完成：将末尾改为GazeFollow／VAT上的定位竞争力、较低计算开销、批量推理效率，以及目标覆盖和多人固定后段预算下的定位保持；删去数字、骨干规模、保留比例和测速配置。问题、方法、标题与关键词原文保留。
- 同步与检查：整稿、摘要证据映射及README同步，摘要仍为单段；第1–5章与关键词逐字保持，实验数据、21个引用键和6个语义ID未变。具体指标及测试配置继续保留在实验正文与来源记录。
- 状态与下一步：摘要v2保持Discussing，供用户继续讨论；本轮不改结论、英文稿、图像或实验工件。

## 本轮引用核对

正文使用 `[@citation_key]`，由 `references.bib` 管理。文献核对日期均为 2026-11-26。

| Citation key | 一手内容与书目信息核对 |
|---|---|
| recasens2015where | [NeurIPS 2015 正式页面及 BibTeX](https://proceedings.neurips.cc/paper/2015/hash/ec8956637a99787bd197eacd77acce5e-Abstract.html)：题名、4 位作者、卷 28、年份；官网 BibTeX 页码为空，未补造页码 |
| chong2018connecting | [ECVA正式页面](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Eunji_Chong_Connecting_Gaze_Scene_ECCV_2018_paper.php)：6位作者，ECCV2018，383–398；比较值采用GazeLLE正式Table 3的统一汇总 |
| bao2022escnet | [CVF正式页面／BibTeX](https://openaccess.thecvf.com/content/CVPR2022/html/Bao_ESCNet_Gaze_Target_Detection_With_the_Understanding_of_3D_Scenes_CVPR_2022_paper.html)：Bao、Liu、Yu，CVPR2022，14126–14135；网页直读403时核对官方搜索索引 |
| jin2022depth | [出版方页面](https://www.sciencedirect.com/science/article/pii/S0952197622001464)：题名、EAAI113、104924及DOI；7位作者与GazeLLE正式参考文献[31]一致；数值明确采用GazeLLE Table 3口径 |
| miao2023patch | [CVF正式WACV条目／BibTeX](https://openaccess.thecvf.com/WACV2023)：Miao、Hoai、Samaras，WACV2023，880–889；[作者所属学校成果条目](https://researchconnect.stonybrook.edu/en/publications/patch-level-gaze-distribution-prediction-for-gaze-following/)同步核对 |
| tafasca2023childplay | [CVF正式页面／BibTeX](https://openaccess.thecvf.com/content/ICCV2023/html/Tafasca_ChildPlay_A_New_Benchmark_for_Understanding_Childrens_Gaze_Behaviour_ICCV_2023_paper.html)：3位作者，ICCV2023，20935–20946；主表为该文模型在GF/VAT上的报告，不是ChildPlay测试指标 |
| nan2026gazehrnet | [Sensors正式全文及Table 1](https://www.mdpi.com/1424-8220/26/15/4799)：6位作者，2026，26(15)，4799，DOI；RGB-only输入，GF/VAT完整指标与素材表一致 |
| chong2020detecting | [CVF 正式页面](https://openaccess.thecvf.com/content_CVPR_2020/html/Chong_Detecting_Attended_Visual_Targets_in_Video_CVPR_2020_paper.html)：VAT 数据集与画内／画外任务，Chong、Wang、Ruiz、Rehg 4 位作者，CVPR 2020、5396–5406；本轮网页直读403时核对官方搜索索引全文 |
| fujita2025group | 本地完整作者 PDF 的会议协作动机及 Attention Target Detection 小节；[出版方提交的 Crossref 元数据](https://api.crossref.org/works/10.1109/CSCWD64889.2025.11033359) 核对 5 位作者、CSCWD 2025、1362–1367、DOI；HAL 页面访问受限时使用已归档原文 |
| fang2021dual | [CVF 正式页面及 BibTeX](https://openaccess.thecvf.com/content/CVPR2021/html/Fang_Dual_Attention_Guided_Gaze_Target_Detection_in_the_Wild_CVPR_2021_paper.html)：深度信息约束双重注意力；7 位作者、CVPR 2021、11390–11399 |
| gupta2022modular | [CVF 正式页面及 BibTeX](https://openaccess.thecvf.com/content/CVPR2022W/GAZE/html/Gupta_A_Modular_Multimodal_Architecture_for_Gaze_Target_Prediction_Application_to_CVPRW_2022_paper.html)：明确引入 depth 和 pose 的模块化多模态架构；3 位作者、CVPR Workshops 2022、5041–5050 |
| ryan2025gaze | [CVF 正式页面及作者／页码／BibTeX](https://openaccess.thecvf.com/content/CVPR2025/html/Ryan_Gaze-LLE_Gaze_Target_Estimation_via_Large-Scale_Learned_Encoders_CVPR_2025_paper.html)，CVPR 2025、28874–28884；[作者公开原文](https://arxiv.org/abs/2412.09586) 及本地正式 PDF 支持冻结编码器与逐人提示的描述 |
| mi2026objectaware | [作者 arXiv v1 原文 §3.2–3.4、§4.1](https://arxiv.org/html/2606.29334v1)：对象掩码、方向／FOV、多层 DINOv3；[元数据](https://arxiv.org/abs/2606.29334) 标注 Accepted by ECCV 2026。本轮按已核对 arXiv v1 建条目，保留作者接受声明；不填写未核到的正式卷页／DOI |
| rao2021dynamicvit | [NeurIPS 2021 正式页面](https://proceedings.neurips.cc/paper_files/paper/2021/hash/747d3443e319a22747fbb873e8b2f9f2-Abstract.html) 及其 BibTeX：6 位作者、卷 34、13937–13949 |
| rao2023spatial | [作者公开原文](https://arxiv.org/abs/2207.01580v2) 说明非对称计算与完整网格；[IEEE 正式信息](https://ieeexplore.ieee.org/abstract/document/10091227) 及出版方 Crossref 元数据核对 TPAMI 45(9)、10883–10897、2023、DOI |
| simeoni2025dinov3 | [原始技术报告元数据](https://arxiv.org/abs/2508.10104v1)：题名、26 位作者及 2025 年；按技术报告引用 |
| tafasca2024sharingan | [CVF 正式页面／BibTeX](https://openaccess.thecvf.com/content/CVPR2024/html/Tafasca_Sharingan_A_Transformer_Architecture_for_Multi-Person_Gaze_Following_CVPR_2024_paper.html)：受控人物 token 与图像 token 联合处理，3 位作者、CVPR 2024、2008–2017 |
| song2024vitgaze | [出版方全文与元数据](https://doi.org/10.1007/s44267-024-00064-9) §3.2–3.3：多层／多头自注意力交互表示和空间引导；6 位作者、Visual Intelligence 2、文章 31、2024、DOI |
| she2026textgaze | [IJCAI 正式论文条目／BibTeX](https://www.ijcai.org/proceedings/2026/177)：冻结视觉编码器、视觉语言模型生成文本线索及融合；7 位作者、IJCAI 2026、1586–1594、DOI 10.24963/ijcai.2026/177 |
| miao2026omnigf | [作者公开 v2 全文](https://arxiv.org/html/2605.26399v2) 摘要／§3：结构化语言与连续空间解码分支，定位／语义／社交推理；[arXiv 记录](https://arxiv.org/abs/2605.26399v2) 核对 5 位作者及 NeurIPS 2026 Spotlight 声明，引用固定 v2 |
| zhang2025sparsevlm | [PMLR 正式会议条目及 BibTeX](https://proceedings.mlr.press/v267/zhang25s.html)：文本相关性引导视觉 token 的逐层稀疏化；11 位作者、ICML 2025、PMLR 267、74840–74857 |

后续实验章节按实际引用继续补充条目。引言及相关工作均按各方法的输入与执行方式陈述，不把文献精度差异转为未实测的速度结论。

## Git 版本与接力

- 开工基线：分支 `codex/coverage-aware-router`，HEAD `e9070baf591598e236537a1bf72aba2e70970132`。
- 稿件标记：W14-INTRO-V1；对应正文及配套索引 commit：`9c8d26674497b532b234bacb2dcc28cd96b44f22`（`docs(cscwd): draft Chinese introduction and writing scaffold`）。当前状态 Discussing，提交本身不表示人工批准。
- 历史修订标记：W14-INTRO-V2；对应正文及同步文档 commit：`df6747763fa012d1235b6765d25fb7a902014f79`（`docs(cscwd): revise introduction motivation and contributions`）。
- 引言稳定版本：W14-INTRO-V3；对应正文及引用 commit：`9e89933f8fffa494b3d21da74f5ccbfe5a13ba63`（`docs(cscwd): cite depth and pose cues and add empirical contribution`）；已获阶段确认。
- 相关工作稳定版本：W16-RELATED-V1；正文和同步文档 commit：`8e92cc63543d19acc3b0d6cb56c1542f64f9e1dc`（`docs(cscwd): draft related work on gaze estimation and sparse computation`）；已获阶段确认。
- 当前方法方案：W17-METHOD-PLAN-V2，对齐用户指定 v07；方案、图文映射及术语 commit：`00222ead5d0d336b3848820f829781bac1035e7a`（`docs(cscwd): align method outline with framework figure v07`）。
- 方法稳定版本：W17-METHOD-V1，已获阶段确认；正文及同步文档 commit：`efe992ff43f999650bced0d95e9b183bb3eff77c`（`docs(cscwd): draft method chapter aligned with framework v07`）。
- 实验初稿：W18-EXPERIMENTS-V1，正文及同步文档 commit：`806fe12f6a0142dcea19b99d8263104ad25e6d52`（`docs(cscwd): draft experiments on routing quality and compute budget`）。
- 实验第二版：W18-EXPERIMENTS-V2，16行主表、选模段落删除、多人预算说明澄清；正文及同步文档 commit：`9add9098b3fe9def2ff3647bb815e3079d82a49d`（`docs(cscwd): expand baselines and clarify multi-query budget evidence`）。
- 当前实验正文：W18-EXPERIMENTS-V3，补充无人物条件路由与头部优先项列、GF／VAT权衡及继承说明，Discussing；正文及同步文档 commit：`07cf1b3d28216fed160301266a3c0fc456722d98`（`docs(cscwd): update Chinese ablation with unconditional routing results`）。
- 完整初稿基版：CHINESE-ABSTRACT-CONCLUSION-V1，新增摘要／关键词与结论、实验表注删句，整稿六部分已齐；正文及同步文档 commit：`cde019f0c68cb3ec81e50ade247a94c377c5b527`（`docs(cscwd): complete Chinese abstract and conclusion`）。实验数据和前三章原文沿用上述版本。
- 当前摘要：CHINESE-ABSTRACT-V2，末尾改为定性效果概述，Discussing；正文及同步文档 commit：`62e342c0950eb95f805db360b772ea65dfac1885`（`docs(cscwd): simplify abstract result summary`）。
- 本轮保留开工时已有目录迁移和其他文件修改；共享进展只追加本轮内容。`CORE_DRAFT_ZH.md` 与旧 `gazelle/` 源码均保持开工状态。

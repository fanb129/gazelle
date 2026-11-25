# 中文稿状态与人工确认记录

更新：2026-11-26。已完成第一版完整引言、整稿阅读版和写作配套索引。当前按章讨论引言，其余章节尚未撰写。

| 部分 | 状态 | 章节文件 | 人工确认记录 |
|---|---|---|---|
| 标题、摘要、关键词 | Draft（标题候选；摘要未写） | 标题见下方工作区；`sections/00_abstract.md` 后续建立 | 尚未收到人工确认 |
| 引言 | Discussing | `sections/01_introduction.md` | 2026-11-26 第一版，供逐段讨论 |
| 相关工作 | Not started | `sections/02_related_work.md` | — |
| 方法 | Not started | `sections/03_method.md` | — |
| 实验 | Not started | `sections/04_experiments.md` | — |
| 结论 | Not started | `sections/05_conclusion.md` | — |
| 整稿 | Draft（目前含引言） | `manuscript_zh.md` | 按现有章节源拼接；全文尚未确认 |

只有用户明确确认才更新为Approved；Git提交与素材稿存在均不代表人工确认。中文会话在下方记录提纲、贡献句讨论及每次修改，最终整稿确认时记录对应版本供英文接力。

## 工作区：暂定标题、目录与贡献

### 暂定标题

**面向高效注视目标估计的人物条件化空间路由**

对应英文工作标题：**Gaze-Conditioned Spatial Routing for Efficient Gaze Target Estimation**。

方法工作名沿用 gaze-conditioned spatial routing，表格行名暂用 Router-B / Router-L。中文标题中的“人物条件化”直接对应人物查询、头部外观及相对空间线索。候选关键词：注视目标估计、条件化计算、空间 token 路由、冻结视觉基础模型、多人查询。摘要在方法和实验章节稳定后撰写。

### 正式章节目录

| 章节 | 正文组织 | 六页英文稿的体量安排 |
|---|---|---|
| 标题、摘要、关键词 | 问题、方法、主要结果 | 约 0.35 页；摘要在全文稳定后写成一段 |
| 1 引言 | 应用需求 → 冻结模型的稠密推理成本 → 人物查询指导计算 → 方法与实测 → 贡献 | 约 0.85 页 |
| 2 相关工作 | 注视目标估计与冻结基础模型；动态 token／空间计算分配 | 约 0.40 页 |
| 3 人物条件化空间路由 | 任务和符号；中层 support；多人 max-union 与固定预算；稀疏后段与回填／解码；训练监督 | 约 1.35 页，包含方法总图 |
| 4 实验 | 数据与训练／选模；主结果；同权重质量与效率；条件消融；真实多人；GOO 零样本与定性分析 | 约 2.25 页，合并相近表格 |
| 5 结论 | 条件化计算分配及实测权衡 | 约 0.15 页 |
| 参考文献 | 已核对的一手论文 | 约 0.65 页；以上组织目标合计 6 页 |

### 贡献表述 v1

1. 提出注视目标估计中的人物条件化计算分配方法，联合共享中层场景特征、头部外观与相对空间线索预测注视支持分布，在编码器中途决定继续接受深层处理的空间位置。
2. 设计固定预算下的多人共享稀疏执行流程，通过逐位置最大值聚合与一次 Top-K 协调多个人物查询，并结合路由层激活回填，为逐人解码保留完整网格。
3. 在 GazeFollow、VideoAttentionTarget 和 GOO-Real 上评估定位、覆盖率与泛化，并以同权重 K100/K50 对照和完整前向计时，量化该计算分配方法在不同 batch 设置下的精度与成本权衡。

前两条承担方法贡献，第三条概括实证。DINOv3、多层 raw concat 和同图共享场景编码作为沿用配置说明；旧稿的 HCSG／GGSF、SASA 属于编码后门控与层级融合，本稿将新增主张落在编码器中途选择实际执行的空间 token。

## 引言讨论记录

### 2026-11-26 · W14-INTRO-V1

- 完成内容：先读共享交接及所列六类基础材料、当前目录，再读取 MM 正文第 1–5 页的贡献／方法、rebuttal 全页、ICASSP 第 1–3 页的贡献／方法，目视核对 MM 方法图页和 ICASSP 方法图页。参考 CSCWD 阅读目录及会议论文的协作动机与六页组织。就近查看 Router／backbone 实现、同权重精度与效率 JSON、条件消融、多人和 GOO 汇总。
- 正文结果：引言形成“应用 → 训练参数效率与推理成本 → 查询相关计算 → 方法 → 实测 → 三条贡献”的完整叙述。方法概述包含人物 support、多人 max-union、固定预算、共享稀疏后段与路由层回填。数字明确对应同权重 K100/K50、RTX 3090、FP16、单查询和 batch 设置。
- 文档检查：7 个引用键与 BibTeX 一一对应，25 个显式来源路径存在，整稿与章节源逐字同步；IEEEtran.bst 的 BibTeX 处理通过。
- 配套结果：建立 `TERMINOLOGY.md`、`TABLE_FIGURE_MAP.md`、7 条已核对引用及 `manuscript_zh.md`。方法图文字需求以 FIG_ROUTING_OVERVIEW 交接；尚无 AI 草图或人工重绘终图。素材表 2、3 的合并方案写入图表映射供实验章讨论。
- 本轮具体讨论措辞：标题采用“人物条件化空间路由”；support 暂译“注视支持分布”，与最终热图区分；贡献采用“两条方法＋一条实证”的三条结构。引言以同权重质量与批量效率为结果重点，多人及 GOO 在本章只作范围概述。
- 人工确认：尚未收到本章修改或确认，保持 Discussing。摘要及第 2–5 章未展开。
- 下一步：根据用户对引言的具体意见直接修改章节源，同步整稿、术语和状态；人工确认后再推进相关工作。

## 本轮引用核对

正文使用 `[@citation_key]`，由 `references.bib` 管理。文献核对日期均为 2026-11-26。

| Citation key | 一手内容与书目信息核对 |
|---|---|
| recasens2015where | [NeurIPS 2015 正式页面及 BibTeX](https://proceedings.neurips.cc/paper/2015/hash/ec8956637a99787bd197eacd77acce5e-Abstract.html)：题名、4 位作者、卷 28、年份；官网 BibTeX 页码为空，未补造页码 |
| fujita2025group | 本地完整作者 PDF 的会议协作动机及 Attention Target Detection 小节；[出版方提交的 Crossref 元数据](https://api.crossref.org/works/10.1109/CSCWD64889.2025.11033359) 核对 5 位作者、CSCWD 2025、1362–1367、DOI；HAL 页面访问受限时使用已归档原文 |
| ryan2025gaze | [CVF 正式页面及作者／页码／BibTeX](https://openaccess.thecvf.com/content/CVPR2025/html/Ryan_Gaze-LLE_Gaze_Target_Estimation_via_Large-Scale_Learned_Encoders_CVPR_2025_paper.html)，CVPR 2025、28874–28884；[作者公开原文](https://arxiv.org/abs/2412.09586) 及本地正式 PDF 支持冻结编码器与逐人提示的描述 |
| mi2026objectaware | [作者 arXiv v1 原文 §3.2–3.4、§4.1](https://arxiv.org/html/2606.29334v1)：对象掩码、方向／FOV、多层 DINOv3；[元数据](https://arxiv.org/abs/2606.29334) 标注 Accepted by ECCV 2026。本轮按已核对 arXiv v1 建条目，保留作者接受声明；不填写未核到的正式卷页／DOI |
| rao2021dynamicvit | [NeurIPS 2021 正式页面](https://proceedings.neurips.cc/paper_files/paper/2021/hash/747d3443e319a22747fbb873e8b2f9f2-Abstract.html) 及其 BibTeX：6 位作者、卷 34、13937–13949 |
| rao2023spatial | [作者公开原文](https://arxiv.org/abs/2207.01580v2) 说明非对称计算与完整网格；[IEEE 正式信息](https://ieeexplore.ieee.org/abstract/document/10091227) 及出版方 Crossref 元数据核对 TPAMI 45(9)、10883–10897、2023、DOI |
| simeoni2025dinov3 | [原始技术报告元数据](https://arxiv.org/abs/2508.10104v1)：题名、26 位作者及 2025 年；按技术报告引用 |

其余近期方法在相关工作与实验章节撰写时逐条加入。中文引言没有把文献精度差异转为未实测的速度结论。

## Git 版本与接力

- 开工基线：分支 `codex/coverage-aware-router`，HEAD `e9070baf591598e236537a1bf72aba2e70970132`。
- 稿件标记：W14-INTRO-V1；对应正文及配套索引 commit：`9c8d26674497b532b234bacb2dcc28cd96b44f22`（`docs(cscwd): draft Chinese introduction and writing scaffold`）。当前状态 Discussing，提交本身不表示人工批准。
- 本轮保留开工时已有目录迁移和其他文件修改；共享进展只追加本轮内容。`CORE_DRAFT_ZH.md` 与旧 `gazelle/` 源码均保持开工状态。

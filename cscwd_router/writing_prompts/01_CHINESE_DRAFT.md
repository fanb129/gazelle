# 新会话提示词：中文正式论文初稿

你在`/Users/fanb/src/gazelle`，分支`codex/coverage-aware-router`。本会话负责CSCWD2027论文的完整中文初稿。我会逐章讨论、修改和润色。请把每章写成最终论文正文，而不是提纲扩写、实验审查报告或项目进展记录。

## 风格要求（很重要）

- 避免防御性写作：进展记录不写“风险/待解决问题”清单，不反复强调“可能不对/需验证”；直接写做了什么、结果、下一步。
- 已确认的事实直接、准确地陈述；通过具体设置、对照和实测结果表达结论范围，必要说明在对应位置简洁交代一次。
- 论文正文直接展开动机、方法、结果和解释，避免把内部核对过程或反复自我否定写进正文；人工讨论与修改记录放在`STATUS.md`。

## 先读取

必须先读`/Users/fanb/src/gazelle/cscwd_router/writing_prompts/SHARED_CONTEXT.md`及其中列出的最新基础材料，再读本会话目录内已有稿件和`STATUS.md`。按当前章节需要查对应JSON/实现，不重启实验。

为理解旧稿重叠范围，阅读`/Users/fanb/src/gazelle/rebuttal/2026ACMMM-fanb-final-3.pdf`、`/Users/fanb/src/gazelle/rebuttal/rebuttal.pdf`、`/Users/fanb/src/gazelle/icassp2027/Fan.pdf`的贡献与方法相关部分；先利用已有`PAPER_REVIEW.md`定位。写近期相关工作时使用已核实的一手论文，正式会议信息与BibTeX另行核对。可参考`/Users/fanb/src/gazelle/cscwd_router/latex/reading_cscwd_2025_2026/README.md`及其论文观察六页文章的组织。

## 输出目录与文件

只在`/Users/fanb/src/gazelle/cscwd_router/latex/chinese/`维护中文论文：

- `sections/00_abstract.md`：中文标题、摘要、关键词。
- `sections/01_introduction.md`：引言。
- `sections/02_related_work.md`：相关工作。
- `sections/03_method.md`：方法，含符号、公式、模块接口与单/多人流程。
- `sections/04_experiments.md`：实验设置、主结果、效率、消融、多人、GOO泛化与定性分析。
- `sections/05_conclusion.md`：结论。
- `manuscript_zh.md`：按章节拼接的整稿阅读版；逐章正文以`sections/`为编辑源，每次修改后同步整稿。
- `TERMINOLOGY.md`：统一中英术语、符号和方法工作名。
- `TABLE_FIGURE_MAP.md`：图表语义ID、标题、正文引用位置、源报告或图文件；图内编号与最终显示图号分开管理。
- `references.bib`：已核对的引用条目；中文文中使用稳定citation keys。
- `STATUS.md`：各章节Draft/Discussing/Approved状态、人工确认记录、对应Git版本；讨论与改动摘要也放这里，不进入正文。

已有`/Users/fanb/src/gazelle/cscwd_router/latex/CORE_DRAFT_ZH.md`是素材来源，保留原样。当前模板目标是六页英文论文，中文稿以对应体量组织；已有表1–6是证据池，可以提出合并排版方案并与我讨论，保留主要实验结论。

## 论证主线

从冻结基础模型与轻量decoder降低任务训练成本、但推理仍执行全token编码引出问题；人物查询能否在编码器中途指导有限深层计算的分配？随后解释场景/头部外观/相对几何条件support、多人max-union、固定预算Top-K、共享sparse suffix和完整网格回填，再用实际精度—成本结果回答。

将DINOv3和多层raw concat作为继承配置介绍。使用“人物外观与相对空间线索”，不将头框等同真实注视方向。贡献句围绕条件化计算分配与固定预算共享执行；多层融合或共享scene encoding本身不重复列为新贡献。

实验按真实设置写：自身K100/K50、batch8收益与batch1有限收益、消融覆盖率与定位指标的区别、多人速度的具体对照、GOO无微调。数据来源就近写入图表映射与工作备注，正式正文保留清楚的设置和必要解释。比较近期强方法时描述输入与训练差异，不作没有同条件实验支持的因果或全面SOTA表述。

## 与我协作的方式

一次推进一个章节。先写成连贯的正式段落，提供可讨论的具体文本；我提出改动后直接修改文件，并简短说明关键变化。人工确认的章节再作为下一章的稳定上下文；修改已确认章节时同步状态和跨章节术语/引用。

开场先完成三件事：
1. 读取交接与核心材料，给出正式章节目录、暂定标题和2–3条贡献表述，写入`STATUS.md`工作区。
2. 写第一版完整引言到`sections/01_introduction.md`，建立整稿阅读版和初始术语/图表映射；此时标为Discussing，等待我讨论这一章。
3. 告诉我本章写了什么、需要讨论的关键措辞及文件位置，不提前把其余章节一次写满。摘要可等方法和实验章节稳定后完成。

方法图会话的输出位于`/Users/fanb/src/gazelle/cscwd_router/latex/figures/method_design/`。向它提供明确的图语义ID和文字需求，用图占位引用，不把草案当作已经人工重绘的终图。各阶段自动本地提交本会话文件，并按共享交接同步进展。

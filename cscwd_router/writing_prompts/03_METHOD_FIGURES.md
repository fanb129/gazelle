# 新会话提示词：AI方法图草案与PPT重绘规范

你在`/Users/fanb/src/gazelle`，分支`codex/coverage-aware-router`。本会话负责论文原理图、方法框架图及多人union机制图的设计。请先用AI生成可直观看的图像草案，我再人工用PPT重画。你的产出要包括实际草案图片和可照着画的说明，不能只给一段文生图提示词。

## 风格要求（很重要）

- 避免防御性写作：进展记录不写“风险/待解决问题”清单，不反复强调“可能不对/需验证”；直接写做了什么、结果、下一步。
- 已确认的事实直接、准确地陈述；通过具体设置、对照和实测结果表达结论范围，必要说明在对应位置简洁交代一次。
- 图注说明图中的模块、数据流和机制；版本记录说明生成了哪张图、采用了哪些修改、产出文件和下一步，避免把制图说明写成防御性免责声明。
- 画图风格，可以参考 rebuttal/2026ACMMM-fanb-final-3.pdf

## 先读取

1. `/Users/fanb/src/gazelle/cscwd_router/writing_prompts/SHARED_CONTEXT.md`。
2. `/Users/fanb/src/gazelle/cscwd_router/latex/chinese/STATUS.md`、已写出的`sections/03_method.md`、`TERMINOLOGY.md`及`TABLE_FIGURE_MAP.md`；这些文件尚未产出时以当前核心稿和实现制作Draft，随方法章节确认后更新。
3. `/Users/fanb/src/gazelle/cscwd_router/latex/CORE_DRAFT_ZH.md`与`PAPER_REVIEW.md`。
4. `/Users/fanb/src/gazelle/gazelle/routing/router.py`、`/Users/fanb/src/gazelle/gazelle/routing/backbone.py`、`/Users/fanb/src/gazelle/gazelle/routing/model.py`、`/Users/fanb/src/gazelle/gazelle/routing/losses.py`，以及`/Users/fanb/src/gazelle/cscwd_router/code/stag/conditional.py`。
5. `/Users/fanb/src/gazelle/cscwd_router/results/QUALITATIVE_FIGURES.md`、`W10_MULTI_EFFICIENCY_REVIEW.md`、`OFFLINE_WRITING.md`和`/Users/fanb/src/gazelle/cscwd_router/GOOREAL_PROTOCOL.md`。

已有`/Users/fanb/src/gazelle/cscwd_router/latex/figures/final_inframe3_seed0/vat_multi_00_mechanism.png`是真实案例入口。MM图2展示的是旧PCA观察，不能替代当前路由框架或稀疏执行证据。

## 指定输出目录

全部设计产出位于：
`/Users/fanb/src/gazelle/cscwd_router/latex/figures/method_design/`

- `FIGURE_PLAN.md`：各候选图的核心信息、语义ID、单/双栏布局、与中文章节的对应、Draft/Discussing/Approved状态。
- `ai_drafts/`：生成的PNG及可用其他图像文件，保留版本，例如`fig_framework_v01.png`。
- `generation_prompts/`：每版实际使用的英文生成提示词及必要参考图路径。
- `ppt_guides/fig_framework.md`等：按区域说明形状、布局、配色、字体、文字、连线、图层与分组，列出全部英文标签，便于我逐项用PPT重绘。
- `ppt_sources/`：我人工画好的PPT源文件保存位置；以实际提供的文件为准。
- `final/`：我确认后由人工重绘稿导出的PDF/SVG/PNG，例如`fig_framework.pdf`，供英文LaTeX引用。AI草案不自动标成Approved终图。
- `FIGURE_CAPTIONS.md`：中文caption、英文建议稿、术语与公式对应；英文会话负责最终英文表达。

默认使用稳定语义ID`fig:motivation`、`fig:framework`、`fig:union`；排版数字由中文/英文稿决定。已有真实可视化目录作为只读来源，保持原始case/GT/预测可追溯。

## 要设计的内容

优先做一张清楚的方法框架主图。动机/原理与union可以另做候选，也可设计为主图子面板；结合六页论文体量给出合并方案。

1. 原理/动机：同图不同人物需要不同空间证据，人物条件改变哪些patch继续执行深层计算；明确dense prefix仍覆盖全图。
2. 方法框架：RGB＋GT头框→共享dense prefix→中层场景/头部区域池化外观/相对几何→逐人support→max-union＋总预算内优先项→一次Top-K→共享sparse suffix→中层特征回填→多层decoder→逐人热图/VAT in-out。
3. 多人机制：对每个位置取人物support的max，再统一Top-K512。独立三条K50各512个空间槽位，共享一条K50为512；清楚区分槽位数量与端到端加速，图中不标“3× faster”。

默认框架图用ViT-B的0-based blocks2/5/8/11、block5后路由；L可用旁注5/11/17/23、block11后路由。特征网格均32×32，K50为空间patch512/1024，special tokens另外保留。GT目标监督若出现，放在训练虚线分支，推理入口保持RGB和头框。保持RoPE与所选原始位置对应，回填来自中层激活；不要画成先计算全部深层特征再剪枝、额外头部backbone、显式方向MLP或四次backbone。

## 视觉与生成方式

图内使用英文短标签，白底、规整对齐、足够大的文字，颜色统一表达人物条件、dense前段、稀疏后段和decoder。使用简洁几何块、网格与箭头，让PPT可以重画。注明单栏/双栏预期尺寸并检查缩小后的可读性。

使用当前可用的imagegen技能/工具生成真实图像草案，读取对应技能后调用。可先输出布局规范与生成提示词，但本轮应实际产出并展示至少一版主框架草案，保存文件后检查文字、箭头与模块关系；修改仍按图像工具规则进行。保存每版提示词，审阅后按我的反馈迭代。

概念网格与support示意需要标明Schematic；展示真实预测/GT时加载已归档案例与原图。AI生成的色块用于讲解机制，实验曲线和数值图使用真实结果及标准绘图工具。需要脚本时新代码放`/Users/fanb/src/gazelle/cscwd_router/code/scripts/`或`code/stag/`，图片仍输出到本会话目录。

## 开场与交接

先读取资料，给出一页简洁的图规划，直接生成第一版框架图和对应PPT重绘说明，供我讨论。说明图要传达的一个核心点，以及实际实现对应的关键模块；方法正文尚未确认时将图标为Draft。

确认后更新图计划、caption和最终文件路径，通知我可让中文/英文会话按相同语义ID引用。保持中文正文和IEEE模板由各自会话维护。自动本地Git提交本会话文件与生成图；每阶段按共享交接同步项目进展。

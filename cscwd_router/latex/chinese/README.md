# 中文正式稿工作目录

本目录由中文写作会话维护。完整任务见`/Users/fanb/src/gazelle/cscwd_router/writing_prompts/01_CHINESE_DRAFT.md`。

`sections/`为章节编辑源，`manuscript_zh.md`为拼接阅读稿。引言v3、相关工作v1与方法v1沿用2026-11-26阶段确认版本；2026-11-29实验v3按补充消融更新§4.4，增加无人物条件路由与头部优先项列，完整保留GF／VAT指标及权衡分析，当前为Discussing。主表、同权重质量与效率、多人表继续对应原模型。其余章节按人工讨论逐章推进。英文会话以`STATUS.md`中明确人工确认的整稿版本为依据。

- 当前正文：`sections/01_introduction.md`至`sections/04_experiments.md`；阅读整稿：`manuscript_zh.md`。
- 标题、目录、贡献表述与人工讨论：`STATUS.md`。
- 中英术语与符号：`TERMINOLOGY.md`；图表语义ID、方法图文字交接与数字来源：`TABLE_FIGURE_MAP.md`。
- 引用条目：`references.bib`，正文采用稳定的`[@citation_key]`。
- 实验审阅：[2026-11-26 审阅记录](REVIEW_20261126.md)，说明 AP 适配方向、消融原始精度与逐查询差异；原始分析见 `../../results/chinese_experiment_review_20261126.json`。
- 补充消融：[W20结果审阅](../../results/W20_OVERNIGHT_REVIEW.md)；本轮任务为`../../writing_prompts/04_CHINESE_ABLATION_UPDATE.md`。新增行的两份summary、support继承及精确差值入口见`TABLE_FIGURE_MAP.md`；英文会话后续按`TAB_CONDITION_ABLATION`同步四行表与caption，详细选模仍留工作备注。

英文输出在`/Users/fanb/src/gazelle/cscwd_router/latex/ieee_template/IEEEtran/`，方法图在`/Users/fanb/src/gazelle/cscwd_router/latex/figures/method_design/`。

# 方法图设计与人工重绘

完整提示词：`/Users/fanb/src/gazelle/cscwd_router/writing_prompts/03_METHOD_FIGURES.md`。

本会话负责AI原理图/框架图/union机制图草案与PPT重绘说明。`ai_drafts/`保存生成图，`generation_prompts/`保存实际提示词，`ppt_guides/`保存重绘说明，`ppt_sources/`供用户保存人工PPT，`final/`保存确认后导出图。2026-11-26 已完成首轮主框架 AI 草案与连线迭代，状态 Draft。

入口：[一页规划](FIGURE_PLAN.md)、[主图 PPT 重绘规范](ppt_guides/fig_framework.md)、[中英图注](FIGURE_CAPTIONS.md)、[生成与审阅记录](GENERATION_LOG.md)。首选六页方案为一张双栏方法图，合并 Router／union／回填细节；真实案例另并入定性图。

2026-11-26 已按 [v03 修改意见](REVIEW_V03.md) 修订，当前草案为 [v07 PNG](ai_drafts/fig_framework_v07.png)。[审核落实对照](REVIEW_RESPONSE.md) 逐项对应三路条件、三个 support 输出、统一回填、整数预算、优先项来源与逐人计算起点。保留 v01–v06，状态 Draft。

2026-11-27 引言图一按用户反馈改为 Router 主导的 MM 式上下流程：[v02 PNG](ai_drafts/fig_motivation_v02.png)／[可编辑 SVG](ai_drafts/fig_motivation_v02.svg)，配套 [PPT 指南](ppt_guides/fig_motivation.md) 与 [真实素材重排记录](generation_prompts/fig_motivation_v02_recipe.md)。真实 RGB、头部裁剪、support 和实际 mask 直接取自归档 case；v01 保留为历史布局。稳定 ID 为 `fig:motivation`，当前 Draft。

中文稿位于`/Users/fanb/src/gazelle/cscwd_router/latex/chinese/`，英文稿位于`/Users/fanb/src/gazelle/cscwd_router/latex/ieee_template/IEEEtran/`。保持语义ID和术语一致。已有真实实验图继续使用原`final_seed0/`、`final_inframe3_seed0/`目录，不覆盖其GT或预测。

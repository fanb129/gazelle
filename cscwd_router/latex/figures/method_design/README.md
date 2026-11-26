# 方法图设计与人工重绘

完整提示词：`/Users/fanb/src/gazelle/cscwd_router/writing_prompts/03_METHOD_FIGURES.md`。

本会话负责AI原理图/框架图/union机制图草案与PPT重绘说明。`ai_drafts/`保存生成图，`generation_prompts/`保存实际提示词，`ppt_guides/`保存重绘说明，`ppt_sources/`供用户保存人工PPT，`final/`保存确认后导出图。2026-11-26 已完成首轮主框架 AI 草案与连线迭代，状态 Draft。

入口：[一页规划](FIGURE_PLAN.md)、[主图 PPT 重绘规范](ppt_guides/fig_framework.md)、[中英图注](FIGURE_CAPTIONS.md)、[生成与审阅记录](GENERATION_LOG.md)。首选六页方案为一张双栏方法图，合并 Router／union／回填细节；真实案例另并入定性图。

2026-11-26 最新审阅：[v03 修改意见](REVIEW_V03.md)。下一版先补齐头部外观与 support 输出连线，统一回填网格及符号，再突出总览中的人物条件 Router。

中文稿位于`/Users/fanb/src/gazelle/cscwd_router/latex/chinese/`，英文稿位于`/Users/fanb/src/gazelle/cscwd_router/latex/ieee_template/IEEEtran/`。保持语义ID和术语一致。已有真实实验图继续使用原`final_seed0/`、`final_inframe3_seed0/`目录，不覆盖其GT或预测。

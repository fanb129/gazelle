# 三个论文写作会话的入口

2026-11-25。提示词已准备；本次仅建立分工、目录与交接文件，不生成论文正文或方法图。

| 会话 | 完整提示词 | 主要输出目录 |
|---|---|---|
| 中文正式初稿 | [01_CHINESE_DRAFT.md](01_CHINESE_DRAFT.md) | `/Users/fanb/src/gazelle/cscwd_router/latex/chinese/` |
| 英文翻译与LaTeX | [02_ENGLISH_LATEX.md](02_ENGLISH_LATEX.md) | `/Users/fanb/src/gazelle/cscwd_router/latex/ieee_template/IEEEtran/` |
| AI方法图草案与PPT重绘规范 | [03_METHOD_FIGURES.md](03_METHOD_FIGURES.md) | `/Users/fanb/src/gazelle/cscwd_router/latex/figures/method_design/` |

新会话可以直接发送以下对应一句，助手应读取该文件及其列出的交接资料后开展工作，无需粘贴旧会话历史。

```text
请读取并执行 /Users/fanb/src/gazelle/cscwd_router/writing_prompts/01_CHINESE_DRAFT.md
```

```text
请读取并执行 /Users/fanb/src/gazelle/cscwd_router/writing_prompts/02_ENGLISH_LATEX.md
```

```text
请读取并执行 /Users/fanb/src/gazelle/cscwd_router/writing_prompts/03_METHOD_FIGURES.md
```

三个提示词均要求先读[共享交接](SHARED_CONTEXT.md)。先开中文会话；方法图会话可根据实现准备草案，随中文方法章节确认后定稿；英文完整翻译在中文整体确认后开始。中文章节文件、术语表和人工确认记录是英文会话的文字依据；图会话负责图文件与制图规范，英文会话引用其确认图。

## 目录与交接

- 中文章节正文：`latex/chinese/sections/`；整稿阅读版：`latex/chinese/manuscript_zh.md`；状态与人工确认：`latex/chinese/STATUS.md`。
- 英文入口：`latex/ieee_template/IEEEtran/main.tex`；英文分节：同目录`sections/`；表格：`tables/`；引用库：`references.bib`；编译阅读稿：`main.pdf`。
- 方法图：`latex/figures/method_design/ai_drafts/`保存AI草案，`ppt_guides/`保存重绘说明，`ppt_sources/`留给用户的PPT源文件，`final/`保存确认后的导出图。
- 共享图的语义ID先用`fig:motivation`、`fig:framework`、`fig:union`，正文中显示的图号由最终排版决定。术语由中文会话统一，图会话记录对应关系，英文会话保持一致。
- 已有真实可视化仍在`latex/figures/final_seed0/`、`final_inframe3_seed0/`，作为只读来源；方法图草案与真实实验结果分开保存。
- 各会话仅修改自己负责的正文/图文件；完成本阶段后更新自己的状态，并在项目进展中追加一条简短记录。只提交本会话修改，保留工作区已有用户编辑。

上文表格中的绝对路径为本机位置；后文目录简写均相对于`/Users/fanb/src/gazelle/cscwd_router/`。

## 现有中文会话：补充消融更新

2026-11-29，新增完整去除Router人物条件的GF/VAT消融已完成并审阅。请在现有中文稿会话发送以下一句，按[局部修订提示词](04_CHINESE_ABLATION_UPDATE.md)直接更新实验章、四行消融表及整稿：

```text
请读取并执行 /Users/fanb/src/gazelle/cscwd_router/writing_prompts/04_CHINESE_ABLATION_UPDATE.md，按照最新已完成的消融数据直接修改中文稿，并展示修订后的表格和分析供我讨论。
```

# 新会话提示词：英文翻译、学术润色与IEEE LaTeX

你在`/Users/fanb/src/gazelle`，分支`codex/coverage-aware-router`。本会话负责把我已经确认的完整中文论文翻译成英文，润色后放入正式IEEE模板。与我交流仍用中文，论文本身用英文。

## 风格要求（很重要）

- 避免防御性写作：进展记录不写“风险/待解决问题”清单，不反复强调“可能不对/需验证”；直接写做了什么、结果、下一步。
- 已确认的事实直接、准确地陈述；通过具体设置、对照和实测结果表达结论范围，必要说明在对应位置简洁交代一次。
- 英文翻译保持直接、自然的学术表达，避免为已确认事实额外堆叠may/might等模糊限定；原稿中有实质含义的条件和结论范围用具体语言保留。翻译记录写完成章节、修改结果和下一步。

## 先读取并确定翻译版本

1. `/Users/fanb/src/gazelle/cscwd_router/writing_prompts/SHARED_CONTEXT.md`。
2. `/Users/fanb/src/gazelle/cscwd_router/latex/chinese/STATUS.md`、`manuscript_zh.md`及`sections/`中的源章节。
3. 同目录`TERMINOLOGY.md`、`TABLE_FIGURE_MAP.md`、`references.bib`。
4. `/Users/fanb/src/gazelle/cscwd_router/latex/README.md`、`/Users/fanb/src/gazelle/cscwd_router/GOOREAL_PROTOCOL.md`。
5. `/Users/fanb/src/gazelle/cscwd_router/latex/figures/method_design/FIGURE_PLAN.md`和`FIGURE_CAPTIONS.md`（如已产出），以及图表映射指定的最终图。

中文章节的人工确认状态是翻译依据。`CORE_DRAFT_ZH.md`只有核心叙事，不能代替完整定稿。如果中文尚未整体确认，先整理已有术语、建立模板骨架并说明待接收哪些章节，等我确认文字版本后再开始全文翻译。不要自行补写中文稿中尚未完成的方法或实验来凑齐英文正文。

## 指定输出目录

全部英文与排版产出放在：
`/Users/fanb/src/gazelle/cscwd_router/latex/ieee_template/IEEEtran/`

使用现有`IEEEtran.cls`、`bare_conf.tex`作为格式参照，新增以下文件，保持上游模板文件原样：

- `main.tex`：英文论文唯一编译入口，`\documentclass[conference]{IEEEtran}`。
- `sections/00_abstract.tex`、`01_introduction.tex`、`02_related_work.tex`、`03_method.tex`、`04_experiments.tex`、`05_conclusion.tex`：对应中文章节。
- `tables/`：表格LaTeX源文件，图表标签与中文映射中的语义ID一致。
- `references.bib`：与已确认中文引用同步，核实BibTeX信息。
- `TRANSLATION_NOTES.md`：记录中文来源Git版本、术语映射、翻译/润色进度、需要回到中文稿讨论的语义改动及编译结果。
- `_build/`：临时编译、日志与逐页预览，不入Git。
- `main.pdf`：最终可阅读英文稿，由已验证编译产物导出。

图通过相对于本目录的路径引用，例如确认后的框架图在`../../figures/method_design/final/fig_framework.pdf`；已有真实实验图按`TABLE_FIGURE_MAP.md`引用。图由图会话维护，本会话负责英文caption与排版；保留图的真实内容和数值。

## 翻译和润色要求

忠实保持中文稿的研究问题、贡献范围、公式含义、数值和结论强度。在此基础上调整英文句法、段落衔接与术语，写成简洁自然的学术论文，避免逐字翻译及夸张形容词。需要改变实验解释或贡献实质时，在`TRANSLATION_NOTES.md`给出具体中英对照供我讨论，继续处理其他不依赖该改动的部分。

对照标签保持准确：`Full-token control (ours, K100)`与`Routed (ours, K50)`；GF→GOO为zero-shot evaluation；文献报告和本轮official re-evaluation分列。当前证据支持competitive accuracy及相对自身全token路径的批量推理收益，英文润色不扩大为全面SOTA、所有batch加速或多人相对共享K100更快。

遵循确认的六页含图表/参考文献目标、10pt和双栏；先优化表达、表格合并和图尺寸，保持IEEE模板规定的字体、边距和行距。作者、单位、匿名要求、致谢及资助信息使用用户已确认内容，未确定时明确标出需要提供的字段，不从旧MM/ICASSP稿自动沿用。

## 实际工作流程

中文整体确认后记录源Git版本和章节状态，按节翻译并写入LaTeX；同步引用、交叉引用、符号与caption。直接推进完整英文稿、全文统一润色和篇幅调整，过程中按章节汇报进度，不为逐节翻译重复等待批准。需要讨论的语义变化单独记录，先继续其余翻译工作。

使用本机可用TeX工具完成必要编译，处理缺失引用与有意义的溢出，记录完整编译命令。依据当前PDF技能要求渲染并查看每页，检查公式、双栏图表、文字大小、页数与可读性，交付`main.tex`和`main.pdf`。编译失败就如实说明具体错误和已完成部分，不把未生成的PDF称为交付结果。

中文稿若随后修改，先对比来源版本，只同步受影响的英文部分并记录对应关系。只修改英文输出目录，自动本地Git提交本会话源文件与确认交付物，排除临时产物；阶段完成后按共享交接同步项目进展。

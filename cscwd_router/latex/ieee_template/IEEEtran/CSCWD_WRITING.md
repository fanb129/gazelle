# CSCWD 英文稿与本地编译

输出目录：`/Users/fanb/src/gazelle/cscwd_router/latex/ieee_template/IEEEtran/`。

2026-12-01已接入最终目录的teaser.pdf、method.pdf、exp.pdf；摘要、关键词、实验v3、结论及作者沿用上一轮同步内容。入口为[main.tex](main.tex)，阅读稿为[main.pdf](main.pdf)，来源及编译记录见[TRANSLATION_NOTES.md](TRANSLATION_NOTES.md)。

当前为IEEEtran conference默认10pt、双栏Letter，共6页。作者依次为Bin Fan、Wenqing Ji、Zhixiang Fu、通信作者Yalan Ye，均按IEEE作者块排版。动机图在第1页右上，方法图在第3页双栏顶部，表I在第5页顶部；表II／III单栏贴近对应讨论，表III采用9pt字号并铺满栏宽，表IV及真实多人图在第6页左栏。实验末尾设置浮动边界，图不进入参考文献；References标题与全部21条文献从第6页右栏顶部起排。三图均原样直接引用最终PDF；实验图正文与图注已同步为四个真实输入的四阶段展示。

主文条件消融现聚焦GazeFollow，表III保留四种Router及AUC／Avg L2／Min L2／覆盖率，正文直接陈述目标覆盖与定位收益；摘要／引言／结论概括固定预算下的目标覆盖改善，不单独点名某个数据集。既有VAT消融结果及指标权衡完整留在翻译记录和原始结果文件。表II按指标增加组间留白，表IV按人数加横线，两表只加粗组内最优值；表I／III继续标出最优与次优。

全部21条参考文献已于2026-12-01对照一手来源复核；Mi等更新为ECCV 2026正式条目，ViTGaze／GazeHRNet／Jin等的文章编号按`art. no.`显示。逐条来源和核查结果见翻译记录，引用编号保持。

使用 **pdfLaTeX** 编译；当前XeLaTeX会使ptm字体回退为Latin Modern，得到不同分页。项目`.latexmkrc`默认指定pdfLaTeX和`_build`输出，源码也标明编译引擎。在本目录运行 `make pdf` 生成阅读稿，`make preview`另生成150dpi逐页PNG。`_build/`存放临时编译、日志和预览，不入Git。上游类文件、样式及`bare_conf.tex`等示例保持原样。

完整任务要求见 `../../../writing_prompts/02_ENGLISH_LATEX.md`；中文来源为 `../../chinese/`，方法终图由 `../../figures/method_design/final/`交接。

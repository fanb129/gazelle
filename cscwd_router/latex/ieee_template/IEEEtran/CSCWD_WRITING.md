# CSCWD 英文稿与本地编译

输出目录：`/Users/fanb/src/gazelle/cscwd_router/latex/ieee_template/IEEEtran/`。

2026-11-26 已按用户授权完成已确认前三章的英文翻译和实验章英文工作稿。入口为 [main.tex](main.tex)，阅读稿为 [main.pdf](main.pdf)，来源版本、术语、编译与逐页检查见 [TRANSLATION_NOTES.md](TRANSLATION_NOTES.md)。

当前稿为 IEEEtran conference、10pt、双栏 Letter，共6页。四表保留全部原始结果，21条引用与八组公式检查通过；两张图分别引用 v07 Draft 和既有真实三人案例。摘要、结论和作者信息保留占位，实验章仍是工作稿。今晚正在运行的新AP与无条件消融未写入正文。

本地在本目录运行 `make pdf` 生成阅读稿，`make preview` 另生成150dpi逐页PNG。`_build/`存放临时编译、日志和预览，不入Git。上游类文件、样式及`bare_conf.tex`等示例保持原样。

完整任务要求见 `../../../writing_prompts/02_ENGLISH_LATEX.md`；中文来源为 `../../chinese/`，方法终图由 `../../figures/method_design/final/` 交接。

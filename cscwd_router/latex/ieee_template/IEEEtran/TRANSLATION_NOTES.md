# 英文翻译与本地 LaTeX 记录

日期：2026-11-26。分支：`codex/coverage-aware-router`。

## 本轮完成

按用户本轮指令，先翻译已阶段确认的前三章，实验章形成英文工作稿，无需等待中文整稿确认。英文入口为 `main.tex`，阅读稿为 `main.pdf`。中文稿、原始结果、图片资产及上游 IEEE 模板保持原样。

| 内容 | 中文依据 | 英文产出与状态 |
|---|---|---|
| 工作标题 | STATUS / TERMINOLOGY 中的英文候选 | 使用 Gaze-Conditioned Spatial Routing for Efficient Gaze Target Estimation，仍为工作标题 |
| 引言 | Approved，v3 | `sections/01_introduction.tex`，翻译与精简润色完成 |
| 相关工作 | Approved，v1 | `sections/02_related_work.tex`，翻译与润色完成 |
| 方法 | Approved，v1 | `sections/03_method.tex`，五小节、八组公式完成 |
| 实验 | Discussing，v2 | `sections/04_experiments.tex`，五小节和四表工作稿完成，沿用已有真实结果 |
| 摘要、关键词 | 尚无确认稿 | `sections/00_abstract.tex` 显式占位，说明工作稿范围 |
| 结论 | Not started | `sections/05_conclusion.tex` 显式占位 |
| 作者等元信息 | 尚未确认 | 作者、单位、联系方式显式占位；匿名设置、致谢和资助信息随用户确认内容补充 |

前三章的 Approved 是中文来源状态；本轮没有将英文稿、实验章或图片自动标记为人工确认。

## 来源版本

开始翻译时的仓库 HEAD：`ce3bfe8fe402a17afb532868a83d6c5f85097ead`。四个中文源章节均与工作区整稿中的相应章节逐字一致，完成检查时四个 SHA256 仍与开始时相同。

| 中文源文件（相对 `../../chinese/`） | 最近正文提交 | SHA256 |
|---|---|---|
| `sections/01_introduction.md` | `9e89933f8fffa494b3d21da74f5ccbfe5a13ba63` | `ba31eb506f01cf47912cf1924ef83981ce65b35818143c41367ad47a41180881` |
| `sections/02_related_work.md` | `8e92cc63543d19acc3b0d6cb56c1542f64f9e1dc` | `fe5e7b33c6525c09ca264553b6fe4e59b0aaa0764b4d6782fb1cb1abbbf5bbe7` |
| `sections/03_method.md` | `efe992ff43f999650bced0d95e9b183bb3eff77c` | `37aef01fba57ce263adfbc39a8126703403363f9d5202c252aa82ca3fa0e6839` |
| `sections/04_experiments.md` | `9add9098b3fe9def2ff3647bb815e3079d82a49d` | `5ffa6ba577b8d30f128c51b3d494f057f2afaf7c5351e3a198122c076a2f74ab` |


已读取共享交接、中文 STATUS、整稿与章节源、术语和图表映射、中文 BibTeX、LaTeX README、GOO 协议，以及方法图规划和候选图注。中文整稿 SHA256：`0b4e6031a892869ddc5298759b1a96b53c61d8b9bcf0b5a841b8e38f8eef5735`；中文 BibTeX SHA256：`7830e41d5fb953a4aa0cb69cf26bb94480eff0063343bdecfaa1d955ae3cba07`。

## 术语、公式和排版处理

| 中文概念 | 本轮英文表达 |
|---|---|
| 人物条件化空间路由 | gaze-conditioned spatial routing；局部机制使用 person-conditioned，沿用已确认的工作名 |
| 注视支持分布 | gaze support distribution / support；区别于最终 heatmap |
| 全图前段／稀疏后段 | dense prefix / sparse suffix |
| 逐位置最大值聚合 | pointwise maximum aggregation / max aggregation；选择前不重新归一化 |
| 完整网格回填 | intermediate fill / grid reconstruction；raw activations 回填后再 LN |
| 全 token 控制／路由配置 | Full-token control (ours, K100) / Routed (ours, K50) |
| GT 注视点覆盖率 | GT point coverage |
| 后段空间槽位 | suffix spatial slots；不含 special tokens，不乘后段层数 |

语义 ID 与中文映射一致：`TAB_MAIN`、`TAB_EFFICIENCY`、`TAB_BUDGET_QUALITY`（表 II 别名）、`TAB_CONDITION_ABLATION`、`TAB_MULTI_QUERY`；图使用既定 `fig:framework` / `fig:union`。八个公式使用中文映射中的 `EQ_*` ID。

为适应双栏，将中文式（2）的三路加和记为辅助变量 `v_i(p)` 后接原来的 tanh 与评分网络；其运算与原式完全相同。式（4）将回填与随后 LN 分行。其他变形只调整公式布局。消融表按 GF/VAT 分为两个单栏数据块，三个条件、八项原指标及其精度均保留，新增的横向空位标为未适用。图注删去正文和图内已有的重复说明，图片本身未裁剪或重绘。本轮没有需要改变中文研究含义、贡献或实验解释的语义修改。

## 实验与引用同步

- 四表分别保留主表 16 行、同权重表 8 行、三个完成条件（排版为 6 行）及多人表 6 行。全部原有 AP 数值保留。
- 四个主模型继续使用已有 K50 选中权重的真实结果；K100 是同权重全 token 控制。精度 FP32、效率 FP16，B8 是八张图各一个查询的完整 batch 时间。
- 当前结论保持 competitive localization、相对自身 K100 的批量推理收益及固定预算目标覆盖收益。保留 batch-1 小收益、VAT AP 随规模变化以及消融 AUC/AP 不一致提升的原有说明。
- 旧 scene-only 消融仍有相同 head/escape priority；本稿明确这一设置。没有将它改称今晚正在训练的完全无人物条件 Router。
- 今晚 AP 专项与完整无人物条件消融没有写入新数值、新增益或新结论。多人空间槽位的减少没有换算为端到端加速。
- GOO 按当前中文范围留在证据池，未另加主文结果表；其协议继续是固定 GF 模型的 zero-shot evaluation，文献值与 official re-evaluation 分列的约定保留。
- `references.bib` 同步中文 21 条文献。根据中文 STATUS 已登记的一手核对信息保留作者、题名、年份、卷页、DOI、URL 及版本身份，仅将会议／丛书名改为常见缩写，arXiv note 简写为版本号。没有新增引用事实。`bibliography_control.bib` 只控制 IEEEtran 的 URL 隐藏和长作者列表 et al.，完整 URL 与作者信息仍在 BibTeX 源文件。

本地检查直接读取四份 `final_k100_seed0/{gazefollow,vat}/{vitb,vitl}/summary.json`、四份映射指定的效率汇总，以及 `cpu_macs_seed0`、`final_ablation_seed0`、`final_multi_seed0` 汇总，逐项核对精度、覆盖率、空间槽位、MACs、延迟和加速比；没有调用模型或启动实验。

## 图片引用

| 图 | 本轮实际引用 | SHA256 |
|---|---|---|
| 方法总图 | `../../figures/method_design/ai_drafts/fig_framework_v07.png`，保留图内 Draft 标记 | `b2d296150905e8a3316590dbca50c46e12fc9e80847fc4b47952fd8214aeda51` |
| 真实三人案例 | `../../figures/final_inframe3_seed0/vat_multi_00_mechanism.png` | `cbd770176e53bcf78eb7f5a7eaf39fe93b92688840698e7d9be4764ecc15d1ee` |

两图均以完整双栏宽引用，真实预测和 P(in) 标记原样保留。方法图的 `final/` 当前为空；源文件设置了最终 `fig_framework.pdf` 存在时的引用分支，收到确认终图后同步图注并重新编译检查。

## 本地编译与检查

工作目录：`/Users/fanb/src/gazelle/cscwd_router/latex/ieee_template/IEEEtran/`。

```bash
make preview
```

实际执行：

```bash
mkdir -p _build
latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir=_build main.tex
cp _build/main.pdf main.pdf
pdftoppm -r 150 -png main.pdf _build/page
pdfinfo main.pdf
pdffonts main.pdf
python3 _build/verify_manuscript.py
```

本机工具：`/Library/TeX/texbin/latexmk`、`pdflatex`、`bibtex`（TeX Live 2026）；Poppler 用于渲染。`latexmk` 自动完成 BibTeX 和必要的多轮 pdfLaTeX。

结果：6 页，612 × 792 pt（US Letter），IEEEtran conference 默认 10pt、双栏和边距。21 个引用键、八组公式、图表交叉引用全部解析，无 Overfull、未定义引用或重复标签。日志保留三条 Underfull hbox 提示，逐页目视检查无溢出、遮挡或裁切。所有 PDF 文字字体均为嵌入的 Type 1。

63 项本地检查通过，包括中英表格逐值一致、原始 JSON 值一致、引用身份、公式／标签及中文源未变。150 dpi 的六张逐页预览已全部查看，覆盖公式、双栏图、四表和参考文献。`main.pdf` 与 `_build/main.pdf` 逐字节一致。编译日志、检查脚本／报告与逐页 PNG 均在忽略的 `_build/`，不入 Git。

下一步：接收中文实验修订及完整新结果后，仅同步对应段落和整套关联指标；摘要、结论、作者信息和确认方法终图按中文与图会话交接补入，再检查最终六页版面。

# 英文翻译与本地 LaTeX 记录

## 2026-12-01：消融解释与表II／IV分组

按用户本轮意见直接修订英文稿，来源起点为`a72df4d`。消融结果后补充GT point coverage衡量目标位置是否获得深层更新，而最终定位还使用未选位置的route-layer fill及早层稠密特征，因此覆盖率与定位指标不必同步改善。保留GF相对无条件配置的4.06个百分点覆盖收益与轻微定位改善，以及VAT覆盖率／AP收益和AUC／L2权衡；保留完整移除对照同时关闭head priority、其他三配置固定head priority的比较范围。引言的动机、实验概述与贡献表述统一围绕人物条件的预算分配和目标覆盖，并注明最终精度随数据集和指标变化。

表II的每个指标保留K100／K50两行，指标组间增加3pt留白，精度／成本块之间保留横线。表IV在N=1／2／3组间增加横线。两表均只加粗相同比较组内最优值，显示精度相同的并列值均加粗，移除次优下划线；表I／III的既有最优／次优规则保持。

为维持六页，精简消融和多人案例中的重复表述，提前声明单栏实验图以与表IV共同浮动到第6页左栏。三图原文件、图尺寸、实验数值及IEEE字号／边距／行距均保持。最终图1第1页右上、图2第3页顶部双栏、表I第5页顶部、表II／III第5页单栏、表IV与图3第6页左栏；实验浮动边界继续阻止图表进入参考文献。

本地`make pdf`使用pdfLaTeX成功生成6页Letter稿，150dpi六页均已目视检查，无溢出、字体回退或未定义引用。234项表值／方向／排名核对通过，208个数值及行标签保持，最优标记62处、次优标记16处（仅表I／III）；八项GF／VAT差值与归档原始JSON逐项一致。交付PDF与构建产物逐字节一致，临时预览、原稿快照及核对结果位于忽略的`_build/ablation_grouping_20261201/`。中文稿、上游模板和真实实验工件保持原样。

---

## 2026-12-01：定位七页原因并统一编译引擎

用户将第二、三位作者更新为Wenqing Ji和Zhixiang Fu后发现输出七页。检查当前根目录PDF的Producer为xdvipdfmx、根目录日志为XeTeX；日志明确报告 `TU/ptm/m/n` 未定义，改用 `TU/lmr/m/n`，PDF字体为Latin Modern。此前验证稿使用pdfLaTeX与IEEEtran的Times字体，字体度量不同导致重新断行和分页。

以同一份用户已修改作者的源码，在独立临时目录完成多轮对照编译：

| 引擎 | 页数 | 正文字体 |
|---|---:|---|
| pdfLaTeX | 6 | IEEEtran的Times／Nimbus Roman |
| XeLaTeX | 7 | ptm不可用后回退Latin Modern |

由此确认作者修改本身可正常保持六页。本轮保留用户第二、三位作者与邮箱，并同步PDF元数据为Bin Fan、Wenqing Ji、Zhixiang Fu、Yalan Ye。源码加入pdfLaTeX编辑器提示；新增项目 `.latexmkrc`，设置 `$pdf_mode=1` 及 `_build` 输出目录，默认文件为main.tex；编辑器若显式选择XeLaTeX仍需改为pdfLaTeX。现有Makefile的 `make pdf`继续显式使用 `latexmk -pdf`，并复制阅读稿到main.pdf。`.xdv`加入构建忽略项，已有文件未删除。

配置依据：[latexmk引擎选项](https://github.com/debian-tex/latexmk/blob/master/_autodocs/api-reference/command-line.md)与[项目配置](https://github.com/debian-tex/latexmk/blob/master/_autodocs/configuration.md)，通过Context7解析 `/debian-tex/latexmk` 后读取，并与本机latexmk 4.88帮助和实际双引擎编译对照。

重新执行 `make pdf`，确认Producer为pdfTeX、6页，四位作者和邮箱及通信标记正确；无字体替换、溢出或未定义引用。默认 `latexmk`已读取项目配置并以 `_build/main.pdf` 为目标。150dpi首页目视通过，第2–6页PNG与之前已检查的六页版本逐字节一致；交付PDF与构建产物一致。没有修改正文、表格、图尺寸、字号、边距或行距。原七页PDF、原源码和日志以及双引擎对照保存在忽略的 `_build/engine_diagnosis_20261201/`。

---

## 2026-12-01：确认第四位通信作者

按用户提供信息，将第四位作者替换为 **Yalan Ye**，单位为 School of Computer Science and Engineering, University of Electronic Science and Technology of China，地址 Chengdu, Sichuan, China，邮箱 `yalanye@uestc.edu.cn`。保留第四位星号与Corresponding author脚注；前三位继续使用此前临时Bin Fan记录。PDF作者元数据同步更新。

本地 `make pdf` 成功，仍为6页。首页150dpi预览已查看，姓名、单位、邮箱及通信标记正确；第2–6页渲染PNG与上一版逐字节一致。正文、图表与最优／次优标记均保持。临时文件位于 `_build/corresponding_author_20261201/`。

---

## 2026-12-01：实验表格最优与次优标记

按用户要求，四张实验表的最优值加粗、次优值加下划线，表注补充标记及比较范围。数值保持原来的显示精度，按指标箭头方向排名：AUC／AP／覆盖率／加速比越高越好，距离／MACs／延迟／空间槽位越低越好。显示值并列时同等标记，次优取下一档不同的显示值；仅有一档数值时只标最优，未报告的破折号不排名。

| 表 | 比较范围 | 最优加粗数 | 次优下划线数 |
|---|---|---:|---:|
| I | 各指标列的全部方法 | 6 | 7 |
| II | 同一数据／模型、同一指标的K100与K50 | 26 | 26 |
| III | 同一数据集内四个Router配置 | 10 | 9 |
| IV | 相同查询人数内的Independent与Shared | 20 | 10 |

四表208个原始数值、缺失值及行标签逐项保持；新增62处最优、52处次优标记。234项独立核对通过，按“优于当前值的不同值个数”重新计算排名，覆盖各指标方向与并列情况。重新本地 `make pdf` 后仍为6页，三张图及表格页位保持原安排；150dpi六页预览已全部查看，表格无溢出或遮挡，引用解析正常。临时对照、排名记录与校验脚本位于忽略的 `_build/table_ranking_20261201/`。

---

## 2026-12-01：接入三张更新的最终目录PDF

用户更新 `final/` 中三张图片后，论文统一直接引用 `teaser.pdf`、`method.pdf`、`exp.pdf`，原文件保持逐字节不变，并随本轮本地提交保存为编译输入。方法图已移除v08草稿回退，实验图替换旧单案例PNG，动机图通过原有路径读取更新版本。

- 图1仍在第1页右上单栏，图2仍在第3页顶部双栏，图3仍在第6页左栏单栏；表I仍在第5页顶部。六页及IEEE默认10pt、双栏Letter设置保持。
- 方法图注同步头框条件化逐人解码、raw route-layer回填后LN，以及四层32×32特征的示意约定。
- 实验正文与图注改为四个不同真实输入：前三列单人、第四列三人，四行依次对应输入、support、实际mask、预测热图。多人的support为逐位置max，实际mask保持共同K50；叉号说明改为预测点，GT未绘制。旧的同图切换三个人物及GT星号说明已替换，没有改变量化实验表或结论。

本轮源HEAD：`26e7453ce3a0dc2f35a9a1abad3891a0dc344bd7`。

| 最终目录输入 | SHA256 |
|---|---|
| `teaser.pdf` | `0ca539008905b2dd08332c21d4039d2519dfac6037824adc66f7770386ef77b1` |
| `method.pdf` | `2c4bd4027e1fd5a903dfd0d66f4bdc993a8efa285290724108b68020a95549e4` |
| `exp.pdf` | `0e1e92d81c2143ffd240d5a1c5f568e3894445d46dbfe49f0dc13bf21bce9978` |

本地 `make pdf` 成功，`pdftoppm -r 150 -png main.pdf _build/final_figures_20261201/page` 生成的六页已全部目视检查。21项检查通过：三个PDF确实进入编译、输入SHA保持、四表逐字节未改、八组公式／21个引用键／标签完整、页位与栏宽、无溢出或未定义引用，以及交付PDF与当前构建一致。所有临时文件在忽略的 `_build/final_figures_20261201/`。

下一步：按用户后续逐项排版意见继续调整；后续更新同名最终PDF时，重新编译即可读取新图。

---

## 2026-11-30：完整正文同步与本轮版面

按用户五项要求完成作者、最新正文与图表布局调整。当前 `main.pdf` 为6页，继续使用 IEEEtran conference 默认10pt、双栏Letter、模板边距和行距。

- 作者：以 `IEEEauthorblockN`、`IEEEauthorblockA` 和 `and` 排成四列，四份均为用户提供的 Bin Fan、完整 UESTC 单位及邮箱。第四份姓名加星号，并用模板允许的 `thanks` 标记 Corresponding author；这些重复记录是用户指定的临时作者信息，后续可逐份替换。
- 正文：补入摘要v2、关键词v1和结论v1，移除旧占位；实验同步v3及删除主表来源汇总句的修订。前三章正文沿用，仅增加动机图引用，并移动方法图声明以安排页位。中文 STATUS 中的阶段确认／Discussing记录原样保留。
- 实验：补入完整无人物条件Router的GF/VAT真实结果及训练继承说明，区分其关闭head priority与旧三个保留head priority的打分消融。保留GF定位收益、VAT AP／覆盖收益及定位权衡。AP专项采用原模型，主表和同权重效率结果保持不变。
- 表格：表II转置为“指标×预算”行、四个数据／模型列，全部56个指标单元保留；表III按GF/VAT分块列出四种配置，以上标正负号标记head priority。表IV继续单栏。
- 浮动：引言图在标题后提前声明，并抑制第一栏顶部浮动，使其进入第一页右上；框架图在相关工作之前声明，以进入第三页双栏顶部。实验图回到多人小节末尾，并在实验后设置 `FloatBarrier`，使其不再插入参考文献。

| 对象 | 当前页位／栏宽 | 源文件 |
|---|---|---|
| 图1（动机） | 第1页右上，单栏 | `figures/00_teaser.tex` → 用户指定的 `../../figures/method_design/final/teaser.pdf` |
| 图2（框架） | 第3页顶部，双栏 | `figures/01_framework.tex` → 图会话当前v08；图内Draft保留；确认终图路径分支保留 |
| 表I（主比较） | 第5页顶部，双栏 | `tables/01_main.tex` |
| 表II（质量／效率） | 第5页左栏，邻近§IV-C | `tables/02_efficiency.tex` |
| 表III（条件消融） | 第5页右栏，紧接§IV-D结果文字 | `tables/03_condition_ablation.tex` |
| 表IV（多人） | 第6页左栏，邻近§IV-E | `tables/04_multi_query.tex` |
| 图3（真实多人） | 第6页左栏，单栏，位于结论和参考文献之前 | `sections/04_experiments.tex` → 原始三人机制图 |

本轮来源起点HEAD：`7d4990388fd3a6a9342cb3de811e255f96a29f7c`。新增／更新中文来源：

| 来源 | 最近正文提交 | SHA256 |
|---|---|---|
| `00_abstract.md` | `62e342c0950eb95f805db360b772ea65dfac1885` | `716c12d486eedfb14530a265d0275b3362f5113124cb3293721197d4c958b6a8` |
| `04_experiments.md` | `cde019f0c68cb3ec81e50ade247a94c377c5b527` | `e6be95c15639a936b6a2a38e645265cc9a09af310788c5d0a7be0107f3a96ce6` |
| `05_conclusion.md` | `cde019f0c68cb3ec81e50ade247a94c377c5b527` | `febc2e61eafb4a58c0604229fd52290c3cca60f442a6672db4d54af79c6cf3df` |

六个中文源章节的SHA256在本轮前后保持一致。动机图直接嵌入用户提供的PDF，未栅格化或编辑；SHA256为 `fa305a01cf34f8d67aa21e0b18cd80fb39a9ca56076516ef373368fc23e7a006`。框架图v08 SHA256为 `16ded46614ed72e4565a4c9920c25fbfd80e62390606552e2e86c6c3287c35b2`。三人机制图内容、预测与数值保持原样。

本地执行 `make pdf`，随后 `pdftoppm -r 150 -png main.pdf _build/layout_20261130/final`，六页预览均已查看。55项核对通过，包括全部中英表值、原始JSON、引用／公式、作者记录、图表页位与栏宽、中文源未改及最终PDF与构建产物一致。日志无Overfull、未定义引用或重复标签，保留4条不影响显示的Underfull hbox提示；正文与公式为嵌入Type 1字体，用户动机PDF中的Calibri为嵌入TrueType字体。临时对照、检查脚本／报告及逐页预览均在忽略的 `_build/layout_20261130/`。

下一步：按用户逐项版面意见继续微调，并在收到正式作者名单与最终方法图时替换对应记录。

---

## 2026-11-26：首次翻译记录（保留原始阶段信息）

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

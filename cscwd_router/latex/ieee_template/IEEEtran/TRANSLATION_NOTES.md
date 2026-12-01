# 英文翻译与本地 LaTeX 记录

## 2026-12-01：放大表III与参考文献右栏起排

按用户要求，表III由`footnotesize`改为`small`（8pt→9pt），使用整栏宽度的`tabular*`分配列间留白，列距设为4pt、行距系数1.1。四种Router、16个数值及最优／次优标记逐项保持。

结论后加入一次换栏，将References标题和全部21条参考文献统一从第6页右栏顶部开始；未修改IEEEtran类或BST。图三、表IV和结论留在第6页左栏，其他图表既定页位保持。

本地`make pdf`成功，仍为6页IEEE Letter。150dpi第1–4页PNG与上一轮已目视检查稿逐字节一致，第5／6页已重新目视检查，表III字体和留白更清晰，参考文献标题不再留在左栏末尾。24项数据／文件／字体尺寸／参考文献坐标／输出核对通过；正文、其余三表和参考文献内容保持，无溢出或未定义引用。临时预览、原稿快照与核对结果位于忽略的`_build/table3_references_layout_20261201/`。

---

## 2026-12-01：概述中的条件收益统一省略数据集名称

按用户最新意见，摘要、引言实验概述／贡献及结论的条件消融总结统一省略数据集名称，不再单独点名GazeFollow。当前概括为`Person conditions improve fixed-budget target coverage`或`Ablations show that person conditions improve fixed-budget target coverage`；结论中的GF相对无条件Router的小幅定位增益概述同时删去。介绍总体实验的句子仍并列GazeFollow和VideoAttentionTarget。

表III和具体消融小节保持GF四组设置／数据，VAT完整记录保持，全部表值、实验正文、方法和参考文献均未改动。本地`make pdf`使用pdfLaTeX生成6页Letter稿，六页150dpi预览全部目视通过；16项定向检查通过，无溢出或未定义引用，阅读稿与构建产物一致。临时快照、日志、预览及核对记录位于忽略的`_build/summary_dataset_neutral_20261201/`。

---

## 2026-12-01：GF条件消融的主文范围与正向表述

在GF／VAT消融均已审阅后，按用户本轮要求，将主文表III及对应小节聚焦GazeFollow，移出VAT消融行及其正文讨论。此为报告范围调整，既有GF／VAT实验和原始结果保持。主实验、同权重效率与多人实验继续保留原有VAT结果。

主文删除“覆盖率不必与定位同步改善”及其回填解释段，改为直接报告GF的实测收益：Full覆盖率94.58%，相对保留head priority的scene-only提高4.30个百分点；相对完全无条件配置提高4.06个百分点，AUC增加0.000612，Avg／Min L2降低0.000922／0.000365。四种Router的输入和head priority开关、decoder头框提示及无条件GF训练继承继续交代。表III保留全部16个GF数值与原显示精度／最优次优标记，移除冗余Data和无适用值的AP列。

同步摘要、引言实验概述／贡献和结论，将条件消融的收益明确写为GazeFollow结果。当前英文总结为：`GazeFollow ablations show that person conditions improve fixed-budget target coverage, with modest localization gains over unconditional routing.` 对应中文为“GazeFollow消融显示，人物条件提高固定预算下的目标覆盖，并相对无条件路由带来小幅定位收益”。方法章节的完整网格回填机制与八组公式保持。

从主文移出的VAT消融结果继续在此保留，来源为`results/final_ablation_seed0/summary.json`和`results/overnight_20261126/unconditional/vat/vitb/summary.json`，完整审阅见`results/W7D_ABLATION_REVIEW.md`及`results/W20_OVERNIGHT_REVIEW.md`：

| VAT Router | AUC ↑ | L2 ↓ | AP ↑ | GT点覆盖率 ↑ |
|---|---:|---:|---:|---:|
| U− | 0.941937 | 0.098811 | 0.871635 | 95.92% |
| S+ | 0.940565 | 0.100693 | 0.886334 | 94.95% |
| (S+G)+ | 0.940438 | 0.100879 | 0.886571 | 95.27% |
| Full+ | 0.940033 | 0.100131 | 0.883183 | 96.33% |

VAT上Full相对U的覆盖率／AP增加0.41／1.15个百分点，AUC低0.001904、L2高0.001320；该结果中的定位权衡保持记录。正文新的GF消融结论以GF为范围。

本地`make pdf`使用pdfLaTeX成功生成6页Letter稿。150dpi六页均已目视检查，无溢出、字体回退或未定义引用。43项GF值／显示标记／原始JSON／范围／输出核对通过；GF16个数值与标记保持，其余三表全部数据保持，原始GF／VAT结果SHA不变。图1仍第1页右上，图2第3页顶部双栏，表I第5页顶部，表II／III第5页单栏；多人表IV延后声明并允许就近放置，与实验图均在第6页左栏，实验浮动边界保持。临时原稿、预览与核对结果位于忽略的`_build/gf_ablation_scope_20261201/`。

---

## 2026-12-01：删去图三GT说明并解释现有消融

按用户要求，从图三caption中删去`GT is not drawn`，相邻句改为`Colored crosses mark predictions.`。消融正文、表III与全部实验数值保持。为中文解释核对四种Router条件、head priority开关、共享训练／评估设置，以及GF／VAT的完整指标和差值：Full相对U的GF覆盖增加4.06个百分点、定位轻微改善；VAT覆盖／AP增加0.41／1.15个百分点，AUC／L2存在权衡。明确S仅在学习打分中不使用人物条件，S仍保留head priority；U关闭Router显式人物条件及head priority，但decoder仍保留头框提示。固定priority的三组用于比较打分输入，缺少scene+appearance完整分支，不将其写成完整二因素消融。

本地`make pdf`编译仍为6页Letter，无溢出或未定义引用；第1–5页150dpi PNG与上轮已检查稿逐字节一致，第6页已目视检查，删除后的图注清晰、参考文献完整。交付PDF与构建产物一致，快照、预览与用于解释的原始消融数值摘录位于忽略的`_build/caption_gt_removed_20261201/`。

---

## 2026-12-01：全部21条参考文献复核

按用户要求重新在线核查英文稿全部参考文献，起点为`dbea8cc`。核对作者全名及顺序、题名、年份、正式出处、卷期、页码／文章编号、已有DOI、arXiv身份与版本，并核对正文／表格引用键和最终编号。来源使用会议／出版社官网、作者arXiv及出版社提交的Crossref记录；CVF网页在浏览工具中返回403时，使用本机直接读取的同一官方页面和BibTeX完成核对。

结果：21条均可对应到真实的一手记录，作者、题名、年份及既有卷页／DOI未发现身份错配。完成以下出版信息与显示更新：

- [6] Mi等：找到已于2026-09-14上线的ECCV 2026正式章，页156–174、DOI `10.1007/978-3-032-36839-3_9`。由arXiv条目更新为正式会议条目，正文引用键／编号保持；已核读的arXiv v1来源通过注释和eprint字段保留。
- [11] ViTGaze的31、[16] GazeHRNet的4799、[19] Jin等的104924是文章编号。源条目改存`eid`并用`note`输出`art. no.`，避免IEEEtran将其误排为单页`p.`；未改上游BST。
- [1] NeurIPS 2015官网BibTeX的页码字段为空，保留卷28／年份，不补造页码。[9] DINOv3保留原始技术报告引用；[13] OmniGF固定arXiv v2，记录页标注NeurIPS 2026 Spotlight，本轮未以未经核实的正式论文集卷页替换。

下表编号与当前PDF一致；每项的题名、完整作者列表及顺序均已核对。页范围中的连字符表示起讫页，单个文章号不作页码。

| 编号／引用键 | 核实的出版记录 | 一手依据与处理 |
|---|---|---|
| [1] `recasens2015where` | Recasens等4人；NeurIPS 2015，卷28 | [会议官网及BibTeX](https://proceedings.neurips.cc/paper/2015/hash/ec8956637a99787bd197eacd77acce5e-Abstract.html)，页码为空；保持 |
| [2] `fujita2025group` | Fujita等5人；CSCWD 2025，1362–1367 | [IEEE提交的Crossref记录](https://api.crossref.org/works/10.1109/CSCWD64889.2025.11033359)、作者机构成果页及已归档作者PDF；DOI与引言中的互视识别描述对应；保持 |
| [3] `fang2021dual` | Fang等7人；CVPR 2021，11390–11399 | [CVF页面／BibTeX](https://openaccess.thecvf.com/content/CVPR2021/html/Fang_Dual_Attention_Guided_Gaze_Target_Detection_in_the_Wild_CVPR_2021_paper.html)；保持 |
| [4] `gupta2022modular` | Gupta、Tafasca、Odobez；CVPR Workshops 2022，5041–5050 | [CVF页面／BibTeX](https://openaccess.thecvf.com/content/CVPR2022W/GAZE/html/Gupta_A_Modular_Multimodal_Architecture_for_Gaze_Target_Prediction_Application_to_CVPRW_2022_paper.html)；准确保留Workshops身份 |
| [5] `ryan2025gaze` | Ryan等6人；CVPR 2025，28874–28884 | [CVF页面／BibTeX](https://openaccess.thecvf.com/content/CVPR2025/html/Ryan_Gaze-LLE_Gaze_Target_Estimation_via_Large-Scale_Learned_Encoders_CVPR_2025_paper.html)及归档正式论文；冻结DINOv2与人物位置提示的正文引用对应；保持 |
| [6] `mi2026objectaware` | Mi、Liu、Song、Chen；ECCV 2026，156–174 | [Springer正式章](https://link.springer.com/chapter/10.1007/978-3-032-36839-3_9)与Crossref；更新正式会议身份／页码／DOI |
| [7] `rao2021dynamicvit` | Rao等6人；NeurIPS 2021，卷34，13937–13949 | [会议官网及BibTeX](https://proceedings.neurips.cc/paper_files/paper/2021/hash/747d3443e319a22747fbb873e8b2f9f2-Abstract.html)；保持 |
| [8] `rao2023spatial` | Rao等5人；TPAMI 45(9)，10883–10897，2023 | [IEEE提交的Crossref记录](https://api.crossref.org/works/10.1109/TPAMI.2023.3263826)与[作者v2](https://arxiv.org/abs/2207.01580v2)；保持正式期刊身份 |
| [9] `simeoni2025dinov3` | Siméoni等26人；arXiv:2508.10104，2025 | [作者技术报告v1](https://arxiv.org/abs/2508.10104v1)；26位作者及重音拼写保持 |
| [10] `tafasca2024sharingan` | Tafasca、Gupta、Odobez；CVPR 2024，2008–2017 | [CVF页面／BibTeX](https://openaccess.thecvf.com/content/CVPR2024/html/Tafasca_Sharingan_A_Transformer_Architecture_for_Multi-Person_Gaze_Following_CVPR_2024_paper.html)；保持 |
| [11] `song2024vitgaze` | Song等6人；Visual Intelligence 2，文章31，2024 | [Springer正式全文](https://link.springer.com/article/10.1007/s44267-024-00064-9)及Crossref；文章号显示修正 |
| [12] `she2026textgaze` | She等7人；第35届IJCAI 2026，1586–1594 | [IJCAI官网](https://www.ijcai.org/proceedings/2026/177)及Crossref；正式年份／页码／DOI一致，保持 |
| [13] `miao2026omnigf` | Miao、Wu、Xu、Hoai、Samaras；arXiv:2605.26399v2，2026 | [作者v2记录](https://arxiv.org/abs/2605.26399v2)，2026-11-09更新；保留固定v2身份 |
| [14] `zhang2025sparsevlm` | Zhang等11人；ICML 2025，PMLR267，74840–74857 | [PMLR正式条目及BibTeX](https://proceedings.mlr.press/v267/zhang25s.html)；11位作者及系列／卷页保持 |
| [15] `chong2020detecting` | Chong、Wang、Ruiz、Rehg；CVPR 2020，5396–5406 | [CVF页面／BibTeX](https://openaccess.thecvf.com/content_CVPR_2020/html/Chong_Detecting_Attended_Visual_Targets_in_Video_CVPR_2020_paper.html)；VAT数据集引用对应，保持 |
| [16] `nan2026gazehrnet` | Nan等6人；Sensors 26(15)，文章4799，2026 | [MDPI正式全文](https://www.mdpi.com/1424-8220/26/15/4799)及Crossref；文章号显示修正 |
| [17] `chong2018connecting` | Chong等6人；ECCV 2018，383–398 | [ECVA正式页面／BibTeX](https://www.ecva.net/papers/eccv_2018/papers_ECCV/html/Eunji_Chong_Connecting_Gaze_Scene_ECCV_2018_paper.php)；保持 |
| [18] `bao2022escnet` | Bao、Liu、Yu；CVPR 2022，14126–14135 | [CVF页面／BibTeX](https://openaccess.thecvf.com/content/CVPR2022/html/Bao_ESCNet_Gaze_Target_Detection_With_the_Understanding_of_3D_Scenes_CVPR_2022_paper.html)；保持 |
| [19] `jin2022depth` | Jin等7人；EAAI113，文章104924，2022 | [Elsevier页面](https://www.sciencedirect.com/science/article/pii/S0952197622001464)及[出版方Crossref记录](https://api.crossref.org/works/10.1016/j.engappai.2022.104924)；文章号显示修正 |
| [20] `miao2023patch` | Miao、Hoai、Samaras；WACV 2023，880–889 | [CVF页面／BibTeX](https://openaccess.thecvf.com/content/WACV2023/html/Miao_Patch-Level_Gaze_Distribution_Prediction_for_Gaze_Following_WACV_2023_paper.html)；保持 |
| [21] `tafasca2023childplay` | Tafasca、Gupta、Odobez；ICCV 2023，20935–20946 | [CVF页面／BibTeX](https://openaccess.thecvf.com/content/ICCV2023/html/Tafasca_ChildPlay_A_New_Benchmark_for_Understanding_Childrens_Gaze_Behaviour_ICCV_2023_paper.html)；引用的是该论文，表I所列为其GF／VAT结果，保持 |

引用对应关系：21个唯一学术条目均被正文或表格引用，最终`main.bbl`恰好输出21条，编号顺序逐项保持，无缺失、重复或未引用条目。引言／相关工作中的数据集和方法描述与一手记录相符。表I传统指标沿用已确认的Gaze-LLE正式Table 3汇总口径；本轮不改既定数值或实验解释。

编译验证：`make pdf`成功，仍为6页IEEE Letter；无BibTeX警告、未定义引用、字体回退或溢出。143项元数据／完整作者顺序／引用键／编号／文章号／输出检查通过。第1–5页150dpi PNG与上一轮已目视检查版本逐字节相同，第6页已重新目视检查，参考文献未遮挡实验图。所有正文、四表数值、作者信息、图文件与模板保持原样。原始一手网页／JSON／BibTeX快照、修订前PDF和核对脚本放在忽略的`_build/reference_audit_20261201/`。

---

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

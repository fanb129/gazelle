# 图三 fig:union · MM式精简排版与PPT重绘

2026-11-30，Draft。当前候选：`ai_drafts/fig_union_v02.png`／SVG，单栏86×70mm。原始实验图 `../final_inframe3_seed0/vat_multi_00_mechanism.png` 保留，原指南归档为 `fig_union_v01.md`。本文相对路径以 `method_design/` 为基准。

## 原图整个图怎么读

| 位置 | 内容 | 数据含义 |
|---|---|---|
| 第1行 Query + GT | 前三列分别指定P1／P2／P3，第四列同时指定三人 | 同一RGB，彩色框指定查询人物，彩色星号为真实注视点 |
| 第2行 Learned support | 前三列人物支持分布，右列逐位置最大值聚合 | 用于路由排序的软分布；右列尚未加入head／escape排序优先项 |
| 第3行 Discrete execution | 前三列各自独立K50的选区，右列共同K50选区 | 各图均512/1024；亮区执行suffix，暗区跳过suffix |
| 第4行 Final gaze | 三张共享路径输出热图；右侧为预算说明 | 三张都来自union共享路径，彩星GT、白叉预测；并非上方三个独立mask各自的输出 |

原图第2行的support取union分支，第3行前三张取independent分支。v02上半部统一取independent的support和mask，下半部统一取union的mask和输出，明确两组策略。

底行的L2为归一化坐标上的预测点与GT距离，越小越好；p(in)为模型预测的画内概率。P2的GT在画内，p(in)约0.12是该例真实分类结果；精简排版保留原始预测而移除每格数值标题。

## 右下角逐行解释

| 原文字 | 含义 |
|---|---|
| ONE dense prefix | 同一RGB完整编码一次，由三个人物共享 |
| MAX support + priority -> Top-K | 对逐人support逐位置max，加入预算内头部／探索优先项，再做一次Top-K |
| ONE sparse suffix (512 patches) | 只用一份512位置集合执行一条共享编码后段 |
| 3 query outputs | 共享场景特征后，分别输出三个人物的热图／VAT画内概率 |
| Independent: 1536 patch evaluations | 三条独立K50后段，各512空间位置，合计1536个空间槽位 |
| Shared: 512 patch evaluations | 一条共享后段使用512个空间槽位 |
| suffix patch slots; special tokens excluded | 仅统计后段空间token输入槽位；不乘深层层数，特殊token另保留 |

1536包含不同独立路径中重复出现的位置；独立路径共有1024种可能空间位置，但跨路径累计为1536。预算数字描述空间槽位，端到端延迟见效率实验。

## MM参考与v02构图

参考 `rebuttal/2026ACMMM-fanb-final-3.pdf` 第7页图4，以及图源 `icassp2027/2026ACMMM/Figure/baseVSspot_compressed.pdf`：图片按行列对齐，共用行名，不给每张图重复写整句标题，详细机制与数字放caption。

本图展示同一模型的独立／共享策略，采用两组图片：

- **(a) Individual routing**：三列P1／P2／P3，两行Support／Indiv. mask，各人物support与实际独立选区配对。
- **(b) Shared execution**：一行四张，Shared mask／P1 output／P2 output／P3 output；四张均来自同一个真实共享路径。
- 上部Input＋GT并入各图片上的头框与星号；删除单独输入行、每格重复标题、L2／p(in)、GT与预测连线、右下角文字段。
- 图内只保留两组标题、少量行列名、GT／Prediction图例和“1536 → 512 slots”；Top-K、priority、特殊token由图注说明。

## PPT画布与位置

按2倍原生尺寸绘制：**PPT宽17.2cm、高14.0cm**，最后导出到论文单栏86mm。锁定图片纵横比，保持16:9原图比例，裁剪设置一致。所有照片使用同一原图范围。

最终字号：组标题8.5pt，P1／P2／P3列名8pt，行名和图例7.5pt。PPT中分别设为17／16／15pt。字体Arial或与论文协调的无衬线字体，照片之间不加粗外框，不使用背景色面板。

下表为原生成图mm，PPT中的cm值为表中数值×0.2：

| 元素 | x, y, w, h |
|---|---|
| (a)标题 | 左对齐x=1，中心y=3 |
| 三列P1／P2／P3 | 中心x=25.5／50／74.5，y=8 |
| Support图片 | x=14／38.5／63，y=11，各23×12.9375 |
| Indiv. mask图片 | 同上x，y=26，各23×12.9375 |
| Support／Indiv. mask行名 | 中心x=6.7，y=17.46875／32.46875 |
| (b)标题 | 左对齐x=1，中心y=43 |
| 预算短注 | 右对齐x=85.5，中心y=43 |
| 下部四列标题 | 中心x=11／32.5／54／75.5，y=48.5 |
| 下部四张图片 | x=1／22.5／44／65.5，y=52，各20×11.25 |
| 图例 | y=67，居中放GT和Prediction |

PPT示例换算：上部第一张图片x=2.8cm、y=2.2cm、宽4.6cm、高2.5875cm；下部第一张x=0.2cm、y=10.4cm、宽4cm、高2.25cm。

## 十张可直接插入PPT的PNG

素材含头框和GT／预测标记，不含外部标题。PNG按1200dpi导出，均保留原图比例。

| 位置 | 素材文件 |
|---|---|
| (a)Support P1 | `ai_drafts/assets/fig_union_v02_support_p1.png` |
| (a)Support P2 | `ai_drafts/assets/fig_union_v02_support_p2.png` |
| (a)Support P3 | `ai_drafts/assets/fig_union_v02_support_p3.png` |
| (a)Indiv. mask P1 | `ai_drafts/assets/fig_union_v02_individual_mask_p1.png` |
| (a)Indiv. mask P2 | `ai_drafts/assets/fig_union_v02_individual_mask_p2.png` |
| (a)Indiv. mask P3 | `ai_drafts/assets/fig_union_v02_individual_mask_p3.png` |
| (b)Shared mask | `ai_drafts/assets/fig_union_v02_shared_mask.png` |
| (b)P1 output | `ai_drafts/assets/fig_union_v02_shared_output_p1.png` |
| (b)P2 output | `ai_drafts/assets/fig_union_v02_shared_output_p2.png` |
| (b)P3 output | `ai_drafts/assets/fig_union_v02_shared_output_p3.png` |

身份色P1／P2／P3为红 `#E64B35`、蓝 `#4DBBD5`、绿 `#00A087`；彩色星号GT，白叉配深色细描边为预测。取消图内头框标签文字和GT／预测长连线。

## 来源与交接

真实数据来自 `results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json`；原case／RGB和归档图只读。支持图共用magma色阶，输出热图共用turbo色阶；暗化mask保留亮度15%，输出50%RGB＋50%热图颜色。模型预测、GT和索引直接取case，未重新运行模型。

脚本：`code/scripts/render_union_figure.py`；配方：`generation_prompts/fig_union_v02_recipe.md`。当前候选保持 `fig:union`，采用后需要将英文图三的图片路径和caption同时替换为本版，两组新面板与原四行四列caption对应不同。

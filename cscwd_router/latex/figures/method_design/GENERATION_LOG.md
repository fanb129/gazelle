# AI 草案生成与审阅记录

日期：2026-11-27。框架当前阶段 FRAMEWORK-V08，讨论入口 **fig_framework_v08.png**／SVG；v01–v08 均为 **Draft**。v07 审核记录保留，最新精简对应见 `FRAMEWORK_V08_CHANGES.md`。

## 实际生成

v01–v07 使用内置 `image_gen.imagegen`。首次从英文规格生成，后续以前一版 PNG 为编辑目标，原图字节均保留。v08 按真实素材与精简模块要求新建原生 SVG／PNG 重排，配方与来源单独登记。

| 版本 | 实际提示词 | 输入参考／目标 | 输出 | 本版变化 |
|---|---|---|---|---|
| v01 | `generation_prompts/fig_framework_v01.txt` | 新图生成，无工具输入参考图 | `ai_drafts/fig_framework_v01.png` | 建立总览、Router、回填三面板 |
| v02 | `generation_prompts/fig_framework_v02.txt` | v01，图像编辑目标 | `ai_drafts/fig_framework_v02.png` | 深层 8/11 先回填；特征库移至下方；增加匹配的 F5／S 端口和头框坐标输入 |
| v03 | `generation_prompts/fig_framework_v03.txt` | v02，图像编辑目标 | `ai_drafts/fig_framework_v03.png` | F5 从 block-5 单独分支；补齐特殊 token 支路；回填经四层特征库再进入 projection |
| v04 | `generation_prompts/fig_framework_v04.txt` | v03，图像编辑目标 | `ai_drafts/fig_framework_v04.png` | 按审核重排：显式 Router、共同分数／mask、整数预算、三行公式、同坐标 5×5、逐人计算组 |
| v05 | `generation_prompts/fig_framework_v05.txt` | v04，图像编辑目标 | `ai_drafts/fig_framework_v05.png` | 补 predictor 三输出与 head priority 来源；修正四层网格到 Repeat 的唯一路径 |
| v06 | `generation_prompts/fig_framework_v06.txt` | v05，图像编辑目标 | `ai_drafts/fig_framework_v06.png` | 补头框坐标独立输入箭头，前段特征线移至输入框外 |
| v07 | `generation_prompts/fig_framework_v07.txt` | v06，图像编辑目标 | `ai_drafts/fig_framework_v07.png` | 删除 raw token 到 Router 的多余竖线，保留 F5／头框两路入口 |
| v08 | `generation_prompts/fig_framework_v08_recipe.md` | v07 三面板＋真实 VAT 三人 case | `ai_drafts/fig_framework_v08.png`／SVG | 保留 a／b／c；(b)合并路由算子，(c)删除公式；输入、support、输出均用真实案例 |

生成原始文件位于 `/Users/fanb/.codex/generated_images/01a213bf-43da-7a71-bec2-1090b7729fe2/`，原始 basename 和 SHA 登记在 `ASSET_MANIFEST.json`。项目交接使用本目录副本。

风格参考为本地 MM PDF 第 4 页图 3，目视采用“总览＋模块细节”、白底、浅色块、细箭头的组织；该 PDF 没有作为 imagegen 图片参数上传。真实案例机制图用于核对语义与后续定性图，不是 AI 编辑底图。

## 首轮文字与机制审阅（v01–v03 历史）

首轮逐版查看生成结果，v03 的结构与接口记录如下；连线和符号的后续修订以审核落实表为准：

- 全图 dense prefix、block-5 路由点和单条 sparse suffix；输入为 RGB＋真实头框。
- 中层场景、头部区域池化、头框坐标和相对几何；逐人 softmax→pointwise max→预算内优先项→一次 Top-K。
- K50 的 512/1024 空间预算，另保留 5 个特殊 token；selected patches 保持原始 RoPE。
- raw block-5 激活回填、两个深层取样点 8/11、归一化和四层 2/5/8/11 特征库；逐人 decoder 的头框条件接口。
- S 与 F5 使用匹配命名端口；独立 3×512 与共享 512 标为空间槽位。
- 概念输入、support 与回填缩略网格标 Schematic；图中保留 Draft。图内未添加实验曲线、精度或速度倍数。

PPT 连接规范额外明确两个实现细节：scatter 与 Gather 复用同一 S；Router 输入 F5 已归一化，而未选位置回填源是归一化前 raw block-5 激活。回填面板重画时使用 `T_l`／`F_l=LN(T_l)`，与正文符号统一。

## 首轮缩小检查（v03 历史）

- 原图尺寸：1683×935 px；宽 178 mm 时约高 98.9 mm。PPT 预留 178×105 mm，增加文字与连线留白。
- 使用 `ai_drafts/fig_framework_v03_print_check.html` 在浏览器检查双栏 178 mm 与单栏 86 mm；两张图均成功加载。DOM 实测显示尺寸分别为 672.75×373.75 CSS px、325.04×180.57 CSS px；已查看整页截图。
- 双栏主流程、三面板关系与颜色可辨。Router 左侧小标签、总线长字和 ViT-L 索引在缩小后偏小：人工重画正文采用 9–10 pt，辅助注至少 7.5 pt；删除冗长总线标签，将 ViT-L 索引移入图注，并给条件模块增宽。
- 单栏完整图不采用；单栏需拆面板并重新排字。保留对照 HTML，可本地直接打开，无需运行模型。

## 交接

当前可讨论图：`ai_drafts/fig_framework_v07.png`。新版 PPT 采用 35.6×23.8 cm 画布，最终双栏约 178×119 mm。配套图规划、PPT 规范、标签、连接表、三行公式、中英 caption 已按审核同步。新版栏宽检查入口为 `ai_drafts/fig_framework_v07_print_check.html`；实测尺寸与审核结论登记在 `REVIEW_RESPONSE.md`。

v07 缩小检查：1536×1024 px 原图；双栏显示 672.75×448.5 CSS px，单栏 325.04×216.69 CSS px。两图成功加载并目视整页截图；采用双栏，PPT 按 9–10 pt 正文重排条件小字，单栏拆面板。回填源／结果的青绿坐标按 5 行逐格复查，记录在审核落实表。

稳定 ID 为 `fig:framework`，对应中文 `FIG_ROUTING_OVERVIEW`；独立真实图使用 `fig:union`，对应 `FIG_QUERY_UNION`。本轮不改中文正文与英文模板。`ppt_sources/` 和 `final/` 等待人工重绘稿；确认后登记 Approved 与最终 PDF／SVG／PNG 路径。

## 2026-11-27 · FIG-MOTIVATION-V1：新增引言图一候选

- 使用内置 `image_gen.imagegen` 新图生成，无工具输入参考图；实际英文提示词保存于 `generation_prompts/fig_motivation_v01.txt`，项目图为 `ai_drafts/fig_motivation_v01.png`。
- 上部使用同一场景的两个人物查询，紫色区域表达查询相关 support；下部用一个全图 prefix 对照全 token 深算和人物条件选择后的共享 sparse suffix。图内标 Draft／Schematic，数字仅使用实际空间预算 1024／512。
- 审阅确认 prefix 覆盖全图，查询在深层执行前控制选择，特殊 token 数量在 caption 另行说明。网格为缩略示意；PPT 按同一 8×8 母组复制，统一行列。
- 输出包含动机图 PPT 指南、中英 caption、更新的图计划。上部正式重画可采用既有便携 case 的两个人物真实 support；原始 GT／预测来源保持可追溯。
- 若独立动机图采用为图一，框架及真实定性图的显示编号由正文会话顺延；语义 ID 保持 `fig:motivation`／`fig:framework`／`fig:union`。
- 原图 1224×1285 px；浏览器按 86 mm 显示为 325.04×341.23 CSS px，已查看整页缩小效果。两层关系可辨；PPT 用短标题、缩短结语并按 9 pt 重排下半部标签，网格统一母组。预览页为 `ai_drafts/fig_motivation_v01_print_check.html`。

## 2026-11-27 · FIG-MOTIVATION-V2：Router 主导与真实照片重排

- 用户反馈：重点展示 Router，参考 MM 图；使用本地真实实验图片裁剪。查看 MM 第 1 页图 1 及对应 `teaserV2.pdf`，沿用上下流程、两端真实照片和新增模块居中的组织。
- 本版按指定的真实素材裁剪与重排生成原生 SVG／PNG，脚本为 `cscwd_router/code/scripts/render_intro_router_figure.py`，配方在 `generation_prompts/fig_motivation_v02_recipe.md`。v01 文生图保留为历史草案。
- 当前输出 `ai_drafts/fig_motivation_v02.png`／SVG。下行紫色 Router 为最大模块，内部标 Support＋Top-K；头框查询接 Router，真实 support 放其下方，右端放实际深层执行选区。上行为全 token 执行范式对照。
- RGB 来自 `final_inframe3_seed0/assets/vat_multi_00.jpg`；support／mask／索引取对应 case 的 `predictions.independent[person=0]`。核对 mask 32×32、512 个选中位置，索引集合一致，RGB／case SHA 与 manifest 一致。
- 头框裁剪像素 `[507,64,636,207]`；分别保存 head／support／selected 三张可用于 PPT 的真实素材。原生尺寸 86×75 mm，PNG 600 dpi，所有文字至少 7.5 pt，边界检查通过；Router 为 11 pt。图计划、PPT 指南和 caption 同步，状态 Draft。
- 已在浏览器查看 `ai_drafts/fig_motivation_v02_print_check.html` 整页截图；SVG 成功加载，86 mm 内容宽约 325.04 CSS px。真实人物、头部裁剪、中心 Router 及下方 support 在单栏中关系清楚。

## 2026-11-27 · FRAMEWORK-V08：真实图片与必要模块

- 用户要求换成真实图片，并明确总体与 v07 相近、仍保留 a／b／c，只精简内部。新建 `render_framework_figure.py`，(a)保留共享编码／Gather／路由／回填／解码主线，(b)合并条件与投影子步骤，(c)保留位置回填示意并删除公式。
- (b) 保留合并的人物条件、共享 predictor、三个真实 support、Max-union + Top-K 和 K=512；特殊 token、RoPE、projection 与恢复公式由 caption 及正文说明。(a) 中同一 S 连 Gather 和 restore，原始中层激活沿蓝线回填。
- 输入仍为 `vat_multi_00.jpg`，数据改用同 case 的 `predictions.union`，三幅 support 与三个预测热图来自同一共享路径。核对逐位置 max、512 个共同位置和索引一致，色阶与身份色统一。
- 当前输出 `ai_drafts/fig_framework_v08.png`／SVG；178×103 mm，PNG 600 dpi；文字至少 8.5 pt，文字画布／模块边界检查通过。(c)三个5×5网格的青绿坐标一致。另存七张真实 support／heatmap／mask 素材，原 v07 与其 PPT 指南保留。
- 图计划、caption、PPT 规范和重排配方同步。稳定 ID 保持 `fig:framework`，原 (a)/(b)/(c) 引用分工不变。
- 浏览器按178 mm查看真实三面板 SVG，内容显示672.75×389.28 CSS px，已目视检查整页；(a)主流程、(b)合并路由步骤、(c)无公式的蓝绿格点回填均保持对应。

## 2026-11-28 · MOTIVATION-ASSET：补齐(a)全网格图片

- 原(a)右端1024 patches照片的网格与查询框只嵌在整图中，本轮补充 `ai_drafts/assets/fig_motivation_v02_full_grid_p1.png`／SVG，便于PPT使用。
- 复用与原面板相同的照片绘制函数、32×32网格、白线透明度与红色查询框；PNG为1200 dpi（803×451 px），SVG保留网格与头框矢量。
- 检查33条横边界和33条竖边界、单张真实RGB及无文字标签；已目视独立PNG。原动机图整张PNG／SVG的SHA保持不变。素材表、重排记录与资产清单同步。

## 2026-11-28 · MOTIVATION-ASSET：统一移除独立素材红框

- 按用户反馈，独立1024 patches素材去除红色头框，保留原照片与32×32白色网格，与其他PPT素材一致。
- 更新同名PNG／SVG、渲染脚本、素材说明与资产清单；目视检查通过，SVG不含红框绘制，整张动机图PNG／SVG的SHA保持不变。

## 2026-11-30 · FRAMEWORK-V09：参考MM图形状与图标

- 按用户反馈查看 `icassp2027/2026ACMMM/Figure/pipelineV2.pdf` 完整第1页，借鉴叠片特征、立体特征块、梯形和圆形操作符；用原生矢量生成v09，保留a／b／c与v08内部简化程度。
- 编码器前后段采用同向梯形，decoder用反向梯形；Gather用token收集符号，恢复用蓝绿叠片，Router用胶囊，条件用立体块，选择用六边形，Fill用圆形。同步Grid restoration、priorities、Indices S／Shared mask及热图标签，补同源头框到decoder的虚线。
- 输出主图PNG／SVG、八种形状的PNG／SVG图标页、七张真实素材与PPT替换对照；178×103mm、600dpi、最小8.5pt。case／RGB SHA、max-union、512个共同位置及索引检查通过；七张素材与v08逐字节相同，v08所有图像保持原SHA。
- 在浏览器按178mm检查主图与图标页，两张SVG成功加载，内容宽672.75 CSS px；主图高389.28 CSS px。查看最终整页截图，S连线避开Gather和恢复标签，模块文字边界通过。当前Draft，等待用户PPT重画确认。

## 2026-11-30 · SHARED-MASK-ASSET：真实共享选区照片

- 用户询问Shared mask实物图，补充 `fig_framework_v09_shared_selected.png` 与 `fig_framework_v09_shared_mask_large.png`，分别为768×432真实RGB选区图与1024×1024最近邻放大二值mask。
- 使用同一case的 `predictions.union.kept_masks[0]`，512/1024位置；逐像素核对选中RGB不变、未选RGB乘0.15，大mask缩回32×32与原mask一致。没有叠加头框；既有主图、图标页及素材SHA保持不变。PPT指南增加真实照片替换方法。

## 2026-11-30 · FRAMEWORK-V10：最终热图改为真实照片叠加

- 按用户指出(a)末端热图近黑，核对同一 `vat_multi_00::predictions.union.heatmaps` 的三个64×64真实预测。v09纯色热图仅有局部高响应，本版将原预测统一色阶映射后与原RGB各50%叠加。
- 输出 `ai_drafts/fig_framework_v10.png`／SVG、三个768×432 `fig_framework_v10_heatmap_overlay_p*.png`、并排预览和纯色热图；主图缩略图宽11.5mm并保持16:9。case／RGB、三个峰值和原始预测坐标保持归档结果；纯色热图与v09逐字节一致。
- v09全部输出保持原SHA；v10的b／c及(a)输出区之前的像素与v09逐像素一致。178×103mm、600dpi、最小8.5pt，文字边界与来源检查通过。
- 浏览器按178mm查看主图与并排预览，两张SVG加载成功；宽672.75 CSS px，分别高389.28／151.18 CSS px，已查看整页截图。指南、caption、图计划和资产清单同步，当前Draft。

## 2026-11-30 · FIG-UNION-V02：图三MM式精简与PPT素材

- 按用户需求解释原图四行／四列和右下角七行文字。确认第三行前三图为独立mask、底行三图为共享输出，重排时拆为明确的两组；查看MM论文第7页图4及原图源，借鉴共用行列标签和紧密对齐方式。
- 新增 `render_union_figure.py`，生成单栏86×70mm `ai_drafts/fig_union_v02.png`／SVG。上部三列两行采用independent的support／mask；下部采用union的共同mask和三个输出，保留彩框、GT星与预测叉，移除输入重复行、逐格标题、L2／p(in)、连线和右下角说明段。
- 导出十张1200dpi独立PNG，提供PPT17.2×14cm的坐标、字号与素材清单；正文图注和图计划同步为候选。按空格统计的图中文字项由148降为26，图片15张减至10张。
- 核对case／RGB SHA、逐位置max、三个独立512预算和共享512／索引、原始预测峰值及坐标；原归档图与v10方法图全部输出SHA保持。浏览器按86mm查看SVG，加载成功，显示325.04×264.56 CSS px；查看完整截图，最小7.5pt和文字边界通过。当前Draft，英文稿及用户PPT保持原版。

## 2026-11-30 · FIG-UNION-V03-ASSETS：按四例四阶段交付16张素材

- 用户修正实验图目标：展示四个不同输入，包含单人与多人；四行固定为Input＋queries、Learned support、Shared mask、最终热图，多人最终热图同图显示，只准备16张素材。当前方案改为素材包，v02完整排版作为历史保留。
- 选择gf_single_00、vat_single_00、vat_single_01、vat_multi_01四个不同输入，查询数1／1／1／3；逐例使用真实union分支的support、共同512 mask与最终逐人预测。多人热图以人物颜色层合在一张原图，叉号为原始预测位置。
- 输出 `ai_drafts/fig_union_v03_materials/` 恰好16张1024×576无标题PNG及同名ZIP，按r行号／c列号命名。全图不裁剪，保留纵横比，第一例需要时左右留白。内部QA拼图仅位于临时目录。
- 逐张查看16张素材，核对四个RGB SHA互异、case／RGB SHA、pointwise max、512 mask／索引、预测峰值、PNG尺寸及ZIP恰好16项且逐文件相同。原始GT／预测与既有图稿保持；素材索引、候选图注和清单同步，英文稿及用户PPT未改。

## 2026-12-01 · FIG-UNION-V03-TRIM：移除第一列白边

- 按用户要求移除第一列四张素材左83px／右84px的人工白边，同名更新为857×576。裁去部分仅为补白，完整画面、头框与热图像素逐一保持。
- 导出脚本与素材指南同步，ZIP仍包含16张PNG。对照旧图内容矩形逐像素检查通过；其他12张PNG的SHA保持不变，目视输入／热图确认无白边。

# fig:motivation · 引言图一布局与 PPT 重绘

日期：2026-11-27。阶段 FIG-MOTIVATION-V1。当前草案 `ai_drafts/fig_motivation_v01.png`，状态 **Draft**；实际英文提示词为 `generation_prompts/fig_motivation_v01.txt`。本文件的素材路径以 `method_design/` 为基准。

## 一个核心点

**同图不同人物需要不同空间证据，人物条件应参与深层计算分配。**

引言图表达“为什么要这样分配计算”；v07 框架图继续解释 Router、共享后段、回填及解码的实现。建议动机图在引言“空间路由需要响应具体人物需求”段附近出现，稳定 ID 为 `fig:motivation`。若将它排为图 1，框架及真实定性图的显示编号由中文／英文排版顺延。

## 两层布局

| 区域 | 怎么画 | 读者应看懂什么 |
|---|---|---|
| (a) 上半部 | 两个相同场景，并排分别突出 P1、P2 头框；紫色 support 区域随查询改变 | RGB 相同，人物查询改变所需的空间证据 |
| (b) 下半部 | 左侧一个蓝色全图 prefix，右侧上下对照全 token 路径和人物条件路由；后者由 Person queries 控制 Select K，再进入一条 shared sparse suffix | 全图前段照常执行；人物条件决定哪些位置继续深层更新 |

上／下两支为替代路径的对照；绘制时可在对照区域标 `Alternative deep routes`，避免读成同时运行的两个后段。数量只写 1024 与 K=512 个空间 patch；5 个特殊 token 另计，放 caption。

## PPT 画布与配色

- 建议最终单栏宽 **86 mm**、高约 **90 mm**；PPT 使用 **17.2×18 cm** 页面，50% 缩小。模块文字 18 pt（最终 9 pt），辅助标签至少 16 pt（8 pt）。
- 上半部约 48%，下半部约 48%，中间留分隔空白。两张场景图等宽、同一裁切范围；只更换查询框与 support 叠层。
- P1 珊瑚色 `#D95A49`，P2 蓝色 `#358BCB`；support／条件为紫色 `#7946AE`；prefix 为浅蓝 `#DCECF9`；深层更新为青绿 `#248C79`；仅保留中层的格点用浅灰。
- 主图用简单矩形、网格与直角箭头，图例只留 Deep update／Intermediate only。PPT 可缩短小标题与结语，让标签保持字号。

## 按区域绘制

### (a) 查询改变证据

当前 AI 图为人物与场景的机制示意。正式论文优先从 `../final_inframe3_seed0/vat_multi_00_mechanism.png` 对应便携 case 提取真实同图两人查询与 support，建议先看原 P1／P3 两个查询；保留原身份标签和同一色彩映射。出处为 `../../../results/QUALITATIVE_FIGURES.md` 及 `../../../results/final_visualizations_inframe3_seed0/manifest.json`。

正式重排时，两张底图使用同一 RGB，人物与背景逐像素一致；support 使用归档数组。真实 GT／预测若出现，沿用归档坐标与符号。概念图中的紫色色块只用于确认布局。

推荐短标题 `Query-dependent evidence`；两幅图分别标查询人物；下方一句 `Same image, different support`。不必把整张四行真实机制图缩进引言。

### (b) 编码深度分配

1. 左侧满蓝网格标 Full-image prefix，所有位置均有中层特征。
2. 上支为 Full-token path：全部位置继续深算，标 1024 spatial patches，接 Dense suffix。
3. 下支为 Person-conditioned route：Person queries→Select K，prefix 特征同时进入 Select K；选中格进入 Shared sparse suffix，标 K = 512 patches。
4. 网格画成相同 8×8 母组，稀疏示意可用左上与右下两块共 32 格青绿，其余灰色；格点只作缩略示意，真实是 32×32 网格。两个分离的选区表达多人需求在同一预算中协调。
5. 灰色格表示该位置只保留中层激活；prefix 始终处理全图。解码、原位回填与具体 max／Top-K 细节由 v07 方法图说明。

## 英文标签

实际 AI 草案标签：

- `(a) Different queries, different evidence`
- `Query P1`、`Query P2`、`Same image; query-dependent support`
- `(b) Allocate deep computation`
- `Full-image prefix`、`Full-token path`、`1024 spatial patches`、`Dense suffix`
- `Person-conditioned route`、`Person queries`、`Select K`、`K = 512 patches`、`Shared sparse suffix`
- `Deep update`、`Intermediate only`
- `Full-image encoding first; query-aware deep processing`
- `Draft`、`Schematic`

PPT 可采用更短结语 `Query-aware deep processing`，并在 caption 交代全图 prefix，以提高单栏可读性。

## 重绘顺序与分组

先画两个共享同一底图的场景组 `A_Query1`／`A_Query2`，再加身份框和 support 叠层；下半部按 `B_Prefix`、`B_FullToken`、`B_Selection`、`B_SparseSuffix` 分组。先铺连线、后放盒子与文字，查询控制箭头用紫色。三组网格从同一个母组复制，统一行列与比例。

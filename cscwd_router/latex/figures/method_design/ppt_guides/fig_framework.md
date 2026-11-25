# fig:framework · PPT 重绘规范

日期：2026-11-26。状态 **Draft**。当前参考 `ai_drafts/fig_framework_v03.png` 的分区与配色，按本文的数据连接表重绘；相对设计路径以 `method_design/` 为基准，源码路径以仓库根目录为基准。

## 1. 画布、文字与输出尺寸

- PPT 自定义页面：**35.6 × 21.0 cm**，白底。最终双栏宽 **17.8 cm**、高约 **10.5 cm**，整体缩小 50%。
- Arial 或 Aptos；数学符号用 Cambria Math。面板标题 22 pt（最终 11 pt），模块名 18–20 pt（9–10 pt），辅助标签 **至少 15 pt**（7.5 pt）。正文尽量 18 pt。
- 主图不能直接压至单栏 8.6 cm；单栏时拆分面板并重排。已做 178 mm／86 mm 浏览器对照；重画时删除冗长总线标签，将 ViT-L 索引移入 caption，增宽 Router 条件模块，给正文标签让出空间。
- 线条 1.4–1.8 pt（最终 0.7–0.9 pt），箭头等尺寸；圆角半径不超过 0.15 cm。模块内边距至少 0.15 cm。
- 重绘终稿先导出 PDF／SVG，必要时附 300 dpi 以上 PNG。人工确认后才放入 `final/`。

## 2. 颜色与编码

| 用途 | 填充 | 描边／文字 |
|---|---|---|
| Dense prefix／中层回填 | `#DCECF9` | `#3B6C98` |
| Sparse suffix／选中深层激活 | `#D9F2EB` | `#248C79` |
| Router／索引 | `#EBDDFA` | `#7946AE` |
| Fusion／decoder | `#FCE6CB` | `#BA8042` |
| 特殊 token／头框总线 | `#F1F2F4` | `#626975` |
| P1 / P2 / P3 身份 | 白底 | `#D95A49` / `#358BCB` / `#289B73` |
| 通用数据箭头／正文 | — | `#252B34` |

人物颜色只表示身份；青绿表示深层计算，蓝色表示前段／回填。support 网格的强弱用同一紫色色阶，人物色用于边框和名字。小网格是概念缩略图，统一标 **Schematic**。

## 3. 分区和几何布局

坐标以 PPT 左上角为原点，单位 cm；允许为字号微调 0.2–0.4 cm。

| 区域 | x, y, w, h | 绘制内容 |
|---|---|---|
| (a) 总览 | 0.3, 0.3, 35.0, 11.0 | 上部单路径，下部特征与头框两条总线 |
| (b) Router | 0.3, 11.6, 22.6, 9.1 | 线索→逐人 support→max→优先项→一次 Top-K；底部槽位对比 |
| (c) 回填 | 23.2, 11.6, 12.1, 9.1 | 两个源网格→一个完整网格；下部两行公式 |

### (a) 一条共享编码路径

主流程中心线 y≈5.1，模块高约 2.5–3.0：

| 模块 | x 范围 | 形状和文字 |
|---|---|---|
| 输入 | 0.7–5.0 | 图片矩形＋三个头框，概念图下标 Schematic；正式重画可用真实原图，保留案例来源 |
| Dense prefix | 5.8–9.7 | 浅蓝矩形，Blocks 0-5、1024 spatial patches |
| Gather | 10.5–12.3 | 白色小矩形；输出为少量青绿方块＋省略号 |
| Sparse suffix | 15.5–19.3 | 浅绿矩形，Blocks 6-11、512 spatial patches |
| 回填 | 19.9–23.2 | 白色矩形，Scatter + intermediate fill；then normalization |
| Fusion＋decoder | 24.0–30.0 | 两个橙色相邻矩形 |
| 输出 | 30.6–35.0 | 三张小热图、P1/P2/P3；Per-person heatmaps；VAT: in/out |

在 dense 与 suffix 上方用同一括号及雪花标 Frozen DINOv3。用 **patch token 实线** 从 prefix→Gather→suffix；**特殊 token 灰色支路** 从 prefix 原始输出→suffix，旁注 + 5 special tokens；**紫色短端口** Indices S (b)→Gather，三者互不合并。

prefix 原始 block-5 patch 激活另走上方绕行线到回填框，标 Unselected: block-5 activations。这条线从归一化前的 token 分支取值。

下方 y≈8.2 是四层特征线：block 2、block 5 和回填后 block 8／11 汇入四层特征库。四张等大网格标 2 / 5 / 8 / 11；特征库→Raw concat + projection→Per-person decoder。回填框不再直接另连 projection。不要把 block 8 的稀疏序列直接接入特征库。

下方 y≈10.0 为头框总线；同一个输入头框集合提供 Router 与 decoder 的条件。头框线不接到“中层场景特征”端口。ViT-L 索引放右下短注或 caption。

### (b) 逐人条件与共同预算

从左到右五组，对齐中心线：

1. 左侧宽约 5.5：一个小 F5 网格分别连 Scene projection 和 Head-region pooling；GT head boxes 同时连池化位置、Head appearance + box coordinates 和 Relative geometry。
2. 宽约 2.5 的 Support predictor；三个输入投影相加、tanh 后评分，不需要把逐层卷积结构全部展开。
3. 三张竖排 support 缩略网格 P1/P2/P3，分别表示空间 softmax。softmax 在人物内，不能在人物间做。
4. Pointwise max；公式 `u(p) = max_i s_i(p)`。旁边加法圆接入 Head + escape priority；标 Within K。
5. Top-K once；标 `K = 512 / 1024`；输出 Indices S，接 (a) Gather。可用匹配端口代替跨面板长线。

底部用虚线圆角框对比三个独立序列条与一个共享序列条：Independent: 3 x 512 suffix patch slots；Shared: 512 suffix patch slots。这里统计每个后段 block 的空间槽位，不写端到端加速倍数。

### (c) 回填是逐位置替换

选中网格用青绿格点，未选位置底图用浅蓝满格；输出图在**相同选中位置**画青绿，其余位置浅蓝。两个网格用相同 5×5 或 6×6 缩略格，选中位置严格对应，不要求缩略格数量恰好为 512。

下部公式使用归一化前的符号：

```text
T_l(p) = deep_l(p),  p in S
T_l(p) = route(p),   p not in S
F_l = LN(T_l),       l in {8, 11}
```

将标题写 Before normalization，或在公式末直接写第三行。route(p) 是 **raw block-5 patch activation**，不是 Router 的归一化输入 F5；每个深层取样点都使用相同的 block-5 回填底图。

## 4. 必须落实的数据连接表

| 起点 | 终点 | 内容 |
|---|---|---|
| RGB | dense blocks 0–5 | 全图 1024 patches＋5 特殊 token |
| raw block-5 patches | Gather | 全部路由层 patch，随后按 S 收集 |
| normalized F5 | Router scene、head pooling | 场景／人物条件；F5 直接分支，不从四层合并总线取值 |
| GT head boxes | Router 与 decoder | 头部池化位置、坐标、相对几何、预算内优先项、decoder 头部位置嵌入 |
| per-person softmax support | pointwise max | `u(p)=max_i s_i(p)`；选择前不再归一化 |
| u 与 head／escape priority | Top-K | 固定 K；优先项不在 Top-K 后额外追加 |
| S | Gather 与 scatter | 同一套空间索引 |
| selected raw patches 与对应 RoPE | shared suffix | 同一原空间位置，不能重新编号为连续空间坐标 |
| 5 prefix special tokens | shared suffix | 单独保留，不计入 512 |
| selected deep outputs 8／11 | 各自 scatter＋fill | 两个深度分别回填 |
| raw block-5 patches | 各自未选位置 | 中层回填后再 LN |
| normalized maps 2／5／8／11 | concat＋projection | 同一编码、同一 32×32 网格，通道拼接 |
| 逐人复用的多层特征＋头框嵌入 | decoder | 共享权重的逐人实例，不是多人共享一个预测 |
| decoder | heatmap／VAT in-out | 推理输出 |

## 5. 全部英文标签

| 区域 | 标签原文 |
|---|---|
| 面板与状态 | (a) One shared encoder path; (b) Person-conditioned routing (Schematic); (c) Full-grid reconstruction (Schematic); Draft |
| 输入 | RGB + GT head boxes; 512 x 512; Schematic; P1; P2; P3 |
| 编码 | Frozen DINOv3; Shared dense prefix; Blocks 0-5; 1024 spatial patches; Gather; Selected patches + original RoPE; + 5 special tokens; Shared sparse suffix; Blocks 6-11; 512 spatial patches |
| 回填与特征 | Unselected: block-5 activations; Scatter + intermediate fill; then normalization; Block 2; Block 5; Restored 8 / 11; Feature bank; 32 x 32 each; 2; 5; 8; 11 |
| 可选总线标签 | Feature bus; GT head boxes bus; GT head boxes (P1 / P2 / P3) |
| 接口 | Indices S (b); F5 -> (b); Indices S -> Gather (a); Mid-layer scene F5; 32 x 32 |
| 条件 | Scene projection; Head-region pooling; Head appearance + box coordinates; Relative geometry; Support predictor; Spatial softmax per person |
| 选择 | Pointwise max; u(p) = max_i s_i(p); Head + escape priority; Within K; Top-K once; K = 512 / 1024 |
| 槽位 | Independent: 3 x 512 suffix patch slots; Shared: 512 suffix patch slots |
| 回填细节 | Selected: deep activations; Unselected: route-layer activations; Restore positions, then norm; Before normalization |
| 解码输出 | Raw concat + projection; Per-person decoder; Per-person heatmaps; VAT: in/out |
| 索引短注 | All feature grids: 32 x 32; Block indices are 0-based; ViT-L: route after 11; taps 5/11/17/23 |

## 6. 图层与分组

底层为白底和面板边框；其次放总线／跨模块连接；再放模块、网格与文字；最高层放身份框和端口。连线穿过时不加交点；真正分支才用实心小圆点。

选择窗格中分组名：`A_Input`、`A_Prefix`、`A_Gather`、`A_Suffix`、`A_Fill`、`A_FeatureBank`、`A_Decoder`、`A_Output`、`B_Cues`、`B_Support`、`B_UnionSelect`、`B_Slots`、`C_Reconstruction`。同一网格内部先分组，再与标题组合。人物条件按 P1/P2/P3 三套复制；不要复制 backbone。

## 7. 对照源码

- `gazelle/routing/router.py`：头区均值池化，4 维归一化头框，6 通道 `[dx,dy,|dx|,|dy|,w,h]`，空间 softmax；`u + 3 H + 2 E` 排序；一次 Top-K 并排序索引。默认 escape=8。
- `gazelle/routing/backbone.py`：`forward_prefix`／`forward_suffix`、`gather_rope`、`scatter_patch_tokens`。
- `gazelle/routing/model.py`：中途路由路径和冻结 backbone；`gazelle/model.py:forward_from_features`：逐人特征、拼接、位置／head embedding、热图与 in/out。
- `gazelle/routing/losses.py`：训练时 GT 热图监督 soft support 的目标区域覆盖；主图省略训练分支。
- `cscwd_router/code/stag/conditional.py`：组件消融的条件开关；主图画 full。

## 8. 人工导出前检查

在最终宽 178 mm 的页面上查看主流程与细注；模块正文至少 9 pt，次要短注至少 7.5 pt。确认数据连接表逐行有对应箭头或匹配端口，回填两个深层图均归一化后才进入特征库。图注使用 `fig:framework`；真实例图保留 `fig:union`。确认前的任何 AI PNG 都保留 Draft。

# fig:framework · PPT 重绘规范

日期：2026-11-26。状态 **Draft**。按 `REVIEW_V03.md` 修订；当前参考 `ai_drafts/fig_framework_v07.png`，逐项落实情况见 `REVIEW_RESPONSE.md`。相对设计路径以 `method_design/` 为基准，源码路径以仓库根目录为基准。

## 1. 画布、文字与输出尺寸

- PPT 自定义页面：**35.6 × 23.8 cm**，白底。最终双栏宽 **17.8 cm**、高约 **11.9 cm**，整体缩小 50%；增加的高度用于条件分支、选区和三行公式。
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
| (a) 总览 | 0.3, 0.3, 35.0, 12.5 | 一条编码路径；显式 Router；紧凑四层网格；逐人计算组 |
| (b) Router | 0.3, 13.1, 23.3, 10.4 | 三路条件→逐人 support→max→共同分数→优先项→Top-K→共同 mask |
| (c) 回填 | 23.9, 13.1, 11.4, 10.4 | 同尺寸三个 5×5 网格、同一 S 端口、三行 raw／LN 公式 |

### (a) 一条共享编码路径

主流程中心线 y≈5.8；Router 与四层网格安排在 y≈9.5：

| 模块 | x 范围 | 形状和文字 |
|---|---|---|
| 输入 | 0.5–5.3 | 示意图＋三个头框；RGB + GT head boxes、512 x 512、Schematic |
| Dense prefix | 5.9–9.9 | 浅蓝矩形，Blocks 0-5、1024 patches |
| Gather | 10.6–12.6 | 白色矩形；输出 patch 条及 Original RoPE |
| Sparse suffix | 16.1–20.2 | 浅绿矩形，Blocks 6-11、512 patches |
| 回填 | 20.6–23.3 | Scatter + fill；then LN |
| Router | 9.9–17.3，y≈9.5 | 紫色大模块 Person-conditioned router (b) |
| 四层网格组 | 18.3–25.8，y≈9.5 | 2/5 蓝色，8/11 蓝绿混合；不再另画 FEATURE BUS |
| 逐人计算 | 23.4–35.2 | Repeat per person→Concat + projection→Head-box embedding + decoder→三个输出 |

在 dense 与 suffix 上方用雪花标 Frozen DINOv3。patch 实线为 prefix→Gather→suffix；特殊 token 灰色支路为 prefix→suffix，旁注 + 5 special tokens。显式 Router 接收 normalized F5 和 GT head boxes，仅输出紫色 Indices S，分支到 Gather 与 Scatter + fill。F5 盒从 prefix 接入，不能悬空；raw token 不直接额外进入 Router。

prefix 原始 block-5 patch 激活另走上方绕行线到回填框，标 Unselected: block-5 activations。这条线从归一化前的 token 分支取值。

用细线把 prefix 的 2/5 和回填后 8/11 接入同一四层网格组。2/5 为蓝色满格；8/11 为蓝绿混合格，体现未选位置回填。Router 不能连到该组；回填不能绕过该组直接连 Repeat。细线绕开输入框，交叉处无连接点。

四层网格组→Repeat per person→Concat + projection→Head-box embedding + decoder。橙色 Per-person computation 外框从 Repeat 开始，包含 projection 和 decoder；同图共享编码不表示 projection 已共享计算。GT head boxes 用薄线或匹配命名输入供 Router 与 decoder，不再画粗头框总线。ViT-L 索引只放 caption。

### (b) 逐人条件与共同预算

从左到右五组，对齐中心线：

1. 左侧宽约 5.5：一个小 F5 网格分别连 Scene projection 和 Head-region pooling；GT head boxes 同时连池化位置、Head appearance + box coordinates 和 Relative geometry。
2. Shared support predictor；三路输入投影相加、tanh 后评分。Scene projection、Head appearance + box coordinates、Relative geometry 各有清晰箭头，外观框与 predictor 间留足画箭头的间距。
3. predictor 的输出干线分三条箭头进入 P1/P2/P3 网格左边缘；身份标签放网格上方，不遮箭头。这表示同一 predictor 逐人应用。三张图分别连 max，Spatial softmax per person 标在其下。
4. Pointwise max，公式 `u(p) = max_i s_i(p)`；之后画 Shared support u 紫色分数网格。GT head boxes 分支接 Head priority，独立 Fixed escape positions 接同一加法圆，标 Within K。
5. Top-K once；分两行写 `K = 512`、`50% of 1024 patches`。后接青绿／白色 Shared mask S，输出 Indices S，在 (a) 同时控制 Gather 与 scatter。

底部用虚线圆角框对比三个独立序列条与一个共享序列条：Independent: 3 x 512 suffix patch slots；Shared: 512 suffix patch slots。这里统计每个后段 block 的空间槽位，不写端到端加速倍数。

### (c) 回填是逐位置替换

三个网格全部 **5×5**，每个都是 6 条竖边界和 6 条横边界。选中深层网格与输出网格的青绿位置严格对应：1-based `(1,2)、(2,4)、(2,5)、(3,1)、(4,3)`。源深层其余格白色；raw route 底图 25 格蓝色；输出其余格蓝色。该位置示意不按真实保留数量等比绘制，标题标 Schematic。

紫色 Indices S 接回填操作，与 Gather 使用同一 S；不能只按颜色猜测替换位置。

下部公式使用归一化前的符号：

```text
T_l(p) = deep_l(p),   p in S
T_l(p) = T_r(p),      p not in S
F_l = LN(T_l),        l in {8, 11}, r = 5
```

标题写 Scatter, then normalize (Schematic)。`T_r(p)` 是 raw block-5 patch activation，F5 是归一化后输入；每个深层取样点使用同一份 `T_r`。最终 LN 一行必须显示。

## 4. 必须落实的数据连接表

| 起点 | 终点 | 内容 |
|---|---|---|
| RGB | dense blocks 0–5 | 全图 1024 patches＋5 特殊 token |
| raw block-5 patches | Gather | 全部路由层 patch，随后按 S 收集 |
| normalized F5 | Router scene、head pooling | 场景／人物条件；F5 直接分支，不从四层合并总线取值 |
| GT head boxes | Router 与 decoder | 头部池化位置、坐标、相对几何、预算内优先项、decoder 头部位置嵌入 |
| head pooling 与 GT head boxes | Head appearance + box coordinates | 两条独立输入；坐标箭头可走条件盒下方空白通道 |
| 三路 cue | Shared support predictor | scene／appearance+box／geometry 各一条箭头 |
| Shared support predictor | P1/P2/P3 support | 一条输出干线分三路；同权重逐人预测 |
| per-person softmax support | pointwise max | `u(p)=max_i s_i(p)`；选择前不再归一化 |
| GT head boxes／Fixed escape positions | Head priority／加法圆 | head 来源可见，escape 为独立固定位置；均在 Top-K 前 |
| Shared support u 与优先项 | Top-K→Shared mask S | 固定整数 K=512；优先项不在 Top-K 后额外追加 |
| S | Gather 与 scatter | 同一套空间索引 |
| selected raw patches 与对应 RoPE | shared suffix | 同一原空间位置，不能重新编号为连续空间坐标 |
| 5 prefix special tokens | shared suffix | 单独保留，不计入 512 |
| selected deep outputs 8／11 | 各自 scatter＋fill | 两个深度分别回填 |
| raw block-5 patches | 各自未选位置 | 中层回填后再 LN |
| normalized maps 2／5／8／11 | Repeat per person | 同一编码、同一 32×32 网格；先复制到人物维度 |
| repeated features | concat＋projection | 实测实现的 projection 随人物执行 |
| 逐人复用的多层特征＋头框嵌入 | decoder | 共享权重的逐人实例，不是多人共享一个预测 |
| decoder | heatmap／VAT in-out | 推理输出 |

## 5. 全部英文标签

| 区域 | 标签原文 |
|---|---|
| 面板与状态 | (a) Shared encoding and person-conditioned routing; (b) Person-conditioned routing (Schematic); (c) Scatter, then normalize (Schematic); Draft |
| 输入 | RGB + GT head boxes; 512 x 512; Schematic; P1; P2; P3 |
| 编码 | Frozen DINOv3; Shared dense prefix; Blocks 0-5; 1024 patches; Gather; Original RoPE; + 5 special tokens; Shared sparse suffix; Blocks 6-11; 512 patches |
| 回填与特征 | Raw block-5 activations; Scatter + fill; then LN; 2 / 5; 2; 5; 8; 11 |
| 主图核心模块 | Person-conditioned router (b); F5 (normalized block-5 features); GT head boxes |
| 接口 | Indices S; Mid-layer scene F5; 32 x 32 |
| 条件 | Scene projection; Head-region pooling; Head appearance + box coordinates; Relative geometry; Shared support predictor; Spatial softmax per person |
| 选择 | Pointwise max; u(p) = max_i s_i(p); Shared support u; Head priority; Fixed escape positions; Within K; Top-K once; K = 512; 50% of 1024 patches; Shared mask S |
| 槽位 | Independent: 3 x 512 suffix patch slots; Shared: 512 suffix patch slots |
| 回填细节 | Selected deep activations; Raw route activations; Restored activations T_l |
| 解码输出 | Per-person computation; Repeat per person; Concat + projection; Head-box embedding + decoder; P1; P2; P3; VAT: in/out |
| 索引短注 | All grids: 32 x 32; block indices: 0-based |

## 6. 图层与分组

底层为白底和面板边框；其次放总线／跨模块连接；再放模块、网格与文字；最高层放身份框和端口。连线穿过时不加交点；真正分支才用实心小圆点。

选择窗格中分组名：`A_Input`、`A_Prefix`、`A_Gather`、`A_Router`、`A_Suffix`、`A_Fill`、`A_FourGrids`、`A_PerPerson`、`A_Output`、`B_Cues`、`B_Support`、`B_UnionSelect`、`B_Slots`、`C_Reconstruction`。三个回填网格从同一个 5×5 母组复制，仅改填色；锁定位置后不再拉伸行列。人物条件按 P1/P2/P3 三套应用；不要复制 backbone。

## 7. 对照源码

- `gazelle/routing/router.py`：头区均值池化，4 维归一化头框，6 通道 `[dx,dy,|dx|,|dy|,w,h]`，空间 softmax；`u + 3 H + 2 E` 排序；一次 Top-K 并排序索引。默认 escape=8。
- `gazelle/routing/backbone.py`：`forward_prefix`／`forward_suffix`、`gather_rope`、`scatter_patch_tokens`。
- `gazelle/routing/model.py`：中途路由路径和冻结 backbone；`gazelle/model.py:forward_from_features`：逐人特征、拼接、位置／head embedding、热图与 in/out。
- `gazelle/routing/losses.py`：训练时 GT 热图监督 soft support 的目标区域覆盖；主图省略训练分支。
- `cscwd_router/code/stag/conditional.py`：组件消融的条件开关；主图画 full。

## 8. 人工导出前检查

在最终宽 178 mm 的页面上查看主流程与细注；模块正文至少 9 pt，次要短注至少 7.5 pt。确认数据连接表逐行有对应箭头或匹配端口，回填两个深层图均归一化后才进入特征库。图注使用 `fig:framework`；真实例图保留 `fig:union`。确认前的任何 AI PNG 都保留 Draft。

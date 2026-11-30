# fig:framework · 真实热图叠加版 v10

日期：2026-11-30。状态 **Draft**。当前 `ai_drafts/fig_framework_v10.png`／SVG；保留 a／b／c 总体布局和 v08 的内部精简程度。v08／v09指南分别归档为 `fig_framework_v08.md`／`fig_framework_v09.md`。本文路径以 `method_design/` 为基准。

## 三面板结构

**人物条件化 Router 在共享编码器中途选择深层执行位置。**

- (a) 真实RGB→共享dense prefix→Gather→共享sparse suffix→网格恢复→多层逐人decoder；Router输出同一S控制Gather与回填。
- (b) 条件特征→共享support predictor→三个真实support→Max-union／Priorities／Top-K→共享mask与索引S。
- (c) 深层选中格与中层完整网格接入Fill，按同一S回写，再归一化；保留无公式设计。

## 形状与PPT替换

参考 `icassp2027/2026ACMMM/Figure/pipelineV2.pdf` 的叠片特征图、立体特征块、梯形与圆形操作符风格，采用原生矢量重画。

| 模块 | v09外形 | PPT元素与替换方式 |
|---|---|---|
| Shared dense prefix／Shared sparse suffix | 同向、左宽右窄梯形 | 梯形旋转为左右方向；分别填浅蓝和青绿，两段保持同向 |
| Gather | 两组短token条＋小箭头 | 小矩形组合，也可换成参考稿特征薄片，保留Gather与S输入 |
| Grid restoration (c) | 蓝绿完整网格＋后方叠片 | 参考multi-layer feature maps，复制同尺寸网格向右上偏移，前片用(c)相同蓝绿位置 |
| Multi-level per-person decoder | 左窄右宽梯形 | 编码梯形镜像，浅橙填充，保留三行短标题 |
| Person-conditioned Router (b) | 紫色胶囊 | 圆角矩形，将圆角调大，保持醒目 |
| Scene／Head cues／Geometry | 紫色立体特征块＋三行文字 | 参考SASA特征立方体，用三个面和正面网格组合 |
| Shared support predictor | 紫色圆角矩形 | 一个学习模块概括共享参数预测器 |
| Max-union／Priorities／Top-K | 紫色六边形 | 基本形状“六边形”，三行操作名，下方写K = 512 |
| (c) Fill | 白底圆形 | 椭圆锁定等宽高，内部写Fill，输入为Deep、Mid-layer和S |
| (c) S | 小紫色胶囊 | 与Router相同圆角风格 |

图标页：`ai_drafts/fig_framework_v09_shapes.svg`／PNG；参考出处和占位对照见 `ppt_guides/fig_framework_v09_shapes.md`。

梯形表示模块角色，两个编码阶段来自同一个ViT；叠片表示特征类型。实际四层网格均为32×32，Gather短条数量为示意，预算由1024／512标签表达。

## 页面、颜色与坐标

最终双栏 **178×103mm**；PPT **35.6×20.6cm**，缩小50%。正文至少8.5pt，模块8.8–9.7pt，面板标题10.2–10.4pt；PPT字号乘2。

Prefix浅蓝 `#DEECF8`／`#608EB7`；Router浅紫 `#EEE2F8`／`#7946AE`；suffix青绿 `#DFF2EC`／`#258C79`；decoder浅橙 `#FCE6CB`／`#A46B30`。身份色P1／P2／P3为 `#E64B35`／`#4DBBD5`／`#00A087`。

最终图mm，左上为原点，PPT尺寸乘2：

| 区域／模块 | x, y, w, h |
|---|---|
| (a)外框 | 1, 1, 176, 55 |
| (b)外框 | 1, 58, 120.5, 43 |
| (c)外框 | 124, 58, 53, 43 |
| RGB | 2, 16.5, 24, 13.5 |
| Dense prefix梯形 | 31, 15, 20, 18 |
| Gather图标 | 56, 19, 12, 10；标签y=32.5 |
| Sparse suffix梯形 | 74, 15, 21, 18 |
| 恢复叠片 | 104, 15, 21, 18；标签中心y=37.3 |
| Decoder梯形 | 136, 15, 21, 18 |
| Router胶囊 | 45, 38, 39, 13 |
| 三个真实热图叠加输出 | x=164.5，中心y=14.75／27.25／39.75；各11.5×6.46875，保留16:9 |
| 条件立体块 | 6.8, 69.5，正面10×10，深度2.4 |
| Shared predictor | 26, 72, 21, 20 |
| 三个真实support | x=61，y=67／77.5／88，宽13 |
| 选择六边形 | 82, 72, 23, 20；K = 512中心y=96 |
| Shared mask | 111, 77.5, 8, 8 |
| (c) Deep／Mid-layer | x=127，y=68／85，各11×11 |
| Fill圆 | 145.5, 75.5, 12, 12 |
| 完整网格 | 163, 76, 11, 11 |

## 关键连线

- Prefix输出处分出上方蓝色 `Raw route tokens` 接恢复图标，用作未选位置回填源。
- Router的S接Gather图标右侧下端；同一S绕开恢复模块下方文字，从右侧进入恢复。
- 头框虚线同源接Router和逐人decoder。多层decoder沿用前段取层及恢复后的深层取层，四层融合见caption。
- (b) 三幅support先逐位置max，加预算内priorities，再做一次Top-K，合在一个六边形。二值图下写 `Shared mask`，上方写 `Indices S`。
- (c) 三张5×5示意网格使用同一母组，1-based青绿坐标为(1,2)、(2,4)、(2,5)、(3,1)、(4,3)。相同位置回写后再归一化。

## 素材与英文标签

### 三个最终真实heatmap

- 当前(a)右端改用 `ai_drafts/assets/fig_framework_v10_heatmap_overlay_p1.png`／p2／p3，每张768×432，三图分别取同一真实共享路径的 `predictions.union.heatmaps[0/1/2]`。
- 原始64×64预测双线性映射到RGB尺寸，三人统一使用turbo色图、vmin=0、vmax=0.8226649761199951；图像为50%原RGB＋50%热图颜色，无头框、GT点或额外标记。
- 原始纯色热图也保存为 `fig_framework_v10_heatmap_p1.png`／p2／p3，与v09对应文件逐字节一致。原始预测、峰值位置和in/out值保持归档结果。
- 三图并排预览为 `ai_drafts/fig_framework_v10_heatmaps.png`／SVG，便于选取PPT素材。主图照片保持16:9比例，输出分支与P1/P2/P3标签已重排。

### Shared mask的真实照片版

- `ai_drafts/assets/fig_framework_v10_shared_selected.png`：768×432，真实三人共同选区叠加原RGB；选中位置保留原像素，未选位置亮度为15%，不附头框或额外网格。
- `ai_drafts/assets/fig_framework_v10_shared_mask_large.png`：1024×1024纯二值mask，由真实32×32结果最近邻放大，白色表示选中。
- 原 `fig_framework_v10_shared_mask.png` 保持32×32原始mask。三者均使用 `predictions.union.kept_masks[0]`，选择512/1024个位置。

PPT可将(b)末端的正方形mask换为真实选区照片，保留16:9比例（例如13×7.31mm），标签可写 `Shared selection`，索引端口仍写 `Indices S`。当前主图保持原版，素材独立提供。

RGB、三个头框、三个support、共同mask和三个热图继续来自 `vat_multi_00::predictions.union`；独立素材为 `ai_drafts/assets/fig_framework_v10_*.png`，原有七张素材与v08对应文件逐字节相同。

- (a)：Overall framework; RGB + queries; Shared dense prefix; 1024 patches; Gather; Shared sparse suffix; 512 patches; Grid restoration (c); Multi-level per-person decoder; Person-conditioned Router (b); Raw route tokens; Head boxes; S; Same S; P1/P2/P3; Heatmaps; VAT in/out; Draft。
- (b)：Person-conditioned routing; Scene; Head cues; Geometry; Shared support predictor; Max-union; Priorities; Top-K; K = 512; Indices S; Shared mask。
- (c)：Grid restoration; Deep; Mid-layer; S; Fill; Full grid; Then normalize; Schematic。

稳定ID为 `fig:framework`，a／b／c引用分工保持。脚本 `code/scripts/render_framework_figure.py --version v10`；配方见 `generation_prompts/fig_framework_v10_recipe.md`。本版供PPT人工重画和讨论。

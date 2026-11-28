# fig:motivation · Router 主导的引言图一 v02

日期：2026-11-27。阶段 FIG-MOTIVATION-V2，状态 **Draft**。当前 `ai_drafts/fig_motivation_v02.png`／同名 SVG；v01 保留为历史布局。本文件相对素材路径以 `method_design/` 为基准。

## 核心信息与 MM 风格

**人物条件化 Router 在编码器中途决定哪些位置继续深算。**

参考 MM 图 1 的上下两行流程、真实输入和结果两端、新增模块居中突出的组织。上行展示全 token 深层执行，下行在同一位置加入紫色 Router，后段只处理选中 patch。完整多层解码、回填和多人 max-union 由 v07 方法图展开。

## 真实素材与来源

| 素材 | 文件／数据 |
|---|---|
| 同一 RGB | `../final_inframe3_seed0/assets/vat_multi_00.jpg`，768×432 |
| 原查询人物 | VAT `vat_multi_00` 的 P1；真实头框 `[0.66129,0.14949,0.82770,0.47727]` |
| (a) 1024 patches 全网格图 | `ai_drafts/assets/fig_motivation_v02_full_grid_p1.png`／同名 SVG；真实照片＋32×32网格，查询框由PPT另加，2026-11-28更新 |
| 头框图标 | `ai_drafts/assets/fig_motivation_v02_head_p1.png`；源图像素裁剪 `[507,64,636,207]` |
| Router support | `ai_drafts/assets/fig_motivation_v02_support_p1.png`；真实 support 叠加同一 RGB |
| 选中区域 | `ai_drafts/assets/fig_motivation_v02_selected_p1.png`；真实独立 P1 K50 mask，512/1024 |
| 便携 case | `../../../results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json` 的 `predictions.independent` |

support、mask 与索引来自同一个人物路径；人物图标直接裁剪。右端照片展示深层执行位置；上行为全选范式示意，下行为实测 mask。头部裁剪标识人物身份，Router 的头部外观来自共享中层池化。

## PPT 页面、字号与颜色

- 最终单栏 **86×75 mm**；PPT 页面 **17.2×15 cm**，50% 缩小。导入 SVG 后可依照其中的矢量模块与文字重绘。
- 模块正文最终 8–9 pt，Router 11 pt，行标题 9.4 pt，辅助标签至少 7.5 pt；PPT 对应字号均乘 2。
- Dense prefix／suffix 浅蓝 `#DEECF8`、描边 `#608EB7`；Router 紫色 `#7946AE`／浅底 `#EEE2F8`；sparse suffix 青绿 `#258C79`／浅底 `#DFF2EC`；查询框珊瑚红 `#E64B35`。
- 上下两行输入使用相同 RGB 和头框。行间以细灰虚线分隔；让下行 Router 成为最大、最醒目的模块。

## 布局坐标

以下按最终成图 mm 计，左上为原点；PPT 尺寸按 2 倍换算：

| 元素 | x, y, w, h |
|---|---|
| 上行 RGB | 1, 10, 18.5, 10.4 |
| 上行 prefix | 23, 10.4, 10, 11 |
| 全 token 特征条 | 37–47, 11.1–20.6 |
| 上行 suffix | 55, 10.4, 10, 11 |
| 全选位置照片 | 68, 10.45, 17, 9.56 |
| 行间分隔线 | y=32 |
| 下行 RGB | 1, 41, 18.5, 10.4 |
| 下行 prefix | 23, 41, 10, 11 |
| 核心 Router | 35.5, 39, 17, 15.8 |
| 下行 sparse suffix | 55, 41, 10, 11 |
| 实测选区照片 | 68, 41.45, 17, 9.56 |
| 真实头部裁剪 | 5, 59.6, 7, 约7.8 |
| 真实 support 照片 | 35.5, 58.1, 17, 9.56 |

Router 内标题写 **Router**，下面两行 **Support / + Top-K**。人物条件含义由行标题 `Person-conditioned routing`、头框控制箭头及 caption 共同说明，避免长词挤出盒子。

## 连线与标签

- 上行：RGB→dense prefix→全部 patch 条→dense suffix→全选位置照片。
- 下行：同一 RGB→dense prefix→Router→sparse suffix→实测选区照片。prefix 的中层表示供 Router 获取场景与池化头部外观。
- 头部裁剪以红色虚线标 `Head box` 接 Router，表示头框查询条件。
- Router 向下连真实 support 缩略图，说明其预测内容。mask 中暗化位置跳过 suffix，仍具有全图 prefix 的中层表示。
- 最右侧 1024／512 为空间 patch 数；special tokens 另保留，放在 caption。

全部英文标签：`(a) Full-token encoding`、`(b) Person-conditioned routing`、`RGB + query`、`Dense prefix`、`All patches`、`Dense suffix`、`Full-image deep processing`、`Router`、`Support + Top-K`、`Sparse suffix`、`1024 patches`、`512 patches`、`K = 512`、`Query`、`Head box`、`Router support`、`Select before deep execution`、`Draft`。

## 分组与重排

建议分组：`A_RGB`／`A_Encoder`／`A_Execution`；`B_RGB`／`B_Prefix`／`B_Router`／`B_Query`／`B_Support`／`B_Suffix`／`B_Execution`。照片保留等比缩放，框和 mask 坐标跟随同一图像组。模块是执行原理，真实图和数组由可复现脚本重排。

脚本：`../../../code/scripts/render_intro_router_figure.py`；命令与数据域见 `generation_prompts/fig_motivation_v02_recipe.md`。当前 SVG 位于 `ai_drafts/`，人工确认后再登记 Approved 与 `final/` 导出。

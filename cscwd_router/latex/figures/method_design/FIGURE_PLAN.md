# 方法图一页规划

日期：2026-11-30。框架版本 FRAMEWORK-V10；引言图阶段 FIG-MOTIVATION-V2。按用户要求使用真实图片并精简必要模块；依据已获阶段确认的中文引言 v3、方法 v1，图稿均为 **Draft**。

**核心点：人物条件在编码器中途选择继续接受深层处理的空间位置；同图多人共享一次固定预算选择与一条稀疏后段。**

| 语义 ID | 内容与布局 | 中文章节对应 | 当前产出／状态 |
|---|---|---|---|
| `fig:framework` | 双栏 178×103 mm，保持 (a)总体架构／(b)人物条件路由／(c)网格恢复；(b)合并算子细节，(c)保留蓝绿位置示意并删除公式；采用编码／解码梯形、特征叠片等图标，保留真实 RGB、support 与照片叠加热图 | 引言方法概述；方法总览、路由与稀疏执行 | 当前 `ai_drafts/fig_framework_v10.png`／SVG，保留 v01–v09；Draft |
| `fig:union` | 按用户指定四例×四阶段：Input＋queries／Learned support／Shared mask／Final heatmaps；三例单人、一例三人，多人热图同图显示 | 实验定性分析，展示不同输入的路由与预测 | 当前16张PNG位于 `ai_drafts/fig_union_v03_materials/`，同名ZIP；用户自行PPT重排；Draft |
| `fig:motivation` | 单栏 86×75 mm；参照 MM 图一上下流程，上行全 token 编码，下行紫色 Router 居中，真实头框／support／执行 mask 表达人物条件到深层选择 | 引言中途 Router 与人物条件计算选择段 | 当前 `ai_drafts/fig_motivation_v02.png`／SVG；v01 为历史布局；Draft |

## 六页合并方案

引言图采用单栏、Router 主导的两行流程；方法图按用户明确意见保留 a／b／c 三面板，只精简框内细节，双栏尺寸178×103 mm。Router 投影算子、回填公式和多层解码子步骤交给正文说明；真实案例沿用归档数组。显示编号由中文／英文排版顺延，稳定语义 ID 保持不变。

## 与中文占位 ID 的对应

| 当前中文占位 | 稳定 LaTeX ID | 使用方式 |
|---|---|---|
| `FIG_ROUTING_OVERVIEW` | `fig:framework` | v10 的 (a)/(b)/(c) 保持原分工；详见 `FRAMEWORK_V10_CHANGES.md` |
| `FIG_QUERY_UNION` | `fig:union` | 独立真实机制图保留此 ID；主图内引用 Router (b)，不重复 label |
| 新增引言图一候选 | `fig:motivation` | 采用后在引言注册；框架图显示编号相应顺延 |

## 机制与实现

- `CoverageAwareSpatialRouter.forward`：中层场景投影、头区均值池化＋4 维头框、6 通道相对几何→逐人空间 softmax；人物间逐位置 max；加 head／escape 排序优先项；一次 Top-K。
- `RoutedDinoV3Backbone.forward_prefix/forward_suffix`：每图一次全图前段；patch 与原位置 RoPE 同索引 gather；保留 5 个特殊 token；共享后段；每个深层采样点以原始路由层激活回填再归一化。
- `GazeLLE.forward_from_features`：四层等空间分辨率特征按人物复用、raw concat＋projection、头框位置嵌入及逐人 decoder；VAT 增加 in/out。
- 默认 ViT-B：0-based blocks 2/5/8/11，在 5 后路由；ViT-L：5/11/17/23，在 11 后路由。512×512 输入，32×32 网格；K50=512/1024 个空间 patch，后段另有 5 个特殊 token。

## 素材与交接

- 风格参考：`../../../../rebuttal/2026ACMMM-fanb-final-3.pdf` 第 4 页图 3 的总览＋模块细节组织，采用白底、浅色几何块与细箭头；旧 PCA 图不用于当前机制。
- 只读真实入口：`../final_inframe3_seed0/vat_multi_00_mechanism.png`；案例、权重和选样依据见 `../../../results/QUALITATIVE_FIGURES.md`。
- 框架 v10 重排：`generation_prompts/fig_framework_v10_recipe.md`；当前 PPT 规范：`ppt_guides/fig_framework.md`；中英图注：`FIGURE_CAPTIONS.md`。原v01–v09图稿和v07审核记录保留；v08指南为 `ppt_guides/fig_framework_v08.md`。沿用v09八种形状图标页和 `ppt_guides/fig_framework_v09_shapes.md` 替换对照，借鉴 `icassp2027/2026ACMMM/Figure/pipelineV2.pdf` 的特征堆叠、立体块和模块形状。
- 实验图三当前采用用户指定的四例四阶段方案：`generation_prompts/fig_union_v03_assets_recipe.md`、`ppt_guides/fig_union.md`；只提供16张无文字素材及ZIP，用户PPT重排。v02为历史方案，英文稿保留原图等待确认。
- 当前引言图：`generation_prompts/fig_motivation_v02_recipe.md`、`ppt_guides/fig_motivation.md`；使用 VAT `vat_multi_00` 的 P1 RGB、头框裁剪与真实独立 K50 support／mask。原生 SVG 保留模块与文字，真实素材分别保存。
- `ppt_sources/` 供用户保存人工源文件；`final/` 供用户人工导出；当前新框架为Draft。
- 下一步：讨论主图分区与标签；按反馈迭代 AI 草案，人工 PPT 重绘确认后登记 Approved 和最终引用路径。中文正文与 IEEE 模板由各自会话维护。

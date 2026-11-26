# 方法图一页规划

日期：2026-11-26。版本 W15-FIG-V2，落实 `REVIEW_V03.md`。依据中文引言 v3 及当前实现；方法章节尚未撰写，设计状态为 **Draft**。

**核心点：人物条件在编码器中途选择继续接受深层处理的空间位置；同图多人共享一次固定预算选择与一条稀疏后段。**

| 语义 ID | 内容与布局 | 中文章节对应 | 当前产出／状态 |
|---|---|---|---|
| `fig:framework` | 双栏宽 178 mm、高约 119 mm；(a) 显式 Router→共同 S 控制共享后段及回填→四层网格→先逐人复制再 projection／解码；(b) 三路条件、三个输出、max 与共同分数、优先项、整数 Top-K 及 mask；(c) 同坐标 5×5 回填和 LN | 引言方法概述；方法总览、路由与稀疏执行 | 当前 `ai_drafts/fig_framework_v07.png`，保留 v01–v06；Draft |
| `fig:union` | 首轮并入主图 (b)，用 3×512 与共享 512 解释后段空间槽位；真实案例另用于实验定性图 | 方法多人机制；实验多人／定性分析 | 主图子面板为 Schematic；真实来源见下；Draft |
| `fig:motivation` | 不另占正文图位；由主图输入的同图多人、不同 support，以及真实机制图共同表达。若后续单独使用，采用单栏 86 mm、两人对比 | 引言人物查询动机；实验定性分析 | 本轮为候选设计，不单独生成；Draft |

## 六页合并方案

正文优先使用一张双栏方法图，合并机制示意；另保留一张真实定性图，合并查询变化和预测对比。主图不重复实验表中的延迟和精度，真实案例沿用归档 GT／预测。单栏不直接缩放三面板主图；若排版只允许单栏，拆为总览与细节后重新排字。

## 与中文占位 ID 的对应

| 当前中文占位 | 稳定 LaTeX ID | 使用方式 |
|---|---|---|
| `FIG_ROUTING_OVERVIEW` | `fig:framework` | 总图 (a–c)；显示图号由排版决定 |
| `FIG_QUERY_UNION` | `fig:union` | 独立真实机制图保留此 ID；若仅为主图 (b)，引用 `fig:framework`(b)，不重复 label |
| 动机独立候选 | `fig:motivation` | 真正独立成图时才注册引用 |

## 机制与实现

- `CoverageAwareSpatialRouter.forward`：中层场景投影、头区均值池化＋4 维头框、6 通道相对几何→逐人空间 softmax；人物间逐位置 max；加 head／escape 排序优先项；一次 Top-K。
- `RoutedDinoV3Backbone.forward_prefix/forward_suffix`：每图一次全图前段；patch 与原位置 RoPE 同索引 gather；保留 5 个特殊 token；共享后段；每个深层采样点以原始路由层激活回填再归一化。
- `GazeLLE.forward_from_features`：四层等空间分辨率特征按人物复用、raw concat＋projection、头框位置嵌入及逐人 decoder；VAT 增加 in/out。
- 默认 ViT-B：0-based blocks 2/5/8/11，在 5 后路由；ViT-L：5/11/17/23，在 11 后路由。512×512 输入，32×32 网格；K50=512/1024 个空间 patch，后段另有 5 个特殊 token。

## 素材与交接

- 风格参考：`../../../../rebuttal/2026ACMMM-fanb-final-3.pdf` 第 4 页图 3 的总览＋模块细节组织，采用白底、浅色几何块与细箭头；旧 PCA 图不用于当前机制。
- 只读真实入口：`../final_inframe3_seed0/vat_multi_00_mechanism.png`；案例、权重和选样依据见 `../../../results/QUALITATIVE_FIGURES.md`。
- 英文提示词：`generation_prompts/fig_framework_v01.txt` 至 `fig_framework_v07.txt`；PPT 规范：`ppt_guides/fig_framework.md`；中英图注：`FIGURE_CAPTIONS.md`；审核落实：`REVIEW_RESPONSE.md`。
- `ppt_sources/` 供用户保存人工源文件；`final/` 供确认后的人工导出，本轮保留为空。
- 下一步：讨论主图分区与标签；按反馈迭代 AI 草案，人工 PPT 重绘确认后登记 Approved 和最终引用路径。中文正文与 IEEE 模板由各自会话维护。

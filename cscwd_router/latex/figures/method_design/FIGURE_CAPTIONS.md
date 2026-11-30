# 图注建议与公式对应

日期：2026-11-30。图稿及图注建议均为 Draft；英文稿会话负责最终英文表达。方法正文 v1 已获阶段确认，以下符号与中文术语表及方法正文对应。

## fig:framework

**中文（v10）：** 人物条件化空间路由框架。（a）共享全图前段生成中层表示，Router 输出同一位置集合 S，用于收集进入共享稀疏后段的 patch 及后续回填，再结合前段取层和恢复后的深层取层，由头框条件化的多层逐人 decoder 输出热图与 VAT 画内／画外预测。（b）共享预测器融合场景、池化头部外观、头框与相对几何，产生逐人 support，经 max-union 和预算内优先项后执行一次 Top-K。（c）选中位置使用深层激活，其余位置沿用原始中层激活，恢复完整网格后归一化。四层特征在投影前复制到人物维度。K50 保留512/1024个空间 patch，特殊 token 另计。RGB、support 和热图取自同一真实共享三人案例，热图以照片叠加显示且三人共用色阶，(c)为机制示意。梯形与叠片表示模块和特征类型，实际四层特征均为32×32网格。

**English suggestion (v10):** Person-conditioned spatial routing. (a) A shared dense prefix produces intermediate representations. The router outputs one index set S for gathering patches into the shared sparse suffix and for subsequent grid restoration, followed by multi-level fusion and per-person decoding conditioned on head boxes. (b) A shared predictor combines scene, pooled head, box, and relative geometric cues. Max-union aggregation and within-budget priorities precede a single Top-K selection. (c) Selected positions use deep activations; other positions retain raw intermediate activations before normalization. Four feature grids are repeated per person before projection. K50 retains 512 of 1024 spatial patches, with special tokens counted separately. The RGB, supports, and heatmaps are from the same real shared three-person case, with heatmaps overlaid on RGB using one shared color scale; panel (c) is schematic. Trapezoids and stacked grids denote module and feature types; all four sampled feature grids have a 32-by-32 spatial resolution.

**ViT-L 图外短注：** ViT-L 在 block 11 后路由，取层 5/11/17/23；全图前段每图一次；support、projection 与解码随人物执行，后段空间预算保持 K。

当前 `ai_drafts/fig_framework_v10.png`／SVG 保持 (a)/(b)/(c) 分工；精简内容见 `FRAMEWORK_V10_CHANGES.md`。图内合并路由子算子并删去(c)公式，正文中的原始位置 RoPE、恢复公式和四层配置保持实际实现。

## fig:union · 实验图三精简候选 v02

当前候选 `ai_drafts/fig_union_v02.png`／SVG，86×70mm单栏，Draft；PPT规范见 `ppt_guides/fig_union.md`。原始归档入口 `../final_inframe3_seed0/vat_multi_00_mechanism.png`／SVG与case保持只读。

**中文：** 人物条件支持与固定预算共享路由。（a）同一图像下三个查询人物的支持分布与独立K50选区，各独立路径保留512个空间patch。（b）共同选区及共享路径的三个人物预测。彩色头框指定查询人物，彩色星号为GT，白色叉号为预测点。共同选区通过逐位置max聚合、预算内优先项和一次Top-K得到；后段空间槽位从独立三人路径的1536降为共享路径的512，特殊token另计。暗化位置跳过后段更新，全图前段仍覆盖所有位置。

**English suggestion:** Query-dependent support and shared K50 routing. (a) Per-person supports and selections for three independent K50 routes, each retaining 512 spatial patches. (b) One shared selection and three corresponding output heatmaps. Colored boxes identify queries; colored stars and white crosses mark GT and predictions. Pointwise max aggregation and within-budget priorities precede one shared Top-K. Sharing reduces suffix spatial slots from 1536 to 512, excluding special tokens. Dark patches skip suffix updates; the prefix covers the full image.

本版上部support和mask来自independent分支，下部mask和输出来自union分支。采用后需将英文图三的图片路径与原“四行四列”caption同时更新；当前英文稿继续引用原图，等待PPT人工重排确认。

## fig:motivation · Router 主导的引言图一 v02

**中文：** 人物条件化 Router 在编码器中途分配深层计算。（a）全 token 编码对所有空间位置执行深层更新。（b）Router 结合共享中层特征和头框条件预测 support，在固定预算内选择进入稀疏后段的位置。两行使用同一真实 RGB 和查询人物；上行右端示意全选执行，下行 support 与执行 mask 来自归档 VAT-B 的 P1 独立 K50 路径。亮／暗区域表示该位置是否接受深层更新，全图前段仍覆盖所有位置。K50 保留 512/1024 个空间 patch，特殊 token 另计。头部裁剪标识查询人物，头部外观由共享中层网格池化获得。

**English suggestion:** A person-conditioned router allocates deep computation inside the encoder. (a) Full-token encoding updates every spatial position at depth. (b) The router predicts support from shared intermediate features and head-box conditions, then selects positions for a sparse suffix under a fixed budget. Both rows use the same real RGB and person query. The upper-right panel illustrates full selection; the lower support and execution mask are archived outputs for the independent P1 K50 route of VAT-B. Bright/dim regions indicate whether positions receive deep updates; the dense prefix still processes the full image. K50 retains 512 of 1024 spatial patches, with special tokens counted separately. The head crop identifies the query; head appearance is pooled from the shared intermediate grid.

当前文件 `ai_drafts/fig_motivation_v02.png`／SVG，尺寸 86×75 mm；数据来自 `final_visualizations_inframe3_seed0/cases/vat_multi_00.json::predictions.independent` 的 person index 0。右端为执行位置可视化，来源与重排配方见 `generation_prompts/fig_motivation_v02_recipe.md`；图号由排版确定。

## 术语与公式

| 图中文字 | 中文约定／公式 | 实现 |
|---|---|---|
| Mid-layer scene F5 | `F^(r)=LN(T^(r))`；B 的 r=5 | `tokens_to_map` |
| Head-region pooling | `h_i = sum_p H_i(p) F^(r)(p) / sum_p H_i(p)` | Router 头区均值池化 |
| Head appearance + box coordinates | `[h_i; b_i]`；头框 4 维 | `head_projection` |
| Relative geometry | `[dx,dy,abs(dx),abs(dy),w,h]` | `_geometry` |
| Spatial softmax per person | `s_i(p)=softmax_p(z_i(p)/tau)` | `support_probs` |
| Pointwise max | `u(p)=max_i s_i(p)` | `image_union_probs`；选择前无再归一化 |
| Within K | `q(p)=u(p)+3H(p)+2E(p)` | `H` 为头区并集，`E` 为 escape mask |
| Top-K once | `S=TopK_p q(p)`；K50=512 | 先选一次再排序索引；优先项包含在 K 内 |
| Intermediate fill | `T_l(p)=deep_l(p)` 若 `p∈S`，否则 `T_r(p)`；`F_l=LN(T_l)` | `scatter_patch_tokens`，B 的 l=8/11 |
| Concat + projection | `Proj([F_2;F_5;F_8;F_11])` | 通道拼接，四层均 32×32 |
| Repeat per person | 先将四层网格复制到人物维度 | `utils.repeat_tensors` 早于 concat／projection |
| Per-person heatmaps / VAT: in/out | `M_hat_i / p_hat_i` | 与中文术语表输出符号对应 |

图中后段“512”是每层保留的空间 patch 数，三个独立路径的“1536”是跨路径槽位之和；它们不表示完整模型延迟比。实验速度继续使用已完成实测表。

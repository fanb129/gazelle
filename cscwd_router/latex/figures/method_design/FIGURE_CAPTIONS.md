# 图注建议与公式对应

日期：2026-11-27。图稿及图注建议均为 Draft；英文稿会话负责最终英文表达。方法正文 v1 已获阶段确认，以下符号与中文术语表及方法正文对应。

## fig:framework

**中文：** 人物条件化空间路由框架。（a）共享全图编码前段产生中层特征，路由器由 F5 和真实头框预测共同选择索引 S，用于 patch 收集与回填。选中 patch 携带原始位置编码进入一条共享稀疏后段；深层取样点将激活放回原位，未选位置沿用 raw 路由层激活，再归一化。四层完整网格先复制到人物维度，再进行通道拼接、投影、头框嵌入及解码，输出逐人热图和 VAT 画内／画外预测。（b）同一 predictor 对各人物联合场景、池化头部外观、头框坐标及相对几何，预测空间 softmax support；逐位置最大值聚合后加入来自头框的保留优先项与固定全局探索位置，再执行一次 Top-K，得到共同 mask。（c）同一 S 指定深层激活的回写位置，随后 LN。ViT-B 在 block 5 后路由，取 2/5/8/11 层，均为 0-based；K50 的整数预算 K=512，占 1024 个空间 patch 的 50%，另保留 5 个特殊 token。缩略网格和输入为机制示意，格点数量不代表实际预算。

**English suggestion:** Person-conditioned spatial routing. (a) A shared dense prefix produces intermediate features. The router takes F5 and ground-truth head boxes and outputs a shared index set S for gathering and scattering. Selected patches retain their original positional encodings and continue through one shared sparse suffix. At deep feature taps, selected activations replace the corresponding raw route-layer activations before normalization. The four full-grid features are repeated per person before concatenation, projection, head-box embedding, and decoding. (b) A shared predictor combines scene features, pooled head appearance, box coordinates, and relative geometry for each person's spatial softmax support. Pointwise maximum aggregation is followed by within-budget head priorities from the boxes and fixed escape positions, then one Top-K selection yields the shared mask. (c) The same S determines replacement positions, followed by LN. For ViT-B, routing follows block 5 and taps are 2/5/8/11 (0-based). K50 uses integer K=512, 50% of 1024 spatial patches, plus five special tokens. The input and reduced grids are schematic; their cell counts do not represent the actual budget.

**ViT-L 图外短注：** ViT-L 在 block 11 后路由，取层 5/11/17/23；全图前段每图一次；support、projection 与解码随人物执行，后段空间预算保持 K。

## fig:union · 真实案例候选

只读来源：`../final_inframe3_seed0/vat_multi_00_mechanism.png`，与同名 SVG、`../../../results/final_visualizations_inframe3_seed0/manifest.json` 对应。该图由原图、GT、模型 support、实际选择与预测构成；本轮不更改其内容或冒充 AI 机制图。

**中文：** 同图查询变化与多人共享路由。各列在同一 RGB 中切换被查询人物，依次展示 GT、逐人 support 和独立 K50 路径的实际保留区域；共享列展示各人物 support 经逐位置最大值聚合、预算内优先排序及一次 Top-K 后得到的共同选区。最后一行展示共享路径的逐人预测。暗化位置跳过深层后段，全图编码前段仍处理整幅图像。三个独立路径各有 512 个后段空间槽位，共享路径共 512 个；特殊 token 另计。样例选自固定候选池中的三人 GT 均在画内案例。

**English suggestion:** Query-dependent support and shared routing in the same image. Columns switch the queried person while keeping the RGB input fixed, showing ground truth, per-person support, and the retained regions of separate K50 routes. The shared column shows one selection obtained by pointwise maximum aggregation, within-budget priorities, and a single Top-K operation. The last row presents per-person predictions from the shared route. Darkened positions skip the deep suffix; the dense prefix still processes the full image. Three independent routes each use 512 suffix spatial slots, whereas the shared route uses 512 in total; special tokens are counted separately. The example comes from a fixed candidate pool with all three gaze targets in frame.

若采用主图 (b) 的机制示意，则使用主图 caption，不把此真实案例图注附在 AI 缩略网格下。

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

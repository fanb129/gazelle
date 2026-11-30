# 图三 v02 · MM式紧凑实验图

2026-11-30。用户要求解释当前实验图及右下角文字、参考MM实验图重新PPT排版并减少文字。本轮按真实数据绘制单栏候选PNG／SVG，并输出十张独立图片。

## 实际设计指令

Use the row/column organization of the MM qualitative comparison figure: align real images, share row and column labels, and move detailed explanations into the caption. Create an 86-by-70-mm single-column figure with two groups. Panel (a) has three columns P1/P2/P3 and two rows, Support and Indiv. mask. Both rows use the archived independent K50 branch. Panel (b) has one shared mask followed by three shared-route output heatmaps, all from the union branch. Display one compact budget note, 1536 to 512 slots, and one GT/prediction legend.

Fold the input and GT into the colored query boxes and GT stars on the real images. Remove repeated image titles, per-image L2 and p(in), gaze connection lines, and the bottom-right mechanism paragraph. Retain all original query boxes, GT points, selected indices, and shared predicted points from the archive. Use short English labels of at least 7.5 pt. Keep every image at the original 16:9 aspect ratio. Export ten separately annotated PNG tiles for manual PPT placement.

## 来源

- MM参考：`rebuttal/2026ACMMM-fanb-final-3.pdf` 第7页图4；对应图源 `icassp2027/2026ACMMM/Figure/baseVSspot_compressed.pdf`。
- case：`cscwd_router/results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json`。脚本核对case／RGB SHA、三个独立512 mask、共同512 mask／索引、pointwise max和最终预测坐标。
- 上半部取independent.support_probs／kept_masks；下半部取union.kept_masks／heatmaps／prediction_xy。两种策略按组配对，避免把独立mask和共享输出连成同一条路径。
- 图中1536／512为空间槽位总数，不乘层数，特殊token另计。细节放caption。

## 复现

```bash
MPLCONFIGDIR=/private/tmp/cscwd-union-v02-mpl XDG_CACHE_HOME=/private/tmp/cscwd-union-v02-cache python cscwd_router/code/scripts/render_union_figure.py --provenance /private/tmp/union-v02-provenance.json
```

输出：`ai_drafts/fig_union_v02.png`／SVG和 `ai_drafts/assets/fig_union_v02_*.png`。PPT页面17.2×14cm，以2倍绘制，导出后排入86mm单栏；对应指南 `ppt_guides/fig_union.md`。本版Draft，原始归档图和英文稿保留。

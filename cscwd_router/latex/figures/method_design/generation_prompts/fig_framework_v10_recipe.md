# 方法框架 v10 · 真实输出照片叠加版

2026-11-30。用户认为(a)末端三张热图近黑，希望使用真实heatmap结果。核对后，v09纯色图已经使用归档真实预测；本版改进显示方式和输出缩略图比例。

## 实际设计指令

Keep the v09 three-panel Router framework, including all module shapes and simplified internals. Replace only the three final output thumbnails with real RGB/heatmap overlays from the same archived shared-route prediction. Use the three unchanged 64-by-64 arrays in predictions.union.heatmaps. Map all three through one linear turbo color scale from zero to their shared maximum. Bilinearly resample each heatmap to the original RGB size, then blend 50 percent RGB and 50 percent heatmap color. Add no head boxes, GT markers, or prediction markers to these assets. Preserve the original pure heatmap files as separate assets.

Display the three output photos at their original 16:9 aspect ratio, with 11.5-mm width in the 178-mm framework. Retain P1/P2/P3 identity labels and adjust the output bus. Export standalone overlay PNGs and a labeled three-image preview for manual PowerPoint use. Keep the archived prediction arrays, coordinates, in/out scores, and case unchanged.

## 数据与显示

- 来源：`cscwd_router/results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json` 的共享三人路径 `union`。
- 原始热图：3×64×64；峰值分别为0.7435309886932373／0.6977900266647339／0.8226649761199951。显示共用vmax=0.8226649761199951，无逐人拉伸。
- 原始预测位置：P1=(0.328125,0.296875)，P2=(0.15625,0.765625)，P3=(0.6875,0.3125)。RGB为原768×432。
- 独立素材：`ai_drafts/assets/fig_framework_v10_heatmap_overlay_p1.png`／p2／p3；并排预览：`ai_drafts/fig_framework_v10_heatmaps.png`／SVG。

## 复现

```bash
MPLCONFIGDIR=/private/tmp/cscwd-framework-v10-mpl XDG_CACHE_HOME=/private/tmp/cscwd-framework-v10-cache python cscwd_router/code/scripts/render_framework_figure.py --version v10 --provenance /private/tmp/framework-v10-provenance.json
```

v08／v09渲染入口和图稿保留。图标继续沿用v09的 `fig_framework_v09_shapes.svg`。当前主图为178×103mm、600dpi，状态Draft。

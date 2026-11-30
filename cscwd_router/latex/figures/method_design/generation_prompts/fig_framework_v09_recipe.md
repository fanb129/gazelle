# 方法框架 v09 · 参考图形状与图标重排

2026-11-30。用户要求改变全矩形外观，借鉴 `icassp2027/2026ACMMM/Figure/pipelineV2.pdf` 的图标／形状，后续在PPT中替换。采用原生矢量，保留a／b／c和v08必要模块。

## 实际设计指令

Create a publication-style Router framework as editable SVG and a 600-dpi PNG. Preserve the three-panel layout: (a) overall architecture, (b) concise person-conditioned routing, and (c) grid restoration without equations. Use the archived real RGB, three shared-route support maps, and three heatmaps from the existing v08 case.

Borrow the visual vocabulary of pipelineV2.pdf: layered feature maps, a feature-tensor cube, trapezoids, rounded learning modules, and circular operations. Use matching right-narrowing trapezoids for both stages of the same encoder, an expanding orange trapezoid for the decoder, a token-collection icon for Gather, stacked blue/teal grids for restoration, a purple Router capsule, a purple conditioning cube, one shared predictor, one hexagonal max-union/priorities/Top-K group, and a circular Fill node. Keep all shapes simple and replaceable in PowerPoint. Treat miniature token bars and grids as schematic symbols; write the actual 1024/512 spatial budget nearby. Use equal-resolution feature-map symbols.

Use short English labels at least 8.5 pt at the native 178-by-103-mm size. Route S to Gather and the same S to restoration without crossing labels. Show head-box conditions reaching both Router and the decoder. Label the bypass Raw route tokens and the outputs Heatmaps / VAT in/out. Separate Indices S from Shared mask. Export an additional eight-symbol editable shape key for manual PPT replacement.

## 参考与数据

参考PDF第1页以180dpi渲染并完整目视，再用原生矢量借鉴其图形风格。RGB、case、shared support、max-union、512个共同索引与真实输出和v08相同，色阶保持一致。(c)沿用同一5×5母网格与五个选中位置，不增加公式；四层实际网格仍为32×32。

## 复现

```bash
MPLCONFIGDIR=/private/tmp/cscwd-framework-v09-mpl XDG_CACHE_HOME=/private/tmp/cscwd-framework-v09-cache python cscwd_router/code/scripts/render_framework_figure.py --version v09 --provenance /private/tmp/framework-v09-provenance.json
```

`--version v08`保留矩形版入口。公共形状与图标页位于 `code/scripts/framework_shapes.py`。输出为 `ai_drafts/fig_framework_v09.png`／SVG、`fig_framework_v09_shapes.png`／SVG及九张真实素材（原七张与新增共享选区照片、放大mask）。指南为 `ppt_guides/fig_framework.md`，参考映射为 `ppt_guides/fig_framework_v09_shapes.md`，状态Draft。

2026-11-30补充共享选区照片：直接将真实union mask最近邻映射到原图，选中RGB保持原值，未选RGB乘0.15；另导出1024×1024纯二值mask。无新增头框与网格绘制，主图及图标页SHA保持不变。

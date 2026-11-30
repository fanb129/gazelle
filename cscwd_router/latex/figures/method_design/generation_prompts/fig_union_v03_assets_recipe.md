# 图三 v03 · 仅交付四例十六张素材

2026-11-30。用户明确修正：实验图应展示不同输入，四列为四例，四行为输入与queries／Learned support／Shared mask／最终热图，多人热图合画在同一张图片中。只准备16张素材，不生成完整排版图。

## 实际导出要求

Export exactly sixteen title-free real-image PNG tiles for four different archived test inputs. Use columns gf_single_00, vat_single_00, vat_single_01, and vat_multi_01, with one, one, one, and three queries. Export four rows: input with query boxes, learned support, the actual shared Top-K mask, and final per-person heatmaps. For multiple people, display all final heatmaps simultaneously on the same original RGB, using colors matched to the query boxes and archived predicted-point crosses.

Preserve the full source image and its aspect ratio. Following the 2026-12-01 correction, remove only the added side padding from all four first-column tiles, producing 857-by-576 PNGs. Keep the other twelve tiles at 1024 by 576. Use identical image placement across all four stages of each case. Do not place titles, stage labels, numeric scores, GT markers, legends, or explanatory paragraphs inside the tiles. Save row/column indices in filenames and create a ZIP containing only the sixteen PNGs.

## 数据与显示

- 来源manifest：`results/final_visualizations_inframe3_seed0/manifest.json`，四个case均取 `predictions.union`。
- Support显示 `union_probs[0]`，核对其等于各人物support逐位置max。使用magma共用案例内色阶，30%RGB＋70%色图。
- Shared mask取 `kept_masks[0]`，核对512个空间位置及其与keep_indices一致，未选像素亮度为15%。
- 最终热图完整保留原3×64×64或1×64×64预测。各人物色层与头框颜色对应，案例内按所有人物共同vmax归一化，双线性映射到原图。位置处颜色按各人物热图权重平均，透明度为0.8倍逐人归一化热图最大值；这是显示合成，模型预测不变。
- 彩色叉号采用归档 `prediction_xy`，并核对其与原始64×64热图argmax一致。GT不绘制但保留来源。
- 所有原始case／RGB及既有图稿只读。原始case的GT／预测／p(in)和SHA记录在资产清单。

## 复现

```bash
MPLCONFIGDIR=/private/tmp/cscwd-union-v03-mpl XDG_CACHE_HOME=/private/tmp/cscwd-union-v03-cache python cscwd_router/code/scripts/export_experiment_figure_assets.py --provenance /private/tmp/union-v03-provenance.json
```

输出目录：`ai_drafts/fig_union_v03_materials/`，打包：同名.zip。内部QA拼图只保存在临时目录，不作为交付素材。

2026-12-01：第一列四张统一裁掉原左83px／右84px的人工白边，完整内容像素逐一保持不变；其余12张PNG的SHA保持不变。ZIP同步更新，仍恰好16张PNG。

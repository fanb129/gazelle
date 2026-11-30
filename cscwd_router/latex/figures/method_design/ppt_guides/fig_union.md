# 图三当前素材 · 四例四阶段 v03

2026-12-01更新。按用户指定准备16张独立PNG，由用户自行用PPT排成四行四列。当前素材目录 `ai_drafts/fig_union_v03_materials/`，打包文件 `ai_drafts/fig_union_v03_materials.zip`，包内恰好16张PNG。v02排版指南归档为 `fig_union_v02.md`。

| 行号 | 素材内容 |
|---|---|
| r01 | Input + queries，原图与查询头框 |
| r02 | Learned support，单人support或多人逐位置max聚合support |
| r03 | Shared mask，真实共同Top-K选区；单人是N=1特例 |
| r04 | Gaze Heatmaps，各人物真实预测；多人在同一RGB上同时显示 |

| 列号 | 案例 | 查询数 |
|---|---|---|
| c01 | GF医院场景，gf_single_00 | 1 |
| c02 | VAT室内对话，vat_single_00 | 1 |
| c03 | VAT户外交谈，vat_single_01 | 1 |
| c04 | VAT采访另一帧，vat_multi_01 | 3 |

文件名例如 `r01_c01_input_queries.png`，行号决定纵向位置，列号决定案例。第一列四张为857×576，已移除左右人工白边；其余12张维持1024×576。完整原图及纵横比保留，同列四阶段使用完全相同的图像映射。

素材内没有标题、P1文字、指标或长说明。查询框按人物着红／蓝／绿；最终热图用相同人物颜色表示各自响应，彩色叉号标原始预测峰值。多人所有热图合在一张图内。共同mask保留512/1024空间位置，暗区为15%亮度。

原case、RGB、GT和预测数组保持归档结果。多人颜色叠加只用于同时展示各人物热图，使用同一案例内共用强度上限。四例数据及SHA在 `ASSET_MANIFEST.json::union.provenance`。英文正文与旧图仍待用户PPT确认后同步，当前只交付素材。

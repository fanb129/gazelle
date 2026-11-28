# 引言图一 v02 · 真实素材重排记录

日期：2026-11-27。用户指定“重点展示 Router，参考 MM 图；使用本地真实实验图片裁剪”。本版为可编辑 SVG／PNG 的真实数据重排，保留 v01 文生图记录。

## 构图

- 风格依据：`/Users/fanb/src/gazelle/rebuttal/2026ACMMM-fanb-final-3.pdf` 第 1 页图 1；同图源 `/Users/fanb/src/gazelle/icassp2027/2026ACMMM/Figure/teaserV2.pdf`。采用上下流程、真实照片两端、居中突出新增模块的组织。
- 上行：RGB＋query→dense prefix→所有 patch→dense suffix→全图深层执行位置。
- 下行：同一 RGB＋query→dense prefix→紫色 Router（Support＋Top-K）→sparse suffix→真实 K50 选区；Router 下方放真实 support，头框裁剪用于查询人物图标。
- SVG 以 86×75 mm 单栏原生尺寸排字，模块文字 8 pt、Router 11 pt、其余文字至少 7.5 pt。

## 真实素材

- RGB：`cscwd_router/latex/figures/final_inframe3_seed0/assets/vat_multi_00.jpg`。
- 数据：`cscwd_router/results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json` 的 `predictions.independent`，person index 0，即原 P1 查询。
- `support_probs[0]`、`kept_masks[0]` 与 `keep_indices[0]` 对应同一独立 K50 路径。mask 为 32×32，恰好 512 个位置，和索引集合逐项一致。
- 头框裁剪在 768×432 便携 RGB 上的像素框为 `[507,64,636,207]`；保留源图像素。头部外观仍由共享中层特征池化，裁剪仅用于图中标识人物。
- 上行全选网格是 full-token 执行范式示意；下行 support 和 mask 是归档实测。右端表示深层更新位置。

## 重排命令

从仓库根目录执行，使用本机已有 numpy／matplotlib／Pillow 环境：

```bash
MPLCONFIGDIR=/private/tmp/cscwd-router-mpl XDG_CACHE_HOME=/private/tmp/cscwd-router-cache python cscwd_router/code/scripts/render_intro_router_figure.py
```

输出 `ai_drafts/fig_motivation_v02.png`（600 dpi）、同名 SVG，以及 `ai_drafts/assets/` 下的 head／support／selected 素材和 `fig_motivation_v02_full_grid_p1.png`／SVG。全网格素材于2026-11-28补充独立导出，复用(a)右端网格绘制函数，按用户要求仅保留真实照片与32×32网格，查询框可在PPT另加，PNG为1200 dpi。可传 `--provenance /private/tmp/intro-router-provenance.json` 导出核对；来源和产出 SHA 同步写入 `ASSET_MANIFEST.json`。

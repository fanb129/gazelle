# 方法框架 v08 · 三面板精简与真实素材重排

日期：2026-11-27。用户要求保持 v07 的总体架构和 a／b／c，只精简框内细节，并换成本地真实实验图片。本版为原生 SVG／PNG 重排。

## 构图

- (a) 总览：真实 RGB→共享 dense prefix→Gather→共享 sparse suffix→网格恢复→多层逐人 decoder。下方 Router 输出 S 控制 Gather 与回填；保留 raw 中层激活回填线。
- (b) 路由：一个条件框→共享 support predictor→三个真实 support→合并的 Max-union + Top-K→实际共享 mask S。投影／池化／softmax 等细节由正文展开。
- (c) 回填：Deep／Mid-layer 两个源网格接 Fill，同一个 S 指定位置，得到蓝绿完整网格；只写 Then normalize，不出现公式。

## 数据

与引言图使用同一 `final_inframe3_seed0/assets/vat_multi_00.jpg`。方法图使用 `predictions.union`：三人 support、共同 mask／索引、最终热图与 in/out 来自同一共享路径。上层输入头框与 P1/P2/P3 色彩对应原始 case。

脚本核对 case／RGB SHA、逐位置 max、512/1024 共同预算与索引一致。真实支持图和输出热图分别保存于 `ai_drafts/assets/`。(c) 三个网格固定5×5，青绿坐标逐格一致，标注 Schematic。

## 重排

```bash
MPLCONFIGDIR=/private/tmp/cscwd-framework-mpl XDG_CACHE_HOME=/private/tmp/cscwd-framework-cache python cscwd_router/code/scripts/render_framework_figure.py
```

可用 `--provenance /private/tmp/framework-provenance.json` 导出来源与 SHA。当前 178×103 mm 双栏、600 dpi；文字至少8.5 pt，并检查画布／模块文字边界。v07 保留原图与指南，当前重绘说明为 `ppt_guides/fig_framework.md`。

# FRAMEWORK-V09 · 形状与图标改版

2026-11-30，Draft。当前图：`ai_drafts/fig_framework_v09.png`／SVG。按用户反馈改变模块全矩形的外观，参考 `pipelineV2.pdf` 的图形语言。

| 部分 | 修改 |
|---|---|
| (a)编码／解码 | prefix、suffix统一左宽右窄梯形；decoder镜像为左窄右宽 |
| (a)特征／选择 | Gather换为token收集；恢复换为蓝绿叠片；Router用胶囊 |
| (b)条件／路由 | 条件框换为立体特征块；保留一个predictor；max-union、priorities和Top-K合入六边形 |
| (c)恢复 | Fill换为圆形操作；S用小胶囊；保留同位置蓝绿网格和无公式设计 |
| 标签与接口 | Grid restoration、Raw route tokens、Indices S／Shared mask、Heatmaps／VAT in/out；头框同源接Router与decoder |
| PPT素材 | 八种图标页及参考元素／PPT替换对照；v08图和指南保留 |

三面板分工、实验来源、三个support、共同512/1024预算与三个热图沿用v08。原生双栏178×103mm、600dpi，最小文字8.5pt。图标表达模块和数据类型，实际四层特征保持相同32×32网格。

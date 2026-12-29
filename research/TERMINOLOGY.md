# 术语与版本对照

| 用语 | 本项目含义 | 用法 |
|---|---|---|
| 注视目标估计 GTE | 给定场景和查询人物估计注视落点，可附带画内外判别 | 与注视方向回归、目标实例识别分开 |
| Gaze-LLE / GazeLLE | 基础方法或代码类名 | 以配置判断模型。`GazeLLE` 类也能承载完整 GazeSpot |
| GazeSpot | GS 工作的统一名称 | MM 原稿标题为 Gaze in the Crowd，ICASSP 使用 GazeSpot |
| GGSF / HCSG | Geometry-Guided Spatial Focus / Head-Conditioned Spatial Gating | 同一个空间门，正文以头部条件空间门控 HCSG 为主，代码参数 `ggsf` |
| Spotlight Mask | 头框相对几何经网络生成的软掩码 | 多层特征融合前使用，无法单凭头框确定视线方向 |
| SASA | Scale-Aware Semantic Aggregation | 四个深度的特征自适应加权，保持网格对齐。层级有差异并不代表网格分辨率不同 |
| Router | 按人物和场景预测空间支持度，选择进入深层的 patch | 与 SASA 的层级加权及 HCSG 的软门控分开 |
| K50 / K100 | 对 512²、patch 16 的配置，保留 512 / 1024 个空间 patch | 百分比仅针对后段空间位置。额外前缀 token 另计 |
| A / B / C | 仅 GR 的历史完整模型 / 新权重 K100 / 同权重 K50 | 表格显式写方法。ViT-B 是骨干，B1 是批量 1 |
| GF / VAT | GazeFollow / VideoAttentionTarget | VAT 的逐帧推理可以完全不读取历史 |
| Avg L2 / Min L2 / L2 | GF 多标注平均和最小距离，VAT 单点距离 | 归一化坐标，越小越好 |
| AUC / AP | 定位热图 AUC、画内外分类 AP | 越高越好。AP 绝对差乘 100 后报告百分点 |
| Coverage | 路由位置与真值的覆盖程度 | 点命中率、热图覆盖、定位精度分别记录 |
| 报点覆盖率 / 错误报点率 | 提供落点占全部查询的比例 / 所报点中画外或定位偏离的比例 | 与 Router 空间覆盖分开。定义见 [VR-01](handoffs/ch05_feasibility.md) |
| B1 / B8 | 每批 1 / 8 张输入 | 完整批次前向耗时、单位吞吐、在线首结果延迟分别统计 |

正式用语和符号以对应版本 PDF 为准。写作前查看 [版本来源](SOURCES.md)，作图前查看 [图表约定](../thesis/figures/README.md)。

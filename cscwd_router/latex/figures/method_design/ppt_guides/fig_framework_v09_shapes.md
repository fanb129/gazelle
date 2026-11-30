# v09 · 参考图元素与PPT替换对照

2026-11-30。形状预览：`ai_drafts/fig_framework_v09_shapes.png`；可编辑矢量：同名SVG。以下为模块类型占位，可在PPT中换成原稿的对应组件。

参考文件：`icassp2027/2026ACMMM/Figure/pipelineV2.pdf`，第1页。

| 新图位置 | 参考图可借用部分 | 当前占位 | PPT替换说明 |
|---|---|---|---|
| (a)两段视觉编码器 | Frozen VFM的片状符号、MLP的梯形轮廓 | Shared dense prefix／Shared sparse suffix，两个同向梯形 | 可换原稿片状编码符号并着蓝／绿；同一个ViT分两段，朝向一致 |
| (a)Gather | 主图多层特征薄片 | Gather＋短token条 | 两组薄片表达收集前后，S接选中一组；实际1024→512用文字表达 |
| (a)恢复输出 | Multi-layer feature maps叠片 | Grid restoration (c)＋蓝绿叠片 | 各片同尺寸，表示同分辨率、不同深度的特征 |
| (a)Decoder | Transformer Decoder独立模块 | Multi-level per-person decoder，反向梯形 | 一个整体图标概括内部结构 |
| (b)条件输入 | SASA左侧立体特征块 | Scene／Head cues／Geometry＋紫色立方体 | 表达共享中层提取的条件特征 |
| (b)Shared predictor | Scale-Attention Network圆角模块 | Shared support predictor，圆角矩形 | 一个模块概括共享参数预测器 |
| (b)统一选择 | Scores椭圆等操作符与网络外框的区分方式 | Max-union／Priorities／Top-K，六边形 | 保持一个操作组，K = 512放外侧 |
| (c)Fill | 主图圆形乘法节点的视觉形式 | 圆内写Fill | 圆表示操作，此处含义为scatter＋回填，保留Fill文字 |

图标页的图形为可编辑矢量，文字保留为文本。蓝绿网格和短token条属于机制示意，真实照片、support与热图使用归档实验素材。

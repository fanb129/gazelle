# v03 审核落实 · v07

日期：2026-11-26。阶段 W15-FIG-V2。输入意见为 `REVIEW_V03.md`，当前输出 `ai_drafts/fig_framework_v07.png`，状态 **Draft**。

## 五项直接修正

| 审核项 | 图片中的修改与复查结果 |
|---|---|
| 1. 外观输入与 support 输出 | (b) Scene projection、Head appearance + box coordinates、Relative geometry 分别接同一个 Shared support predictor；池化与头框坐标分别进入外观条件盒。predictor 输出干线分三条箭头，箭头端点落在 P1/P2/P3 网格左边缘，三图仍分别连到 max。 |
| 2. 回填格点与 S | (c) 三个网格均为 5 行×5 列；选中深层与恢复网格的 5 个青绿位置相同，其余恢复格为蓝色。紫色 Indices S 端口接替换操作，(a) 同一个 S 分支到 Gather 与 Scatter + fill。 |
| 3. raw／LN 符号 | (c) 三行分别为 `T_l(p)=deep_l(p), p in S`、`T_l(p)=T_r(p), p not in S`、`F_l=LN(T_l), l in {8,11}, r=5`。F5 输入明确标 normalized；回填来源标 Raw route activations。 |
| 4. 整数预算 | (b) 改写为 `K = 512`，另写 `50% of 1024 patches`；没有把 K 写成分数。 |
| 5. 优先项来源 | (b) 灰色头框支路向上绕行进入 Head priority；Fixed escape positions 为独立固定源。两者与 Shared support u 在 Top-K 前相加，Within K 标在加法圆下。 |

## 贡献与布局修改

| 审核建议 | 本版落实 |
|---|---|
| 总览直接显示 Router | (a) 放大紫色 Person-conditioned router (b)，由 prefix 产生的 normalized F5 和头框输入，只输出 S；S 分别控制收集与回填。 |
| 显示共同选区 | (b) 在 max 后加入紫色 Shared support u，在 Top-K 后加入青绿／白色 Shared mask S。support 与 hard mask 用不同颜色区分。 |
| 压缩沿用配置 | 删除 FEATURE BUS 和 GT HEAD BOXES BUS 粗总线；用一组紧凑的 2/5/8/11 网格接前段与回填，8/11 为蓝绿混合。 |
| 逐人计算起点 | 四层网格→Repeat per person→Concat + projection→Head-box embedding + decoder；橙色 Per-person computation 从 Repeat 开始，projection 位于人物维度。 |
| 双栏与小标签 | 保留双栏，画布从首轮约 178×99 mm 增至约 178×119 mm，给条件、选区和公式留空间；ViT-L 索引移到 caption。PPT 正文 9–10 pt、辅助标签至少 7.5 pt。输入继续使用 Schematic 配图，真实案例单独归档。 |

## 网格逐格复查

按左上为原点、1-based 行列：

| 行 | Selected deep 中的青绿列 | Restored activations 中的青绿列 |
|---|---|---|
| 1 | 2 | 2 |
| 2 | 4、5 | 4、5 |
| 3 | 1 | 1 |
| 4 | 3 | 3 |
| 5 | 无 | 无 |

Raw route 网格全部 25 格蓝色；恢复网格其余 20 格蓝色。小网格只表达替换坐标，真实预算为 512/1024；caption 明确格点数量不代表实际预算。

## 连线复查

- (a) RGB→全图前段→Gather→稀疏后段；5 个特殊 token 单独绕过 Gather；raw block-5 激活绕行到回填。Router 与四层特征组之间没有数据箭头。
- F5 已接 prefix，Router 保留 F5／头框两路入口。前段特征线绕开输入框，经下方 2/5 细线进入四层组；回填后 8/11 进入同组，再接 Repeat。没有回填直接绕过四层组进入 Repeat 的路径。
- (b) 三路输入、三个输出、三图到 max、max→共同分数→优先项加法→Top-K→共同 mask 均有连接。头框池化位置、坐标条件与 head priority 各有输入；固定 escape 单独标识。
- (c) 同一 S、两种激活源、替换后 T_l 和最后 LN 均可见。support 示意与归档真实预测分别使用。

## 交接

修改过程保留 v04–v06，实际英文编辑提示词逐版保存；v07 为当前讨论入口。PPT 几何、标签与公式、中英 caption、图计划、版本记录及资产 SHA 清单同步。本轮保留原审核文件及 v01–v03，中文正文和模型实现由原会话维护。

已在浏览器查看 `ai_drafts/fig_framework_v07_print_check.html` 整页截图。原图 1536×1024 px；178 mm 对应 672.75×448.5 CSS px，86 mm 对应 325.04×216.69 CSS px，两图均成功加载。采用双栏；主路径、Router 与回填关系可辨，PPT 继续将条件盒等小标签按正文 9–10 pt、辅助至少 7.5 pt 重排。单栏需要拆分面板。尺寸与结果同步登记于资产清单。

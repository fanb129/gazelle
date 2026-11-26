# 方法框图 v03 审阅

日期：2026-11-26。任务：W15-FIG-REVIEW。对象：`ai_drafts/fig_framework_v03.png`，1683×935 px，SHA256 `3a80f2b3d8f4d6715ea4581961b1b384fd57b84d10abbe24fe8cfb9bc020e838`。

**结论：保留“总览＋人物条件路由＋回填”的三面板结构，可以作为 PPT 重画底稿。下一版先补齐人物外观分支与 support 输出连线，统一回填网格，再简化主流程。当前仍为 Draft。**

## 1. 已与实现一致的内容

- 全图 dense prefix 之后选择空间位置，选中的 patch 才进入共享 sparse suffix；没有画成先完成全图深层计算再剪枝。
- ViT-B 使用 0-based blocks 0–5／6–11，四层取样 2／5／8／11；图注补充 ViT-L 配置即可。
- 头部外观直接从共享中层网格池化；输入为 RGB 与真实头框。
- 三张人物 support **均已连到** pointwise max。聚合后加入预算内优先项，再做一次 Top-K，符合 `router.py:181–213`。
- 512 个空间 patch 与另保留的 5 个特殊 token 分开；所选 patch 对应原始位置 RoPE。
- 深层 8／11 特征先回填再进入四层特征库；未选位置的来源是 raw block-5 激活。
- “独立 3×512／共享 512”标为空间槽位，没有写成端到端速度倍数。

## 2. 下一版直接修正

| 顺序 | 图中位置与实际观察 | 重画要求 | 实现依据 |
|---|---|---|---|
| 1 | (b) `Head appearance + box coordinates` 到 `Support predictor` 没有箭头；predictor 到右侧三张 support 也没有输出线 | 补齐外观条件输入；predictor 输出分成 P1／P2／P3 三条支路，明确为同一预测器对不同人物应用。现有三图→max 连线保留 | `gazelle/routing/router.py:169–184`，场景、人物外观＋头框、相对几何三路相加后预测 |
| 2 | (c) 两个来源网格为 5×5，结果网格为 5 行×6 列；部分绿色格的列位置发生变化 | 三个网格统一为同样的 5×5；选中格坐标逐格一致，其他格使用中层蓝色。给回填模块加 `Indices S` 端口，与 Gather 共用同一 S | `gazelle/routing/backbone.py:158–185`，gather 与 scatter 使用相同索引 |
| 3 | (c) `Before normalization` 下用 `F_l` 表示 raw 激活，且没有写出最终 LN；与已有 F5 输入和 caption 的符号不同 | 使用下列 `T_l`／`F_l` 三行，保留 raw route activation 与 normalized feature 的区分 | `gazelle/routing/backbone.py:184–188`；现有 `FIGURE_CAPTIONS.md` 已使用这套区分 |
| 4 | (b) `K = 512 / 1024` 把整数预算写成分数 | 改为 `K = 512`，下一行 `50% of 1024 patches`；正文可用 ρ=0.5 | `gazelle/routing/router.py:202–212`，K 是 Top-K 的整数个数 |
| 5 | (b) `Head + escape priority` 没有展示其来源 | 头框支路接 head priority；escape 可标为 `Fixed escape positions`。两者仍在 Top-K 前相加，不在选择后追加 token | `gazelle/routing/router.py:194–211` |

回填公式建议：

```text
T_l(p) = deep_l(p),   p in S
T_l(p) = T_r(p),      p not in S
F_l = LN(T_l),        l in {8, 11}, r = 5
```

这里的 `T_r` 是归一化前 block-5 patch 激活；每个深层取样点都以同一份 `T_r` 为回填底图。图 (a) 特征库中的 8／11 也建议画成蓝绿混合网格，延续这一颜色含义。

## 3. 贡献表达与布局

1. **在 (a) 直接显示紫色 `Person-conditioned router (b)` 模块。** 由 F5 和头框输入，输出 S 到 Gather；保留 (b) 展开细节。当前 (a) 只有小小的 `Indices S (b)` 端口，首次阅读需要跨面板寻找核心方法。
2. **让“不同人物需求如何变成一个共同选区”可见。** (b) 可在 max 后补一张聚合小网格，Top-K 后补一张选中 mask；概念网格继续标 Schematic。预算、公式和选区对应，不填入伪造实验数值。
3. **压缩沿用的多层解码配置。** 将 `FEATURE BUS` 与虚线 `Feature bank` 合并成一组四层网格，减少两条横贯全图的粗总线。细节留给 caption，给 Router 条件分支和选区让出空间。
4. **标清逐人计算的起点。** 当前代码在通道拼接／projection 前已将四层特征复制到人物维度；可以在特征库后加 `Repeat per person`，再接 `Concat + projection → Head-box embedding + decoder`。同图共享的是编码路径，实测实现中的 projection 和解码随人物数增加。对应 `gazelle/model.py:241–274,306–321`。
5. **保持双栏输出，放大小标签。** 按已有规范最终宽 178 mm，正文目标 9–10 pt，辅助标签至少 7.5 pt；ViT-L 索引放 caption。输入可换成已归档的真实 RGB／GT 头框，增强任务直观性；support 示意与真实实验图分开使用。

主图应让读者顺着三件事阅读：**从共享中层特征提取人物条件 → 固定预算协调不同人物的选区 → 只对共同选区执行一次深层编码，并回填解码。** DINOv3 和四层拼接作为底座配置，颜色与面积优先突出 Router 和共享稀疏执行。

## 4. 下一步交接

- 保留 v01–v03 和生成记录；按第 2 节五项修正生成 v04，或直接在 PPT 重画时落实。
- 重画后先逐一核对三路条件、三个人物输出、max、优先项、Top-K、S 的去向以及回填格点，再检查缩小后的标签。
- 本轮产出为审阅文件；未修改 AI 图片、模型代码、中文正文和实测结果。图的 Approved 状态由用户确认。

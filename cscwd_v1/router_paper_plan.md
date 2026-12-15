# Router 效率线 · CSCWD 论文方案

> 依据：`COVERAGE_AWARE_ROUTING_IDEA_PROGRESS.md`（总账）与 `experiments/coverage_router/` 原始结果。
> 状态：方案稿。所有数字均来自真实跑过的结果，缺的消融标为"待补"，不编。

## 0. 一句话定位（CSCWD 视角）

> 多人协同场景要持续感知"谁在看什么"，但现有 gaze target estimation 让整张图走完同样贵的深层视觉推理、且多人各自重复——撑不起多人实时协同。本文在 DINOv3 中层根据"谁在看"预测一个高召回 gaze support，只让深层 blocks 处理 support 内的 token，把深层计算变成 gaze-conditioned，用小幅精度代价换批量推理加速 + 多人共享一次前向。

**不是"刷点"，是"可部署性"——这是 CSCWD（IEEE SMC 的 CSCW/系统会）的题眼。**

## 1. Motivation（四步，落 Introduction）

1. 协同工作（远程会议、协作设计、多人评审）的底座是 shared gaze awareness：参与者要知道别人在看什么/看谁。
2. CV 的 gaze target estimation 能细粒度定位"谁在看哪"，但现有方法（Gaze-LLE、GazeSpot）的计算结构是**整张图 → 完整深层 backbone → 再注入人物信息**：backbone 决定"哪些区域值得深挖"时，根本不知道当前查询的是谁。即使 gaze 落点只可能在少量区域，所有 patch 都过同样贵的深层 blocks。
3. 这在多人协同场景是双重浪费：一张图多人共享同一场景，却要对每个人物重复完整深层前向，无法支撑持续、多人、实时的感知。
4. gap：缺一个 gaze-conditioned 的计算方案——把深层计算分配到"值得看的 support"，让多人共享一次前向。

## 2. 贡献（四条）

1. **问题重述**：gaze query 与 backbone 深层计算分配之间的结构性错配（不只针对一篇，是一类）。
2. **Coverage-aware single-mask routing**：人物条件化的 free-form support（可多峰、不规则，不是固定 FOV cone）；多人用 max-union 单 mask，不增加第二条 DINO 分支。
3. **真实 backbone 稀疏化**：路由发生在 DINOv3 内部，patch/RoPE 同步 gather，未选位置用浅层特征（early-exit）回填——不是 decoder 末端乘 mask。
4. **Accuracy–efficiency evidence**：正式 GazeFollow 结果 + learned-router 因果对照 + 三 seed + B1/B4/B8 实测效率。

## 3. Method（三块）

```
输入图像
  → DINOv3 blocks 0–5（全部 patch，dense）
  → Coverage Router：scene feature + head appearance + bbox-relative geometry
        → 每人 free-form support → 同图多人 max-union → Top-K（固定 K，优先 head footprint + escape anchors）
  → DINOv3 blocks 6–11：只处理 K 个 patch + special tokens（patch/RoPE 同步 gather）
  → scatter 回 32×32，未选位置用 block-5 early-exit 特征回填
  → 原 multi-layer decoder → heatmap / in-out
```

- 底座：DINOv3 + multi-layer decoder（Router 线自训 dense 底座，具体 ViT-B/L 与 GazeLLE/GazeSpot 关系以实现文档为准）。
- 训练：staged recipe（dense 15ep → support 3ep 只训 Router → K100→K75→K50 只训 decoder）；joint training 已证伪。

## 4. 实验

### 4.1 数据集与指标

| 数据集 | 角色 | 指标 |
|---|---|---|
| **GazeFollow** | 主数据集（静态，~122k 图/130k 人物；official test 4,782 single-head） | AUC↑、Avg L2↓、Min L2↓ |
| GazeFollow split-clean multi-head 子集（428 图/1008 人物） | 多人共享的精度分层 | single/two/three-plus 分层 AUC/L2 |
| VAT | 跨数据集（**当前失败**，写 limitation） | AUC/L2/AP |
| RTX 3090 正反序 benchmark | 效率 | B1/B4/B8 latency、throughput、peak memory |

### 4.2 主表（GazeFollow official，已冻结，🔒）

| | AUC↑ | Avg L2↓ | Min L2↓ |
|---|---:|---:|---:|
| matched dense | 0.957264 | 0.102592 | 0.043748 |
| **learned K50** | 0.956462 | 0.104375 | 0.045044 |
| K50 − dense | −0.000802 | +0.001783 | +0.001296 |

公开 SOTA 同协议表（Gaze-LLE 等）**待整理**（总账 R1 未完成）。

### 4.3 效率表（已就绪 ✅）

| batch | speedup | latency | throughput |
|---|---:|---:|---:|
| 1 | 1.002x | −0.15% | +0.25% |
| 4 | 1.061x | −5.72% | +5.49% |
| 8 | 1.149x | −12.93% | +14.56% |

（K50 vs dense；K50 vs K100 在 B4/B8 快 15.85%/19.24%。无显存收益，只报批量 throughput。）

### 4.4 消融（现成 vs 待补）

| 消融 | 状态 | 回答 |
|---|---|---|
| learned vs untrained Router（因果） | ✅ 已有 | learned +0.005 AUC / −0.012 L2，coverage 53%→95% |
| matched dense（公平预算） | ✅ 已有 | L2 持平、AUC 小幅代价 |
| 三 seed | ✅ 已有 | AUC delta −0.001153 ± 0.000159 |
| **A1 Router 输入（geometry/head/full）** | ⬜ 待补（投稿前必须） | 三个输入各自贡献 |
| **A2 预算 Pareto（K25/K50/K75）** | ⬜ 待补（投稿前必须） | 精度-效率折中曲线 |
| **A3 early-fill vs zero-fill** | ⬜ 待补（投稿前必须） | 浅层回填是否关键 |
| A4 路由位置（block 2/5/8） | ⬜ 待补（建议） | block5 折中 |
| A5 多人 union 正式效率 | 🟡 部分 | union vs repeat latency |
| A6 逐样本统计/可视化 | ⬜ 待补 | support 图、失败案例、CI |

### 4.5 多人共享（CSCWD 卖点）

- 428 张 multi-head 图、1008 in-frame people，max-union 把 backbone 前向从 1008 person 次降到 428 image 次。
- 分层精度已有（multi-head 的 L2 代价比 single-head 明显，如实写）。
- **缺** union-vs-repeat 的正式 latency（A5）。

## 5. 明确不能声称的（红线）

- 不能写"无损""整网 FLOPs 减半""2x 加速"（B8 才 1.149x，且只批量）。
- 不能声称显存节省、B1 实时加速。
- 不能用 GazeFollow official（全 single-head）证明多人 union 精度。
- 不能声称 VAT 成立（K75 −0.010 AUC，失败）。

## 6. 9 天取舍（关键）

现成：主表、效率表、因果对照、三 seed、多人分层——**论文的骨架数字已经齐了**。

缺口是 3 个"投稿前必须"的消融（A1/A2/A3），每个是复用 frozen support 的短训练（几天内可完成，但三个加起来 + 写 6 页，9 天紧）。

**取舍方案**：
- 最低可行：A1 + A2 必做，A3 视时间（A3 的 zero-fill 对照如果太赶，可降级为正文一句话 + supplement）；A4/A5/A6 砍掉，多人共享只报"前向次数 1008→428 + 分层精度"，不报 union latency。
- 若 3 个消融都来不及：诚实收缩贡献——不写"三个输入都必要"，只写"learned routing 有因果贡献"（已有证据），输入消融留 supplement 或下一版。

## 7. 相对时序线/社会注视线的优势

1. 主结果已冻结、有 provenance，不是"从零赌"；
2. CSCWD 匹配硬（效率/多人/可部署，可量化）；
3. 与 ICASSP 的 GazeSpot（精度）不重叠，效率 vs 精度是两个贡献；
4. 能进大论文（GazeSpot 精度章 → Router 部署效率章）。

# VR-01 · 第五章首周可靠性实验交接

[决策 D014](../DECISIONS.md) · [第 5 章](../../thesis/chapters/05_video.md) · [实验索引](../experiments/INDEX.md)

**完整特征导出、B0–B5 对照与审查已完成。产物和复现通过；当前 Router 可靠性增量未通过既定可行性门槛。** 建议保留 B3 简单融合基线，停止当前 Router 可靠性增量主张；Master 已按 D015 验收，下一步建议见 [VR-02](ch05_vr02.md)。本轮只看 VAT 单帧，未扩展时序、ChildPlay、K100、UI 或边云。

## 正式证据入口

| 内容 | 入口 |
|---|---|
| 审查结论、继续/停止建议与限制 | [REVIEW.md](../../cscwd_router/vr01/results/20261229_review/REVIEW.md) |
| 完整 B0–B5/乱序消融、覆盖率、阈值和校准 | [REPORT.md](../../cscwd_router/vr01/results/20261229_review/fit/REPORT.md) · [analysis.json](../../cscwd_router/vr01/results/20261229_review/fit/analysis.json) |
| 完整性与独立复核 | [数据核查](../../cscwd_router/vr01/results/20261229_review/integrity_audit.json) · [56 工作点与难例](../../cscwd_router/vr01/results/20261229_review/independent_checks.json) |
| 简单融合基线的补充区间 | [supplement.json](../../cscwd_router/vr01/results/20261229_review/simple_baseline_supplement.json) |
| 执行身份、文件 SHA 和复现 | [导出 manifest](../../cscwd_router/vr01/results/20261229_review/20261229_gpu0_features/export_manifest.json) · [归档清单](../../cscwd_router/vr01/results/20261229_review/ARCHIVE_MANIFEST.json) · [复现步骤](../../cscwd_router/vr01/results/20261229_review/REPRODUCE.md) |

## 固定输入与已关闭事项

- 完整 GR-02 C：DINOv3 ViT-L/16、`ggsf/sasa`、VAT seed0、K50；原执行 `8560767`，原 rate-6 test L2 选中 epoch 0。新增估计器仅用 train 拟合，底座仍是原 test-selected 检查点。
- 检查点 SHA `6dd1befcf1b63cfd7fd3ffa6928ec8e11f32efa268cac8e941859310618bc739`；原完整 test 预测 SHA `924a84cc1c7766c795eae9541d264b8f38fdd42b3fc7a6c1759ced9684f6faba`。
- 正式 run_id `20261229_gpu0_features`。train rate-6 22,641 查询（15,169 画内），完整 test 31,978 查询（20,655 画内、11,323 画外）。查询键 `path + head_index`、sample_index、标签与官方标注全部对齐；head_index 不是跨帧轨迹 ID。
- 新 test 基础预测解压后与原预测逐字节一致。L2 0.088621145987、逐人 AUC 汇总 0.947309629020、AP 0.892322608849；新增熵统计最大差 2.27e-7，符合预定 1e-6 容差。AUC 未从热图重新计算。
- 7 项针对性测试通过；6 次轻量拟合收敛；56 个工作点的报点数和错误数由保存系数及原坐标独立复核。无 GT/L2/AUC/真值覆盖输入泄漏。
- 导出曾因错误覆盖 cuDNN TF32 默认值导致首个 smoke 不一致，已修正；失败结果未混入正式数据。覆盖层提交 `c6d049f`、`b0567e6`、`4e339e2`；分析及报告工具执行版本 `e1f0cbf`。原模型、检查点和投稿产物未改。

## 三个问题的结论

1. **高分仍有错误。** 画内分数 ≥0.9 的 10,280 查询中，852 实际画外、1,872 画内偏离，联合错误率 26.50%。高分且 test 熵底四分位的描述性子集有 462/4,825 个错误；主要工作点下 B3/B4/B5 全部保留这 462 个错误。
2. **人物 Router 独立增量未验证。** 主比较 B4 对 B3，多错 27 点，风险增加 0.169 个百分点；片段簇 95% 区间 [-0.380, +0.781] 跨零。B4 未胜过同维数乱序对照，低覆盖及主要点有方向反转。
3. **简单融合可降险，新增方案未过门槛。** B3 对仅画内分数 B1 相对降险 16.49%，补充片段簇区间 [-8.081, -1.651] 个百分点未跨零。B5 对最强简单基线 B3 相对降险仅 2.07%，低于既定 10%，片段簇区间 [-1.461, +0.530] 仍跨零。

主要点预先固定 50% 覆盖，每方法 15,989 点，联合命中为真值画内且 L2 ≤0.1：

| 方法 | 错误数 | 联合错误率 |
|---|---:|---:|
| B3：分数 + 热图统计 | 4,052 | 25.34% |
| B4：B3 + Router | 4,079 | 25.51% |
| B5：分层乘积 | 3,968 | 24.82% |

风险下降来自查询选择，不是坐标纠正。B5 两个估计器共 32 个系数，B4 为 16 个，不能把小幅差异完全归因于分层结构。所有等覆盖表均为 test 离线排序；B3 的 train 50% 分位阈值在 test 仅覆盖 43.27%，不能当作在线 50% 报点策略。

## 成本、待核实与下一步

- 共用 GPU 0 冻结导出用时 7,872.64 s（131.21 分钟，另有启动开销），含数据加载、GT 统计和文件写入。两次 smoke 额外 1,024 查询；前一完整尝试在 GPU 前停止，零查询。实际执行记录已归档。
- CPU 完整分析 40.85 s，六次拟合及打分合计约 1.52 s。**在线额外开销 ≤5% 尚未测量**，不能用导出或离线处理耗时代替。
- 当前特征方案未通过效果门槛，执行会话建议停止该 Router 可靠性增量支线。结论限于本轮配置，不推断所有 Router 可靠性方法均无效。
- 交 Master 决定是否以 B3 为基线另评分级输出、状态维护与恢复；时间机制本轮未验证，不能据此判定整个第五章或 GOO-real 备选路线。以上为归档时建议，已归并至 D015。

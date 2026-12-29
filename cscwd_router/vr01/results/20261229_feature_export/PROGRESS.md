# VR-01 冻结特征补测 · 已完成

**完整导出和 CPU 对照审查已完成，当前 Router 可靠性增量未通过预定门槛。** 正式结论见 [审查报告](../20261229_review/REVIEW.md)，全组结果见 [完整对照](../20261229_review/fit/REPORT.md)；当前任务摘要见 [交接](../../../../research/handoffs/ch05_feasibility.md)。

## 实际执行

- 原模型执行源 `8560767`，完整 GR-02 C（VAT ViT-L K50），检查点 SHA `6dd1befcf1b6…`。原模型、权重、投稿和旧结果未修改。
- 正式 run_id `20261229_gpu0_features`，服务器产物根 `/home/fb/src/paper/gazelleV1/experiments/vr01/20261229_gpu0_features/`。train rate-6 22,641、test rate-1 31,978 查询全部完成。
- 用户明确指定继续使用 0 卡，导出采用 `--allow-shared-gpu`。GPU UUID `GPU-9abd86a3-e5fb-bca1-4843-b29aefbfbd46`；[启动记录](gpu0_launch.json) 和 [负载快照](gpu0_resource_snapshot_01.json) 保留实际资源条件。
- 原覆盖层 `c6d049f`；后端修正及 smoke 证据 `b0567e6`；实际共享卡导出代码 `4e339e2`；CPU 分析和报告工具版本 `e1f0cbf`。完整 manifest 和 SHA 见 [归档清单](../20261229_review/ARCHIVE_MANIFEST.json)。
- 新 test 基础预测与原文件解压内容逐字节一致；新增熵统计最大差 2.27e-7，未放宽 1e-6 容差。数据核查、系数、图表和独立复核均已正式归档。

## 保留的异常与纠正依据

首个各 256 查询 smoke 完成但分数不一致：导出器错误覆盖了原准确率脚本的 cuDNN TF32 默认值，见 [smoke_audit.json](smoke_audit.json)。修正后第二次 smoke 的坐标、分数、AUC、L2 全部一致，见 [smoke_v2_audit.json](smoke_v2_audit.json) 与 [backend_defaults.json](backend_defaults.json)。失败版本没有混入正式特征。

前一完整尝试 `20261229_defaults_v2_features` 在 GPU 前停止，零查询。原因是 0 卡被另一用户占用；用户随后明确要求继续使用 0 卡，按共用模式重启正式任务。记录见 [full_launch.json](full_launch.json) 和 [first_full_attempt_pause.json](first_full_attempt_pause.json)，没有操作其他用户的进程。

## 结果及下一步

主要 50% 覆盖（每方法 15,989 点）：B3 25.34%、B4 25.51%、B5 24.82%。B4 对 B3 未见稳定独立增益；B5 对最强简单基线 B3 相对降险 2.07%，低于 10% 门槛，分组区间跨零。B3 对仅画内分数的降低可保留为简单基线。完整统计、分组区间、阈值和校准见正式报告。

完整导出合计 131.21 分钟，另有启动开销；两次 smoke 额外 1,024 查询。本地分析 40.85 s，拟合及打分约 1.52 s。在线额外开销 ≤5% 仍未核实，不能用共用卡导出吞吐代替。

当前不重复启动导出或扩大实验范围。复现步骤见 [REPRODUCE.md](../20261229_review/REPRODUCE.md)。Master 负责归并停止当前 Router 可靠性增量主张的建议，并决定是否另评分级输出与恢复。

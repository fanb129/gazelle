# 实验索引

按编号定位证据。论文中报告的值与后续重评使用独立编号，原始数值由链接中的运行记录维护。实验前查 [服务器数据集索引](DATASETS.md)，对照定义、样本和时间单位见 [协议](PROTOCOLS.md)。

| 编号 | 研究对象与归属 | 证据入口 | 状态 |
|---|---|---|---|
| GS-01 | 原始 GazeSpot B/L，GF 与 VAT 主表，第 3 章 | [ICASSP 第 3 页表 1](../../icassp2027/Fan.pdf) · [来源](../../icassp2027/RESULT_PROVENANCE.md) | 已报告 |
| GS-02 | ViT-B 组件消融、骨干对照，第 3 章 | [ICASSP 第 4 页表 4](../../icassp2027/Fan.pdf) · [审稿追溯](../../icassp2027/rebuttal/reviews_analysis_zh.md) | 有结果，部分行口径待核实 |
| GS-03 | 拥挤分组、框扰动、跨域与计算，第 3 章 | [命令](../../rebuttal/p0_experiment_commands.md) · [≥4 人](../../rebuttal/results/p0/vat_crowd_bbox_noise_test_crowd_ge4.json) · [GOO-real](../../rebuttal/results/p0/gooreal_eval.json) · [计时](../../rebuttal/results/p0/complexity_latency.json) | 有原始记录 |
| SR-01 | CSCWD 单帧 K50 与同权重 K100，第 4 章机制 | [精度](../../cscwd_router/results/final_k100_seed0/summary.md) · [表 II](../../cscwd_router/latex/ieee_template/IEEEtran/tables/02_efficiency.tex) · [溯源](../../cscwd_router/results/RESULT_PROVENANCE.md) | 已验证 |
| SR-02 | 条件打分、多人共享，第 4 章机制 | [打分消融](../../cscwd_router/results/W7D_ABLATION_REVIEW.md) · [表 III](../../cscwd_router/latex/ieee_template/IEEEtran/tables/03_condition_ablation.tex) · [表 IV](../../cscwd_router/latex/ieee_template/IEEEtran/tables/04_multi_query.tex) · [计时](../../cscwd_router/results/W10_MULTI_EFFICIENCY_REVIEW.md) | 已验证，含限制 |
| SR-03 | 原 Router 跨域评估，补充候选 | [GOO-real](../../cscwd_router/results/W11_GOOREAL_REVIEW.md) | 已验证，不并入 GS-03 |
| GR-01 | 完整 ViT-B，`247c7d9`，`20261217_v1` | [GF](../../cscwd_router/results/gazespot_router_v1/gazefollow/vitb/seed0/20261217_v1/RESULT_PROVENANCE.md) · [VAT](../../cscwd_router/results/gazespot_router_v1/vat/vitb/seed0/20261217_v1/RESULT_PROVENANCE.md) | seed0 已验证 |
| GR-02 | 完整 ViT-L，`8560767`，`20261219_vitl_v1` | [GF](../../cscwd_router/results/gazespot_router_v1/gazefollow/vitl/seed0/20261219_vitl_v1/RESULT_PROVENANCE.md) · [VAT](../../cscwd_router/results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/RESULT_PROVENANCE.md) · [三路精度](../../cscwd_router/results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/evaluation/accuracy.json) | seed0 已验证 |
| GR-03 | 完整模型 MACs、参数、B1/B8、显存 | [报告](../../cscwd_router/results/gazespot_router_v1/FINAL_REVIEW_20261221.md) · [JSON](../../cscwd_router/results/gazespot_router_v1/FINAL_RESULTS_20261221.json) · [L 同卡复核](../../cscwd_router/results/gazespot_router_v1/L_GF_B1_RECHECK_REVIEW_20261221.md) · [B 跨卡补测](../../cscwd_router/results/gazespot_router_v1/B_GPU3_GF_B1_REVIEW_20261225.md) | 均已收口 |
| TM-01 | 早期时序候选，第 5 章背景 | [当前帧](../../cscwd_v0/results/r4_current_frame_comparison.md) · [历史效用](../../cscwd_v0/results/r4_history_utility.md) | 已归档 |
| TM-02 | ConvLSTM，第 5 章背景 | [停止记录](../../cscwd_v1/results/convlstm_v1_stopped_summary.json) | 6 轮，已停止 |
| VR-01 | GR-02 C，VAT 错误分布、Router 增量与等报点覆盖率对照 | [正式审查](../../cscwd_router/vr01/results/20261229_review/REVIEW.md) · [全组结果](../../cscwd_router/vr01/results/20261229_review/fit/REPORT.md) · [交接](../handoffs/ch05_feasibility.md) | 完整导出与 B0–B5 审查已完成；B4/B5 未过既定增益门槛，保留 B3 基线，在线开销待核实 |
| VR-02 | 冻结 B3，未报点时的状态信息与同人重入恢复 | [正式报告](../../cscwd_router/vr02/results/20261229_vr02_cpu_v1/REPORT.md) · [任务交接](../handoffs/ch05_vr02.md) | A/B CPU 验证及原生轨迹映射已完成；状态主点风险 11.65% 未达 10%，两帧确认/EMA 均未过收益与代价门槛，建议停止本轮增益主张，待 Master 验收 |
| VD-01 | GR-02 逐人物互补性和增量耗时 | [旧方案](../handoffs/ch05_vd01.md) | 暂缓，暂无四格结果 |

## 查错示例

同为 VAT、ViT-L、K50，SR-01 的 L2 为 0.089676，GR-02 的 C 为 0.088621146。前者属于原单帧路由，后者保留完整门控和 SASA。第 3 章引用 GS-01 的稿件值时，不能用 GR-02 的 A 覆盖它。

登记新实验时追加编号、工作、用途、运行入口、状态与适用章节。在运行目录记录 commit、配置、权重 SHA、数据版本、选中轮次、评估范围和结果。未改变研究结论的重测用原编号的补充记录。

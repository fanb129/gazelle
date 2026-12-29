# 分章实验表来源

[第 3 章](03_gazespot.md) · [第 4 章](04_router.md) · [第 5 章可靠性](05_reliability.md) · [第 5 章历史探索](05_temporal_history.md) · [实验登记](../../research/experiments/INDEX.md) · [协议](../../research/experiments/PROTOCOLS.md)

稿件值保留原精度。实测表按同一数据集、同一权重取整组指标，差值与比值用未舍入值计算。轮次从 1 起算，文件名和历史基线的第 0 轮沿用原记录。— 表示未报告或不适用。覆盖率、AP 和 AUC 用 0–1 表示，百分数另标。GF 为 GazeFollow，VAT 为 VideoAttentionTarget。

## 第 3 章

| 编号与表项 | 来源及定位 |
|---|---|
| GS-01 主表、训练 | [MM](../../rebuttal/2026ACMMM-fanb-final-3.pdf) 第 6 页表 2 含 B/L，[附录](../../rebuttal/Appendix%20of%20GazeSpot.pdf) 第 1 页表 1–2。[ICASSP](../../icassp2027/Fan.pdf) 第 3 页表 1 仅列 GS-L。[结果来源](../../icassp2027/RESULT_PROVENANCE.md) 另列 Mi 等。Gaze-LLE-B 的 GF AUC 以原文表 3 的 0.956 为文献值，ICASSP 转录 0.958 单列。 |
| GS-01 复评 | 下列 GR-01/02 的 `dense_checkpoint`、`accuracy_fp32.a_dense`。GF 和 VAT 分别为历史 `epoch_14.pt` 和 `epoch_7.pt`。 |
| GS-02 消融 | MM 第 8 页表 4–5，ICASSP 第 4 页表 4(a,b)。[MM 答复](../../rebuttal/rebuttal.pdf) 第 1 页右栏空间先验、表 3–4，附录第 2 页图 2 从左至右。答复对照与投稿消融各自保留，未见逐行检查点。 |
| GS-03 分组 | MM 第 5–7 页表 1、3 含 AP，ICASSP 第 4 页表 3 含 ≥4 合并行。分组沿用各稿基线名称，≥4 的 7.5% 为稿件展示值。骨干表 0.139 的运行[待核实](../../icassp2027/rebuttal/reviews_analysis_zh.md)，不作扰动降幅分母。 |
| GS-03 扰动 | [=4](../../rebuttal/results/p0/vat_crowd_bbox_noise_test_crowd_eq4.json) · [>4](../../rebuttal/results/p0/vat_crowd_bbox_noise_test_crowd_gt4.json) · [≥4](../../rebuttal/results/p0/vat_crowd_bbox_noise_test_crowd_ge4.json) 的 `metadata` 与 `results`。末层和 GS 分别为 `train_vat_vitb_v0/2026-03-20_22-30-50` 与 `train_vat_sasa_ggsf/2026-03-12_19-24-13`。 |
| GS-03 GOO-real、开销 | ICASSP 第 4 页表 2，[GOO 实测](../../rebuttal/results/p0/gooreal_eval.json) 和[开销实测](../../rebuttal/results/p0/complexity_latency.json)。GOO 基线按 JSON 为 DINOv3 末层。权重由结果来源及 [help.md](../../help.md) 第 93–100 行映射，命令输出名带 `1`，归档 JSON 不含权重 SHA。开销以 JSON 的 448²/512² 为准。 |
| CP-ZS-01 官方 / GS 零样本补测 | [四组汇总](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/summary.json) 的 `metrics.{official,gs_dense}.{full,child,adult}`；逐单元见 [official](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/official/summary.json)、[GS](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/gs_dense/summary.json)。GF 权重分别为 `abb2950b3f`、历史 `epoch_14 / 835ffc33fa`。两组原完成结果由 `20261228_vitl_seed0` 原样复用，与第 4 章为同一批预测，未重复训练或推理。 |
| ChildPlay 文献 | [Gaze-LLE 正文](../../cscwd_router/latex/reading_gazelle/gazelle_cvpr2025_main.pdf) 第 4 页式 (3)、第 5 页训练设置、第 6 页表 3–5、第 7 页图 3。[补充材料](../../cscwd_router/latex/reading_gazelle/gazelle_cvpr2025_supplement.pdf) 第 6 页表 15、第 8–9 页 §15 与图 9。仅录文献值。 |

## 第 4 章

[CSCWD 终稿](../../cscwd_router/latex/ieee_template/IEEEtran/cscwdV1.pdf) 第 5 页表 I–IV。以下 SR、GR 路径相对 [cscwd_router/results](../../cscwd_router/results/)。各运行的 `manifest.json` 查初始化、训练配置与数据，`summary.json` 查选模、权重和完整指标。支持度与任务阶段分别查 `support_history.json` 和 `sparse_decoder_history.json` 或 `history.json`。正式 SR/GR 中 GF 取完整 test Min L2，VAT 取 rate 6 test L2，平局看 AUC、较早轮次。W20 AP 另按 AP 含父权重选模。正式指标取 rate 1。早期探索沿用各自的留出集、聚合单位与选择记录。

| 编号与表项 | 来源及定位 |
|---|---|
| SR-01 精度 | [K50/K100](../../cscwd_router/results/final_k100_seed0/) 下 `{gazefollow,vat}/vit{b,l}/summary.json` 的 `request.source`、`K50_saved` 与 `K100`。GF 见 [B](../../cscwd_router/results/testselected_k050_seed0/gazefollow/vitb/summary.json)、[L 收口](../../cscwd_router/results/testselected_k050_seed0/gazefollow/vitl/interrupted_summary.json)，VAT 见 [B](../../cscwd_router/results/vat_from_gfb_router_k050_joint_seed0/summary.json)、[L](../../cscwd_router/results/vat_from_gfl_router_k050_joint_seed0/summary.json)。[官方 GF-B 复测](../../cscwd_router/results/t4_gf_fulltrain_seed3106/accuracy/dense_official.json) 为 T4。 |
| SR-01 计算与计时 | [CPU 结构计数](../../cscwd_router/results/cpu_macs_seed0/summary.json) 的 `cells` 与 `summary`。E3 各运行 `summary.json` 的 `efficiency` 与正反序原测见 [GF-B/L](../../cscwd_router/results/efficiency_dinov3_seed0_20261124/gazefollow/)、[VAT-B](../../cscwd_router/results/efficiency_dinov3_seed0_20261124_vatfix/vat/vitb/)、[VAT-L](../../cscwd_router/results/efficiency_dinov3_vatl_seed0_20261124/vat/vitl/)。 |
| SR-02 条件与配对 | [S+、(S+G)+、Full+](../../cscwd_router/results/final_ablation_seed0/summary.json) 对应 scene_only、scene_geometry、full。[U−](../../cscwd_router/results/overnight_20261126/unconditional/) 复用 scene_only 的支持度权重并关闭头框优先。[配对原值](../../cscwd_router/results/chinese_experiment_review_20261126.json) 取 `paired_comparisons`。scene_head 中止。 |
| SR-02 多人 | [精度](../../cscwd_router/results/final_multi_seed0/summary.json) 的 `quality` 与 [抽样帧](../../cscwd_router/results/final_multi_seed0/cohort.json)。[计时](../../cscwd_router/results/self_multi_timing_seed0/summary.json) 取 `timing`，固定一帧。独立为 independent，共享为 union。 |
| SR-03 GOO-real | [W11 文献来源与协议](../../cscwd_router/results/W11_GOOREAL_REVIEW.md) · [实测](../../cscwd_router/results/gooreal_zero_shot_seed0/summary.json) 的 `metrics` 和各模型 `reports`。 |
| SR 补充 | [E2](../../cscwd_router/results/testselected_k050_seed0/vat/) · [E2C](../../cscwd_router/results/vat_continue_k050_lr1e5_seed0/) · [W20 AP](../../cscwd_router/results/overnight_20261126/ap/) 各自的 vitb、vitl 目录。[W20 更新步数](../../cscwd_router/results/W20_OVERNIGHT_REVIEW.md) · [R1 逐轮](../../cscwd_router/results/vatl_epoch_selection_history.json)。初值取转移运行的 `initial_test.json` 和 E2C 的 `probes.json`。 |
| GR-01/02 | [机器汇总](../../cscwd_router/results/gazespot_router_v1/FINAL_RESULTS_20261221.json) 的 `models.{b,l}.datasets` 及 `sources`。B 为 `247c7d9 / 20261217_v1`，L 为 `8560767 / 20261219_vitl_v1`。每个数据集的 `evaluation/accuracy.json` 中 A 为历史完整 GS，B 与 C 共用选中的 GR 权重。 |
| CP-ZS-01 四组零样本补测 | [manifest](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/manifest.json)、[四组指标](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/summary.json)；official / A / B / C 分别对应 `official / gs_dense / gr_k100 / gr_k50`。A 为上述历史 GS，B/C 共用 GR-02 GF 第 3 轮 `6bb34775fa`。GT 点命中数由[本地核对](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/verification.json)的 `cells.{gr_k100,gr_k50}.metrics.{full,child,adult}` 取值。 |
| GR-03 | [原测](../../cscwd_router/results/gazespot_router_v1/FINAL_REVIEW_20261221.md) 对应机器汇总的 `compute`、`timing_original`。[L 同卡](../../cscwd_router/results/gazespot_router_v1/L_GF_B1_RECHECK_REVIEW_20261221.md) 与 [B 跨卡](../../cscwd_router/results/gazespot_router_v1/B_GPU3_GF_B1_REVIEW_20261225.md) 分别取 `L_GF_B1_recheck` 和 `B_GF_B1_GPU3_supplement_20261225`。各 `evaluation/` 下查 `complexity.json`，计时查该目录与两次复核子目录的 `timing_b*_{forward,reverse}.json`。每个顺序合并 5×200 个时延样本取中位数，正反序取几何均值，显存取最大 allocated。 |
| 早期路由 | [归档摘录](../../cscwd_router/results/WRITING_EVIDENCE_20261122.json) 的 `gazefollow`、`vat_holdout`。本机 [experiments/coverage_router](../../experiments/coverage_router/) 下 `{gf,vat}_splitclean_{配置}_seed{seed}/summary.json` 取 `selection.metrics`。另见 `eval_holdout*.json`、`gf_sparse_init_controls/`、`gf_{配置}_seed3106/history.jsonl`、`query_unit_*.json`、`benchmark_*.json`、`formal_efficiency/`、`stage_profile_*.json`。计时输入为预加载的合成张量。 |

## 第 5 章单帧可靠性

[VR-01 数据](05_reliability.md) 对应 `c16f528` 的[审查](../../cscwd_router/vr01/results/20261229_review/REVIEW.md)。同目录 `fit/analysis.json` 提供基准、诊断、AUROC 和主比较区间，`fit/workpoints.csv` 为等报点数，`fit/train_thresholds.csv` 为训练侧阈值应用于 test。阈值列为显示精度。分组区间按固定选择掩码配对重采样，另查 `simple_baseline_supplement.json`。难例保留数查 `independent_checks.json`。B2_entropy 使用负熵排序。联合错误为画外报点或画内 L2 > 0.1。

## 第 5 章分级输出与画内重入

[VR-02 数据](05_reliability.md) 对应 `b8ab86c` 的原始交付及[验收补充](../../cscwd_router/vr02/results/20261229_vr02_cpu_v1/VERIFICATION.md)。固定 VR-01 的 B3 训练侧阈值 `0.5717840185784613`，test 报点覆盖 43.27%。与 VR-01 离线排序 50% 分列。

- A 来自 [A_results.json](../../cscwd_router/vr02/results/20261229_vr02_cpu_v1/A_results.json)。状态覆盖以 18,142 个未报点查询为分母，错误率以实际输出状态数为分母。区间按 128 个有未报点查询的片段重采样。主点为 `dual_0.10`。表内阈值仅作显示，精确值见 [train_selection.json](../../cscwd_router/vr02/results/20261229_vr02_cpu_v1/train_selection.json)。
- B 来自 [B_results.json](../../cscwd_router/vr02/results/20261229_vr02_cpu_v1/B_results.json)。正常画内剔除每次重入后的前 5 帧。成功平均等待按各方法的成功事件计算，配对差仅比较与 B3 共同成功的事件，按 131 个片段配对重采样。事后分组取 [independent_audit.json](../../cscwd_router/vr02/results/20261229_vr02_cpu_v1/independent_audit.json) 中的 `b3_unrecovered_posthoc`。

## 第 5 章历史探索

| 编号 | 来源及定位 |
|---|---|
| TM-01 | [v0 归档](../../cscwd_v0/results/) 的 `t3_stag_comparison`、`t5_ema_ablation`、`r1_split_and_diagnosis`，R4 的 `r4_{validation,official,state_supervised,current_frame}_comparison` 取 `candidate_rows` 与 `selected`。D2、D5、D6 依次为 `r4_state_calibration`、`r4_history_utility`、`r4_utility_selector`，均为 JSON。 |
| TM-02 | [停止快照](../../cscwd_v1/results/convlstm_v1_stopped_summary.json) 的 `baseline_metrics` 与 `training_history`。仅列完成轮次。 |

## ChildPlay 协议取证

| 对象 | 公开依据与边界 |
|---|---|
| Gaze-LLE | 官方仓库固定到 `2d78f9f3bd2a5db360354954ec1a4c526ee8ab55`。[README](https://github.com/fkryan/gazelle/blob/2d78f9f3bd2a5db360354954ec1a4c526ee8ab55/README.md#L34-L42) 列 GF、GF→VAT、GF→ChildPlay 三类权重。[模型](https://github.com/fkryan/gazelle/blob/2d78f9f3bd2a5db360354954ec1a4c526ee8ab55/gazelle/model.py#L12-L45) 与 [VAT 训练器](https://github.com/fkryan/gazelle/blob/2d78f9f3bd2a5db360354954ec1a4c526ee8ab55/scripts/train_vat.py#L42-L79) 支持冻结骨干、任务模块及新增分类分支的核对。公开 `scripts/`、`data_prep/` 仅见 GF/VAT，ChildPlay 的训练批量、采样、选模、框转换、有效样本及 AUC 网格没有完整运行清单。 |
| ChildPlay 作者基准 | `idiap/geomgaze` 固定到 `4906405325cf7b7ec93c28de5a8a1b594810c432`。[数据类](https://github.com/idiap/geomgaze/blob/4906405325cf7b7ec93c28de5a8a1b594810c432/datasets/childplay.py#L57-L123) 排除四类状态和 `inside_visible/gaze_x=-1`，使用标注头框并转成方框。[训练器](https://github.com/idiap/geomgaze/blob/4906405325cf7b7ec93c28de5a8a1b594810c432/train.py#L94-L103) 训练 stride 3，val/test 全量。[评估器](https://github.com/idiap/geomgaze/blob/4906405325cf7b7ec93c28de5a8a1b594810c432/eval_on_vat_childplay.py#L121-L162) 用有效画内查询算 AUC/L2。这些是 ChildPlay 基准实现，不能据此补写 Gaze-LLE 未公开的细节。 |
| P.Head 与数据条件 | [compute_lah.py](https://github.com/idiap/geomgaze/blob/4906405325cf7b7ec93c28de5a8a1b594810c432/compute_lah.py#L39-L127) 需要 `LAH_annotations/ChildPlay-test/` 检测框、`childplay_gt_looking_head*.csv` 和按 path/pid 配对的预测，排除与查询者高度重叠的框。本地未找到这些文件，服务器[数据索引](../../research/experiments/DATASETS.md) 未登记，计算条件待核实。 |

## CP-ZS-01 实测归档

`20261229_vitl_ssd_v1` 于 2026-12-30 00:18:57 +08:00 完成。第 3、4 章的 CP-ZS-01 表引用同一个 [summary.json](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/summary.json)，保留 JSON 精确值、表内显示 9 位小数。[核对说明](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/VERIFICATION.md)与[机器记录](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/verification.json)提供 85,560 条预测的 SHA/CRC、身份、GT、分组汇总及 L2 独立复算结果。

| 变体 | 实际执行来源 | 逐查询本地归档 |
|---|---|---|
| official | `c27e5de / 20261228_vitl_seed0`，官方 DINOv2-L/14 GF，448² | [official.jsonl.gz](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/predictions/official.jsonl.gz) |
| A dense | `c27e5de / 20261228_vitl_seed0`，完整 DINOv3-L/16 GS GF，512² | [gs_dense.jsonl.gz](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/predictions/gs_dense.jsonl.gz) |
| B K100 | 原运行前缀 10,300 条 + `80f3105 / 20261229_vitl_ssd_v1` 续算 11,090 条，DINOv3-L/16，512² | [gr_k100.jsonl.gz](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/predictions/gr_k100.jsonl.gz) |
| C K50 | `80f3105 / 20261229_vitl_ssd_v1`，21,390 条，DINOv3-L/16，512² | [gr_k50.jsonl.gz](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/predictions/gr_k50.jsonl.gz) |

协议为固定 GF 权重、FP32、TF32 关闭、batch 4、单图单人、test 全部有效画内查询。无 VAT 权重、ChildPlay 训练或目标域选模。full/child/adult 分别为 21,390/12,806/8,584 条查询、9,883/8,978/7,946 帧，子集帧可重叠。头框取标注方框，AUC 使用共同长宽比网格，L2 使用原生 64² 热图 argmax，定义见 manifest 的 `metric` 与准备清单的 `audit`。这是本项目对公开基准的适配，与上方 Gaze-LLE 文献表 4/5 各自独立；official 与 GS 的骨干及输入尺寸不同，不能将差值单独归因于某一组件。

所有原报告保留服务器路径与原字节，[archive_manifest.json](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/archive_manifest.json)给出服务器到本地路径映射、SHA 和压缩方式。准备清单、四份预测、父报告、K100 原前缀及 SSD 回执均随 Git 归档，可用同目录 `verify_archive.py` 离线复核。AUC 为重聚合已保存的逐查询值，L2 独立复算；模型权重和 45 个原 CSV 的 SHA 另由[服务器只读记录](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/provenance/server_readonly_verification.json)核实。提速观察仅作排障记录，不并入章节模型时延或吞吐表。SR、AP、P.Head 本轮未测，不补 0。

## 覆盖与缺项

| 项目 | 本轮收录边界 |
|---|---|
| 数值核查 | GS-03 JSON 与配套 CSV 一致。SR K50 的来源与 K100 对照、GR 全部 A/B/C 的原始精度和算量逐值核对。GR 十组“数据集/骨干/批量/日期”各含三变体、两顺序，每顺序 1000 个样本，共 60000 个时延样本，已重新聚合。CP-ZS-01 四组共 85,560 条预测已在本地校验，跨章复用与单权重指标保持一致。 |
| 仅有稿件的结果 | GS 原主表、顺序消融、骨干表、MM 答复中的先验/融合/特征分析保留稿件精度。部分行没有独立运行清单、原始数值或权重 SHA，不能补成精确复现。附录 SASA 图仅录三个示例的柱顶显示值。 |
| 本地历史工件 | `experiments/coverage_router/` 中早期 JSON/JSONL 在本机可读，受 Git 忽略。来源映射可在本机使用，换机须结合已跟踪的 `WRITING_EVIDENCE_20261122.json` 与原始工件核查。未改动这些记录。 |
| 未收录的测量 | 合成数据工程 smoke、未完成的 scene_head 与中断轮次、重复摘要、曲线及案例的人工估读。逐查询全量明细不逐行放入章节表，CP-ZS-01 明细另随归档同步。小报告提供的逐轮实测已录；早期摘要中非有限的 `best_metrics` 不作正式指标，采用同一轮原始评测。 |
| 尚无结果 | ChildPlay 的 SR、目标域微调、多人和条件化消融，以及 VD-01 新视频方法均无本次实测，不建结果行。GS 同分辨率受控计时、GR 新种子及独立稠密重训对照缺项。 |

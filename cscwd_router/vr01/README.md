# VR-01 · VAT 完整 GR-L K50 单帧可靠性

本目录只处理第五章 VR-01。正式入口：[审查结论](results/20261229_review/REVIEW.md)、[完整对照](results/20261229_review/fit/REPORT.md)、[统计及系数](results/20261229_review/fit/analysis.json)、[复现步骤](results/20261229_review/REPRODUCE.md)。早期仅 B1/B2 的结果另见[首轮报告](results/20261229_cpu_final/REPORT.md)。模型、投稿文件、旧实验和分章汇总表均保留原样。

## 当前完成与缺口

- 已完成官方 train rate-6 与完整 test 的冻结特征导出、身份与标签核查。新 test 基础预测解压后与原文件逐字节相同。
- B0、B1、B2-entropy、B2-full、B3、B4、B5 和 Router 乱序控制均有实测结果；6 次轻量拟合只用 train，56 个工作点独立复核通过。
- 主要 50% 覆盖下：B3 25.34%、B4 25.51%、B5 24.82%。B4 未验证独立增量，B5 对最强简单基线 B3 相对降险 2.07%，未达 10% 门槛。
- 在线额外开销 ≤5% 尚未测量，时间机制尚未评估。执行建议及范围见正式审查，主线决策交 Master 归并。

## 本地复现（已执行）

从仓库根目录执行。当前可用解释器 `/opt/anaconda3/bin/python`；Python 3.12.4、NumPy 1.26.4、scikit-learn 1.4.2。系统 `python3` 没有 NumPy。无需安装新环境。

```bash
mkdir -p cscwd_router/vr01/inputs
scp fb@3090.lab:/home/fb/src/paper/gazelleV1/experiments/cscwd_router/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/evaluation/c_k50_predictions.jsonl.gz cscwd_router/vr01/inputs/
scp fb@3090.lab:/newhome/fb/dataset/videoattentiontarget/test_preprocessed.json cscwd_router/vr01/inputs/
scp fb@3090.lab:/newhome/fb/dataset/videoattentiontarget/train_preprocessed.json cscwd_router/vr01/inputs/
/opt/anaconda3/bin/python cscwd_router/vr01/analyze.py \
  --predictions cscwd_router/vr01/inputs/c_k50_predictions.jsonl.gz \
  --test-annotation cscwd_router/vr01/inputs/test_preprocessed.json \
  --train-annotation cscwd_router/vr01/inputs/train_preprocessed.json \
  --output-dir cscwd_router/vr01/results/NEW_RUN_ID
MPLCONFIGDIR=/private/tmp/vr01_mpl /opt/anaconda3/bin/python cscwd_router/vr01/plot_results.py cscwd_router/vr01/results/NEW_RUN_ID
/opt/anaconda3/bin/python -m unittest discover -s cscwd_router/vr01 -p test_vr01.py -v
```

输入副本不纳入版本管理。输出目录必须是新路径，防止覆盖旧结果。`20261229_cpu_v1/v2/v3` 是本次实现过程中的中间输出，本地保留、不纳入版本管理；最终采用 `20261229_cpu_final`。评估半径、覆盖率与后加诊断见 [PLAN.md](PLAN.md)。

## 本轮数据范围与导出依据

| 数据视图 | 人物数 | 当前可用 | 范围 |
|---|---:|---|---|
| train rate-6 | 22,641 | 全部冻结预测、热图及人物 Router 统计、标签 | 本轮拟合视图，已完成 |
| train rate-1 | 132,563 | 官方标注 | 已核查身份，本轮不要求完整前向 |
| test rate-1 | 31,978 | 全部冻结预测、热图及人物 Router 统计、标签 | 完整 test，已完成 |

原预测中的 `gt_point_hits`、`gt_point_count` 是真值诊断，不能替代 Router 推理特征。`actual_kept_patches` 恒为 512，也不是人物置信度。`support_probs` 是当前查询人物的分布；共享 `image_hard_masks` 仅提供最终预测峰是否被保留，不能作为人物支持分布。

本轮冻结导出为 train rate-6 + 完整 test，共 **54,619 次人物查询**，batch_size=4。关闭增强、FP32、K50，原检查点保持冻结。完整 test 已与原预测逐行对齐，轻量估计器在本地 CPU 拟合。

实测 train 导出 3,415.59 s、test 4,457.06 s，合计 131.21 分钟，另有启动开销；两次 smoke 共额外 1,024 查询。共用 GPU 0 的导出耗时含加载、GT 统计和文件处理，不代替净前向计时。两个完整 feature 压缩文件合计约 8.60 MB，留在服务器和被忽略的本地输入缓存，Git 保存 manifest、SHA 和小结果。

准确率导出沿用原脚本的后端设置：服务器 PyTorch 2.6.0+cu124，`cuda.matmul.allow_tf32=False`、`cudnn.allow_tf32=True`。原始 smoke 的额外覆盖已修正，失败版本未进入正式数据。依据见 [backend_defaults.json](results/20261229_feature_export/backend_defaults.json)、[完整 manifest](results/20261229_review/20261229_gpu0_features/export_manifest.json) 与[官方文档](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md)。

用户已明确指定继续使用 0 卡。实际 `20261229_gpu0_features` 使用 `--allow-shared-gpu`，记录其他计算进程和显卡状态；原先需要空闲卡的完整尝试已在前向前停止。此选项只用于冻结特征导出，独立开销计时仍核查其他计算进程，不能用共用状态下的导出吞吐代替 ≤5% 在线开销测量。

以下导出命令作为执行依据保留。当前结果已完成，直接复用正式输入即可复现 CPU 对照，见 [REPRODUCE.md](results/20261229_review/REPRODUCE.md)。原前向在服务器独立目录使用 `export_features.py` 与 `features.py`，模型代码来自保留的原执行 checkout；实际工具版本、run_id 和异常记录见[补测状态](results/20261229_feature_export/PROGRESS.md)。

```bash
vr01_root=/home/fb/src/paper/gazelleV1_gazespot_vitl
vr01_py=/home/fb/anaconda3/envs/py310/bin/python
vr01_tool=/home/fb/src/paper/vr01_tools_20261229/export_features.py
vr01_out=/home/fb/src/paper/gazelleV1/experiments/vr01
export OMP_NUM_THREADS=4
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=SELECT_FREE_GPU

# Smoke: partial=true；不用于最终统计。
"$vr01_py" "$vr01_tool" \
  --source-root "$vr01_root" \
  --preflight "$vr01_root/cscwd_router/results/gazespot_router_v1/preflight/20261219_vitl_v1/preflight.json" \
  --source-summary "$vr01_root/cscwd_router/results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/summary.json" \
  --data-path /newhome/fb/dataset/videoattentiontarget \
  --output-dir "$vr01_out/20261229_smoke" \
  --batch-size 4 --workers 8 --max-queries 256

# Smoke 通过后，另起新目录执行完整导出。
"$vr01_py" "$vr01_tool" \
  --source-root "$vr01_root" \
  --preflight "$vr01_root/cscwd_router/results/gazespot_router_v1/preflight/20261219_vitl_v1/preflight.json" \
  --source-summary "$vr01_root/cscwd_router/results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/summary.json" \
  --data-path /newhome/fb/dataset/videoattentiontarget \
  --output-dir "$vr01_out/20261229_features" \
  --batch-size 4 --workers 8
```

`export_manifest.json` 记录每 split 查询数、指标、SHA、执行版本、精度和采样率。正式特征已缓存到 `inputs/20261229_gpu0_features/`；新建输出目录可复现已完成的 CPU 对照：

```bash
/opt/anaconda3/bin/python cscwd_router/vr01/analyze.py \
  --predictions cscwd_router/vr01/inputs/c_k50_predictions.jsonl.gz \
  --test-annotation cscwd_router/vr01/inputs/test_preprocessed.json \
  --train-annotation cscwd_router/vr01/inputs/train_preprocessed.json \
  --train-features cscwd_router/vr01/inputs/20261229_gpu0_features/train_features.jsonl.gz \
  --test-features cscwd_router/vr01/inputs/20261229_gpu0_features/test_features.jsonl.gz \
  --feature-manifest cscwd_router/vr01/inputs/20261229_gpu0_features/export_manifest.json \
  --train-rate 6 --output-dir cscwd_router/vr01/results/NEW_FIT_RUN_ID
```

分析器要求完整查询顺序与标签对齐、原 test 坐标和分数保持一致（浮点统计容差 1e-6），拒绝用 partial 导出拟合最终表。原始 L2 必须能从坐标复算；真值画外不带 L2/AUC。推理输入白名单见 `analyze.py` 的 `HEAT` / `ROUTER`。

## B0–B5 与消融实现

- B0 为冻结原预测，不改任何坐标；在 100% 报点时计算联合风险，AUC/L2 仍按全体真值画内汇总，AP 用所有查询。
- B1 按画内分数排序；B2-entropy 按负熵排序。完整 B2 用六项热图统计拟合联合命中。
- B3 为画内分数 + 六项热图统计；B4 再加八项 Router 特征。均为相同线性 LogisticRegression(C=1, max_iter=1000)，无超参数搜索。B3/B4 分别 8/16 个系数（含截距）；B4_shuffled 也为 16 个，作为容量相同的额外对照。
- 分离候选峰在距离最终峰大于 0.1 的热图位置中取最大值，避免将邻接像素当第二个候选。Router 特征包含最终峰的支持度、3×3 支持质量、相对百分位、两候选支持差、Router 主峰分歧、支持熵、与热图的内积、最终峰是否被保留。
- B5 以同一 B4 输入分别拟合画内与条件定位命中，输出乘积；定位监督和标准化均只使用画内 train。两次拟合、32 个系数，单列成本，不能声称与 B4 参数量相同。
- B4_shuffled 在 train 和 test 内分别以 seed0 打乱 Router 特征行，破坏查询对应但保留整组特征的边际和内部关联；这是离线消融，不是可部署策略。
- 每个方法都有固定报点数排序表；有 train 特征时另写训练侧阈值及 test 实际覆盖率。概率仅对训练出的联合命中估计器报 Brier/ECE，B1 的画内概率不能直接当联合命中概率。

## 在线开销补测入口（未执行）

拟合结果会保存标准化参数、系数及特征顺序，可直接用 `features.predict_fit` 在服务器计算判断，无需增加 sklearn 依赖。把最终 `analysis.json` 放到工具目录后，用上面的原配置参数，加：

```bash
--timing-only --fit-report /home/fb/src/paper/vr01_tools_20261229/analysis.json \
--method B4 --timing-iters 200 --warmup 50 --repeats 5 \
--timing-order base-first --output-dir /home/fb/src/paper/gazelleV1/experiments/vr01/NEW_TIMING_RUN_ID
```

另一全新进程/输出目录用 `--timing-order features-first`。同卡、FP32、batch_size=4（需要时再测 batch_size=1），包括 D2H、CPU 特征统计及拟合判断，不包含文件 I/O、预处理和 H2D。原始每次计时保存在 manifest，不能把它称为端到端延迟。只有两序都测完且计入判断，才评价额外时间 ≤5%；当前 NumPy 实现是否达标未知。

## 继续或停止

本轮已按既定主要点和分组核查完成，当前 Router 特征增量未通过可行性门槛，B5 对最强简单基线的降险也不足 10%。建议保留 B3 简单基线，停止当前 Router 可靠性增量主张；分级输出和恢复是否还有独立价值由 Master 另行决定。证据和限制见正式审查，本轮没有验证时间机制。

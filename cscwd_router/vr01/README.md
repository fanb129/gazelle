# VR-01 · VAT 完整 GR-L K50 单帧可靠性

本目录只处理第五章 VR-01。结果入口：[首轮报告](results/20261229_cpu_final/REPORT.md)、[原始统计](results/20261229_cpu_final/analysis.json)、[服务器只读核查](results/20261229_audit/server_inventory.json)。未修改模型、投稿文件、旧实验或分章汇总表。

## 当前完成与缺口

- 已验证 B0、B1、B2-entropy，以及原始预测/检查点/标注身份和逐人物查询对齐。
- 已实现 B2-full、B3、B4、B5、B4_shuffled 的 train-only 拟合与 test 对照；没有真实 train 特征，尚未取得这些方法的实测结果。
- 已实现独立冻结前向导出和同设备计时入口；已通过原服务器 `prepare` 身份核查。用户已授权 GPU 补测；首个 smoke 发现 TF32 设置导致预测不一致，修正版 smoke 已逐查询通过，见 [补测状态](results/20261229_feature_export/PROGRESS.md)。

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

## 完整视图缺失字段和最短补测（进行中）

| 数据视图 | 人物数 | 当前可用 | 尚缺 |
|---|---:|---|---|
| train rate-6 | 22,641 | 官方标注 | 全部冻结预测、热图统计和 Router 统计 |
| train rate-1 | 132,563 | 官方标注 | 同上；首轮不要求全量前向 |
| test rate-1 | 31,978 | 画内分数、原始坐标、熵、逐人 AUC/L2、标签 | 峰值/分离候选峰统计、人物 Router 支持统计 |

原预测中的 `gt_point_hits`、`gt_point_count` 是真值诊断，不能替代 Router 推理特征。`actual_kept_patches` 恒为 512，也不是人物置信度。`support_probs` 是当前查询人物的分布；共享 `image_hard_masks` 仅提供最终预测峰是否被保留，不能作为人物支持分布。

最短一次冻结导出为 train rate-6 + 完整 test，共 **54,619 次人物查询**，batch_size=4 时约 13,655 个 batch。关闭增强、FP32、K50，不反向、不训练底座、不换检查点。固定完整 test 用于与原预测逐行对齐，不能仅补一个 test 子集。轻量估计器随后在本地 CPU 拟合。

资源规划：建议预留 **1 张 RTX 3090、30–90 分钟**，这是未实测的排程区间。先用每 split 256 个查询 smoke 估计吞吐和完整时间，再启动全量。历史 [decoder 首轮记录](../results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/sparse_decoder_history.json) 的 22,641 次训练查询约 1,124 s，只提供量级参考，不能充当前向测速。输出只存标量和身份信息，预计数至数十 MB，实际大小待测。

2026-12-29 首个 smoke 已将排程更新为约 1–2 小时（小批次启动开销较大，待完整任务修正）。准确率导出须沿用原脚本的后端设置：服务器 PyTorch 2.6.0+cu124 默认 `cuda.matmul.allow_tf32=False`、`cudnn.allow_tf32=True`；不能从独立效率计时复制关闭两者的设置。导出 manifest 现会记录实际选项，依据见 [backend_defaults.json](results/20261229_feature_export/backend_defaults.json) 与 [官方文档](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md)。

用户已明确指定继续使用 0 卡。实际 `20261229_gpu0_features` 使用 `--allow-shared-gpu`，记录其他计算进程和显卡状态；原先需要空闲卡的完整尝试已在前向前停止。此选项只用于冻结特征导出，独立开销计时仍核查其他计算进程，不能用共用状态下的导出吞吐代替 ≤5% 在线开销测量。

把本目录 `export_features.py` 与 `features.py` 放到服务器独立目录，例如 `/home/fb/src/paper/vr01_tools_20261229/`；不复制本地旧版模型代码，也不更改原执行目录的代码。以下为命令模板，本轮实际工具版本、run_id 和执行情况见[补测状态](results/20261229_feature_export/PROGRESS.md)：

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

两次命令输出 `export_manifest.json`，逐 split 写清查询数、指标、SHA、执行版本、精度与采样率。smoke 只核查执行与成本。完整导出后将两个 `*_features.jsonl.gz` 和 manifest 回传本地 inputs 子目录，执行：

```bash
/opt/anaconda3/bin/python cscwd_router/vr01/analyze.py \
  --predictions cscwd_router/vr01/inputs/c_k50_predictions.jsonl.gz \
  --test-annotation cscwd_router/vr01/inputs/test_preprocessed.json \
  --train-annotation cscwd_router/vr01/inputs/train_preprocessed.json \
  --train-features cscwd_router/vr01/inputs/20261229_features/train_features.jsonl.gz \
  --test-features cscwd_router/vr01/inputs/20261229_features/test_features.jsonl.gz \
  --feature-manifest cscwd_router/vr01/inputs/20261229_features/export_manifest.json \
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

当前只支持继续这一轮特征补测；不支持进入 UI、时序、ChildPlay 或 K100。补测后先看 B4 对 B3 和容量相同的乱序对照，再看 B5 对 B4。主要工作点对最强简单基线需相对降险 ≥10%，多个工作点方向一致，并保留片段簇区间和节目分组敏感性。Router 无独立增益则删去该贡献，交 Master 评估分级输出/恢复是否还有价值，不在本会话自行改研究方向。

# VR-01 正式归档与复现

本目录保存 2026-12-29 完成的 CPU 审查和全组轻量对照，来自冻结导出 `20261229_gpu0_features`。主要入口：[审查](REVIEW.md)、[全组对照](fit/REPORT.md)、[统计与模型系数](fit/analysis.json)、[归档清单](ARCHIVE_MANIFEST.json)。

## 文件与身份

- 原 GR-L 执行 checkout：服务器 `/home/fb/src/paper/gazelleV1_gazespot_vitl`，提交 `856076701ead8a744614418229f770dea80525fb`。
- 导出覆盖层：`4e339e2`，实际工具 `export_features_v5.py`；CPU 分析、绘图和报告脚本执行版本：`e1f0cbf`。原检查点和选中 epoch 见 [export_manifest.json](20261229_gpu0_features/export_manifest.json)。
- train/test 特征分别 22,641/31,978 查询；本轮拟合采用官方 train rate-6、完整 test rate-1，关闭增强，FP32，沿用原后端默认值。
- Git 保存统计 JSON、CSV、系数、图表、导出 manifest、审查证据及实际日志。两个原始 feature 文件约 8.60 MB，留在服务器和本地 `cscwd_router/vr01/inputs/20261229_gpu0_features/` 缓存，未纳入 Git。原完整 test 预测和官方标注也在 inputs 缓存，SHA 由分析器核对。
- 服务器原始目录：`/home/fb/src/paper/gazelleV1/experiments/vr01/20261229_gpu0_features/`。原文件的完整 SHA 与大小见 ARCHIVE_MANIFEST；特征文件 SHA 也由导出 manifest 记录。
- [review_execution_record.json](review_execution_record.json) 保留原只读审查时的绝对路径、哈希和时间，属于历史执行记录。正式归档以 ARCHIVE_MANIFEST 的相对路径为准，复现无需原临时目录。CSV 已规范为 LF、SVG 行末空白已清理，数字和图形内容保持不变；原始 JSON、PNG、PDF、导出 manifest 保持逐字节一致。

## CPU 复现（不需要重新跑模型）

从仓库根目录执行。原审查环境：`/opt/anaconda3/bin/python`，Python 3.12.4、NumPy 1.26.4、scikit-learn 1.4.2，具体版本也在 `fit/analysis.json`。

如本地 inputs 缓存缺失，从已授权的服务器回传以下文件。已有缓存可直接进入分析命令；不要覆盖正式归档目录。

```bash
mkdir -p cscwd_router/vr01/inputs
scp fb@3090.lab:/home/fb/src/paper/gazelleV1/experiments/cscwd_router/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/evaluation/c_k50_predictions.jsonl.gz cscwd_router/vr01/inputs/
scp fb@3090.lab:/newhome/fb/dataset/videoattentiontarget/train_preprocessed.json cscwd_router/vr01/inputs/
scp fb@3090.lab:/newhome/fb/dataset/videoattentiontarget/test_preprocessed.json cscwd_router/vr01/inputs/
scp -r fb@3090.lab:/home/fb/src/paper/gazelleV1/experiments/vr01/20261229_gpu0_features cscwd_router/vr01/inputs/
```

在一个全新输出目录执行固定分析，脚本会先验证身份、完整查询和 test 对原预测的容差；不按 test 调超参数或改工作点：

```bash
vr01_report_dir=/private/tmp/vr01_reproduce_NEW_RUN_ID
/opt/anaconda3/bin/python cscwd_router/vr01/analyze.py \
  --predictions cscwd_router/vr01/inputs/c_k50_predictions.jsonl.gz \
  --test-annotation cscwd_router/vr01/inputs/test_preprocessed.json \
  --train-annotation cscwd_router/vr01/inputs/train_preprocessed.json \
  --train-features cscwd_router/vr01/inputs/20261229_gpu0_features/train_features.jsonl.gz \
  --test-features cscwd_router/vr01/inputs/20261229_gpu0_features/test_features.jsonl.gz \
  --feature-manifest cscwd_router/vr01/inputs/20261229_gpu0_features/export_manifest.json \
  --train-rate 6 --output-dir "$vr01_report_dir"
MPLCONFIGDIR=/private/tmp/vr01_mpl /opt/anaconda3/bin/python cscwd_router/vr01/plot_results.py "$vr01_report_dir"
/opt/anaconda3/bin/python cscwd_router/vr01/report_fit.py "$vr01_report_dir"
```

原始执行日志见 [analysis_output.txt](analysis_output.txt) 和 [export_output.txt](export_output.txt)。审查额外核对了保存系数的 56 个工作点、高分低熵错误保留情况，以及 B3 对 B1/仅熵的分组区间；相应结果见 [independent_checks.json](independent_checks.json)、[simple_baseline_supplement.json](simple_baseline_supplement.json)，没有新增模型选择或改动主比较。

## 结果边界

主结果是预先固定的 test 离线等报点数对照，不能直接当作在线覆盖保证。B4−B3 为主要 Router 增量比较；B3−B1 的分组区间是审查中的补充诊断。底座沿用原 test-selected 检查点，新增估计器仅用 train 拟合。

在线额外开销 ≤5% 仍未测量，不能用本次共用 0 卡的导出耗时替代。分级输出、状态维护和时间恢复本轮未验证。归档没有新增 GPU 前向或重新拟合，只保存已审查产物、更新证据入口与任务交接。

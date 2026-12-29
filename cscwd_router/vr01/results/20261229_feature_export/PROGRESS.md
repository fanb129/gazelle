# VR-01 冻结特征补测

用户已于 2026-12-29 明确同意提交、推送并继续补测。首轮 CPU 结果已以 `c6d049f` 推送到 `origin/codex/coverage-aware-router`。

当前原执行源仍为服务器 `8560767`，使用 GPU 0（`GPU-9abd86a3-e5fb-bca1-4843-b29aefbfbd46`）。独立工具目录 `/home/fb/src/paper/vr01_tools_20261229_c6d049f/`，产物根 `/home/fb/src/paper/gazelleV1/experiments/vr01/`。没有修改原模型、权重或旧结果。

首个 `20261229_c6d049f_smoke` 已完成各 256 次 train/test 查询，但原预测一致性未通过，见 [smoke_audit.json](smoke_audit.json)。test 坐标与 L2 一致；画内分数最大差 0.00446218、熵最大差 0.000617019。该次结果不能用于拟合或正式可靠性表。完整 manifest 已保存；导出进程在收工时仍停留于 I/O 等待，已在保存产物后终止本人进程以释放 GPU。

原因已验证：原 `accuracy()` 未覆盖 TF32 后端默认值；导出器误用了效率计时中关闭两类 TF32 的设置。按 [PyTorch 当前文档](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md)，矩阵乘法 TF32 默认关闭、cuDNN TF32 默认允许。已移除导出器的额外覆盖，并记录实际后端选项。

第二次 `20261229_c6d049f_smoke_v2` 已通过，见 [smoke_v2_audit.json](smoke_v2_audit.json)。各 split 256 查询的键、标签、L2 均核对；test 原坐标、画内分数、逐人 AUC 和 L2 的最大差均为 0，熵最大差 1.7660e-7，在既定 1e-6 容差内。实际后端与 [backend_defaults.json](backend_defaults.json) 一致。可以放行全量，尚无 B3–B5 结果。

首次启动和身份检查受共享服务器 I/O 影响较大。首个 smoke 的 train/test 导出分别 62.75/29.80 s，含各 split 初始化和小批次启动，不能充当稳定吞吐。按较快一段线性外推 54,619 查询约 106 分钟；当前排程按约 1–2 小时估计，以完整任务进度修正。两次 smoke 的额外查询单列成本。

**当前全量：`20261229_gpu0_features`，PID `3362624`，UTC 2026-12-29 02:56:49 启动。** train rate-6 22,641 与完整 test 31,978 查询。[gpu0_launch.json](gpu0_launch.json) 保存确切命令、GPU UUID、PID、日志和 SHA。用户明确要求继续使用 0 卡，故传入 `--allow-shared-gpu`，记录共用状态而不等待整卡空闲；此导出耗时不能用于无干扰在线开销结论。服务器 `export_features_v5.py` 保留已通过 smoke 的数值路径，仅增加进度和资源状态记录。任务脱离 SSH 持续运行，尚未完成；之后本地 CPU 拟合及同设备开销补测仍按 PLAN。完整 test 仍须逐查询核对，不以 smoke 替代全量身份检查。

原完整尝试 `20261229_defaults_v2_features`（PID `3303594`）在 GPU 前被暂停后终止，零查询；原因是另一用户开始占用 0 卡，记录见 [full_launch.json](full_launch.json) 和 [first_full_attempt_pause.json](first_full_attempt_pause.json)。用户随后明确指定继续使用 0 卡，按当前共用模式重启。没有操作其他用户的进程。执行覆盖层的后端修正与 smoke 证据已以 `b0567e6` 推送。

## 暂停对话后接手

用户准备暂停对话，等待实验完成后唤醒。最后一次核查：PID `3362624` 存活，train 已到 `16,804 / 22,641`，完整 test 尚未开始，最终 manifest 尚未生成。只结束了本地 SSH 监控，没有停止独立导出任务。当前执行代码和 GPU 0 记录已推送 `4e339e2`；报告工具为后续 CPU 汇总准备，不影响在跑的冻结前向。

恢复后先只读检查，不重复启动：

```bash
ssh fb@3090.lab 'ps -p 3362624 -o pid,stat,etime,args; tail -n 15 /home/fb/src/paper/gazelleV1/experiments/vr01/20261229_gpu0_features.log; ls -lh /home/fb/src/paper/gazelleV1/experiments/vr01/20261229_gpu0_features/'
```

确认 `export_manifest.json` 已完整写入、两 split 均完成，再回传两个 feature 文件和 manifest 到 `cscwd_router/vr01/inputs/20261229_gpu0_features/`。原预测/官方标注副本已在 inputs，无需重新下载。后续确切步骤：

```bash
scp -r fb@3090.lab:/home/fb/src/paper/gazelleV1/experiments/vr01/20261229_gpu0_features cscwd_router/vr01/inputs/
/opt/anaconda3/bin/python cscwd_router/vr01/analyze.py \
  --predictions cscwd_router/vr01/inputs/c_k50_predictions.jsonl.gz \
  --test-annotation cscwd_router/vr01/inputs/test_preprocessed.json \
  --train-annotation cscwd_router/vr01/inputs/train_preprocessed.json \
  --train-features cscwd_router/vr01/inputs/20261229_gpu0_features/train_features.jsonl.gz \
  --test-features cscwd_router/vr01/inputs/20261229_gpu0_features/test_features.jsonl.gz \
  --feature-manifest cscwd_router/vr01/inputs/20261229_gpu0_features/export_manifest.json \
  --train-rate 6 --output-dir cscwd_router/vr01/results/20261229_fit_v1
MPLCONFIGDIR=/private/tmp/vr01_mpl /opt/anaconda3/bin/python cscwd_router/vr01/plot_results.py cscwd_router/vr01/results/20261229_fit_v1
/opt/anaconda3/bin/python cscwd_router/vr01/report_fit.py cscwd_router/vr01/results/20261229_fit_v1
```

分析器会核对 SHA、完整查询和标签，以及新 test 对原预测的 1e-6 容差，任一项失败先定位，不生成混合版本结论。B2-full/B3/B4/B5/乱序消融尚无真实拟合结果。报告工具已通过语法检查，待真实数据生成后检查数值和图。在线开销仍待核实；共用 0 卡导出耗时不作 ≤5% 结论。

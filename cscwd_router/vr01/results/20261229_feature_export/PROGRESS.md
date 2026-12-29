# VR-01 冻结特征补测

用户已于 2026-12-29 明确同意提交、推送并继续补测。首轮 CPU 结果已以 `c6d049f` 推送到 `origin/codex/coverage-aware-router`。

当前原执行源仍为服务器 `8560767`，使用 GPU 0（`GPU-9abd86a3-e5fb-bca1-4843-b29aefbfbd46`）。独立工具目录 `/home/fb/src/paper/vr01_tools_20261229_c6d049f/`，产物根 `/home/fb/src/paper/gazelleV1/experiments/vr01/`。没有修改原模型、权重或旧结果。

首个 `20261229_c6d049f_smoke` 已完成各 256 次 train/test 查询，但原预测一致性未通过，见 [smoke_audit.json](smoke_audit.json)。test 坐标与 L2 一致；画内分数最大差 0.00446218、熵最大差 0.000617019。该次结果不能用于拟合或正式可靠性表。完整 manifest 已保存；导出进程在收工时仍停留于 I/O 等待，已在保存产物后终止本人进程以释放 GPU。

原因已验证：原 `accuracy()` 未覆盖 TF32 后端默认值；导出器误用了效率计时中关闭两类 TF32 的设置。按 [PyTorch 当前文档](https://github.com/pytorch/pytorch/blob/main/docs/source/notes/cuda.md)，矩阵乘法 TF32 默认关闭、cuDNN TF32 默认允许。已移除导出器的额外覆盖，并记录实际后端选项。

第二次 `20261229_c6d049f_smoke_v2` 已通过，见 [smoke_v2_audit.json](smoke_v2_audit.json)。各 split 256 查询的键、标签、L2 均核对；test 原坐标、画内分数、逐人 AUC 和 L2 的最大差均为 0，熵最大差 1.7660e-7，在既定 1e-6 容差内。实际后端与 [backend_defaults.json](backend_defaults.json) 一致。可以放行全量，尚无 B3–B5 结果。

首次启动和身份检查受共享服务器 I/O 影响较大。首个 smoke 的 train/test 导出分别 62.75/29.80 s，含各 split 初始化和小批次启动，不能充当稳定吞吐。按较快一段线性外推 54,619 查询约 106 分钟；当前排程按约 1–2 小时估计，以完整任务进度修正。两次 smoke 的额外查询单列成本。

全量安排：`20261229_defaults_v2_features`，train rate-6 22,641 与完整 test 31,978 查询。服务器 `export_features_v3.py` 仅在已通过 smoke 的修正版上增加每 200 查询进度日志及模型加载后 GPU 空闲检查，数值路径未改；`launch_export.py` 保存独立 PID、日志、命令和 SHA，保证 SSH 退出后继续运行。当前已完成代码和启动器准备，待启动；之后本地 CPU 拟合及同设备开销补测仍按 PLAN。完整 test 仍须逐查询核对，不以 smoke 替代全量身份检查。

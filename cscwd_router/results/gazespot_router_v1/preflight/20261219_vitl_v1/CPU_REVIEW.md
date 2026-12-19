# 完整 GazeSpot ViT-L：CPU预检审核

2026-12-19；seed0、run_id=`20261219_vitl_v1`。用户nohup启动后任务正常结束，日志`PREFLIGHT COMPLETE`，CPU结构/来源检查与复核通过。执行代码`856076701ead8a744614418229f770dea80525fb`，独立工作树`/home/fb/src/paper/gazelleV1_gazespot_vitl`。原B工作树仍为`247c7d9`。

| 核查项 | GF | VAT |
|---|---|---|
| 模型 | `gazelle_dinov3_vitl16` | `gazelle_dinov3_vitl16_inout` |
| 完整任务tensors严格加载 | 53，新增keys为0 | 58，新增keys为0 |
| GGSF / SASA / inout tensors | 9 / 4 / 0 | 9 / 4 / 5 |
| 空间门 / 融合 | `ggsf/sasa` | `ggsf/sasa` |
| 骨干状态 | 当前构建模型冻结 | 当前构建模型冻结 |
| train/test查询数 | 113458 / 4782 | 22641 / 5461 |
| train/test采样间隔 | 1 / 1 | 6 / 6 |
| 首项RGB形状 | train/test均3×512×512 | train/test均3×512×512 |

两份历史任务权重的文件SHA与已核实L来源一致，均无Router，投影shape为`[256,4096,1,1]`、SASA首层为`[128,1024]`；不是旧CSCWD raw-concat初始化。实际原生ViT-L骨干严格加载，外部骨干SHA与seed0清单一致。四层索引5/11/17/23，任务decoder维度256、3层。预检通过CPU构建及严格任务state恢复核对keys/shape/dtype，未忽略missing/unexpected keys。

34份执行源码与执行commit及本机L独立工作树逐份SHA一致，原生DINOv3源码树SHA也一致。GF/VAT四份标注SHA、计数/采样与旧L seed0 manifest一致，首项RGB经实际loader读取通过；没有检查全部RGB文件。全部检查是当前模型构建和数据来源证据；旧裸任务权重没有内部model_config/骨干tensors，不能据此恢复未编码的历史骨干状态。

两份小JSON经服务器私有结果ref、SSH直连Git回本机，server提交`d5056269c8b7b5688fc88196e6bf9ab48f9da73f`，本机导入`84ef741`，SHA/字节数一致，不经GitHub，不下载PT/NPY。原始预检报告SHA256：`db4b8ef2a745df08228e9e01db24294e53c722e87e8363e8f5a2a8b41baf6c29`。

本步`forward_checks_performed=false`，没有完整模型forward、Router稀疏前向、训练、真实精度、MACs或GPU计时结果。下一步由用户手动nohup在3卡启动全尺寸GF/VAT dense/K100一致性、GGSF/SASA hook和K50 token/回填前向检查。3卡当前有其他计算进程；仅作工程前向检查，不用于效率比较。该步日志及输出在交接前均不存在，助手未启动。

原始文件：[preflight_cpu.json](preflight_cpu.json)、[服务器复核](server_cpu_review.json)、[Git回执](cpu_git_sync_receipt.json)、[3卡前向交接快照](forward_readiness.json)。当前一步命令见[ViT-L交接](../../VITL_HANDOFF_20261219.md)。

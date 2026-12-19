# 完整 GazeSpot ViT-L：全尺寸GPU前向预检审核

2026-12-19；seed0、run_id=`20261219_vitl_v1`。用户在3卡nohup启动，进程2891946正常完成，日志`PREFLIGHT COMPLETE`。执行代码`856076701ead8a744614418229f770dea80525fb`，原B工作树仍为`247c7d9`。GPU前向预检及来源复核通过。

## 实际完整L权重下的检查

| 检查 | GF | VAT |
|---|---|---|
| K100/dense热图最大绝对误差 | 0 | 0 |
| K100/dense GGSF空间门误差 | 0 | 0 |
| K100/dense SASA层权重误差 | 0 | 0 |
| K100/dense in/out误差 | 不适用 | 0 |
| Router模型GGSF/SASA hook次数 | 1 / 1 | 1 / 1 |
| K50实际空间patch / 特殊tokens | 512 / 5 | 512 / 5 |
| 前12 / 后12层实际tokens | 1029 / 517 | 1029 / 517 |
| 四层索引 | 5/11/17/23 | 5/11/17/23 |
| 热图形状 | 1×64×64 | 1×64×64 |

输入为生成的512×512 RGB、每图1人、FP32，比较的是相同完整任务权重下的原dense与含Router的K100；容差atol=2e-5、rtol=2e-4，实测所有被检输出误差均为0。K50实际执行后12层的稀疏路径，经过原生RoPE和网格解码得到有限输出；不能把这些工程前向结果写成真实数据准确率、MACs或GPU速度结果。

## 来源与回传

- GF/VAT的任务权重、schema、数据与CPU预检逐项一致；完整GGSF/SASA保留，当前骨干冻结。原生DINOv3、34份执行源码与commit、本机L工作树均匹配，三份权重和四份标注SHA重新核对通过。
- 实际进程运行期间读取`/proc/2891946/environ`确认`CUDA_VISIBLE_DEVICES=3`，nvidia-smi也在3卡查到该PID；观察到GPU UUID `GPU-87edac17-70b3-879d-62d4-826791c67e44`。原始preflight.json只记录`forward_device=cuda`，UUID依据本次独立进程核查，不冒充原报告已有字段。
- 原始前向报告SHA256：`1cdbc2b173025b7d3e1e65fd16d199e191bc4ec6a6fd8f25d1edc4287ed5fb15`。
- 两份小JSON通过服务器私有ref/SSH直连Git回本机，server提交`c316b370ee6fef60c7c65ab77aa61780903d4397`，本机导入`031b32b`；逐份SHA/字节数一致。不经GitHub，不传大权重，服务器执行HEAD/index/已跟踪工作树保持原样。
- 3卡有其他计算进程，仅用于工程预检；正式B1/B8计时仍待独占GPU。旧任务权重没有历史骨干/model_config元数据，预检不恢复那些未编码事实。

## 下一步仅交接GF训练

交接核查时，新GF训练报告目录、大工件目录及日志均不存在，3卡约1.4GiB被其他任务使用；没有启动任何新训练。沿用用户既定3卡共用训练，run_id仍为`20261219_vitl_v1`。

固定ViT-L骨干：GF从这份完整L-GF历史任务权重初始化并新建Router，support3轮只训Router（K25，LR1e-3，batch4、不累积）；任务适配5轮固定Router，更新GGSF/SASA、投影和decoder（LR1e-4，batch4、累积8，K100→K75→K50→K50→K50）。沿用原数据/优化器/损失与test选模规则，按K50完整GF test Min L2选择同一个checkpoint；其他指标不跨epoch拼接。真实初始化tensors、各阶段更新与选模将在训练启动/完成后分别核查。

只交接这一项nohup，VAT及A/B/C留后续。命令见[ViT-L交接](../../VITL_HANDOFF_20261219.md)。原始文件：[GPU前向](preflight.json)、[服务器审核及GF交接快照](server_gpu_review.json)、[Git回执](gpu_git_sync_receipt.json)。

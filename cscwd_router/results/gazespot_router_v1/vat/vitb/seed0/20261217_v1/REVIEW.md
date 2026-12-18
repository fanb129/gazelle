# 完整 GazeSpot + Router v1：VAT 完成审核

2026-12-18；DINOv3 ViT-B/16、seed0、run_id=`20261217_v1`。VAT已完整训练8轮并完成rate1 test，训练及结果来源审核通过。服务器执行源码 `247c7d9b98789b1cba4feb7a72ce25433dd41f3a`。

5份原始小JSON/MD通过SSH直连Git回传，服务器结果提交 `3afefcb37f7c4572e78a884eed36586449a21916`，本机导入提交 `cdef308`。没有向GitHub发送服务器核查元数据，PT/NPY和预测gzip留服务器。

## 选模与完整 test 分开记录

所有8轮均固定骨干和Router、固定K50。每轮只用官方rate6采样test的L2选模，同值按AUC高、再最早epoch。选中第 **2/8** 轮；下表全部来自rate6采样test，不能当作完整test结果。

| 轮次 | rate6 AUC | rate6 L2 | rate6 AP | 按L2选中 |
|---:|---:|---:|---:|:---:|
| 1 | 0.939449083 | 0.101913599 | 0.868141290 |  |
| 2 | 0.938994568 | 0.101597099 | 0.872899675 | 是 |
| 3 | 0.939213053 | 0.101974097 | 0.876356486 |  |
| 4 | 0.937995351 | 0.101693966 | 0.879521296 |  |
| 5 | 0.938430683 | 0.102108264 | 0.878843472 |  |
| 6 | 0.938401719 | 0.102367473 | 0.879730899 |  |
| 7 | 0.938449010 | 0.102444830 | 0.880517906 |  |
| 8 | 0.938483051 | 0.102557944 | 0.880385603 |  |

同一个选中第2轮checkpoint的最终FP32、rate1完整test：

| 查询总数 | 画内 | 画外 | AUC（画内） | L2（画内） | in/out AP（全部查询） |
|---:|---:|---:|---:|---:|---:|
| 31978 | 20655 | 11323 | 0.939373860 | 0.100359675 | 0.871406018 |

实际保留512个空间patch，GT点覆盖率 **0.959331881**（19,815/20,655）。该值是GT点覆盖统计，不作为定位精度保留比例。

后期采样AP最高为第7轮 **0.880517906**，高于选中第2轮采样AP **0.872899675**。本实验遵守已确认的L2选模，正式AP仍使用同一选中checkpoint在完整test上的 **0.871406018**，没有拼接其他epoch的最佳AP，没有追加搜索或改变选模指标。

## 审核结论与证据

- GF→VAT初始化链正确：65个GF共享tensors逐值继承，仅新增5个in/out tensors；完整`ggsf/sasa`配置继承，未用历史完整GazeSpot-VAT任务权重初始化。
- 8轮实际checkpoint中的12个Router tensors均逐位保持不变；每轮57个任务tensors/buffers改变，GGSF、SASA、投影、Transformer、热图head、head token、in/out token及in/out head都有更新。
- 每轮backbone/Router可训练参数均为0，任务模块3,548,675参数；每轮22,641人、708次优化器更新。固定K50、8轮、任务LR1e-5、in/out LR1e-3、无Router联合更新，与新配方一致。
- `best_test.pt`、last内嵌最佳状态和选中epoch1.pt（从0计数）权重完全一致；last模型状态与第8轮保存状态一致。全部18项工件SHA核对通过。
- rate6用于选模的5,461查询与rate1最终31,978查询分开记录；没有把采样test列当作最终结果。
- 最终31,978条查询的身份、GT及in/out标记与实际test标注一致。由预测坐标重算画内L2、由全部31,978个分数重算AP，并重聚合逐查询AUC、GT覆盖率和token数；最大聚合差 **4.16e-17**，AP重算差为0。
- 独立构建完整VAT模型并严格加载选中权重通过，优化器状态可恢复；两组可训练参数tensors数为49（任务）和5（in/out），Router与骨干均不在可训练组中。审核未执行新forward、backward或GPU任务。
- 5份回传小报告SHA逐份一致，本机34份源码及对应执行commit源码、原生DINOv3源码镜像与训练manifest匹配；GF来源summary/checkpoint与本机已审核GF结果一致。

## 证据边界与后续

本次审核通过表示训练配方、来源、冻结行为、选模和数值聚合符合记录，不代表已经证明优于dense或实际加速。A/B/C的同协议精度、MACs/FLOPs、B1/B8实际耗时仍待测量，目前不能最终判断是否适合作第4章主模型。

未保存全量热图，AUC在本审核中只从逐查询AUC重聚合，未重新前向重算热图AUC。compact checkpoint不含骨干tensors，因此骨干冻结依据为已核实源码、原生预检与8轮可训练参数日志，而不是嵌入checkpoint的骨干前后tensor比较。

下一步按既定方案做GF/VAT的A（历史完整GazeSpot无Router）、B/C（同一选中权重K100/K50）统一精度复评，之后再做计算量和真实GPU计时。用户尚未启动这些评测，本次审核没有启动新实验。

## 工件入口

- [summary.json](summary.json)、[manifest.json](manifest.json)、[server_review.json](server_review.json)
- [8轮采样test历史](sparse_decoder_history.json)、[工件路径与SHA](RESULT_PROVENANCE.md)、[Git回传回执](git_sync_receipt.json)
- 选中权重SHA：`dfa35e061388c096d227478126f1884f46eef5e87a597461b0930686b23a5a09`
- 最终逐查询gzip SHA：`c22ad55831cf5f54c42cfceb62359ef3c79120015dd938e0a839ac56b28e5a22`

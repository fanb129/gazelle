# 完整 GazeSpot + Router v1：GF 完成审核

2026-12-18；ViT-B/16，seed0，run_id=`20261217_v1`。审核通过，可进入已确认的 GF→VAT 适配。服务器执行源码为 `247c7d9b98789b1cba4feb7a72ce25433dd41f3a`。本机通过 SSH 直连 Git fetch 回传 8 份小 JSON/MD，服务器结果提交 `f8a9279461ba998a92e7d1e12b7b80d510e0273a`，本机导入提交 `db10cc7`；没有通过 GitHub 外发核查元数据，没有下载 PT/NPY/预测 gzip。

## 选模与最终完整 test

完整 GazeSpot-GF 任务权重初始化，显式 `ggsf/sasa`，骨干冻结；support 3 轮仅学 Router，任务适配 5 轮冻结 Router。按 K50 完整 test 的 Min L2 最小选中任务阶段第 **4/5** 轮，同值按 AUC 高、再最早轮次。五轮指标与选模重建如下；最终所有指标来自这一个选中 checkpoint，没有拼接最佳列。

| 任务适配轮次 | 训练预算 | test AUC | Avg L2 | Min L2 | 选中 |
|---:|---:|---:|---:|---:|:---:|
| 1 | K100 | 0.913724521 | 0.167411831 | 0.100672831 |  |
| 2 | K75 | 0.953491208 | 0.107199240 | 0.047266286 |  |
| 3 | K50 | 0.956234361 | 0.104552370 | 0.045422397 |  |
| 4 | K50 | 0.956257087 | 0.103449469 | 0.044907124 | 是 |
| 5 | K50 | 0.956020572 | 0.103862999 | 0.045122863 |  |

最终 FP32、K50、4,782 查询：AUC **0.956257087**，Avg L2 **0.103449469**，Min L2 **0.044907124**。实际保留512个空间patch，GT点覆盖率 **0.943540540**（41,696/44,191）。GF的选模test和最终test均为rate1；VAT后续选模rate6与最终rate1仍需分开记录。

## 审核证据

- 初始53个共享任务tensors与指定完整GazeSpot-GF权重逐值一致，新增12个Router tensors，配置没有回落到raw-concat。
- support每轮只有12个Router tensors改变，53个任务tensors及buffers全部不变；任务适配每轮Router逐位不变，52个任务tensors/buffers改变，GGSF、SASA、投影、Transformer、热图head及head token均有更新。
- 各阶段日志中backbone可训练参数均为0，源码与预检冻结设置一致；compact checkpoint不保存骨干tensors，因此不把本检查写成骨干前后tensors的直接比较。
- `best_test.pt`与last内嵌最佳状态、选中第4轮保存状态的tensors完全一致；summary、checkpoint、manifest、history及全部20项工件SHA核对通过。
- 4,782条逐查询身份/GT与实际test标注一致；从坐标重算Avg/Min L2，重聚合逐查询AUC、GT覆盖率及token数。最大聚合差异 **2.22e-16**，仅浮点舍入。
- 没有保存全量热图；AUC在本审核中是逐查询AUC的重聚合，未重新生成热图逐点计算AUC。
- 独立构建完整模型后严格加载选中checkpoint通过。CPU结构迁移核对表明VAT继承全部65个GF共享tensors，配置完整继承，仅新增5个in/out tensors；骨干/Router固定、其他任务模块可训练。此检查没有运行模型forward或启动VAT训练。
- 8个回传文件逐份SHA一致；当前本机34份源码、执行commit中的对应源码及本机原生DINOv3镜像均与训练manifest一致。

## 已验证与待运行

已验证：GF 3+5完成、完整定位指标与单checkpoint一致、阶段更新符合配方、GF→VAT结构继承可用。

下一步只运行VAT：GPU3，继承本次GF选中模型，固定骨干/Router，K50，8轮，任务LR1e-5、in/out LR1e-3，seed0，不启用Router联合更新，不用历史VAT任务权重初始化。

A/B/C的完整精度与计算量、B1/B8实际耗时仍待后续统一评测。当前GF单点不能量化相对完整dense的定位保留比例，不能据此写整网计算节省、实际加速或第4章主模型最终结论。旧稿的四舍五入dense数值和旧CSCWD加速比均未作为本次同协议对照。

## 工件入口

- [summary.json](summary.json)、[manifest.json](manifest.json)、[server_review.json](server_review.json)
- [阶段历史](sparse_decoder_history.json)、[工件路径与SHA](RESULT_PROVENANCE.md)、[Git回传回执](git_sync_receipt.json)
- 选中权重SHA：`91e32469e55d1effd569ceb7b9c7203d24f185374a7e412dc718461c4f047d0a`
- 逐查询gzip SHA：`503e54baad48543f6b15952a676849298c27c45622e42c895386325f2fe92127`

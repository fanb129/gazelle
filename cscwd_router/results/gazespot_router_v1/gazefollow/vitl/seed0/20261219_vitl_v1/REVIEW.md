# 完整 GazeSpot + Router：ViT-L GF完成审核

2026-12-20；ViT-L/16、seed0、run_id=`20261219_vitl_v1`。GF support3＋任务适配5全部完成，审核通过，可进入GF→VAT。执行代码`856076701ead8a744614418229f770dea80525fb`，服务器独立工作树`/home/fb/src/paper/gazelleV1_gazespot_vitl`；原B工作树仍`247c7d9`。6份小JSON/MD已通过服务器私有ref、SSH直连Git回本机，服务器结果提交`84edd840f96c56d89a69a390f936d5e12214264b`，本机导入`469fc33`。未通过GitHub外发元数据，PT/NPY/逐查询gzip均留服务器。

## 单checkpoint选模与完整test

按K50完整GF test的Min L2最小选择任务第**3/5轮**；并列按AUC高、最早epoch。support不参与正式选模，所有正式指标来自同一个选中checkpoint。GF训练/选模/最终test采样间隔均1，物理batch4，任务累积8。

| 任务适配轮次 | 训练预算 | test AUC | Avg L2 | Min L2 | 选中 |
|---:|---:|---:|---:|---:|:---:|
| 1 | K100 | 0.942279777 | 0.117225762 | 0.056677440 | |
| 2 | K75 | 0.957656469 | 0.098995843 | 0.041105227 | |
| 3 | K50 | 0.959638772 | 0.093682214 | 0.037961381 | 是 |
| 4 | K50 | 0.959676939 | 0.093862385 | 0.038445279 | |
| 5 | K50 | 0.959502807 | 0.093436266 | 0.038085048 | |

最终FP32、K50完整test共4,782查询：AUC **0.959638772**、Avg L2 **0.093682214**、Min L2 **0.037961381**。实际保留512空间patch，GT点覆盖率**0.941843362**（41,621/44,191）。第4轮AUC较高、第5轮Avg L2较低，仍使用Min L2选定第3轮的全部指标，不拼接最佳列。GT点覆盖率不等于定位能力保留比例。

## 来源、更新与逐查询审核

- 初始化53个共享任务tensors与指定完整GazeSpot-L GF权重逐值相同，仅新增12个Router tensors；`ggsf/sasa`、维度1024、block11后路由及四层5/11/17/23完整保留。
- support每轮只改变12个Router tensors，53个任务tensors/buffers全不变；任务5轮Router逐位不变，每轮52个任务tensors/buffers发生变化，GGSF、SASA、投影、Transformer、热图head和head token均更新。
- 8轮记录的骨干可训练参数均0，support/task冻结策略与执行源码、预检及manifest一致。compact checkpoint不保存骨干tensors，不把此项写成骨干训练前后tensors的直接比较。
- `best_test.pt`、last内嵌最佳状态和选中第3轮保存权重逐tensor一致；summary/manifest/context/fingerprint/history、全部工件SHA与选模规则重建均通过。
- 4,782条逐查询身份、GT与实际完整test标注一致；由预测坐标重算Avg/Min L2，重聚合逐查询AUC、GT命中/点数、保留token等，最大聚合差约7.77e-16。
- 本次没有全热图回放；AUC只重聚合已保存逐查询AUC，GT覆盖率只重聚合已保存逐查询命中/点数字段，不声称重新运行Router或独立重算逐点热图AUC。
- 独立CPU构建完整模型、严格加载选中权重和恢复优化器/scheduler通过，moment tensors形状匹配；未执行forward或optimizer step。
- 原生完整ViT-L的GF→VAT CPU结构迁移通过：65个GF共享任务/Router tensors逐值一致，实际构建骨干权重相同，仅新增5个in/out tensors；`ggsf/sasa`、路由配置及K50继承，骨干和Router固定，任务LR1e-5/inout LR1e-3。没有加载历史VAT任务权重或启动VAT实验。
- 34份本机L工作树/执行commit源码和原生DINOv3源码SHA与manifest一致，初始化与启动记录对应。回传6文件逐份SHA/字节数一致，大工件路径及SHA见原始报告。

## 已验证与待运行

已验证：L的GF3+5完成、选中checkpoint一致、阶段实际更新符合冻结方案、完整test逐查询聚合、独立加载/恢复及完整GF→VAT结构继承。

下一步只运行L VAT：GPU3，使用本次GF选中第3轮完整模型，固定骨干与Router、K50、8轮、seed0、batch4/任务累积8、任务LR1e-5、in/out LR1e-3；不启用后期Router联合更新。按rate6 test L2选同一checkpoint，最终rate1完整test全部指标。历史完整GazeSpot-L VAT权重仅供后续dense参照，不进入此初始化链。交接时VAT报告/工件目录和日志均不存在，没有自动启动训练。

当前尚无L的同协议A/B/C完整精度、MACs/FLOPs及B1/B8真实计时，不能用旧稿圆整数值或旧CSCWD结果量化本组合定位保留、计算节省、加速或第4章主模型价值。B的正式计时也继续等待可独占GPU。

## 工件

- [summary.json](summary.json)、[manifest.json](manifest.json)、[服务器审核](server_review.json)
- [任务历史](sparse_decoder_history.json)、[工件来源](RESULT_PROVENANCE.md)、[Git回执](git_sync_receipt.json)
- 选中权重SHA256：`6bb34775facd467989e1fbbd3e1174c969c58aeadbba51a8fd26981e7f0aa171`
- 逐查询gzip SHA256：`f3e7429e8a26cc5dbbba7acd13e96a4930f57dd4a8f07f4f53edc0b4ec5863ad`

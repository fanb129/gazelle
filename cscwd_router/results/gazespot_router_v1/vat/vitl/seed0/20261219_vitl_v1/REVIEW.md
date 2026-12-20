# 完整 GazeSpot-L + Router：VAT完成审核

2026-12-20；ViT-L/16、seed0、run_id=`20261219_vitl_v1`。8轮训练及最终完整test均完成，审核通过。执行版本`8560767`，保留完整ggsf/sasa。5份小JSON/MD经SSH直连Git回本机，服务器提交`94e1f229f8cc44d4774dac778c89134a80cf55b4`，本机导入`4410852`；不经GitHub，不下载PT/NPY/预测gzip。

## 选模与完整test

固定骨干和Router，K50、batch4/累积8，任务LR1e-5/inout LR1e-3，8轮，无后期Router联合更新。rate6采样test按L2最小选中第**1/8轮**，同值按AUC高、最早epoch。下面是采样test，不是完整test：

| 轮次 | rate6 AUC | rate6 L2 | rate6 AP | 选中 |
|---:|---:|---:|---:|:---:|
| 1 | 0.947096464 | 0.091165551 | 0.891937975 | 是 |
| 2 | 0.945878057 | 0.092886142 | 0.900866660 | |
| 3 | 0.945436483 | 0.093457836 | 0.902950531 | |
| 4 | 0.945217089 | 0.093994863 | 0.905821787 | |
| 5 | 0.945470392 | 0.093511387 | 0.905997074 | |
| 6 | 0.945355363 | 0.093809866 | 0.906339969 | |
| 7 | 0.945374731 | 0.093725793 | 0.904728580 | |
| 8 | 0.945385056 | 0.093589776 | 0.905168231 | |

同一个第1轮checkpoint的FP32、rate1完整test为：AUC **0.947309629**、L2 **0.088621146**、in/out AP **0.892322609**；31,978查询（画内20,655、画外11,323），512空间patch，GT点覆盖率**0.965190027**（19,936/20,655）。

第6轮采样AP更高，正式AP仍取L2选定第1轮在完整test上的0.892322609，不混用第6轮AP，不改选择规则或追加搜索。完整test与rate6的L2不同属于不同查询集合，不能直接互换。

## 审核证据

- 从本次新GF第3轮checkpoint完整继承65个共享tensors，仅新增5个in/out tensors；完整模型配置继承，没有使用历史VAT任务权重初始化。
- 8轮checkpoint中12个Router tensors始终逐位不变，每轮57个任务tensors/buffers改变，GGSF、SASA、投影、Transformer、热图head、head token、in/out token和head均更新。每轮骨干/Router可训练参数均0，任务3,843,587；22,641查询、708次优化器更新、K50。
- best_test、last内嵌best及epoch_0权重逐tensor一致，last当前状态与第8轮保存状态一致；全部18项工件SHA及summary/manifest/fingerprint核对通过。
- 31,978条身份/GT/inout标记/顺序与真实完整test一致；由坐标重算画内L2、由全体分数重算AP，重聚合AUC、覆盖率和token数。最大聚合差4.33e-15，AP差0。坐标在64×64预测网格上，分数和已保存热图熵为有限值。
- 独立CPU构建完整VAT模型，严格加载选中状态及优化器/scheduler恢复通过，两个参数组tensors数49/5；骨干和Router固定。没有新forward、backward或optimizer step。
- 本机L冻结工作树、执行commit的34份源码/原生DINOv3与manifest一致；GF来源、初始化checkpoint、manifest与启动审核记录对应。回传5文件SHA/字节数逐份匹配。

compact checkpoint不保存骨干状态，冻结依据为源码/预检/每轮可训练参数及实际任务/Router变化，不是骨干训练前后的直接tensor比较。AUC只重聚合逐查询AUC，没有全热图回放；GT覆盖率也只是重聚合已存命中/点数，没有重新运行Router。热图熵仅保存为小型统计，不用于新增触发策略实验。

## 下一步

L GF/VAT训练及来源审核已完成；L与原完整dense的定位差值尚未测量，不能用旧稿或旧CSCWD数值替代。当前3卡空闲，只交接L GF/VAT A/B/C、FP32/batch4、rate1完整test：A为历史完整GazeSpot-L且无Router，B/C使用各自同一个新选中checkpoint（GF第3轮、VAT第1轮），只改K100/K50预算。命令见[ViT-L交接](../../../../VITL_HANDOFF_20261219.md)。

工件：[summary](summary.json)、[manifest](manifest.json)、[服务器审核](server_review.json)、[采样历史](sparse_decoder_history.json)、[来源](RESULT_PROVENANCE.md)、[Git回执](git_sync_receipt.json)。选中权重SHA256为`6dd1befcf1b63cfd7fd3ffa6928ec8e11f32efa268cac8e941859310618bc739`，逐查询gzip路径/SHA见summary.artifacts。

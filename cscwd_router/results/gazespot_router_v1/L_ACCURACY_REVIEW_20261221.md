# ViT-L A/B/C 完整精度复评审核（2026-12-21）

结论：GF/VAT 六个完整 test 单元全部完成，10 份小 JSON 已经 SSH 直连 Git 回传并通过审核。K50 相对原完整模型，GF Avg L2 增加 0.36%、Min L2 降低 0.72%；VAT L2 降低 3.04%，但 in/out AP 降低 2.04 个百分点。定位结果支持继续测量计算量与真实耗时，目前不能确认 ViT-L 的计算减少比例、B1/B8 加速或第 4 章最终主模型选择。

## 来源与协议

- run_id=`20261219_vitl_v1`，seed0，DINOv3 ViT-L/16，`spatial_prior="ggsf"`、`fusion="sasa"`，完整空间门、SASA、投影与 decoder 保留。
- 固定执行源码 `856076701ead8a744614418229f770dea80525fb`，服务器工作树 `/home/fb/src/paper/gazelleV1_gazespot_vitl`。34 份源码逐文件与本机 L 工作树及该 Git commit 一致，原生 DINOv3 树 SHA 也一致；没有修改冻结代码。
- 统一 FP32、batch4、rate1 完整 test。GF 4,782 查询；VAT 31,978 查询，其中画内 20,655、画外 11,323。实际标注身份、GT 与顺序均逐项检查。
- 用户在 GPU3 手动启动，日志 `/tmp/gazespot_router_vitl_abc_accuracy_gpu3_20261219_v1.log`；结束时无该评测进程，六单元及两个汇总完整、无异常。原精度 JSON 仅记录 `device=cuda`，未记录 GPU UUID；GPU3 来自启动环境/进程核查，不能补造为原报告字段。

| 对照 | 任务权重 | Router | 空间 patch |
|---|---|---|---:|
| A dense | 经预检的历史完整 GazeSpot-L GF/VAT | 无 | 1024 |
| B K100 | 本次各数据集唯一选中 checkpoint | 有 | 1024 |
| C K50 | 与 B 完全相同权重 | 有 | 512 |

GF 仍按完整 test Min L2 选任务第 3/5 轮（zero-based 2）；VAT 仍按 rate6 test L2 选第 1/8 轮（zero-based 0），本表是该 checkpoint 的完整 rate1 复评。没有按 AUC/AP 换 checkpoint，也没有拼接不同 epoch 的列。

GF 选中权重 SHA256：`6bb34775facd467989e1fbbd3e1174c969c58aeadbba51a8fd26981e7f0aa171`。VAT 选中权重 SHA256：`6dd1befcf1b63cfd7fd3ffa6928ec8e11f32efa268cac8e941859310618bc739`。完整 A/B/C 权重路径、骨干与预检 SHA 见各 `accuracy.json` 的 request；历史权重任务结构已严格核对，但缺失的历史骨干/冻结元数据不能由当前检查补造。

## 精度结果

显示值保留 9 位小数；完整精度以原始 JSON 为准。AUC/AP 越高越好，L2 越低越好。

| GF | AUC | Avg L2 | Min L2 | GT 点覆盖率 |
|---|---:|---:|---:|---:|
| A dense | 0.960905053 | 0.093349625 | 0.038234786 | 100% |
| B K100 | 0.957812073 | 0.099995610 | 0.043137471 | 100% |
| C K50 | 0.959638772 | 0.093682214 | 0.037961381 | 94.1843% |

C−A：AUC −0.001266281，Avg L2 +0.000332589（+0.3563%），Min L2 −0.000273405（−0.7151%）。C−B：AUC +0.001826699，Avg L2 −0.006313397（−6.3137%），Min L2 −0.005176090（−11.9991%）。C 命中 41,621/44,191 个 GT 点；点覆盖率不能解释为定位准确率或“保留了 94.18% 的精度”。

| VAT | AUC | L2 | in/out AP | 画内 GT 点覆盖率 |
|---|---:|---:|---:|---:|
| A dense | 0.944350305 | 0.091403247 | 0.912724881 | 100% |
| B K100 | 0.933849637 | 0.093426350 | 0.839089743 | 100% |
| C K50 | 0.947309629 | 0.088621146 | 0.892322609 | 96.5190% |

C−A：AUC +0.002959324，L2 −0.002782101（−3.0438%），AP −0.020402272（−2.0402 个百分点）。C−B：AUC +0.013459992，L2 −0.004805204（−5.1433%），AP +0.053232866（+5.3233 个百分点）。C 命中 19,936/20,655 个画内 GT 点。

B 是稀疏适配权重在 K100 下的预算控制，不是原始 dense，也没有针对 dense 另行训练。A/C 的任务适配经历不同，不能把全部精度变化归因于剪枝；C 优于 B 也不能推出一般性的“剪枝提高精度”。上述 dense 为本次统一复评实测，不替换历史投稿表中的结果。

## 审核证据

1. 服务器 CPU 独立构建六个实际模型，严格加载，无 forward/backward/optimizer step。A 无 Router，任务状态逐值匹配对应历史完整权重；B/C 任务状态 SHA 完全相同；六个实际骨干状态 SHA 均为 `d882f726d9417d1a0c8a28baffc544e8f3640d00938885e6d8ba6dcceaafa720`。完整 L 配置、冻结状态、GGSF/SASA 参数及架构通过。
2. 六个预测 gzip 的 SHA、真实完整 test 的身份/GT/顺序全部通过；从预测坐标独立重算 L2，从全部 VAT in/out 分数重算 AP，重新聚合逐查询 AUC、覆盖率与保留 token。最大聚合差 GF `7.77e-16`、VAT `5.55e-15`，VAT AP 差 0。
3. C 与训练结束选中模型导出的逐查询记录逐项相同，最大数值差 0；GF 第 3 轮、VAT 第 1 轮的来源、配置和 summary SHA 一致。预测坐标网格、GT、in/out、L2、AUC及小型熵统计检查通过。
4. AUC 仅从保存的逐查询 AUC 重聚合，未保存全量热图，不能声称重新从热图计算 AUC。覆盖率仅从保存的命中/总数字段重聚合，没有重跑 Router。逐查询配对变化保存在机器审核 JSON，未作显著性或多种子结论。

| 数据集/对照 | 总参数 | 非骨干参数（含 Router） | Router 参数 |
|---|---:|---:|---:|
| GF A | 306,964,482 | 3,810,306 | 0 |
| GF B/C | 307,558,659 | 4,404,483 | 594,177 |
| VAT A | 306,997,763 | 3,843,587 | 0 |
| VAT B/C | 307,591,940 | 4,437,764 | 594,177 |

参数来自实际严格加载模型；K50 没有减少参数量。当前是评测冻结状态，以上不是训练阶段可更新参数统计。已有 L 前向预检确认前 12 层 1029 tokens、后 12 层 517 tokens，包含 5 个特殊 token；整网计算量仍需下一步实际算子统计，不能由 token 减半推成整网减半。

## Git 回传与下一步

服务器私有结果提交 `89e4052b2eb705f5c6d1ab576cfc0f8abf04c4ba`，本机导入 `9b098de5e28cfcbda208569e1959a1dee27e5f1a`。只回传 10 份小 JSON，逐份 bytes/SHA 一致，没有 GitHub push；PT、逐查询 gzip 与原始大工件留服务器，路径/SHA 在报告中登记。服务器 HEAD/index/已跟踪代码保持原状。回执见 [L_accuracy_git_sync_receipt_20261221.json](L_accuracy_git_sync_receipt_20261221.json)。

原始与机器审核：

- [GF A/B/C 汇总](gazefollow/vitl/seed0/20261219_vitl_v1/evaluation/accuracy.json)、[GF 服务器审核](gazefollow/vitl/seed0/20261219_vitl_v1/evaluation/server_accuracy_review.json)。
- [VAT A/B/C 汇总](vat/vitl/seed0/20261219_vitl_v1/evaluation/accuracy.json)、[VAT 服务器审核](vat/vitl/seed0/20261219_vitl_v1/evaluation/server_accuracy_review.json)。

下一步只交接用户 nohup 手动执行的 ViT-L GF/VAT A/B/C CPU MACs/FLOPs 统计：FP32、B1、1 人/图、512²，1 MAC=2 FLOPs，统计已登记矩阵乘/卷积并补齐 CPU fused SDPA，不声称覆盖全部逐元素操作。交接前两个 `complexity.json` 和新日志均不存在、冻结代码不变；见 [L_COMPLEXITY_HANDOFF_20261221.json](L_COMPLEXITY_HANDOFF_20261221.json) 与 [单步命令](VITL_HANDOFF_20261219.md)。助手没有启动该统计或任何新 GPU 实验。完成审核后再单独交接同 GPU 的 B1/B8 正反序真实耗时，不沿用 B 或旧 CSCWD 的加速比。

后续更新（同日）：用户启动的六单元 CPU 算量已完成并回传审核，C 比 A MACs 减少约 26.13%，独立公式精确匹配，详见 [L 计算量审核](L_COMPLEXITY_REVIEW_20261221.md)。当前下一步为 GPU3 的 L B1/B8 正反序真实计时，尚未由助手启动。

# VAT in/out AP专项优化方案

2026-11-27 结果更新：当晚B/L的LR1e-2分类MLP适配均已完成，新增8轮的AP都低于原模型，最终仍采用原权重，完整AP为0.883183／0.891592。L训练BCE由2.12升至5.18；本轮未沿用原梯度累积，有效batch仅B16／L4。后续先恢复有效batch32并降低续训LR，不从失败末态继续。详见 `results/W20_OVERNIGHT_REVIEW.md`。以下为此前方案和当晚执行设置记录。

2026-11-26 晚执行：用户确认服务器可用，改为立即运行。入口与完整命令见 `RUN_OVERNIGHT_REFINEMENT.md`：GPU0 顺序运行 B/L，只适配 `inout_head`，固定 LR `1e-2`、8轮、原增强训练，不缓存特征、不扫描学习率；GPU1 同时执行完整移除 Router 人物条件的 GF→VAT 消融。

## 实际训练设置

VAT-B、VAT-L的GF→VAT迁移均使用：

| 参数组 | 初始学习率 | 范围 |
|---|---|---|
| in/out | `1e-3` | `inout_token`＋`inout_head`，合计33,281个参数 |
| heatmap decoder | `1e-5` | 其余任务decoder参数 |
| Router | `1e-4` | 首轮冻结，后7轮更新 |
| DINOv3 backbone | 冻结 | 无优化器更新 |

共8轮，AdamW、weight decay 0，所有组按8轮cosine衰减；in/out第8轮为`3.8060234e-5`，最后scheduler.step后为0。B batch16×累积2；L batch4×累积8，二者有效batch均32；seed0。BCE分类损失权重为1，in/out是GF迁移时新初始化的分支。

官方GazeLLE的VAT配置为in/out `1e-2`、其余decoder `1e-5`、8轮；检查的官方脚本使用Adam且没有学习率scheduler。因此本次in/out初始LR为官方默认的十分之一，且随后继续衰减。[官方训练脚本](https://github.com/fkryan/gazelle/blob/main/scripts/train_vat.py)、[论文Technical Details](https://arxiv.org/html/2412.09586v2)

## 已有结果给出的方向

当前B/L都按最小test L2选中第1轮。下表为同一rate-6 test（5,461查询）的真实逐轮AP，不是全帧最终成绩。

| Epoch（1-based） | in/out LR | B采样test AP | L采样test AP |
|---|---|---|---|
| 1 | 0.001 | 0.884416 | 0.892195 |
| 2 | 0.00096193977 | 0.885456 | 0.897783 |
| 3 | 0.00085355339 | 0.888502 | 0.903199 |
| 4 | 0.00069134172 | 0.890810 | 0.901936 |
| 5 | 0.0005 | 0.889190 | 0.904636 |
| 6 | 0.00030865828 | 0.890482 | 0.902607 |
| 7 | 0.00014644661 | 0.890648 | 0.903181 |
| 8 | 3.8060234e-05 | 0.890500 | 0.903668 |

当前第1轮checkpoint的rate-1完整test共31,978查询，B AUC/L2/AP为0.940033/0.100131/0.883183，L为0.948264/0.089676/0.891592。B第4轮采样AP最高0.890810，但L2从第1轮0.100475变为0.103947；L第5轮采样AP最高0.904636，L2为0.093317；L第3轮AP0.903199、L2 0.092521，更接近原定位水平。旧的AP较高checkpoint可作为明天的参考，完整三指标由各自全帧评测得到。

这说明原有L2选模保留了早期定位最好的模型，而in/out仍在后续学习。明天优先从当前best_test出发专门适配分类头，保留已取得的定位表现。

同权重K100完整test的B/L AP为0.878522/0.898700，K50分别为0.883183/0.891592。B在K50更高，L在K100更高，不能把两个规模的AP现状统一归因于剪枝。训练rate-6共22,641查询，画内15,169、画外7,472；现有两组完整test分数无精确1值，唯一分数均超过31,900个。首轮集中处理分类适配与选模，不同时引入类别采样和新损失。

机器可读记录及分数重聚合见`results/vat_ap_planning_20261126.json`；两份原预测gzip SHA匹配，AP重新计算与正式summary一致。

## 明天的执行顺序

| 优先级 | 工作 | 具体设置 | 产出 |
|---|---|---|---|
| P0：已有模型参照 | 评测现存AP较高的checkpoint | B第4轮；L第3轮与第5轮。保持K50、FP32、原全帧test | 每个checkpoint一套AUC/L2/AP，观察分类收益与定位权衡；时间紧时先评L第3轮 |
| P1：首选优化 | 从当前VAT best_test适配仅inout_head | 冻结backbone、Router、完整共享decoder及inout_token；MLP LR先用`3e-3`，以`1e-3`、`1e-2`作同预算比较；每组8轮，恒定LR、seed0、原BCE | 同一定位路径下提高AP，最终保存完整新checkpoint及三指标 |
| P2：P1完成后按结果推进 | 小学习率适配inout_token＋MLP | Router、backbone、其余decoder冻结；token LR `1e-5`、MLP采用P1选定LR；2–4轮，分类BCE＋原热图BCE | 当固定token表征的MLP适配仍不够时，提高分类token的任务适应能力，并同时报告定位变化 |

P0是已有模型参照，不是P1开跑的前置条件。优先完成P1；若0/1卡均可用，可以0卡B、1卡L并行，模型与输出目录各自独立。可先在L验证流程，再用于B。

### P1如何节省GPU时间并保持定位

分类MLP位于共享transformer之后，其输出不回写热图，单独更新该MLP不改变空间路径。只训练`inout_head`约33,025个参数；保持整个模型eval模式，单独让MLP进入train模式以保留其dropout。这样固定前段、Router、inout token和共享decoder，分类训练与定位更新分开。

每个规模先用GPU导出固定模型的train/test inout token特征：`inout_head`输入为256维。之后在缓存特征上训练小MLP，三种LR无需反复跑DINOv3，MLP训练与每轮AP可在CPU完成。首批缓存采用确定性的原train RGB/GT头框、不做几何增强，保留MLP dropout0.1；这是新的分类适配阶段，区别于原来的增强训练。

每个LR从同一当前MLP初始化，新建优化器，不沿用已衰减到0的旧scheduler。每轮报告test AP，按AP选一套MLP权重，平局用更早轮次；保留原模型作为基线。test不参与梯度更新，延续用户要求的train/test与明确test-selected记录。

完成后把选中的MLP写回同一完整模型，在全帧test运行一次forward，输出AUC、L2、AP和逐查询热图差异，确认定位路径保持。新模型的一行结果来自同一套完整权重，不拼接不同epoch的单项指标。

`inout_token`是共享attention的输入，改变它会影响热图，因此P1将它冻结。现有迁移入口的`inout`参数组同时包含token与MLP，简单设`router-lr=0`、`decoder-lr=0`仍会训练token；明天实现独立的head-only入口，并分别控制eval/train模式和参数范围。

## 数据、输出与论文同步

- 沿用原VAT train/test、真实头框、RGB、seed0、K50，不添加val或新模态。缓存、模型和逐查询大文件写入服务器`/home/fb/src/paper/gazelleV1/experiments/cscwd_router/vat_ap_headonly_seed0/`，不进Git。
- 小结果写入`/home/fb/src/paper/gazelleV1/cscwd_router/results/vat_ap_headonly_seed0/`，缓存和checkpoint路径/SHA记录到`RESULT_PROVENANCE.md`，经Git回本地。
- 明天实现的新代码只放`cscwd_router/code/`。先完成专用入口和本机检查，再给出包含GPU、Python、全部参数、日志与输出路径的完整nohup命令；本方案不发布现有脚本无法实现的head-only启动命令。
- 当前论文表、中文稿素材和效率报告保留原有选中模型对应数值。专项结果完成后，按同一完整新checkpoint更新AP及对应说明；P1计算图和Router选择规则保持现有设置，效率关联记录一并补充。

AP由连续分数的排序决定。单独调整0.5分类阈值或做保持排序的温度/偏置变换不会提高数学意义上的AP；本专项优化模型的区分能力。[AP定义](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

# GOO-Real：零样本结果与目标域微调

2026-11-25更新：用户决定与GazeLLE评测设置一致。已核对正式正文与附录，当前采用GF→GOO零样本，不执行迁移训练。详细当前协议见[GOOREAL_PROTOCOL.md](GOOREAL_PROTOCOL.md)。下文保留之前讨论的文献事实与历史备选配方。

## ECCV论文使用了微调

Mi等的 *Multi-scale Object-Aware Gaze Estimation via Geometric Reasoning* 在§4.2明确说明GOO-Real结果经过轻量微调，Table1(D)为AUC0.977、L2 0.092。因此该数值不能当作GF→GOO零样本成绩，与我们当前约0.895–0.896的AUC直接排名。公开正文未明确GOO具体标注预算、微调epoch数及完整划分细节，不假定与我们的设置完全相同。[论文§4.2/Table1](https://arxiv.org/html/2606.29334v1)

当前Router-L的L2为0.173924，同协议官方L为0.173867，定位距离几乎持平；AUC仍低0.005203。约0.89与ECCV0.977之间同时存在目标域训练设置差异，不能全部归因于Router。迁移微调有提升空间，达到何种指标需要实测。

## 可采用的数据

[官方数据说明](https://github.com/upeee/GOO-GAZE2021/blob/main/dataset/gooreal-download.txt)明确将`oneshotrealhumansNew.pickle`用于one-shot训练、`testrealhumansNew.pickle`用于测试。服务器已有这两份标注及RGB zip。

本次只读核对：训练2,450张且全部唯一，测试2,146张，原始图像路径交集0。训练2,450个头框均为label25且包含hx/hy，转换无warnings；标注画布仍为640×480。保留官方train/test分离，不把val拼入训练集。路径、SHA及计数见`results/gooreal_transfer_feasibility.json`。这里的one-shot是官方划分名称，不表示只有一张训练图。

## 历史备选迁移配方（当前不执行）

- 分别以既有GF Router-B/L的best checkpoint初始化，完整继承Router和decoder，不从VAT模型开始。
- 冻结DINOv3，固定K50、seed0，只训练Router及热图decoder；全部画内，不新增in/out头。
- 先安排8轮作为固定首轮配方：第1轮固定Router适配decoder，随后7轮联合优化decoder及support覆盖监督。训练目标仍为热图损失和已有Router损失，RGB与真实头框作为推理输入。
- 沿用既有train/test流程，每轮在相同GOO test上报告AUC及L2，按L2选checkpoint并记录test-selected政策；不扫描预算、不增加深度、时序、检测或分割输入。
- 微调入口需复用当前GOO 5×5 AUC和argmax/64 L2，不改评测口径；零样本结果与源GF checkpoint完整保留，使用新的输出目录。

这项实验回答“在零售场景监督下，固定K50的完整方法能达到什么表现”。它与VAT的迁移逻辑一致，但不能保证复现Mi的0.977。与官方GazeLLE零样本行分别标明训练设置；若要论证目标域训练后相对GazeLLE的方法优势，需要相同GOO数据与训练预算的GazeLLE微调对照。

## 历史备选的表格组织（当前表6只保留零样本）

GOO单独表按训练设置分两组：GF→GOO零样本组保留本次四个实测单元及相应文献；GOO目标域微调组列Mi0.977/0.092及将来实际完成的Router迁移结果，并注明官方one-shot训练集大小和选择方式。两组不混排最优值。该扩展以Router目标域适配作为新增实验，不重复主张ICASSP已有的多层融合方法贡献。

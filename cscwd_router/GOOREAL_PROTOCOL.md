# GOO-Real评测：遵循GazeLLE零样本协议

2026-11-25按用户最新决定核对正式CVPR2025正文、独立附录和官方代码。**本论文GOO保持GF模型直接测试，不进行GOO迁移训练。** 已完成四个单元继续使用；此前八轮迁移配方仅为历史备选，不执行。

## 正文明确的设置

正式正文PDF第6页§4.1的Cross-dataset Results明确使用GazeFollow训练的模型，在VAT、GOO-Real和ChildPlay上无微调评测；第7页Figure3图注再次确认。Table5的GOO结果为GazeLLE-B AUC0.901/L2 0.174，GazeLLE-L AUC0.898/L2 0.175。正文PDF第5页§4说明64×64输出、448×448输入，L2以热图argmax定位，AUC遵循各benchmark计算。[原文](https://arxiv.org/html/2412.09586v2)

## 附录和官方代码的核对

独立附录共10页，全文核对§6–15。GOO仅出现在PDF第8页§15和第9页Figure9的定性可视化；没有额外GOO微调步骤，也没有公布具体dense/sparse测试文件、样本数或头框转换/扩张规则。附录§11的检测头框实验是单独对照，不能推成GOO预处理配方。[正式附录](https://openaccess.thecvf.com/content/CVPR2025/supplemental/Ryan_Gaze-LLE_Gaze_Target_CVPR_2025_supplemental.pdf)

官方仓库main树`2d78f9f3bd2a5db360354954ec1a4c526ee8ab55`只有GF/VAT训练、评测和预处理入口，未提供GOO专用脚本。issue17也在询问GOO/ChildPlay脚本，检查时评论只有其他用户追问，没有给出实现。以上限制了对未公开预处理细节的逐项确认；不把本轮复测值写成原文逐值复现。[官方仓库](https://github.com/fkryan/gazelle)、[issue17](https://github.com/fkryan/gazelle/issues/17)

## 本轮采用的对应实现

| 项目 | 采用设置与依据 |
|---|---|
| 初始化 | 固定既有GF Router-B/L选中权重；官方对照使用发布的非in/out GF decoder权重 |
| 目标域学习 | 不使用GOO训练标签更新模型；不在GOO选epoch、预算或阈值，对应GazeLLE无微调设置 |
| 测试数据 | GOO官方dense test，`testrealhumansNew.pickle`，2,146图/2,146人物；是我们明确采用的官方划分，不声称GazeLLE公布了同一文件名与人数 |
| 推理输入 | 单张RGB＋真实人物头框；从GOO label25标注得到，按640×480标注画布归一化，不使用检测器或其他模态 |
| 输入与网格 | 官方DINOv2-B/L保持448×448，patch14得到32×32；本文DINOv3-B/L保持既有512×512，patch16同为32×32；保留各模型原生尺寸 |
| 热图与指标 | 输出64×64；依GOO官方代码将热图线性缩放到5×5计算逐图ROC AUC，L2为argmax列/宽、行/高与GT的归一化欧氏距离；全测试集均值 |
| 结果记录 | 本轮精度FP32、seed0；论文文献值与本次同数据/头框/指标的官方复测值分列，GazeLLE未报告的精度模式不代其补写 |

GOO具体5×5计算来自[GOO官方评测实现](https://github.com/upeee/GOO-GAZE2021/blob/main/gazefollowing/evaluate.py)，640×480坐标说明来自[官方数据说明](https://github.com/upeee/GOO-GAZE2021/blob/main/dataset/gooreal-download.txt)。这两项依据是benchmark自身，不能表述成GazeLLE公开了GOO专用实现。现有`code/stag/gooreal.py`与该计算对应，无需改模型或重跑。

## 实际结果与论文写法

| 模型 | AUC ↑ | L2 ↓ |
|---|---|---|
| 官方GazeLLE-B本轮复测 | 0.901678 | 0.172190 |
| Router-B K50 | 0.896435 | 0.178415 |
| 官方GazeLLE-L本轮复测 | 0.900474 | 0.173867 |
| Router-L K50 | 0.895270 | 0.173924 |

本轮已按固定GF权重的核心零样本范式完成GOO评测，结果保留为跨域泛化表。ECCV Mi等的0.977/0.092经过轻量目标域微调，属于另一训练设置，保持在文字中说明，不混入本零样本排序。正文可表述为：“Following GazeLLE, we evaluate the GazeFollow-trained checkpoints on GOO-Real without target-domain fine-tuning.” 同时明确本文采用的官方test文件及头框/指标实现。

正式PDF已保存于`latex/reading_gazelle/`；下载与源码核对记录见`results/gazelle_goo_protocol_sources.json`。没有新增GPU任务、训练后结果或新测试数字；下一步继续基于本机资产写作。

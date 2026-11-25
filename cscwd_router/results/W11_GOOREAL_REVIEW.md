# W11：GOO-Real零样本评测完成

使用既有GF Router-B/L选中权重直接推理，不训练、不使用GOO train/val，不按GOO结果选epoch或预算。官方非in/out GazeLLE-B/L使用发布的GF decoder权重。四个FP32单元在GPU0/1共享运行，均已退出；没有执行效率计时。生成源码为`8f11ef0`，CPU汇总入口为`5ca63f1`；服务器结果提交`34c9aa8`已回传。

## 指标

全部模型仅使用GazeFollow训练好的权重，不在GOO-Real训练、调参或选择checkpoint。本文复测使用官方完整test的2,146张RGB图、2,146个真实头框及画内注视点，seed0、FP32；官方GazeLLE保持448×448输入，本文保持512×512输入。

| 结果来源 | 方法 | AUC ↑ | L2 ↓ |
|---|---|---|---|
| 文献报告 | Chong et al. (CVPR 2020) | 0.670 | 0.334 |
| 文献报告 | Miao et al. (WACV 2023) | 0.869 | 0.202 |
| 文献报告 | GazeLLE-B (CVPR 2025) | 0.901 | 0.174 |
| 文献报告 | GazeLLE-L (CVPR 2025) | 0.898 | 0.175 |
| 文献报告 | TextGaze-B (IJCAI-ECAI 2026) | 0.906 | 0.179 |
| 文献报告 | TextGaze-L (IJCAI-ECAI 2026) | 0.918 | 0.159 |
| 文献报告 | OmniGF (NeurIPS 2026) | 0.861 | 0.166 |
| 本轮同协议 | GazeLLE-B 官方权重复测 | 0.901678 | 0.172190 |
| 本轮同协议 | Router-B K50 | 0.896435 | 0.178415 |
| 本轮同协议 | GazeLLE-L 官方权重复测 | 0.900474 | 0.173867 |
| 本轮同协议 | Router-L K50 | 0.895270 | 0.173924 |

文献值分别见[GazeLLE Table 5](https://arxiv.org/html/2412.09586v2)、[TextGaze Table 2](https://arxiv.org/html/2607.10130v2)、[OmniGF Appendix C/Table 10](https://arxiv.org/html/2605.26399v2)。Tonini的UDA设定使用目标域数据，本零样本表不混入该设定。文献行保留原报告；本轮四行使用同一批RGB、同一批GT头框、相同指标实现，原文未发布的GOO预处理细节不假定完全相同。

AUC按[GOO官方实现](https://github.com/upeee/GOO-GAZE2021/blob/main/gazefollowing/evaluate.py)将热图用OpenCV线性缩放到5×5，以GT单元为正例后逐图取均值；L2使用64×64热图argmax的归一化坐标。头框和注视点按标注的640×480画布归一化，2,146条路径/头框/目标已与原始pickle逐条核对，头框均来自label25且包含hx/hy。

相对同协议官方复测，Router-B的AUC低0.005242、L2高0.006224；Router-L的AUC低0.005203、L2高0.000056。L的定位距离几乎持平，AUC仍下降；这组结果用于报告完整系统的跨域泛化，不能作为优于GazeLLE或TextGaze-L的SOTA证据。底座、解码器和路由同时存在配置差异，本表不单独归因于剪枝。来源：[实测汇总](gooreal_zero_shot_seed0/summary.md)、[核对记录](W11_GOOREAL_REVIEW.md)。


## 已完成核对

本机及服务器坐标/指标测试各3项通过。所有2,146条原始标注匹配；没有合成头框、检测框、额外模态或时序输入。四组逐查询身份和GT一致，4份gzip及4份npz SHA通过，原始均值与服务器汇总差小于1e-12。本机镜像离线重新聚合后，四组最终指标与服务器结果完全一致。32份项目源码SHA及DINOv2/v3原生源码树SHA匹配；4个单元报告SHA与回传汇总引用一致。

环境为Python3.10.19、PyTorch2.6.0+cu124、OpenCV4.10.0、NumPy2.2.6、scikit-learn1.7.2、RTX3090，禁用TF32。OpenCV安装在单独`.cscwd_eval_deps`目录，原环境依赖不变。K50实际保留512/1024空间patch；官方保留1024，输出均为64×64。每模型保留固定SHA排序选出的8个热图案例，与预测好坏无关。

小报告见`gooreal_zero_shot_seed0/`，完整命令见`../RUN_GOOREAL.md`。逐查询预测与固定案例已同步到本机忽略目录，路径和SHA见`OFFLINE_WRITING_MANIFEST.json`及`RESULT_PROVENANCE.md`。GOO的2,146张原图、原始pickle及规范化标注均在本地，可继续复核和制图。下一步按精度—计算权衡撰写论文，不将这组写成GOO SOTA；与ICASSP区分的是本次Router模型及其推理实验，数据集本身不作为独立新贡献。

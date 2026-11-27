# CSCWD论文写作共享交接

本机仓库：`/Users/fanb/src/gazelle`；分支：`codex/coverage-aware-router`。与用户交流用中文；代码、标识符、CLI和错误信息用英文；最终英文稿和图内英文标签按相应会话要求编写。

## 风格要求（很重要）

- 避免防御性写作：进展记录不写“风险/待解决问题”清单，不反复强调“可能不对/需验证”；直接写做了什么、结果、下一步。
- 已确认的事实直接、准确地陈述；通过具体设置、对照和实测结果表达结论范围，必要说明在对应位置简洁交代一次。
- 正文、图注和阶段汇报均采用清楚的事实叙述；讨论与修改建议写成具体事项，能直接修正的内容先完成修正，再报告结果。

## 当前工作范围

实验已收口，现在推进中文正式稿、英文翻译和论文图。写作使用本机报告及归档资料，用户会逐章讨论、人工修改，并用PPT重画AI方法图。写作阶段不自动启动服务器训练或评测。

2026-11-27结果更新：补充实验全部完成并回传审阅，入口`/Users/fanb/src/gazelle/cscwd_router/results/W20_OVERNIGHT_REVIEW.md`。B/L分类MLP的LR1e-2、8轮适配均未超过原模型，最终权重和AP保持原值0.883183／0.891592，主表与原效率对照保持。新增完整去除Router人物条件的GF-B为AUC/Avg/Min L2=0.955625/0.102472/0.043785、覆盖90.52%；VAT-B为AUC/L2/AP=0.941937/0.098811/0.871635、覆盖95.92%。完整条件在GF定位更好，VAT的AP更高但定位更差，不能写成各指标一致提升。新行去掉head priority，旧三个打分消融保留，纳入表格时同步区别。21个新工件约347MB已备份本机；正式章节本轮保持原样，写作会话据用户讨论同步。

论文围绕冻结DINOv3 ViT-B/16、ViT-L/16上的人物条件化空间路由。DINOv3和多层特征是沿用的基础配置，新增工作集中于实际改变深层token执行的计算分配。默认工作名为gaze-conditioned spatial routing；论文标题和简称随中文会话确认，不把旧目录`stag`当作已确定的方法名。

当前格式依据：`/Users/fanb/src/gazelle/cscwd_router/latex/README.md`。按已核对的CSCWD2027英文IEEE conference、6页含图表与参考文献组织内容；采用IEEEtran conference、10pt、双栏与模板默认Letter。若用户调整投稿目标，再核对相应官方要求。

## 先读这些最新资料

1. `/Users/fanb/src/gazelle/cscwd_router/latex/CORE_DRAFT_ZH.md`：已有核心叙事、具体表1–6和实测数值，是素材与事实入口，不是已经人工定稿的完整中文论文。
2. `/Users/fanb/src/gazelle/cscwd_router/GOOREAL_PROTOCOL.md`：GOO按GazeLLE做GF→GOO零样本，保留已完成结果，不执行先前讨论的GOO迁移训练。
3. `/Users/fanb/src/gazelle/cscwd_router/latex/PAPER_REVIEW.md`：MM、rebuttal与在审ICASSP的内容边界。
4. `/Users/fanb/src/gazelle/cscwd_router/latex/PAPER_STORY.md`：方法脉络；该文件含历史计划，当前状态以上述最新协议、原始结果和用户后续决定为准。
5. `/Users/fanb/src/gazelle/cscwd_router/results/OFFLINE_WRITING.md`：本地资料索引，包含权重/预测/原图/标注约6.09GB，另有原生源码；无需为写作重连服务器。
6. `/Users/fanb/src/gazelle/PROGRESS.md`和`/Users/fanb/src/gazelle/cscwd_router/implementation_plan.md`的最新进展区；旧T1–T6 DINOv2适配、旧seed3106、旧holdout、历史训练PID属于过程记录。

实验数字以对应JSON和最新专项核对为准；叙事与术语以用户确认的中文稿为准。处理当前章节时就近查相关报告，直接推进写作和配图，无需重做全仓库审计。

## 方法事实

- 输入为单帧RGB与真实头框集合。编码器前段全图执行，人物条件来自同一中层网格的场景特征、头部区域池化外观、头框坐标与相对几何；没有额外头部图像编码器或显式方向/FOV预测模块。
- 每个人物得到空间softmax support；同帧人物support逐位置取max，加入总预算内的头部/escape优先项，再做一次Top-K。它不是逐人Top-K集合再取并集，max后不重新归一化。
- 512×512输入、32×32空间网格共1024个patch，K50选512个，K100选1024个；保留special tokens，实际Transformer token总数需按源码区分，不能把512写成含special tokens的总长度。
- 全图前段仅执行一次；选中patch及对应原始位置/RoPE进入一条共享稀疏后段。未选位置用路由层激活回填，再按实现归一化和解码，不是黑像素输入、零填充或特征插值。
- ViT-B共有12 blocks，0-based特征层为2/5/8/11，在block5之后路由；ViT-L共有24 blocks，特征层为5/11/17/23，在block11之后路由。四层都是同一网格不同深度，不是四遍backbone或四种输入尺度。
- decoder沿用四层raw concat与投影、逐人解码，GF输出热图，VAT另有in/out输出。GT注视点和目标热图用于训练监督，推理不输入GT注视位置。
- 当前实现没有深度、未来帧、检测/分割输入或时序模块；backbone保持冻结。

需要精确公式时查实现：
`/Users/fanb/src/gazelle/gazelle/routing/router.py`、`/Users/fanb/src/gazelle/gazelle/routing/backbone.py`、`/Users/fanb/src/gazelle/gazelle/routing/model.py`、`/Users/fanb/src/gazelle/gazelle/routing/losses.py`，以及`/Users/fanb/src/gazelle/gazelle/backbone.py`、`/Users/fanb/src/gazelle/cscwd_router/code/stag/conditional.py`。旧`gazelle/`包只读，不修改。

## 已完成实证及结论口径

- 主实验GF/VAT×B/L、seed0，按现有train/test及test-selected方式报告。VAT由相应GF Router迁移。GF-L实际完成轮数按收口记录写，不把原计划轮数写成实际完成轮数。
- 效率主对照是本文同权重K100/K50。K100仍有Router、多层decoder和gather/scatter，是自身全token控制，不能命名为官方GazeLLE或独立训练的dense baseline。
- 四组batch8相对自身K100加速约1.25–1.31×；batch1提升很小；常规MACs降低约25.7–26.2%。MACs、FLOPs与毫秒分别报告，注明FP32精度/FP16效率、batch、计时范围与统计方法。
- 多人共享N3相对独立K50较快，但相对共享K100较慢，重复计时有波动。可以说明固定预算共享与定位质量，不写成稳定多人K50加速或3×端到端加速。GazeLLE本来就支持同图共享编码。
- 条件消融已完成scene-only、scene+geometry、full。full提高GT点覆盖，定位指标接近，AUC/AP并非一致提高；scene+head分支已停止，不补造完整行。
- GOO是固定GF模型的零样本评测：2,146张test，不在GOO微调、选epoch或扫描预算。官方复测与文献值分别标注。Mi0.977/0.092经过目标域微调，不放入零样本排序。
- 当前结论是竞争力定位与相对自身全token路径的批量推理收益。表格保留相关强方法，按输入与训练设置说明可比性；不根据是否低于本文筛掉对手，也不宣称全面SOTA。

专项依据：
- `/Users/fanb/src/gazelle/cscwd_router/results/final_k100_seed0/summary.md`
- `/Users/fanb/src/gazelle/cscwd_router/results/cpu_macs_seed0/summary.md`
- `/Users/fanb/src/gazelle/cscwd_router/results/final_ablation_seed0/summary.md`
- `/Users/fanb/src/gazelle/cscwd_router/results/W7D_ABLATION_REVIEW.md`
- `/Users/fanb/src/gazelle/cscwd_router/results/final_multi_seed0/summary.md`
- `/Users/fanb/src/gazelle/cscwd_router/results/W10_MULTI_EFFICIENCY_REVIEW.md`
- `/Users/fanb/src/gazelle/cscwd_router/results/gooreal_zero_shot_seed0/summary.md`
- `/Users/fanb/src/gazelle/cscwd_router/results/SOTA_LANDSCAPE_20261124.md`

## 与旧稿的关系

MM已拒，ICASSP仍在审。DINOv3、多层融合、软空间门控及同图多人共享场景特征已在旧稿覆盖；CSCWD的主贡献集中在编码器中途的条件化token选择与共享稀疏执行。当前没有隔离证明多层特征提高剪枝耐受性，不将其写为实测因果结论。

旧MM图2是DINOv2/DINOv3特征PCA观察，不是Router机制证据。方法图依据当前实现设计。对比Mi时描述其对象语义、方向/FOV及对象掩码配置，不能臆测其实际延迟。

## 写作与文件协作

正文采用正式论文叙述，工作讨论、候选标题和人工反馈放各自备注文件。数字、引文和图内模型机制均可追溯；新参考文献核对一手来源。只在用户明确确认后把章节或图标为Approved，Git提交本身不代表人工批准。

中文会话维护章节、术语、图表语义ID和确认记录；图会话维护设计与图文件；英文会话读取确认中文稿并生成LaTeX，调整建议回写自己的备注，避免跨目录并行改写。

所有新代码仍放`/Users/fanb/src/gazelle/cscwd_router/code/{data_prep,stag,scripts}/`；论文和绘图文档位于各自指定目录。每阶段把完成内容、产出和下一步追加到`implementation_plan.md`最新进展区，并同步`PROGRESS.md`；保留别人的现有修改。自动本地Git提交本会话负责文件，逐项暂存；不做整仓库add、reset或clean，不自动push、投稿或发消息。

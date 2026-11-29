# 术语、符号与方法工作名

更新：2026-11-29。本表统一中文稿的术语与符号，随逐章讨论更新；方法符号沿用阶段确认版本，实验 v3 新增无人物条件路由的定义。

## 标题与方法名

- 暂定中文标题：**面向高效注视目标估计的人物条件化空间路由**。
- 对应英文工作标题：**Gaze-Conditioned Spatial Routing for Efficient Gaze Target Estimation**。
- 方法工作名：人物条件化空间路由（gaze-conditioned spatial routing）。结果行暂用 Router-B / Router-L，不引入新的方法简称。
- 关键词v1：注视目标估计；人物条件化空间路由；Token稀疏化；冻结视觉基础模型；多人查询。摘要及关键词记录在 `sections/00_abstract.md`，当前Discussing。
- 中文“人物条件化”强调查询身份、人物外观与相对空间线索；英文 gaze-conditioned 延续共享交接中的工作名。二者均不表示推理输入已知注视方向或 GT 目标。

## 核心术语

| 中文约定 | 英文或标识 | 含义与使用位置 |
|---|---|---|
| 注视目标估计 | gaze target estimation | 由图像与人物头框预测注视目标；统一使用“注视” |
| 人物查询／被查询人物 | person query / queried person | 指定需要估计注视目标的人物，以真实头框给出 |
| 真实头框 | ground-truth head bounding box | 推理输入；提供头部位置与尺寸 |
| 人物外观与相对空间线索 | appearance and relative spatial cues | 概括头部池化外观、头框坐标及相对几何 |
| 注视支持分布 | gaze support / support distribution | 对每个人物在空间网格上执行 softmax 得到的分布；用于路由，与最终热图区分 |
| 路由器 | Router | 从已完成的中层激活计算人物 support 和每图选择索引 |
| 无人物条件路由 | unconditional routing | Router仅用场景打分，移除头部池化外观、绝对头框、相对几何和head priority；保留固定escape及decoder真实头框提示。指Router不使用人物条件，整个模型仍按人物查询预测 |
| 仅场景打分 | scene-only scoring / scene_only | 学习打分只用场景，仍保留Router的head priority；与unconditional区别在离散选择规则 |
| 动态视觉计算 | dynamic visual computation | 根据输入内容或任务条件调整实际执行的计算 |
| Token 稀疏化 | token sparsification | 减少后续参与计算的 token；与仅调整特征权重区分 |
| 推理计算量 | inference computation / compute cost | 描述实际执行的运算；路由减少参与深层计算的 token，不改变冻结骨干的参数总量 |
| 编码前段 | dense prefix | 路由点之前的全图编码；每张图执行一次 |
| 稀疏编码后段 | sparse suffix | 路由点之后只更新选中 patch 及保留特殊 token 的深层 blocks |
| 逐位置最大值聚合 | max-union | 在 softmax 后的人物分布间逐位置取 max；不再归一化 |
| 固定预算 Top-K | fixed-budget Top-K | 在聚合与优先项之后，每图只选择一次、恰好 K 个空间 patch |
| 头部保留优先项 | head priority | 提高头框网格位置的排序分数，计入总预算 |
| 全局探索位置 | escape positions / escape tokens | 少量均匀分布位置的保留优先项，计入总预算；代码名保留 escape |
| 完整网格回填 | full-grid reconstruction / intermediate fill | 深层选中激活写回原位，未选位置沿用路由层激活，再归一化 |
| 多层直接通道拼接 | raw concatenation / raw_concat | 同一次编码不同深度的四层网格，按人物复制后沿通道维拼接并投影；沿用的解码配置 |
| 全 token 控制 | full-token control (ours, K100) | 与 K50 相同选中权重及路由实现，后段保留全部空间 patch |
| 路由配置 | routed (ours, K50) | 后段保留一半空间 patch；前段、特殊 token、回填与解码照常执行 |
| GT 注视点覆盖率 | GT point coverage | 画内 GT 所在网格是否被选中；区别于目标热图质量和路由软覆盖 |
| 画内／画外预测 | in/out-of-frame prediction | 预测人物注视目标是否在图像内，VAT 另报 AP |
| 完整模型前向 | complete model forward | 计时包括编码器、路由、收集／回填与解码；读取、预处理和 H2D 在外 |
| 常规乘加计算量 | conventional MACs | Conv/Linear/attention 矩阵乘法；1 MAC = 2 FLOPs；算子范围写在实验设置 |
| 平均标注位置距离 | Avg L2 | GF 中预测点到多位标注者坐标均值的距离，再按查询平均；不是各点距离的平均 |
| 最近标注点距离 | Min L2 | GF 中预测点到各标注点距离的最小值，再按查询平均 |
| 画内判别平均精度 | in/out AP | 在 VAT 的全部查询上评价画内概率排序；与只在画内查询上算的 AUC／L2 分开 |
| 后段空间槽位／每帧后段空间 token 数 | suffix patch slots | 按每帧各条后段输入的空间 token 数合计：逐人 K50 为 512N，共享 K50 为 512；不含特殊 token，不乘后段层数，不直接代表端到端时间或总 FLOPs |
| 单查询批量推理 | one-query-per-image batched inference | 效率表 B8 为 8 张图、每图 1 个人物；与同一帧的 3 人查询不同 |
| 零样本跨数据集评测 | cross-dataset zero-shot evaluation | 固定 GF 权重直接测试 GOO-Real，不进行目标域训练或选模 |

## 方法章节符号

| 符号 | 定义 |
|---|---|
| \(I\) | 单帧 RGB 图像 |
| \(\mathcal B=\{b_i\}_{i=1}^{N}\) | 同帧的 N 个查询头框，归一化坐标 |
| \((c_i^x,c_i^y,w_i^b,h_i^b)\) | 头框中心、宽与高；\(h_i^b\) 为框高，与外观向量 \(h_i\) 区分 |
| \(P=H_pW_p\) | 空间 patch 总数；512×512 输入下为 32×32=1024 |
| \(T^{(r)}\) | 路由层 r 的原始空间激活；用于未选位置回填 |
| \(F^{(r)}=\mathrm{LN}(T^{(r)})\) | 归一化后的中层场景网格，作为 Router 的输入；图 v07 的 F5 对应 r=5 |
| \(h_i\)、\(G_i\) | 从中层网格池化的头部外观向量、相对几何场 |
| \(H_i(p)\)、\(H_{\mathcal B}(p)\)、\(E(p)\) | 人物头部二值网格、头部区域并集、固定全局探索位置指示 |
| \(\phi_s,\phi_h,\phi_g,\psi\) | 场景、头部＋坐标、几何三路投影及共享打分网络；投影隐维 d=256 |
| \(z_i(p)\)、\(\tau\) | 人物位置分数及空间 softmax 温度 |
| \(s_i(p)\) | 人物 i 的空间 support，逐人 softmax 后的值 |
| \(u(p)=\max_i s_i(p)\) | 每图的 max-union 分数 |
| \(q(p)=u(p)+\lambda_hH_{\mathcal B}(p)+\lambda_eE(p)\) | 加入预算内优先项后的排序分数；当前 λh=3、λe=2 |
| \(\rho\)、\(K\) | 后段空间保留率、实际空间预算；K50 对应 ρ=0.5、K=512 |
| \(\mathcal S\) | 加入预算内优先项后，一次 Top-K 得到的位置索引集合 |
| \(m_{\mathcal S}(p)=\mathbf 1[p\in\mathcal S]\) | 索引集合的网格 mask；对应图 v07 的 Shared mask S |
| \(D^{(\ell)}(p)\) | 选中位置 p 在深层 ℓ 的原始激活；对应图 v07 的 deepℓ(p) |
| \(T^{(\ell)}\)、\(F^{(\ell)}=\mathrm{LN}(T^{(\ell)})\) | 回填恢复的原始完整网格及随后归一化的输出；对应图 v07 的 Tℓ、Fℓ |
| \(\mathcal J\)、\(F_i^{(\ell)}\)、\(X_i\) | 对应模型的四层取样集合、按人物复制的各层网格、拼接并投影至 256 通道的逐人特征 |
| \(\widehat M_i\)、\(\widehat p_i\) | 人物 i 的输出热图、画内概率 |
| \(\overline M_i\)、\(\Omega_i\)、\(\mathcal V\) | 下采样至路由网格的 GT 热图、以峰值 5% 阈值确定的目标邻域、batch 中有效画内人物集合 |
| \(\bar u(p)\)、\(a(I)\) | 仅用于训练正则的归一化 max-union 与熵对应的有效支持比例；选择阶段仍使用未再归一化的 u |
| \(\mathcal L_{\rm cov},\mathcal L_{\rm route},\mathcal L_{\rm task}\) | 软目标区域覆盖损失、覆盖＋支持范围正则的路由损失、热图／in-out 任务损失 |

## 实现定位

ViT-B 共 12 blocks，0-based 输出层为 2/5/8/11，在 block 5 后路由；ViT-L 共 24 blocks，输出层为 5/11/17/23，在 block 11 后路由。两种规模在 K50 下均为 512 个空间 patch 加 5 个特殊 token，后段序列总长为 517；K100 总长为 1029。

预算标签 K25／K50／K75／K100 表示空间保留率 25%／50%／75%／100%，不是空间 token 的个数。GF 的支持学习设为 K25，解码适配依次 K100→K75→K50 并保持 K50；测试统一 K50。VAT 全阶段为 K50。质量与效率对照中的 K100 是同一 K50 选中权重的全 token 执行控制。

源码对应 `gazelle/routing/{router,backbone,model,losses}.py`、`gazelle/model.py`、`cscwd_router/code/stag/{conditional,dinov3_engine,dinov3_transfer}.py`。方法章 8 组公式与对应实现的关系登记在 `TABLE_FIGURE_MAP.md`。

## 引言中的概念引入顺序

先由全 token 推理成本引出一般的“空间路由器”，再由不同人物的区域需求引出“人物条件化空间路由”。“直接从共享中层特征提取头部外观”描述本方法的实现，不表述为直接移植或等价替代 Mi 等人的方向／FOV 模块。

## 主表输入标记

I 为 RGB，D 为深度，P 为姿态，E 为眼部线索，T 为文本；均给定人物头框。D／P／E／T 按文献原表与方法描述记录，不将头框派生的相对几何写成额外模态。传统方法的数值和输入标记采用 GazeLLE Table 3 汇总口径，近期方法采用各自论文主表。

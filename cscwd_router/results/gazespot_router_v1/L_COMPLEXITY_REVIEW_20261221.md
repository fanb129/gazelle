# ViT-L A/B/C 计算量审核（2026-12-21）

GF/VAT 六个单元的 CPU 算子统计已由用户 nohup 执行完成，四份小 JSON 已 SSH 直连 Git 回传并审核。K50 相对原完整 GazeSpot-L dense 的 GF/VAT MACs 分别减少 26.1337%/26.1333%；真实时间收益仍待 GPU B1/B8 测量。

## 来源与统计口径

执行 L 工作树 `/home/fb/src/paper/gazelleV1_gazespot_vitl`，固定 commit `856076701ead8a744614418229f770dea80525fb`，run_id=`20261219_vitl_v1`。GF 仍用本次第 3 轮、VAT 仍用第 1 轮选中模型，request 与已审 A/B/C 精度逐项相同。A 无 Router、使用历史完整 GazeSpot-L 权重；B/C 使用同一新 checkpoint、仅 K100/K50 不同，完整 GGSF/HCSG、SASA、投影和 decoder 保留。

输入为 CPU/FP32、1 图 1 人、512² 的固定形状生成输入；1 MAC=2 FLOPs，统计已登记矩阵乘和卷积，并补齐 CPU fused SDPA 的 QK/AV 矩阵乘。不是所有标量操作的完整 FLOPs，也不是 GPU 耗时或真实数据精度实验。

## 结果

| 数据集 | 对照 | GMACs/图 | GFLOPs/图 | 总参数 |
|---|---|---:|---:|---:|
| GF | A dense | 368.967500288 | 737.935000576 | 306,964,482 |
| GF | B K100 | 369.305142784 | 738.610285568 | 307,558,659 |
| GF | C K50 | 272.542549504 | 545.085099008 | 307,558,659 |
| VAT | A dense | 368.973039744 | 737.946079488 | 306,997,763 |
| VAT | B K100 | 369.310682240 | 738.621364480 | 307,591,940 |
| VAT | C K50 | 272.548088960 | 545.096177920 | 307,591,940 |

C 比 A 的 MACs 减少 GF 26.1337247%、VAT 26.1333324%；C 比同权重 B 减少 GF 26.2012580%、VAT 26.2008650%。Router 增加 594,177 参数及 0.337642496 GMACs。K50 不减少参数量，不能解释为整网计算减半。

实际 token 图为 A/B 24 层均 1029；C 前 12 层 1029、后 12 层 517，其中分别有 1024/512 个空间 patch 和 5 个特殊 token。四层输出为 zero-based 5/11/17/23，热图保持 1×64×64。

## 审核

- 两数据集的 request 与已审精度一致；source summary、预检、选中/历史任务权重、骨干文件 SHA 重新核对。34 份源码与执行 commit 一致，原生 DINOv3 源码树也一致；服务器 HEAD/已跟踪源码保持不变。
- 六个算子 FLOPs 求和、MAC/FLOP 换算、缩减比例、参数量及 token 图全部通过。参数逐项匹配此前六模型严格加载审核。
- 用 ViT-L 维度 1024、24 层、MLP 比 4 及完整任务模块的独立整数公式核算六个绝对 MACs，全部与算子统计相同。完整骨干、空间门、SASA、投影、3 层 dim256 decoder、热图及 VAT in/out 头均计入。
- B→C 的后 12 层线性层节省 77,309,411,328 MACs，QK/AV 节省 19,453,181,952 MACs，合计 96,762,593,280。公式为 `12 × [(1029−517) × 12 × 1024² + 2 × (1029²−517²) × 1024]`，两个数据集都精确匹配实测差值；fused attention 原始 FLOPs 也精确匹配。
- 四份回传文件的 bytes/SHA 一致。独立审核仅做文件读取、SHA 和整数计算，没有新增模型前向或 GPU 实验。日志 `/tmp/gazespot_router_vitl_complexity_20261219_v1.log` 无异常，已无该统计进程；两份完整原子 JSON 齐全。

算子计数不能完整表示 Top-K、gather/scatter、RoPE、回填、归一化、激活和逐元素空间门等耗时；这些仍须包含在完整 forward 计时中。当前是单人图的工程计算量，不作多人效率结论。

## 与精度合看及下一步

相对 A，K50 在减少约 26.13% MACs 的同时，GF Avg L2+0.36%/Min L2−0.72%，VAT L2−3.04%但 in/out AP−2.04 个百分点。A/C 任务适配经历不同，精度差不全归因剪枝；B 是稀疏适配权重的 K100 控制。详见 [L 精度审核](L_ACCURACY_REVIEW_20261221.md)。

GPU3 预检查为空闲 RTX3090，UUID `GPU-87edac17-70b3-879d-62d4-826791c67e44`；其他 GPU 有作业，主机共享条件保留。GF/VAT 各 8 张真实 train RGB/GT 单人查询的 SHA/PIL verify 通过，B1 是 B8 首项，八份新计时 JSON 与新日志均不存在。下一步只交接用户手动 nohup 的 L GF/VAT×B1/B8×正反序 FP16 完整 forward 计时，50 warmup、200 latency、500 throughput、5 repeats；预处理/H2D 在计时外。助手未启动计时，不由 MACs 推算加速，不沿用 B/旧 CSCWD 结果。最终主模型选择待真实效率。

## 回传与证据

服务器私有结果提交 `2f4025b251f3451878f015871b310e47527cd54b`，本机导入 `e7b327597a38089dfd7d307ee3af3642783a9804`。没有 GitHub push，没有下载大权重或预测 gzip。

- [GF 计算量](gazefollow/vitl/seed0/20261219_vitl_v1/evaluation/complexity.json)、[GF 独立审核](gazefollow/vitl/seed0/20261219_vitl_v1/evaluation/server_complexity_review.json)。
- [VAT 计算量](vat/vitl/seed0/20261219_vitl_v1/evaluation/complexity.json)、[VAT 独立审核](vat/vitl/seed0/20261219_vitl_v1/evaluation/server_complexity_review.json)。
- [Git 回执](L_complexity_git_sync_receipt_20261221.json)、[计时来源/输入与 GPU 快照](L_timing_readiness_20261221.json)、[当前单步命令](VITL_HANDOFF_20261219.md)。

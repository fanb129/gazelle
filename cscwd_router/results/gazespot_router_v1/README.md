# 完整 GazeSpot + Router v1：学位论文扩展实验

最新执行更新（2026-12-25）：旧GPU2监控已清理，用户手动的GPU3 ViT-B GF B1正反序均完成并Git回传审核。新C/A延迟名义1.0143×、C/B1.0004×，正序dense/K100 repeat跨度仍29%/30%，不能确认稳定明显B1加速；吞吐正反序也不一致。原GPU2结果保留，GPU3作为独立补充，当前无新任务/监控排队。见[GPU3补测审核](B_GPU3_GF_B1_REVIEW_20261225.md)。

执行更新（2026-12-24）：按用户要求准备原GPU2的B GF B1自动等待复核，独立计算监控器已部署并通过本机/服务器各16项CPU检查；用户允许忽略Xorg基线。当前GPU2仍有其他计算任务，独占模式支持与后台队列尚待用户本地sudo启动，助手未启动实验。新旧结果分目录保留，冻结B/L源码不变，见[监控器与当前一步命令](gpu_watch_v1/20261224_v1/README.md)。

本目录独立于 CSCWD 正式方法（`none/raw_concat + Router`）。MM 与 ICASSP 是同一项完整 GazeSpot 工作。本实验显式使用 `spatial_prior="ggsf"`、`fusion="sasa"`；现有 GGSF 即论文后称 HCSG 的空间门，没有新增同义模块。保留四层网格、SASA、投影、Transformer decoder。首轮做 DINOv3 ViT-B/16、seed0、GF→VAT；2026-12-19按用户要求进入ViT-L/16第二轮，仍只做seed0、GF→VAT，不写正文，不新增dense训练或模块消融。

ViT-B状态（2026-12-25）：训练、A/B/C精度、CPU算量、原GPU2八单元计时及独立GPU3 GF B1补测均完成审核。C相对dense约25.54% MACs减少，GF Avg/Min L2+1.20%/+2.84%、VAT L2+1.35%/AP−1.54pp；原B8 C/A加速GF1.1255×/VAT1.1333×，allocated峰值略增。B1原GF漂移、VAT近持平，GPU3 GF补测也有慢段且C/A1.0143×、C/B1.0004×，没有稳定明显单帧收益证据。不同卡不拼表，原GPU2同卡复现未做、自动队列已按用户要求取消；当前不追加实验。见[原时间审核](TIMING_REVIEW_20261220.md)、[GPU3补测](B_GPU3_GF_B1_REVIEW_20261225.md)、[精度](ACCURACY_REVIEW_20261219.md)和[算量](COMPLEXITY_REVIEW_20261219.md)。

ViT-L第二轮（2026-12-21）：冻结代码`8560767`，训练、完整A/B/C精度、CPU算量、八单元计时及同卡GF B1独立复核均已完成、Git回传审核。相对A，C的GF Avg/Min L2+0.36%/−0.72%，VAT L2−3.04%但AP−2.04pp，MACs减少约26.13%；B8加速GF1.2478×/VAT1.2565×、allocated峰值约+1.87%。GF B1复核C/A1.1088×，dense正反序跨度0.54%，原26.27%漂移未复现；C/B0.9948×近持平。原名义1.2262×保留并标注漂移，新旧分开分析。当前支持L为第4章研究主模型、B为较小骨干参照，保留AP/显存/单帧剪枝收益限制。见[最终B/L实验汇总](FINAL_REVIEW_20261221.md)、[机器汇总](FINAL_RESULTS_20261221.json)、[L GF B1复核](L_GF_B1_RECHECK_REVIEW_20261221.md)与[L原效率](L_TIMING_REVIEW_20261221.md)。

当前状态：本轮必需A/B/C矩阵与L GF B1复核已审核，后续证据汇总已完成，无需再启动新训练或GPU实验。B原GPU2的B1复核仍可待原卡空闲后补做，不跨卡拼入旧表；当前B1负/不确定结果照实保留。

## 配方与历史来源

| 项目 | 旧 seed0 真实记录 | 本实验首轮 |
|---|---|---|
| GF 来源 | `results/testselected_k050_seed0/gazefollow/vitb/manifest.json`，raw-concat dense 初始化 | 完整 GazeSpot-GF `train_gazefollow_sasa_ggsf/2026-02-26_15-51-06/epoch_14.pt`，服务器预检后才接受 |
| GF support | 3 epochs，只训 Router；K25；LR 1e-3；每步 16 人 | 沿用；任务模块及 BN buffers 固定 |
| GF 任务适配 | 5 epochs，K100→K75→K50→K50→K50；LR 1e-4 | 沿用；骨干和 Router 固定，更新 GGSF/SASA/投影/decoder |
| VAT 来源 | `results/vat_from_gfb_router_k050_joint_seed0/manifest.json`，旧 GF Router 迁移 | 只继承本次 GF 选中 checkpoint 的完整共享参数，随机新增 in/out 5 tensors；不使用历史 VAT 初始化 |
| VAT 适配 | 8 epochs K50；首轮 Router 固定，后 7 轮联合更新；Router LR 1e-4 | 8 epochs K50；Router 全程固定、无联合更新，无 support 重训 |
| VAT LR | decoder 1e-5、in/out 1e-3 | 沿用 |
| 优化 | AdamW，weight_decay=0；各阶段 CosineAnnealingLR；clip_norm=1 | 沿用；GF 全局裁剪，VAT 按 decoder/inout 参数组裁剪 |
| batch | train/eval 16；任务适配 accumulation=2，等效 32 人 | 沿用；support accumulation=1 |
| Router | hidden=256，temperature=1，escape=8；coverage loss 默认各项，budget_weight=.05 | 沿用；任务适配只用原热图 BCE / VAT in/out BCE，Router 固定 |
| 数据 | GF train 113458、test 4782；VAT rate6 train 22641、test 5461 | 预检核对真实计数与标注 SHA，不匹配即停止 |
| 采样与选模 | GF 完整 test 按 Min L2；VAT rate6 test 按 L2；同值按 AUC 高、再最早 epoch | 沿用 `test_selected`；support 不参与最终选模；全部指标使用同一个选中 checkpoint |
| 最终 test | GF rate1；VAT rate1、31978 查询为历史记录 | 两数据集独立 rate1 复评，实际计数以新输出为准 |

实际差异：增加 GGSF/SASA 的继承与适配；GF 改为完整 GazeSpot 初始化；VAT 全程固定 Router，并省去无作用的 Router loss 前向；采用独立格式与 provenance，不改变旧记录。GF support 的 K25 与任务阶段 K100→K75→K50 是两种不同预算设置。

预检将登记历史权重的文件存在性、SHA、任务 keys/shape/dtype、实际构建配置、骨干 SHA/源码树、冻结状态与数据来源。旧任务权重若没有模型元数据或骨干 tensors，只能证明任务结构精确兼容；报告会明确历史配置/骨干来源未编码，不能把当前外部骨干 SHA 宣称为已从旧权重中恢复。

## 对照和口径

| 对照 | 权重 | Router | 空间 patch |
|---|---|---|---|
| A | 经预检的历史完整 GazeSpot GF/VAT | 无 | 1024 |
| B | 本次每个数据集唯一选中 checkpoint | 有 | 1024 |
| C | 与 B 完全相同 checkpoint | 有 | 512 |

B/C 只改变预算；A/C 的任务适配经历不同。旧 CSCWD 仅作历史参照，本轮不加入直接效率比较。精度 FP32；效率默认 FP16、相同输入 512²、每图 1 个真实 GT 头框，同卡 B1/B8 分别测量；50 warmup、每次 200 latency iterations、500 throughput iterations、5 repeats，正反序各一个新进程。完整 forward 包含 Router、Top-K、gather/scatter、回填、GGSF、SASA 和 decoder，预处理/H2D 在计时外。保存全部原始 latency samples 和 throughput 持续时间。GPU 必须独占，报告 UUID 和测前/测后状态。B1 不预设加速。

计算量使用实际前向的算子计数并补齐 CPU fused SDPA：1 MAC=2 FLOPs。统计矩阵乘、卷积等已登记算子，不声称覆盖所有逐元素操作。K50 仅后半段 blocks 的空间 patch 减半（B后六层、L后十二层），保留 5 个特殊 token，前半段与完整任务模块仍运行，不能解释成整网减半。

预测 gzip/PT 保留服务器；小 JSON/MD 由 Git 回传。逐查询保存 path/head_index、预测坐标（argmax/grid size）、GT、in/out、AUC/L2、实际 patch 数、GT 点命中/总数与归一化热图熵，不存全量热图。CPU audit 对照实际完整 test 身份/GT、从坐标重算 L2、从分数重算 AP、重聚合逐查询 AUC、覆盖率和 token 数，并核对单 checkpoint 选模、B/C 工件、源码、计算量和四组计时。没有热图时不能独立重算逐查询 AUC，报告明确这一限制。

按用户 2026-12-17 的执行约定，常规状态与日志由助手直接通过 SSH 只读检查，仅实验启动交给用户手动执行；每次只提供当前一步的 nohup 后台命令，核对结果后再继续。当前状态见 [RUN_SERVER.md](RUN_SERVER.md)。结果写 `{dataset}/vitb/seed0/{run_id}/`，大工件写 `experiments/cscwd_router/gazespot_router_v1/{dataset}/vitb/seed0/{run_id}/`。固定源码执行；配置或来源不一致必须新建 run_id，不覆盖旧结果。

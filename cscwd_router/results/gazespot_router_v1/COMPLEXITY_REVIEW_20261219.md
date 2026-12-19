# 完整 GazeSpot + Router v1：计算量审核

2026-12-19；DINOv3 ViT-B/16、seed0、run_id=`20261217_v1`。用户手动以nohup启动的CPU计算量统计已结束，GF/VAT各A/B/C六个单元完成。两份原始JSON与两份独立审核JSON已通过服务器私有ref、SSH直连Git回本机；服务器结果提交`6eae518835e70be18f59841dc63bee3726cd5feb`，本机导入`3d9353e`。执行源码仍为`247c7d9`，没有修改模型代码或下载大工件。

## 计算量与参数

统一1图1人、512×512、CPU/FP32，使用与精度复评完全相同的权重来源、选中checkpoint及配置。A是无Router的历史完整GazeSpot；B/C是本次同一选中权重，只切换K100/K50。

| 数据集 | 单元 | GMACs/图 | GFLOPs/图 | 总参数 | Router参数 |
|---|---|---:|---:|---:|---:|
| GF | A dense | 112.620177920 | 225.240355840 | 89,185,026 | 0 |
| GF | B K100 | 112.890646016 | 225.781292032 | 89,648,131 | 463,105 |
| GF | C K50 | 83.852430848 | 167.704861696 | 89,648,131 | 463,105 |
| VAT | A dense | 112.625717376 | 225.251434752 | 89,218,307 | 0 |
| VAT | B K100 | 112.896185472 | 225.792370944 | 89,681,412 | 463,105 |
| VAT | C K50 | 83.857970304 | 167.715940608 | 89,681,412 | 463,105 |

C相对A：GF减少25.5440% MACs，VAT减少25.5428%；C相对同路径B分别减少25.7224%、25.7212%。Router增加0.270468096 GMACs及463,105参数。K50没有降低参数量，也没有使整网计算减半。

前六个骨干blocks始终处理1029 tokens（1024空间patch＋5特殊tokens）；K50后六个blocks处理517 tokens（512＋5）。A/B全部12层均为1029。四层输出仍为2/5/8/11，decoder热图保持1×64×64，完整GGSF/HCSG、SASA、投影和decoder均保留。

## 独立计数审核

- 六个单元的算子FLOPs求和、1 MAC=2 FLOPs、缩减比例、参数量与token图均通过。
- 根据实际ViT-B维度768、MLP比4，及任务decoder维度256、3层、MLP比4，独立以整数公式计算骨干、GGSF、SASA、投影、decoder、热图及VAT in/out头；六个绝对MAC数全部与算子统计相同。
- 后六层B→C的线性层节省21,743,271,936 MACs，attention的QK/AV节省7,294,943,232 MACs，合计29,038,215,168；两数据集都与原始报告差值完全一致。公式为`6 × [(1029−517) × 12 × 768² + 2 × (1029²−517²) × 768]`。
- CPU fused SDPA已按QK和AV补计；原始attention FLOPs也与独立公式完全一致，没有遗漏这部分矩阵乘法。
- request与已审精度复评逐项一致；摘要、预检、选中权重、历史dense权重、骨干文件SHA重新核对。34份执行源码与commit、本机源码及原生DINOv3镜像SHA均一致；参数量与此前严格加载的模型核查一致。审核只读取文件、计算SHA与整数公式，没有启动新forward或GPU任务。
- 四份回传文件SHA逐份一致，工件路径和SHA保存在原始request及[Git回执](complexity_git_sync_receipt_20261219.json)，PT/NPY/预测gzip留服务器。

计数口径是已登记的矩阵乘法与卷积运算，不覆盖所有标量运算。Top-K、gather/scatter、RoPE、回填、逐元素门控、归一化及激活等开销不能靠MACs完整表示；它们包含在后续完整forward计时中。这里的固定形状、单人、随机输入CPU计算量结果不构成真实数据精度、多人效率或GPU加速证据。

## 与精度结果合看

相对原dense，K50以约25.54%的整网MACs减少，带来GF Avg L2 +1.20%、Min L2 +2.84%，VAT L2 +1.35%、in/out AP −1.54个百分点。定位误差增幅有限，AP下降仍需如实报告。B/C同权重的K50精度优于K100，说明当前任务模块对稀疏特征的适配影响预算表现；不能把B称作原始dense。A/C任务适配经历不同，精度差不能全部归因于剪枝。完整精度表见[精度审核](ACCURACY_REVIEW_20261219.md)。

## 下一步：独占GPU下B1/B8真实计时

2026-12-19 17:52（北京时间）SSH检查时四张3090均有其他计算进程，3卡也被占用；没有已有timing报告或本次计时日志。既定计时入口会拒绝同卡其他计算进程，当前不适合执行正式效率比较。没有终止其他人的任务或启动新GPU实验。[可用性快照](timing_readiness_20261219.json)保存了检查证据。

待确认有可独占3090后，再只交接一条用户手动nohup计时命令，完成GF/VAT、B1/B8及正反序。沿用FP16、warmup50、latency200、throughput500、repeats5，同输入、每图1人，计时包含完整forward，预处理/H2D在外；保存原始时间样本、吞吐持续时间、峰值显存和GPU UUID。不能由25.54% MACs减少推出对应速度提升，也尚不能决定是否作为学位论文第4章主模型。

## 原始报告

- [GF计算量](gazefollow/vitb/seed0/20261217_v1/evaluation/complexity.json)、[GF独立审核](gazefollow/vitb/seed0/20261217_v1/evaluation/server_complexity_review.json)
- [VAT计算量](vat/vitb/seed0/20261217_v1/evaluation/complexity.json)、[VAT独立审核](vat/vitb/seed0/20261217_v1/evaluation/server_complexity_review.json)

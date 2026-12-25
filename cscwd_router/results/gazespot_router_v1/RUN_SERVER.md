# 服务器逐步执行记录

执行约定更新于 2026-12-17：常规服务器状态、文件和日志由助手直接通过 SSH 只读检查。需要运行实验时，每次只交接当前一步的完整 nohup 后台命令；用户启动，助手读取日志并核对后再继续。助手不自动启动训练、评测或 GPU forward，不自动 push。

研究配方、A/B/C 定义、目录和计时边界继续以 [README.md](README.md) 为准。原 CSCWD 命令和历史结果保留。

## 同步前状态：SSH 只读核查快照

- 服务器仓库 `/home/fb/src/paper/gazelleV1`，分支 `codex/coverage-aware-router`，当前 commit `4162da7`，尚无本次 GazeSpot Router 入口及离线原生源码清单。
- 工作区有未跟踪的旧实验结果、图件、依赖和日志，未处理或覆盖。没有本轮 `experiments/cscwd_router/gazespot_router_v1/` 工件目录。
- 两份指定的完整 GazeSpot 历史权重均存在。GF/VAT 分别含 53/58 个任务 tensors，GGSF 9 项、SASA 4 项，VAT 另有 5 个 in/out tensors；均无 Router、骨干 tensors 或 model_config。
- 当前外部 DINOv3-B 骨干 SHA 与已登记 seed0 来源一致，GF/VAT 四份 train/test 标注 SHA 也一致。
- 查询时四张 RTX 3090 均有计算进程；没有终止或改动这些进程。

完整文件路径、SHA、任务 schema、环境和 GPU 快照见 [server_status_20261217.json](server_status_20261217.json)。任务 keys/shape/dtype 的本机比对也记入该报告；未下载权重或执行模型前向。这份只读状态核查不替代后续完整模型加载及原生 forward 预检。旧任务权重没有历史模型/骨干元数据，不能据此认证历史冻结状态。

## 当前状态：实验代码已通过 Git 同步

服务器已从 `4162da7` 快进到远端已有的 `0bbc67a`。25 份实验及依赖源码/清单 SHA 与本机一致，shell 语法检查通过，tracked 工作区干净。147 个与入站内容一致的旧结果/图件先备份到同级目录，再在更新后逐项核对两份内容一致；其他未跟踪工件保留。备份位置和回执见 [server_sync_20261217.json](server_sync_20261217.json)。

包含服务器核查元数据的后续本机文档提交未上传：自动审批拒绝了该 push。实验代码本身已在远端，因此同步使用现有远端版本完成。没有启动模型前向、训练或评测。下一步交接一项完整历史权重的 CPU 预检，不一次展开后续实验。

## 当前状态：CPU 与 GPU3 前向预检均通过

CPU 预检报告 SHA256：`7e28464034e1594d43636411b41c63908f2fec22f5036595a90402727f61c9d9`。完整 GF/VAT 任务权重严格加载、骨干冻结、标注 SHA、样本数及首项 RGB 读取均通过。

用户在 GPU3 启动原生前向预检后，日志 `PREFLIGHT COMPLETE`，报告 SHA256：`12405477ea77015a44db66667080039e4c1b65cf7c1c1eab243b4e35b2bd27ce`。GF/VAT 的 K100 与 dense 对应输出最大绝对误差均为0；GGSF/SASA确实前向。K50实际前六层1029 tokens、后六层517 tokens，输出64×64热图。CPU/GPU的数据、骨干、任务权重及源码一致，源码和原生DINOv3树SHA核对通过。执行代码 `247c7d9b98789b1cba4feb7a72ce25433dd41f3a`。这只证明工程前向正确，尚无新训练精度/效率结果。

- 原生前向报告：`/home/fb/src/paper/gazelleV1/cscwd_router/results/gazespot_router_v1/preflight/20261217_v1/preflight.json`
- 日志：`/tmp/gazespot_router_gpu3_preflight_20261217_v1.log`
- 本机核查：[gpu_preflight_review_20261217.json](gpu_preflight_review_20261217.json)

## 当前状态：GF完成、审核通过，小报告已回本机

GF完成support3＋任务适配5轮，按K50完整test Min L2选任务第4轮；AUC/Avg L2/Min L2=`0.956257087/0.103449469/0.044907124`。4782查询身份/GT、L2重算与指标聚合、20项工件SHA、选中状态及阶段参数更新均通过，最大聚合差2.22e-16。原始小报告与审核结果通过直连服务器的Git回传，不经GitHub，不传PT/NPY/预测gzip。详见 [GF审核报告](gazefollow/vitb/seed0/20261217_v1/REVIEW.md)。

## 当前状态：VAT 已完成，结果回传及审核通过

以下命令已执行完成，原主进程 `1416070` 已退出；保留运行记录，勿重复执行。

```bash
nohup env CUDA_VISIBLE_DEVICES=3 \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1/cscwd_router/code/scripts/run_gazespot_router.sh \
  vat 20261217_v1 \
  > /tmp/gazespot_router_vat_gpu3_20261217_v1.log 2>&1 < /dev/null &
```

初始化只使用本轮GF summary指向的选中checkpoint，完整继承Router、GGSF/SASA、投影和热图decoder，新增5个in/out tensors。CPU结构迁移已经审核；当前配置固定骨干/Router、固定K50、8轮、任务LR1e-5、in/out LR1e-3、seed0、batch16/accumulation2，不启用旧配方后7轮Router联合更新，不加载历史完整GazeSpot-VAT任务权重初始化。

每轮使用rate6 test按L2选同一个checkpoint，完成后rate1完整test导出全部VAT指标及逐查询输出。权重留 `experiments/cscwd_router/gazespot_router_v1/vat/vitb/seed0/20261217_v1/`，小报告写同构 `cscwd_router/results/gazespot_router_v1/` 路径。交接前已确认VAT工件目录、报告目录和日志均不存在。完成审核通过：8轮Router逐位不变，任务模块与in/out模块每轮正常更新；按rate6 test L2选第2轮，该checkpoint的rate1完整test AUC/L2/AP=`0.939373860/0.100359675/0.871406018`，31978条查询。工件SHA、单checkpoint选模、身份/GT、L2坐标重算与AP重算均通过；5份小报告已通过SSH直连Git回本机，权重和预测gzip留服务器。完整核查见 [VAT REVIEW.md](vat/vitb/seed0/20261217_v1/REVIEW.md)。

## 当前状态：六组A/B/C精度复评完成并审核

GF/VAT六单元完整test均已结束，10份小JSON经SSH直连Git回本机、SHA一致。A无Router且准确加载历史完整GazeSpot；B/C任务权重完全相同，三者骨干权重也一致，C逐查询复现训练结束时的输出。身份/GT、L2/AP重算及逐查询AUC聚合均通过，最大聚合差4.22e-15。

C相对A：GF Avg L2增加1.20%、Min L2增加2.84%；VAT L2增加1.35%、AP下降1.54个百分点。全部原样保留，不改checkpoint或拼接最佳列。B是保留Router的同权重K100控制，A/C的适配经历不同。详见 [ACCURACY_REVIEW_20261219.md](ACCURACY_REVIEW_20261219.md)。

## 已完成：CPU MACs/FLOPs及参数统计

```bash
nohup env CUDA_VISIBLE_DEVICES="" \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended \
  GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1/cscwd_router/code/scripts/run_gazespot_router.sh \
  complexity 20261217_v1 \
  > /tmp/gazespot_router_complexity_20261217_v1.log 2>&1 < /dev/null &
```

只构建六个A/B/C实际图并在CPU统计，1图1人、512×512、FP32，保留完整任务模块，使用已补齐CPU fused SDPA的算子计数，记录MACs/FLOPs、参数、算子明细与实际token图；1 MAC=2 FLOPs，未声称覆盖所有逐元素操作。用户手动nohup启动，助手SSH核对两份输出及计算口径，不运行GPU计时。本次交接前已确认GF/VAT的evaluation/complexity.json以及日志均不存在。

输出为每数据集 `cscwd_router/results/gazespot_router_v1/{dataset}/vitb/seed0/20261217_v1/evaluation/complexity.json`。该命令已经执行完成，不要重复启动。六个单元的参数、token图、算子求和与绝对MACs独立公式审核均通过，四份小JSON已通过SSH直连Git回本机（服务器6eae518，本机3d9353e）。K50相对原dense的GF/VAT MACs分别减少25.5440%/25.5428%，完整结果见[计算量审核](COMPLEXITY_REVIEW_20261219.md)。不能用token减半代替整网计算测量，也不把CPU统计耗时当作GPU速度。

## 已完成：2卡B1/B8正反序计时

2026-12-19 17:52（北京时间）SSH检查时，0—3卡均有其他计算任务；3卡PID2759150正在使用GPU。GPU3计时日志和两个数据集的timing JSON均不存在。沿用独占要求，现有入口遇到其他计算进程会停止；没有终止其他任务或启动计时。快照见[timing_readiness_20261219.json](timing_readiness_20261219.json)。

后续更新（2026-12-20）：用户已启动2卡B timing，队列3578802、16:06核查时GF B1反序子进程3579517。源码247c7d9、实际CUDA2/OMP4、FP16/50/200/500/5和GPU UUID核对通过；2卡只有该计时进程。GF B1正序已完成，3模型各1000个latency样本、throughput时长、token图/权重/输入request复核通过。完整8单元尚未齐全，不下最终速度结论。L VAT在3卡正常首轮test，主机共享条件已登记。状态与原命令见[TIMING_HANDOFF_20261220.md](TIMING_HANDOFF_20261220.md)，不要重复启动。

后续完成更新：8单元已全部结束并回传，B8 C/A加速GF1.1255×/VAT1.1333×，峰值allocated显存略高；B1 GF正反序漂移大、VAT近持平，暂不确认B1加速。来源、24000个latency样本、throughput时长和既定协议均审核通过，结果见[TIMING_REVIEW_20261220.md](TIMING_REVIEW_20261220.md)。原始数值全保留，复核不覆盖旧输出；GPU2当前有其他任务，等待其空闲再考虑同卡B1复核。

## 后续交接约定

最新完成更新（2026-12-25）：GPU3 ViT-B GF B1正反序15:31完成，三份JSON回传审核，新增6000与原6000样本及吞吐聚合/来源/token图通过。新延迟C/A1.0143×、C/B1.0004×，正序dense/K100 repeat跨度29%/30%；吞吐名义+12.47%但两序+25.46%/+0.83%，不能确认稳定B1加速。原GPU2表未替换，这是独立GPU3补充，不是同卡复现。旧root监控已清理、单次任务已结束，当前没有排队/监控；见[补测审核](B_GPU3_GF_B1_REVIEW_20261225.md)。

最新交接（2026-12-25）：用户要求取消GPU2自动队列，检查确认实验从未启动，已封存旧plan并设置无测量数据的输出取消栅栏；root进程仍需用户sudo终止，不能由普通SSH直接结束。GPU3空闲，一次性[手动入口及命令](gpu_watch_v1/manual_gpu3_20261225_v1/README.md)已外部部署/只读预检。该命令先正常停止旧监控、移除安装程序并清空取消栅栏，成功后才以fb跑GPU3 B GF B1正反序，使用独立新目录，不等待卡或重建监控。实际root清理与GPU实验当前均未执行；保留源码/历史日志供追溯。

当前运行更新（2026-12-24）：用户已sudo启动GPU2一次性监控，root PID2781271，源码/计划核对通过、phase=waiting；GPU2仍Default，原PID1877741未结束，暂未改模式或启动B GF B1复核。两个单元完成后恢复原模式、退出监控，不自动重跑；见[启动核查](gpu_watch_v1/20261224_v1/startup_review.json)。不要重复执行下面的已启动命令。

当前交接更新（2026-12-24）：原GPU2 B GF B1自动监控器已实现，服务器外部目录/home/fb/src/paper/gazelle_gpu_watch/20261224_v1只读预检通过、本机/服务器各16项CPU检查通过、44引用SHA匹配。用户在自己的终端执行[单条sudo安装＋nohup启动命令](gpu_watch_v1/20261224_v1/README.md)，密码不交给助手。GPU2空闲后验证计算独占，以fb身份执行正反序，独立输出；Xorg图形基线仅记录。当前还未安装root文件/改模式/启动队列，实际硬件支持仍待sudo确认；不支持则停止，不回退到假锁。B/L源码保持原247c7d9/8560767。

当前完成更新（2026-12-21）：同GPU3的L GF B1正反序20:11完成，三份小JSON已Git回传审核。新增6000及原6000样本、同源同卡/输入/协议、token图和旧报告SHA通过；dense两序跨度由26.27%降至0.54%，C/A1.1088×（两序1.1111×/1.1066×），C/B0.9948×近持平。原名义1.2262×不替换，新旧并列。见[复核审核](L_GF_B1_RECHECK_REVIEW_20261221.md)。

B/L必需训练/精度/计算/时间矩阵及L GF B1复核均已完成并审核，[最终实验汇总](FINAL_REVIEW_20261221.md)和[机器证据](FINAL_RESULTS_20261221.json)已写入。L约26.13% MACs减少、B8约1.25×系统加速，定位基本保留但VAT AP−2.04pp、allocated峰值略增；作为第4章研究主模型的建议保持。当前不新增GPU任务；B的原GPU2仍有其他作业，其B1同卡复核为待空闲可补项，不跨卡拼表或追加搜索。

- 常规只读检查由助手通过 SSH 完成；实验启动仍由用户手动执行。
- 每次实验命令均使用 nohup 后台执行，给出完整 Python 路径、适用的 GPU 号、日志和输出路径。
- 完整历史权重预检通过后才进入训练；GF 完成并核对后再交接 VAT，之后逐项交接评测。
- 每次指定独立 run_id 和日志；已有目录按源码、配置和来源核对后才能恢复。
- 小 JSON/MD 通过既有 Git 工作流回传，PT/NPY/预测 gzip 留服务器并登记路径与 SHA。

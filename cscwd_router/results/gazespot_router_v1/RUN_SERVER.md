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

## 当前状态：GF 已在 GPU3 运行，勿重复启动

已按以下命令启动，主进程 `870607`；此处保留执行记录，无需再次执行。

```bash
nohup env CUDA_VISIBLE_DEVICES=3 \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1/cscwd_router/code/scripts/run_gazespot_router.sh \
  gf 20261217_v1 \
  > /tmp/gazespot_router_gf_gpu3_20261217_v1.log 2>&1 < /dev/null &
```

GF从已核实的完整GazeSpot-GF任务权重初始化，先仅训练Router3轮，再固定Router与骨干适配GGSF/SASA/投影/decoder5轮，按K100→K75→K50课程。沿用batch16、任务阶段accumulation2、seed0，最终在K50按完整test Min L2选中一个checkpoint。权重写 `experiments/cscwd_router/gazespot_router_v1/gazefollow/vitb/seed0/20261217_v1/`，小报告写同构的 `cscwd_router/results/gazespot_router_v1/` 路径。交接前已确认两个目录及日志均不存在。

启动核查已完成：support第1/3轮推进至batch100/7092、loss2.402448、K25；53个共享任务tensors与完整GazeSpot-GF初始权重逐值一致，仅新增12个Router tensors。初始化manifest、预检SHA和源码均匹配。核查见 [startup_review.json](gazefollow/vitb/seed0/20261217_v1/startup_review.json)。当前尚无首个epoch checkpoint，阶段tensor变化待实际保存后核对。让此GF进程继续运行；GF完成并核对后再交接VAT，不启动重复任务。

## 后续交接约定

- 常规只读检查由助手通过 SSH 完成；实验启动仍由用户手动执行。
- 每次实验命令均使用 nohup 后台执行，给出完整 Python 路径、适用的 GPU 号、日志和输出路径。
- 完整历史权重预检通过后才进入训练；GF 完成并核对后再交接 VAT，之后逐项交接评测。
- 每次指定独立 run_id 和日志；已有目录按源码、配置和来源核对后才能恢复。
- 小 JSON/MD 通过既有 Git 工作流回传，PT/NPY/预测 gzip 留服务器并登记路径与 SHA。

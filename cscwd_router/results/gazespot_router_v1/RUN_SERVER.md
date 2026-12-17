# 服务器逐步执行记录

执行约定更新于 2026-12-17：常规服务器状态、文件和日志由助手直接通过 SSH 只读检查。需要运行实验时，每次只交接当前一步的完整 nohup 后台命令；用户启动，助手读取日志并核对后再继续。助手不自动启动训练、评测或 GPU forward，不自动 push。

研究配方、A/B/C 定义、目录和计时边界继续以 [README.md](README.md) 为准。原 CSCWD 命令和历史结果保留。

## 当前状态：SSH 只读核查已完成

- 服务器仓库 `/home/fb/src/paper/gazelleV1`，分支 `codex/coverage-aware-router`，当前 commit `4162da7`，尚无本次 GazeSpot Router 入口及离线原生源码清单。
- 工作区有未跟踪的旧实验结果、图件、依赖和日志，未处理或覆盖。没有本轮 `experiments/cscwd_router/gazespot_router_v1/` 工件目录。
- 两份指定的完整 GazeSpot 历史权重均存在。GF/VAT 分别含 53/58 个任务 tensors，GGSF 9 项、SASA 4 项，VAT 另有 5 个 in/out tensors；均无 Router、骨干 tensors 或 model_config。
- 当前外部 DINOv3-B 骨干 SHA 与已登记 seed0 来源一致，GF/VAT 四份 train/test 标注 SHA 也一致。
- 查询时四张 RTX 3090 均有计算进程；没有终止或改动这些进程。

完整文件路径、SHA、任务 schema、环境和 GPU 快照见 [server_status_20261217.json](server_status_20261217.json)。任务 keys/shape/dtype 的本机比对也记入该报告；未下载权重或执行模型前向。这份只读状态核查不替代后续完整模型加载及原生 forward 预检。旧任务权重没有历史模型/骨干元数据，不能据此认证历史冻结状态。

下一步需先解决代码同步，再交接实验预检。当前不要求用户重复执行仓库状态检查，也不预先给训练或整套评测命令。

## 后续交接约定

- 常规只读检查由助手通过 SSH 完成；实验启动仍由用户手动执行。
- 每次实验命令均使用 nohup 后台执行，给出完整 Python 路径、适用的 GPU 号、日志和输出路径。
- 完整历史权重预检通过后才进入训练；GF 完成并核对后再交接 VAT，之后逐项交接评测。
- 每次指定独立 run_id 和日志；已有目录按源码、配置和来源核对后才能恢复。
- 小 JSON/MD 通过既有 Git 工作流回传，PT/NPY/预测 gzip 留服务器并登记路径与 SHA。

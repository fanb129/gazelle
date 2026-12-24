# GPU2 空闲监控与计算独占：ViT-B GF B1复核

2026-12-24。用户确认改为监测原GPU2，并允许保留Xorg图形基线；sudo密码只由用户在自己的终端输入，程序不读取、保存或传递密码。

## 本次队列

- 原物理GPU2：`GPU-685a94d3-6485-ef42-c5a5-63d112b04098`，RTX3090。
- 仅复核ViT-B GF B1，正反序各一个全新进程，每进程A/B/C；仍用原第4轮选中权重，原历史完整GazeSpot为A。
- FP16、512²、每图1人，warmup50、latency200/throughput500、5 repeats，原计时边界不变。外部监控每5秒读取管理信息，这一额外主机负载会在新测量条件中登记。
- 新输出：原B仓库 `cscwd_router/results/gazespot_router_v1/gazefollow/vitb/seed0/20261217_v1/evaluation/timing_gf_b1_recheck_20261224/`，不覆盖原报告。复核与原结果独立分析，不选择更好的一次替换原值。
- [plan.json](plan.json)固定完整argv、两个expected request、44份文件引用SHA和原生DINOv3树SHA。源仓库HEAD必须仍为`247c7d9b98789b1cba4feb7a72ce25433dd41f3a`，已跟踪文件必须干净。

## 空闲与独占的含义

监控不占用CUDA上下文。默认每10秒检查，连续3次没有CUDA计算进程、显存≤64MiB、利用率≤5%才尝试启动；最多等待24小时。Xorg的常驻图形占用只记录为基线，64MiB阈值允许当前约4MiB图形占用。其他正在计算的进程会自然结束，监控不终止它们。

root监控器在空闲后设置并再次读取确认`EXCLUSIVE_PROCESS`，失败或不支持则停止、绝不开跑；实际实验始终降权为`fb`，不以root运行用户仓库代码。驱动独占限制并发CUDA计算上下文，不能阻止Xorg图形访问、NVML管理查询或管理员改变设置。官方接口需要root/admin，且可能返回`NOT_SUPPORTED`，本机CPU检查不能代替该卡实际设置验证。[NVIDIA模式设置](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceCommands.html)，[模式定义](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlDeviceEnums.html)。

两个独立实验进程切换时没有持续占用CUDA上下文，其他任务可能先得到卡；监控会重新等待。若在启动竞争、运行期间发现外来计算PID或模式变化，则本次实验失败，监控只终止自己的进程组，不终止外来任务、不自动重试。这是每个计时进程的计算独占，不是整段队列无间隙的调度资源预留。普通flock只防止本监控器重复排同一卡，不能冒充跨用户GPU锁。

成功、错误及SIGTERM/SIGINT退出均尝试恢复启动前模式；原本已是独占则保持原状。SIGKILL、主机故障或GPU失联无法保证清理，须按root状态记录核查恢复；不要kill -9监控器。新输出存在或来源变化会拒绝启动，部分完成/失败需要人工审核，不盲目覆盖重跑。

## 部署边界

新源码位于`cscwd_router/code/scripts/gazespot_gpu_watch.py`，测试位于`code/stag/test_gazespot_gpu_watch.py`。执行时安装为独立root所有的`/usr/local/bin/gazespot_gpu_watch_v1.py`；发布文件放在`/home/fb/src/paper/gazelle_gpu_watch/20261224_v1/`。不把新脚本加入冻结B/L服务器工作树，因为原源码指纹会扫描gazespot文件名。

root监控器只调用固定系统nvidia-smi，并管理root所有的`/run/gazespot-gpu-watch/`状态/防重复锁。用户Git、SHA预检、输出检查与实验argv都以fb身份执行；不依赖conda环境执行特权管理，不添加sudoers免密规则，不修改设备节点权限或显示服务。

## 用户启动步骤

代码和计划经Git同步、只读服务器预检完成后，用户在自己的SSH终端复制以下一条复合命令。`sudo install`须前台向用户本人询问密码；密码不发给助手，也不能放进nohup输入。认证成功后，真正的监控任务用nohup后台执行；root监控器已获得权限，不依赖几个小时后可能失效的sudo缓存。

```bash
sudo install -o root -g root -m 0755 \
  /home/fb/src/paper/gazelle_gpu_watch/20261224_v1/code/scripts/gazespot_gpu_watch.py \
  /usr/local/bin/gazespot_gpu_watch_v1.py && {
  nohup sudo -n /usr/bin/python3 -I /usr/local/bin/gazespot_gpu_watch_v1.py \
    --watch --run-as fb \
    --plan /home/fb/src/paper/gazelle_gpu_watch/20261224_v1/plan.json \
    > /tmp/gazespot_gpu2_watch_20261224_v1.log 2>&1 < /dev/null &
}
```

运行日志：`/tmp/gazespot_gpu2_watch_20261224_v1.log`。root状态：`/run/gazespot-gpu-watch/20261224_vitb_gf_b1_gpu2_recheck1/state.json`，fb组可读。记录计划/监控源码SHA、管理PID、原模式、独占确认、图形基线、完成单元及产物SHA。`completed=true`只表示两个进程成功和输出基本结构/来源检查通过；原始样本和新旧科学结论仍须回传后审核。

本机及服务器系统Python3.8.10的16项CPU检查全部通过，[local_checks.json](local_checks.json)与[server_checks.json](server_checks.json)登记结果；44份引用SHA、原生DINOv3树、两个新输出均经只读核对。部署使用18,212字节初始Git包及4,328字节补丁包，执行代码发布commit为`ef0ef56f18e5c88f6b40c0d848fb667767b9a795`，见[deployment.json](deployment.json)。原B/L工作树仍为247c7d9/8560767、已跟踪文件干净；不把新监控器放入原源码指纹扫描范围。

预检时GPU2仍是Default模式，其他计算PID1877741占用约3570MiB，Xorg PID2731约4MiB。硬件实际独占支持和自动计时仍待用户sudo启动，助手没有安装root监控器、修改模式或启动后台监控/GPU实验。外部发布目录的README是打包时快照，后续状态以本目录回执为准；源码、测试、计划与检查文件SHA匹配发布物。

## 用户已启动后的状态

2026-12-24用户已完成本地sudo安装并启动监控，管理PID2781271以root运行，安装文件root:root/0755、SHA与发布源码匹配。当前phase=waiting，GPU2仍是Default，原CUDA PID1877741仍在运行，尚未设置独占或启动实验；见[startup_review.json](startup_review.json)。

之后仅执行本计划的GF B1正反序两单元：空闲→确认计算独占→以fb跑实验→恢复实验开始前模式→退出并释放监控器锁。当前原模式为Default，正常情况下最终恢复Default，不会永久限制其他CUDA任务。两单元结束后不继续轮询或重跑，日志/状态文件保留不等于继续锁卡。默认等待上限24小时；普通报错/TERM/INT也执行恢复流程，硬件失联或kill -9等不可捕获退出仍需按日志核查。

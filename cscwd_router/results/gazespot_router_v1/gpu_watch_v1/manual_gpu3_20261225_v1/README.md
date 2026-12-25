# 取消GPU2自动监控后，手动在GPU3单次运行B GF B1

2026-12-25检查确认：GPU2监控一直等待，未启动实验，两个计时JSON均不存在。当前root管理PID2781271，普通fb会话发送TERM被拒绝，远程sudo也需要本人密码。

为立即阻止原队列起跑，fb所有的原plan已封存为`plan.cancelled_20261225.json`，原未运行输出位置设置了两个空目录作为临时取消栅栏。它们不是JSON测量文件；原冻结benchmark在构造/前向GPU模型前检测输出路径已存在并退出。原权重、代码和历史结果未改。root监控进程本身仍需用户终端sudo正常终止，不能把封存计划声称为进程已结束。

本手动入口是一次性执行，不等待GPU空闲、不注册新监控。它首先核对root状态/PID身份，用sudo非交互TERM停止指定监控，等待退出，再移除匹配SHA的已安装程序和空取消栅栏。若清理失败则不启动GPU3。旧源码、日志、root状态及取消记录保留作追溯。

之后以fb执行原ViT-B GF B1 A/B/C正反序，FP16/50/200/500/5、512²、每图1人，固定原第4轮权重；GPU3必须即时空闲，否则退出。使用原入口的CUDA冲突检查，不启用新的root独占守护。新输出为原B仓库 `evaluation/timing_gf_b1_gpu3_recheck_20261225/`，与原GPU2结果独立保存，不能替换或拼接原表，也不能用它确认原GPU2漂移的原因。

用户在自己的SSH终端执行一条复合命令：

```bash
sudo -v && {
  nohup /usr/bin/python3 \
    /home/fb/src/paper/gazelle_gpu_watch/manual_gpu3_20261225_v1/run_b1_gpu3.py --run \
    > /tmp/gazespot_vitb_gf_b1_gpu3_20261225_v1.log 2>&1 < /dev/null &
}
```

sudo -v只在用户自己的前台终端认证，密码不发给助手；后续清理与实验通过nohup后台运行。日志包含`old_guardian_cleared`后才可能有`launching`，两个单元结束后一次性入口退出。若sudo认证在后台不可用，命令停止并报错，不会绕过清理启动实验。

源文件：[gazespot_manual_gpu3_b1.py](../../../../code/scripts/gazespot_manual_gpu3_b1.py)，固定参数见[plan.json](plan.json)。服务器只读检查不会终止进程或启动GPU；实际清理和实验均待用户上述手动命令。

发布commit=`bf1b27bda6854ac41c2d54d29d218a44ab1f07b3`，9,271字节Git包部署到冻结仓库外；GPU3只读预检为空闲、Default模式，44份来源引用与native树及新输出检查通过，原B HEAD/已跟踪文件不变。见[取消记录](cancellation.json)与[部署预检](deployment.json)。封存/栅栏已执行不代表root进程已经退出，必须由上述用户认证步骤完成实际清理。

用户启动后核查（2026-12-25）：旧root PID2781271已退出，安装程序已删除、原plan仍封存，两个空取消栅栏已移除，旧队列没有运行任何实验。旧root状态中的`failed/Guardian received a stop signal`是用户主动取消记录，不是模型实验失败。GPU2保持Default，原他人CUDA任务不受影响。

新单次父进程2222868与计时子进程2223618均为fb，子进程cwd为原B冻结工作树、CUDA3/OMP4、FP16/50/200/500/5匹配，ggsf/sasa/RawDim768正常构建。核查快照仍GF B1正序、0/2完整单元，GPU3只有本次CUDA进程、日志无异常，HEAD247c7d9/已跟踪代码未改。详见[startup_review.json](startup_review.json)。两个单元结束后退出，不重新监测；GPU3新结果将独立审核，不替换原GPU2表。

## 复核已完成并回传（2026-12-25）

正反序15:31全部结束、日志complete，三份JSON经SSH直连Git回传（服务器8b7ff31、本机33b159f）。新旧共12000样本与吞吐聚合、来源、输入/token图及原报告SHA通过；新C/A1.0143×、C/B1.0004×、正序dense/K100 repeat跨度29%/30%，不能确认稳定明显单帧收益。两次物理GPU不同，原2卡数据不替换。旧root监控和本次单次入口均已退出，当前没有监控或待启动任务。见[补测审核](../../B_GPU3_GF_B1_REVIEW_20261225.md)。

# 服务器逐步执行记录

执行约定更新于 2026-12-17：每次只交接当前一步，用户用 nohup 后台运行并反馈日志，助手核对后再给下一步。后续预检、训练、评测和核验均提供独立 nohup 命令，不一次提交整套执行队列。助手不自动启动服务器任务或 push。

研究配方、A/B/C 定义、目录和计时边界继续以 [README.md](README.md) 为准；本次仅调整执行交接方式。原 CSCWD 命令和历史结果保留。

## 当前第 1 步：核对服务器仓库状态

在服务器已登录的终端执行这一项。日志只记录当前分支、工作区状态、最新提交及本次实现是否已经包含于当前代码；没有训练或 GPU forward，也不修改服务器仓库。

```bash
nohup bash -lc '
set -e
cd /home/fb/src/paper/gazelleV1
git status --short
git branch --show-current
git log -1 --oneline
if git merge-base --is-ancestor 0bbc67a HEAD; then
  echo "GAZESPOT_CODE=present"
else
  echo "GAZESPOT_CODE=not_ready"
fi
' > /tmp/gazespot_router_step1_20261217.log 2>&1 < /dev/null &
```

反馈 `/tmp/gazespot_router_step1_20261217.log` 的内容。下一步根据实际代码及工作区状态决定是否先同步代码或进入完整历史权重的 CPU 预检，不预先执行。

## 后续交接约定

- 每一步给出完整 Python 路径、适用的 GPU 号、日志和输出路径；CPU 步骤明确不执行 GPU forward。
- 预检结果决定能否进入训练；GF 完成并核对后再交接 VAT，之后逐项交接评测。
- 每次指定独立 run_id 和日志；已有目录按源码、配置和来源核对后才能恢复。
- 小 JSON/MD 通过既有 Git 工作流回传，PT/NPY/预测 gzip 留服务器并登记路径与 SHA。

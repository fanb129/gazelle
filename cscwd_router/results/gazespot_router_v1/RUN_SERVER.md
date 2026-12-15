# 服务器手动运行命令

本机已实现；以下命令由用户在 `fb@3090.lab` 执行。助手未登录服务器、未启动 GPU、未下载数据或同步权重。先通过已有 Git 工作流传递本次提交，再在仓库检查 `git status --short`；有其他任务修改时保留，不自动 reset/stash/pull 覆盖。整个 run 保持源码固定；程序以源码 SHA 而非仅 commit 判断恢复身份。

## 环境与 CPU 预检

```bash
ssh fb@3090.lab
cd /home/fb/src/paper/gazelleV1
git status --short
git log -1 --oneline
export GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python
export GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended
export GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget
export GAZESPOT_RUN=20261215_v1
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

bash cscwd_router/code/scripts/run_gazespot_router.sh cpu-preflight "$GAZESPOT_RUN"
```

先检查 `cscwd_router/results/gazespot_router_v1/preflight/$GAZESPOT_RUN/preflight_cpu.json`。这一步读取完整 GF/VAT 权重和实际 train/test 首项，核对 seed0 标注 SHA/计数、任务 schema、骨干 SHA/源码树和冻结状态，没有 GPU forward。找不到文件或出现 keys/shape 不兼容时停止并回传报错，不能改用 baseline 权重或忽略 keys。

待核实的原始完整权重：

- GF：`experiments/train_gazefollow_sasa_ggsf/2026-02-26_15-51-06/epoch_14.pt`
- VAT：`experiments/train_vat_sasa_ggsf/2026-03-12_19-24-13/epoch_7.pt`
- 当前骨干：`checkpoints/dinov3_vitb16_pretrain.pth`，已登记 SHA `73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c`，本轮再次实测。

若 raw task checkpoint 没有历史模型元数据或骨干状态，报告精确记录证据缺口；当前模型 schema 兼容不等于完整历史训练链已获认证。

## 原生 forward 预检

在所选 GPU 空闲时执行。此步只有随机输入的一致性与 token 图检查，不产生真实数据精度或测速结果。

```bash
nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
bash cscwd_router/code/scripts/run_gazespot_router.sh preflight "$GAZESPOT_RUN"
```

正式预检输出 `preflight.json`，分别检查 GF/VAT dense 与同任务权重的 K100 输出：`atol=2e-5, rtol=2e-4`，并保存实际最大误差；hook 验证 GGSF/SASA 前向；K50 应为前六层 1029 tokens、后六层 517 tokens，四层完整网格输出。容差失败需分析，不能直接调宽后宣称通过。GPU preflight 通过后，后续训练使用这一份固定报告。

## GF 3+5 与 VAT 8

```bash
bash cscwd_router/code/scripts/run_gazespot_router.sh gf "$GAZESPOT_RUN"
bash cscwd_router/code/scripts/run_gazespot_router.sh vat "$GAZESPOT_RUN"
```

两条命令顺序执行，VAT 只从上面的 GF `summary.json` 指向的 `best_test.pt` 初始化，绝不加载历史完整 VAT 任务权重。骨干始终冻结，VAT Router 全程冻结。支持阶段结束固定最后一轮 Router；GF 任务阶段按 K50 test Min L2 选模，VAT 按 rate6 test L2 选模；相同主指标按 AUC 高、再最早 epoch。每轮保存 compact PT、原子 last（含优化器/scheduler/最佳状态），选中权重独立写 best_test。正常完成后用同一个 best_test 做 rate1 test 并登记 SHA。

命令自带 `--resume`，全新目录可直接创建；已有 manifest 必须配置、数据、初始化、源码和 preflight 全匹配。遇到不匹配用新 `GAZESPOT_RUN` 从新目录开始；不要删除旧 manifest 绕过核验。中断恢复以已提交的 last epoch 为边界，不支持 batch 中间恢复。

## A/B/C 独立精度和 CPU 计算量

```bash
bash cscwd_router/code/scripts/run_gazespot_router.sh accuracy "$GAZESPOT_RUN"
bash cscwd_router/code/scripts/run_gazespot_router.sh complexity "$GAZESPOT_RUN"
```

accuracy 对 GF/VAT 顺序复评 A/B/C，全部使用 rate1 完整 test，FP32、batch16。C 独立复评必须与训练末尾的选中 checkpoint 输出对应。大预测 gzip 放 experiments；小报告放各 dataset 的 evaluation。complexity 使用相同真实权重在 CPU 统计三条实际前向的 MACs/FLOPs、参数、token 图，不做延迟推断。必要时可单独运行 `eval_gazespot_router.py --help` 所列入口，保留默认配方并登记任何批量变化。

## B1/B8 真实 GPU 计时

```bash
nvidia-smi -i "$CUDA_VISIBLE_DEVICES"
bash cscwd_router/code/scripts/run_gazespot_router.sh timing "$GAZESPOT_RUN"
```

每数据集 B1/B8×正反序四个独立进程，A/B/C 在每个进程内按指定顺序测量，整套默认 FP16；每个 variant 都有真实 token hook 与有限值检查。计时器拒绝有其他计算进程的 GPU，保存 UUID、温度、利用率和原始样本。没有自动更换 GPU、没有自动后台启动。输出已存在时拒绝覆盖；若某单元中断，保留完成报告，只手动补缺失单元，例如：

```bash
reports=cscwd_router/results/gazespot_router_v1
"$GAZESPOT_PYTHON" cscwd_router/code/scripts/eval_gazespot_router.py timing \
  --preflight "$reports/preflight/$GAZESPOT_RUN/preflight.json" \
  --source-summary "$reports/gazefollow/vitb/seed0/$GAZESPOT_RUN/summary.json" \
  --data-path "$GAZESPOT_GF_DATA" --batch-size 8 --order reverse --precision fp16 \
  --warmup 50 --latency-iters 200 --throughput-iters 500 --repeats 5 \
  --output "$reports/gazefollow/vitb/seed0/$GAZESPOT_RUN/evaluation/timing_b8_reverse.json"
```

## CPU 核验与小结果回传

```bash
bash cscwd_router/code/scripts/run_gazespot_router.sh audit "$GAZESPOT_RUN"

git status --short
# 仅提交本 run 的小 JSON/MD。全局 .gitignore 忽略 JSON，因此明确 -f 指定小报告目录。
git add -f -- \
  "cscwd_router/results/gazespot_router_v1/preflight/$GAZESPOT_RUN" \
  "cscwd_router/results/gazespot_router_v1/gazefollow/vitb/seed0/$GAZESPOT_RUN" \
  "cscwd_router/results/gazespot_router_v1/vat/vitb/seed0/$GAZESPOT_RUN"
git diff --cached --stat
# 检查 staged 内容后，用既有 Git 工作流 commit/push 回传；不要加入 experiments/ 或 PT/NPY/gzip。
```

每数据集 `audit.json` 是小型核验结果，汇总三种精度、计算与 B1/B8 实测时间，并保留全部报告路径/SHA。回传全部小 JSON（含 preflight、manifest、训练 history、summary、accuracy 三单元、complexity、四个 timing、audit）和各 run 的 RESULT_PROVENANCE.md；不要只回传截屏或手抄最佳列。大工件留服务器，需要进一步核查时在那里运行只读 CPU audit。

收到结果后核对源码和执行 commit、预检缺口、初始化链、单 checkpoint 选模、逐查询聚合、正反序波动与 A/B/C 同协议，最后回答：定位能力保留程度、实际算量节省、B1/B8 哪种有时间收益，以及是否适合作第 4 章主模型。负结果按真实值报告，不换 checkpoint 或追加搜索制造成功。

# GOO-Real：固定GF权重的零样本推理

2026-11-25四个单元全部完成，任务PID2541821/2542307已退出；本页保留执行命令，无需重跑。结果经Git回传，本机逐查询复核通过，见[汇总](results/gooreal_zero_shot_seed0/summary.md)与[核对](results/W11_GOOREAL_REVIEW.md)。

不训练、不访问GOO train/val、不在GOO选择epoch或预算。固定已有GF Router-B/L选中权重及K50；官方GF GazeLLE-B/L在同一2,146张test图、同一真实头框上复测。FP32、seed0，AUC按官方5×5离散网格，L2按热图argmax/64计算；无in/out AP。GOO标注在640×480画布，逐条与官方pickle核对，图像原始分辨率不用于标注归一化。

准确率推理可共享GPU；这份命令不测效率、不要求独占卡。每卡串行跑Router K50和官方模型，两个规模并行。GF-L使用已由用户收口的选中checkpoint，保留`--allow-closed-gf`核验。原GF/VAT训练和评测不重跑。

依赖安装在单独目录，不更改原Python环境：

```bash
/home/fb/anaconda3/envs/py310/bin/python -m pip install --no-deps \
  --target /home/fb/src/paper/gazelleV1/.cscwd_eval_deps opencv-python-headless==4.10.0.84
```

## GPU0: ViT-B

```bash
cd /home/fb/src/paper/gazelleV1_self_multi_timing
mkdir -p /home/fb/src/paper/gazelleV1/logs/cscwd_router
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=/home/fb/src/paper/gazelleV1/.cscwd_eval_deps:. setsid nohup /home/fb/anaconda3/envs/py310/bin/python -u \
  /home/fb/src/paper/gazelleV1_self_multi_timing/cscwd_router/code/scripts/eval_gooreal_router.py \
  --source-summary \
  /home/fb/src/paper/gazelleV1/cscwd_router/results/testselected_k050_seed0/gazefollow/vitb/summary.json \
  --data-path /newhome/fb/dataset/gooreal_data --official-checkpoint \
  /home/fb/src/paper/gazelleV1/checkpoints/gazelle_dinov2_vitb14.pt --artifact-root \
  /home/fb/src/paper/gazelleV1/experiments/cscwd_router/gooreal_zero_shot_seed0 --report-root \
  /home/fb/src/paper/gazelleV1/cscwd_router/results/gooreal_zero_shot_seed0 --provenance \
  /home/fb/src/paper/gazelleV1/cscwd_router/results/RESULT_PROVENANCE.md --variants k50 official \
  --batch-size 4 --workers 2 --seed 0 --device cuda --resume \
  > /home/fb/src/paper/gazelleV1/logs/cscwd_router/gooreal_vitb_gpu0.log 2>&1 < /dev/null &
echo $! > /home/fb/src/paper/gazelleV1/logs/cscwd_router/gooreal_vitb_gpu0.pid
```

## GPU1: ViT-L

```bash
cd /home/fb/src/paper/gazelleV1_self_multi_timing
mkdir -p /home/fb/src/paper/gazelleV1/logs/cscwd_router
CUDA_VISIBLE_DEVICES=1 PYTHONPATH=/home/fb/src/paper/gazelleV1/.cscwd_eval_deps:. setsid nohup /home/fb/anaconda3/envs/py310/bin/python -u \
  /home/fb/src/paper/gazelleV1_self_multi_timing/cscwd_router/code/scripts/eval_gooreal_router.py \
  --source-summary \
  /home/fb/src/paper/gazelleV1/cscwd_router/results/testselected_k050_seed0/gazefollow/vitl/interrupted_summary.json \
  --data-path /newhome/fb/dataset/gooreal_data --official-checkpoint \
  /home/fb/src/paper/gazelleV1/checkpoints/gazelle_dinov2_vitl14.pt --artifact-root \
  /home/fb/src/paper/gazelleV1/experiments/cscwd_router/gooreal_zero_shot_seed0 --report-root \
  /home/fb/src/paper/gazelleV1/cscwd_router/results/gooreal_zero_shot_seed0 --provenance \
  /home/fb/src/paper/gazelleV1/cscwd_router/results/RESULT_PROVENANCE.md --variants k50 official \
  --batch-size 4 --workers 2 --seed 0 --device cuda --resume --allow-closed-gf \
  > /home/fb/src/paper/gazelleV1/logs/cscwd_router/gooreal_vitl_gpu1.log 2>&1 < /dev/null &
echo $! > /home/fb/src/paper/gazelleV1/logs/cscwd_router/gooreal_vitl_gpu1.pid
```

每个单元输出`results/gooreal_zero_shot_seed0/vit{b,l}/{k50,official}/summary.json`。逐查询`predictions.jsonl.gz`和固定8例`visual_cases.npz`在`experiments/cscwd_router/gooreal_zero_shot_seed0/`，不入Git，路径与SHA写入RESULT_PROVENANCE。小结果经Git回传，本机核验与重新聚合后填中文草稿单独表。

CPU预检：去掉nohup、setsid、后台与重定向，设`CUDA_VISIBLE_DEVICES=""`并加`--check-only`；保留全部数据、权重与输出参数。不执行模型forward。

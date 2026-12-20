# ViT-B A/B/C真实效率：2卡交接

2026-12-20，用户报告2卡已空闲并要求推进B效率测试，同时L VAT已在3卡启动。SSH复核2卡为RTX3090、UUID `GPU-685a94d3-6485-ef42-c5a5-63d112b04098`，显存2MiB、GPU利用率0%、无计算进程；可按既定协议启动。助手没有启动GPU计时，用户手动nohup执行。

## 来源和范围

执行原服务器工作树`/home/fb/src/paper/gazelleV1`，commit仍为`247c7d9b98789b1cba4feb7a72ce25433dd41f3a`，run_id=`20261217_v1`。不在L的新源码工作树运行B工件。GF选中任务第4轮、VAT选中第2轮；模型/预检/权重/标注/源码的request与已审A/B/C完整精度及CPU计算量报告逐项相同。

A是历史完整dense GazeSpot，无Router；B是新完整模型＋Router、K100；C与B完全同权重、K50。显式ggsf/sasa，完整GGSF/HCSG、SASA、投影和decoder均在。不是旧CSCWD raw-concat的测速，也不复用旧加速比。

已通过CPU只读检查：每数据集B1输入是B8的首项，均用seed0按既有规则选择train图像的一名画内GT头；实际每图只查询1人。16张输入文件的SHA与PIL.Image.verify检查通过，尚未在本准备检查中进行完整像素解码或模型forward。每单元实际解码/预处理在benchmark内、计时边界外执行。

## 固定计时协议

| 项目 | 设置 |
|---|---|
| 单元 | GF/VAT × B1/B8 × 正反序，共8个新进程；每进程A/B/C三模型 |
| 精度/输入 | FP16 autocast、512×512、每图1人；TF32关闭，autocast cache关闭 |
| warmup / repeats | 50 / 5 |
| 每repeat | 200次同步墙钟latency、500次连续forward throughput |
| 计时边界 | 完整forward，含Router/Top-K/gather/scatter/回填/GGSF/SASA/decoder |
| 计时外 | checkpoint加载、RGB读取/预处理、H2D |
| 输出 | 每repeat原始latency样本、throughput持续时间；延迟、吞吐、峰值allocated显存及GPU UUID |

选中GPU2必须无其他计算进程，入口在开始、各repeat和结束核查；A/B/C使用同一GPU、输入和查询人数。当前L VAT8在GPU3运行，因此GPU2独占、整台主机共享；这一实际并行负载已记入交接快照。回传后核对原始样本、正反序差异、重复间分散程度和并行训练条件，再报告实测结果。不预设B1加速，不从约25.54% MACs减少直接推导时间收益。

## 已完成：原始启动命令

以下命令已由用户启动，不要重复执行。

```bash
nohup env CUDA_VISIBLE_DEVICES=2 \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended \
  GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1/cscwd_router/code/scripts/run_gazespot_router.sh \
  timing 20261217_v1 \
  > /tmp/gazespot_router_timing_gpu2_20261217_v1.log 2>&1 < /dev/null &
```

交接前8个`timing_b{1,8}_{forward,reverse}.json`及上述日志均不存在。输出分别落在原B工作树`cscwd_router/results/gazespot_router_v1/{gazefollow,vat}/vitb/seed0/20261217_v1/evaluation/`。

启动核查（2026-12-20 16:06，北京时间）：队列3578802正常运行，当前GF B1反序子进程3579517，实际cwd为原B工作树，CUDA_VISIBLE_DEVICES=2、OMP_NUM_THREADS=4及FP16/50/200/500/5参数均核对。2卡仅有该计时进程，UUID与交接相同，无报错。GF B1正序JSON已完成，A/B/C各5 repeats、1000个latency样本及throughput时长重聚合通过，完整forward边界、权重/输入request和B的12层token图均匹配。

上述启动快照当时只完成1/8单元；后续更新：8个单元现已全部完成并Git回传审核，全部原始样本保留。B8 C/A加速GF1.1255×、VAT1.1333×；B1 GF顺逆漂移大、VAT近持平，不能确认稳定B1加速。峰值allocated显存略增。完整表、原始样本审核及边界见[TIMING_REVIEW_20261220.md](TIMING_REVIEW_20261220.md)。证据见[timing_startup_review_20261220.json](timing_startup_review_20261220.json)，不重复执行该命令，不覆盖原计时文件。

来源、输入SHA、选中checkpoint和即时GPU快照见[timing_readiness_20261220.json](timing_readiness_20261220.json)。已审[精度结果](ACCURACY_REVIEW_20261219.md)和[计算量结果](COMPLEXITY_REVIEW_20261219.md)保留原样。本步尚未产生真实耗时结论。

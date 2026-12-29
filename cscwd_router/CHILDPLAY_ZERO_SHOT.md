# ChildPlay ViT-L 四组零样本执行说明

本任务已获确认采用 GF→ChildPlay 零样本。准备代码与服务器命令，由用户启动。仅测试官方 test 的有效画内查询，full/child/adult 从同批预测汇总。不训练，不在 ChildPlay 选择权重或预算。SR、目标域适配、AP 和 P.Head 均不在本次运行内。

| 单元 | 固定来源 | 输入 | 预算 |
|---|---|---:|---|
| official | 官方 Gaze-LLE-L GF 权重，SHA 前缀 `abb2950b3f` | 448² | dense |
| gs_dense | 历史完整 GS-L GF `epoch_14.pt`，`835ffc33fa` | 512² | dense |
| gr_k100 | GR-02 GF 第 3 轮，`6bb34775fa` | 512² | 1024 空间位置 |
| gr_k50 | 与 gr_k100 同一权重 | 512² | 512 空间位置 |

三份任务权重和两个骨干的路径/SHA 来自 [GR 汇总](results/gazespot_router_v1/FINAL_RESULTS_20261221.json) 及 [官方权重既有核查](results/gooreal_zero_shot_seed0/vitl/official/summary.json)。新入口直接构建 L 的 24 个块和 `[5,11,17,23]` 特征层，沿用既有模型 forward，不修改主工作树中 B 版训练器。运行核对相关模型源码、DINOv3 原生源码树、检查点 SHA、GF 选择记录与严格任务键，记录新入口 SHA。所有权重冻结，FP32、TF32 关闭，每模型输入一人，batch 默认 4。

## 数据与指标

数据根区分大小写，为 `/newhome/fb/dataset/ChildPlay/`。从 `annotations/test/*.csv` 读取标注，只从 `clips.zip` 临时取出所需 test MP4，逐帧解码。`frame` 是片段内从 1 开始的帧号，已降采样片段直接按此读取，不加原视频偏移，也不再次隔帧。原始 CSV/ZIP 保持原样。

预处理排除 `gaze_shift`、`inside_occluded`、`inside_uncertain`、`eyes_closed`、无效画内坐标及作者登记的缺帧例外。`outside_frame` 计入审核分母，本次不对它运行模型。仅对有效画内查询保存所需帧，PNG 保留 OpenCV 解码后的像素，RGB 转换由图像加载器完成。头框取标注 xywh，转为居中方框并平移到图内，超大边长限制为图像短边，记录例外计数。注视坐标沿作者基准限制在 `[1,width-1]×[1,height-1]` 后归一化。保存每帧 SHA 与查询身份。

AUC 沿 [ChildPlay 作者实现](https://github.com/idiap/geomgaze/blob/4906405325cf7b7ec93c28de5a8a1b594810c432/eval_on_vat_childplay.py#L121-L162) 的画内查询平均方式及高斯正例区域。统一评测网格按原图长边 512、再按四分之一取整，例如 16∶9 对应 128×72。高斯 `sigma=mean(grid_width,grid_height)/64*3`，以截断高斯大于零的区域作为正例，64² 原预测线性缩放到此网格算 AUC。L2 用原始 64² 热图 argmax 的 `(x/64,y/64)` 与归一化真值计算，禁止用 AUC 缩放图重新取峰值。

这是本项目对公开 ChildPlay 评测器的适配，Gaze-LLE 未公开其完整 ChildPlay 预处理清单。PNG、方框边界处理、共同 AUC 网格与预测插值均写入审核或指标定义。文献表 5 的数字保留文献身份。目标域标签只用于 test 指标与路由命中统计，模型输入仅为 RGB 和指定人物头框。两种原作训练口径见 [Gaze-LLE 正文](https://openaccess.thecvf.com/content/CVPR2025/papers/Ryan_Gaze-LLE_Gaze_Target_Estimation_via_Large-Scale_Learned_Encoders_CVPR_2025_paper.pdf) 第 6 页表 4/5。

## 通过 Git 获取本轮代码

本轮 ChildPlay 代码、测试与执行说明单独提交到现有分支 `codex/coverage-aware-router`，分章数据表不包含在这个提交中。在服务器现有仓库执行以下命令获取更新，无需切换工作分支。

```bash
cd /home/fb/src/paper/gazelleV1
git pull --ff-only origin codex/coverage-aware-router
```

`clips.zip` 无需预先手动解压。预处理直接读取 ZIP 目录，按需临时取出一个 test MP4，解码后删除该临时视频，再处理下一个。缓存目录保留所需 PNG 帧和标注清单，空间需求为这些帧加单个临时 MP4。现有代码仍从 `clips.zip` 读取，手工解压的目录不会被本入口使用。

## 服务器启动

以下为用户执行命令。`CUDA_VISIBLE_DEVICES=0` 指定 GPU0，可按实际卡修改。默认使用既有 py310 环境及 GOO 评测依赖目录 `.cscwd_eval_deps`，不自动安装依赖或下载模型。

```bash
cd /home/fb/src/paper/gazelleV1
mkdir -p logs/childplay
CUDA_VISIBLE_DEVICES=0 CHILDPLAY_RUN_ID=20261228_vitl_seed0 \
  nohup bash cscwd_router/code/scripts/run_childplay_zero_shot.sh \
  > logs/childplay/20261228_vitl_seed0.log 2>&1 < /dev/null &
echo $! > logs/childplay/20261228_vitl_seed0.pid
```

单进程流水线依次完成 CPU 预处理、文件/SHA/配置审核、四组 FP32 评测。审核模式不构建模型或 forward。任一步失败即停止后续步骤。准确率评测没有独占卡要求，此入口不计时，也不测显存。

```bash
tail -f /home/fb/src/paper/gazelleV1/logs/childplay/20261228_vitl_seed0.log
```

如要先仅核对标注与 ZIP 对应关系，可单独运行。

```bash
cd /home/fb/src/paper/gazelleV1
PYTHONPATH="$PWD/.cscwd_eval_deps:$PWD" \
  /home/fb/anaconda3/envs/py310/bin/python data_prep/preprocess_childplay.py --audit-only
```

可用环境变量调整 `CHILDPLAY_PYTHON`、`CHILDPLAY_DATA_ROOT`、`CHILDPLAY_CACHE_ROOT`、`CHILDPLAY_RUN_ID`、`CHILDPLAY_BATCH_SIZE` 和 `CHILDPLAY_WORKERS`。更改批量或代码后使用新 run_id，沿用已完成的同源预处理缓存。原配置中断后重复启动同一命令，已完成的单元按 SHA 复用，未完成的单元从头评测。尚未完成预处理时，只在本任务缓存中重新生成所需 PNG。

## 产物与验收

- 数据缓存默认在 `ChildPlay/processed/test_zero_shot_v1/`，含 `frames/` 和 `test_preprocessed.json`。
- 小报告在 `cscwd_router/results/childplay_zero_shot_v1/20261228_vitl_seed0/`，含 manifest、每单元 summary，以及四组一致性通过后的 `summary.json`、`summary.md`。
- 逐查询输出在 `experiments/cscwd_router/childplay_zero_shot_v1/20261228_vitl_seed0/{variant}/predictions.jsonl.gz`，含 clip、相对帧号、人物 ID、分组、框、GT、预测、AUC/L2 和路由命中。
- 四组查询身份和 GT 摘要必须一致，定位人数必须等于预处理的有效画内查询数。首次 forward 核对 24 个块的 token 数，K50 后 12 块为 517 个 token，K100 为 1029 个，均含 5 个特殊 token。
- 完整四组测完即停止。若精度下降，保留结果，不自动训练、切换来源或搜索预算。参数与已有 GF 同形状计算量可复用，本次不产生新效率结论。

## 本地检查

`tests/test_childplay_zero_shot.py` 共 8 项检查通过，覆盖生成 MP4 的片段相对帧号及降采样命名、多人同帧、BGR/RGB、排除规则、重复身份、帧 SHA、AUC 正例区域、并列分数、原始网格 L2、四组汇总与恢复、官方 GF 任务键、微型原生 DINOv3 的 L 中点路由及 B/C 相同状态。另通过脚本语法和 Python AST 检查。模型文件与归档来源的 8 个关键源码 SHA 一致。

复核命令如下，依赖目录仅供本地临时检查，未改服务器环境。

```bash
PYTHONPATH=/private/tmp/childplay-check-deps OMP_NUM_THREADS=1 \
  /private/tmp/gazelle-cscwd-check/bin/python -B -m unittest discover \
  -s tests -p test_childplay_zero_shot.py -v
bash -n cscwd_router/code/scripts/run_childplay_zero_shot.sh
```

本地检查仅使用生成的 MP4/CSV、热图和小模型，不产生 ChildPlay 实测。服务器大权重、真实视频解码与 CUDA 集成须由本次用户启动后的记录验收。

## 已启动任务的 SSD 提速与断点继续

2026-12-29 用户授权实施提速。原运行 `20261228_vitl_seed0` 的 official、gs_dense 已完成，gr_k100 进行中。提速保持原始 FP32、TF32 关闭、batch=4、查询顺序、模型权重及指标。四个 worker 各缓存最近 64 帧的原始预处理张量，重复人物查询复用同一张量。缓存只影响数据供给，不合并人物或改变 forward。

`stage_childplay_ssd.py` 将已有缓存复制到 SSD。加 `--clips-zip` 时，从原 ZIP 的 45 个 test MP4 在 SSD 重建同编码 PNG，核对 ZIP 成员 CRC/大小、OpenCV 版本和每帧原 SHA。两种方式均保存原标注清单字节和校验回执。运行入口检查回执、清单 SHA、文件大小及 mtime，省去反复读取机械盘上的整套 PNG。

以下命令分两步执行。第一步可在原任务运行期间准备 SSD 缓存。

```bash
cd /home/fb/src/paper/gazelleV1
git pull --ff-only origin codex/coverage-aware-router
PYTHONPATH="$PWD/.cscwd_eval_deps:$PWD" OMP_NUM_THREADS=4 \
  /home/fb/anaconda3/envs/py310/bin/python -u \
  cscwd_router/code/scripts/stage_childplay_ssd.py \
  --prepared /newhome/fb/dataset/ChildPlay/processed/test_zero_shot_v1/test_preprocessed.json \
  --destination /tmp/fb-childplay-ssd-v1 \
  --clips-zip /newhome/fb/dataset/ChildPlay/clips.zip
```

第二步必须在原评测已停止、旧 gzip 不再写入后执行。仅停止本次 ChildPlay 原流水线及其已核实 PID，不使用宽泛的进程匹配来终止任务。

```bash
cd /home/fb/src/paper/gazelleV1
CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=4 PYTHONPATH="$PWD/.cscwd_eval_deps:$PWD" \
  nohup /home/fb/anaconda3/envs/py310/bin/python -u \
  cscwd_router/code/scripts/resume_childplay_ssd.py \
  --prepared /tmp/fb-childplay-ssd-v1/test_preprocessed.json \
  --parent-run-id 20261228_vitl_seed0 --run-id 20261229_vitl_ssd_v1 \
  --workers 4 --cache-frames 64 --resume \
  > logs/childplay/20261229_vitl_ssd_v1.log 2>&1 < /dev/null &
```

新 run_id 下的完整单元引用旧报告、预测 SHA 和原 request，保留真实执行来源。中断单元读取旧 `.gz.tmp` 中完整 JSON 行，逐条核对查询、GT 及数值，保留原 batch 边界前的行，最多重算末尾一个 batch。新输出不修改旧 gzip，报告保留旧文件 SHA、完整行数和复用行数。K50 只执行一次。新汇总要求四组查询/GT 摘要一致。

新日志每 200 个新增查询记录累计耗时、加载等待、forward/传输、指标/输出时间。这些时间用于本次排障，不作为论文 GPU 效率测量。SSD 临时缓存位于 `/tmp`，主机重启或清理后须重新准备。新入口再次中断时，只复用已完成单元，未完成单元仍从原父运行的固定前缀继续。

本地现有 9 项测试通过，新增覆盖原 PNG 与视频重建的 SHA 一致、SSD 张量逐值相等、同帧缓存命中、缺 trailer 的 gzip 恢复、错位 GT 拒绝、固定 batch 的逐行结果及四组续算汇总一致。

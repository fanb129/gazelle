# 第二轮：完整 GazeSpot ViT-L + Router

2026-12-19，用户在B精度/计算量完成、等待独占GPU计时期间提出先做ViT-L。本轮将范围扩至DINOv3 ViT-L/16、seed0、GF→VAT；B首轮记录和待计时任务继续保留，不把旧CSCWD的L结果当成本组合结果。

## 已实现与核对

独立代码分支`codex/gazespot-router-vitl`，commit `856076701ead8a744614418229f770dea80525fb`，基于原B执行版本`247c7d9`。本机代码工作树为`/private/tmp/gazelle-gazespot-vitl`，服务器为`/home/fb/src/paper/gazelleV1_gazespot_vitl`。原服务器`/home/fb/src/paper/gazelleV1`仍在`247c7d9`，保留B后续计时所需的准确源码指纹；不在原B工作树修改或增加gazespot脚本，避免使其manifest来源检查失配。

10份代码/测试变更已通过10364字节的SSH直连Git bundle同步到服务器，SHA逐份匹配，不经GitHub；未改`gazelle/`。新工作树的`dinov3`、`checkpoints`、`experiments`链接到原服务器相应目录，复用已有来源，不复制或同步大型权重。大工件仍落在原仓库`experiments/cscwd_router/gazespot_router_v1/{dataset}/vitl/seed0/20261219_vitl_v1/`；小报告先写新代码工作树同构的`cscwd_router/results/gazespot_router_v1/`目录，完成后经Git回传本机。

| 项目 | L第二轮固定设置 |
|---|---|
| 空间门/融合 | `ggsf/sasa`，完整GazeSpot，不新增HCSG同义模块 |
| 骨干/输出 | 冻结24层ViT-L/16，维度1024，四层5/11/17/23 |
| 路由位置 | 零基block11后，后12层实际稀疏执行 |
| token预算 | support K25；GF任务K100→K75→K50→K50→K50；VAT固定K50，512空间patch＋5特殊token |
| GF训练 | 完整GazeSpot-L GF权重初始化，support3只训Router，任务5固定Router/骨干 |
| VAT训练 | 仅从本次新GF迁移共享权重，新增in/out；8轮固定Router/骨干，不做后期联合更新 |
| batch/累积 | train4、eval4、任务累积8，沿用已记录旧L物理batch/累积设置；support不累积 |
| LR与其他超参 | 沿用本次B固定规则：support Router1e-3；GF任务1e-4；VAT任务1e-5、in/out1e-3；不搜索 |
| 选模 | GF完整test Min L2；VAT rate6 test L2；并列按AUC高、最早epoch；最终完整rate1同checkpoint全部列 |
| 对照 | 独立核实L历史完整dense A；同一新L权重K100 B、K50 C；精度统一FP32/batch4 |

本机25项集成检查全部通过，包含B回归和24层小型原生DINOv3的L接法、真实RoPE/回填、阶段梯度与冻结、GF→VAT、保存恢复及独立加载评测、B1/B8报告token图审核。小模型的GF/VAT K100相对同任务权重dense输出误差均0。以上是生成输入、维度32/64×64小模型的工程证据，不能写成完整L权重前向通过或真实精度/效率结果。

## 完整历史L权重来源

SSH只读文件/CPU tensor元数据核查已确认：

- GF：`experiments/train_gazefollow_vitl_sasa_ggsf/2026-03-22_13-49-56/epoch_14.pt`，SHA256 `835ffc33fa352a4e9773573cc951cc22db01eb4b23a367bd284168d7003c85e4`。
- VAT：`experiments/train_vat_vitl_sasa_ggsf/2026-03-25_14-35-38/epoch_7.pt`，SHA256 `274c9524ccd84232109c1ac043905247347deaab8e673ec147ff89e0105ab437`。
- 外部骨干：`checkpoints/dinov3_vitl16_pretrain.pth`，SHA256 `8aa4cbddda325040fc78db2c272754af6ebe8ff2c55f6ec4f1964d8890f66035`，与旧seed0 L来源一致。

GF/VAT分别有53/58个任务tensors，含GGSF9/SASA4，均无Router；投影shape `[256,4096,1,1]`、SASA首层 `[128,1024]`。本地`help.md`记录了完整L训练命令及GF→VAT的这条历史初始化路径；旧CSCWD raw-concat的初始化目录不同。本次新VAT将从新GF迁移，上面的历史VAT权重只供dense参照。

这些旧文件是裸任务state_dict，没有内部model_config或骨干tensors，不能恢复历史骨干冻结状态等未编码元数据。正式CPU与全尺寸GPU前向预检均完成，完整L模型严格加载、当前骨干冻结、标注SHA/计数及首项数据读取核对通过；GF/VAT K100与同任务权重dense输出误差均0，K50实际前12层1029/后12层517 tokens。未下载这些权重。

## 已完成：CPU结构/来源预检

以下命令已由用户启动并完成，不要重复执行；原始命令保留：

```bash
nohup env CUDA_VISIBLE_DEVICES="" \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended \
  GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1_gazespot_vitl/cscwd_router/code/scripts/run_gazespot_router.sh \
  cpu-preflight 20261219_vitl_v1 l \
  > /tmp/gazespot_router_vitl_cpu_preflight_20261219_v1.log 2>&1 < /dev/null &
```

该步隐藏GPU，不执行模型forward。输出新工作树`cscwd_router/results/gazespot_router_v1/preflight/20261219_vitl_v1/preflight_cpu.json`。日志PREFLIGHT COMPLETE，GF/VAT完整任务53/58 tensors严格加载、ggsf/sasa、当前骨干冻结、实际标注/计数和首项RGB读取均通过。两份JSON已通过SSH直连Git回本机（服务器d505626，本机84ef741），34份源码/原生DINOv3与权重SHA匹配。完整核查见[CPU审核](preflight/20261219_vitl_v1/CPU_REVIEW.md)。

## 已完成：3卡全尺寸前向预检

用户已启动并完成以下命令，不要重复运行。共用3卡仅作工程输出检查；B/L真实计时仍需独占GPU。本步使用完整L GF/VAT权重，比较同任务权重的原dense和Router K100输出、确认GGSF/SASA hook，并验证K50后12层实际tokens减少与完整热图输出。输入为生成的512×512单人查询，不是精度或速度评测。

```bash
nohup env CUDA_VISIBLE_DEVICES=3 \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended \
  GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1_gazespot_vitl/cscwd_router/code/scripts/run_gazespot_router.sh \
  preflight 20261219_vitl_v1 l \
  > /tmp/gazespot_router_vitl_gpu3_preflight_20261219_v1.log 2>&1 < /dev/null &
```

输出新工作树`cscwd_router/results/gazespot_router_v1/preflight/20261219_vitl_v1/preflight.json`，SHA256 `1cdbc2b173025b7d3e1e65fd16d199e191bc4ec6a6fd8f25d1edc4287ed5fb15`。GF/VAT热图、空间门、SASA权重和VAT in/out最大误差均0，GGSF/SASA hook各1次；K50实际前12层1029、后12层517，输出64×64热图。两份小JSON已SSH直连Git回传并审核（服务器c316b37，本机031b32b），来源与CPU报告一致。核查见[GPU审核](preflight/20261219_vitl_v1/GPU_REVIEW.md)。

## 已完成并审核：3卡GF support3＋任务适配5

GPU/CPU预检均通过，以下GF命令已由用户启动，不要重复执行。使用本轮已核实的完整L-GF初始化权重，seed0、batch4、任务累积8；骨干始终冻结，support仅训Router，任务适配固定Router。support预算K25，任务预算K100→K75→K50→K50→K50；按K50完整test Min L2选同一个checkpoint的全部正式指标。

```bash
nohup env CUDA_VISIBLE_DEVICES=3 \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1_gazespot_vitl/cscwd_router/code/scripts/run_gazespot_router.sh \
  gf 20261219_vitl_v1 l \
  > /tmp/gazespot_router_vitl_gf_gpu3_20261219_v1.log 2>&1 < /dev/null &
```

新GF报告目录、大工件目录及该日志在交接前均不存在，不覆盖旧实验。工件落在共享原仓库`experiments/cscwd_router/gazespot_router_v1/gazefollow/vitl/seed0/20261219_vitl_v1/`，报告落在新L工作树的同构results目录。

启动审核（2026-12-19 18:32，北京时间）：3卡主进程2896824＋8个数据worker，当前support第1/3轮、K25，日志batch1850/28365、loss1.783445、elapsed299.0s，未见异常。只读CPU加载initial.pt，与指定历史完整L-GF权重逐tensor比较，53个共享任务tensors全部一致，仅新增12个Router tensors（594177参数），完整GGSF/SASA保留。初始context/config/fingerprint、manifest、预检、34份源码/原生DINOv3、骨干与数据SHA均匹配。initial SHA `a5921c58a51414fb171024a9d94cf6803601a93ac16cd20db3b174fbab4ce7e7`，manifest SHA `ca462b1a2d3cb169900ea79f5df937c49744e71f1d785b60e2769dfb9dc6828f`。完整证据见[启动核查](gazefollow/vitl/seed0/20261219_vitl_v1/startup_review.json)。

上述启动快照当时尚无epoch checkpoint；后续更新（2026-12-20）：GF3+5已完整结束并审核，support每轮仅改12个Router tensors、任务5轮Router不变/52个任务tensors/buffers更新。按Min L2选任务第3轮，完整test AUC/Avg L2/Min L2=`0.959638772/0.093682214/0.037961381`，4,782查询、512空间patch、GT点覆盖0.941843362。逐查询身份/GT、L2重算及聚合通过，最大差7.77e-16；独立加载/优化器恢复及65共享tensors→VAT、仅新增5个in/out tensors的CPU迁移通过。6份小报告已经SSH直连Git回本机，权重/预测gzip留服务器。详见[GF完成审核](gazefollow/vitl/seed0/20261219_vitl_v1/REVIEW.md)。

## 已完成并审核：3卡VAT固定Router适配8轮

以下命令已由用户启动，不要重复运行。只从本次GF summary所指向的选中第3轮checkpoint迁移完整配置、Router、GGSF/SASA、投影和热图decoder，新增in/out模块。固定骨干和Router，固定K50，8轮，seed0、batch4、eval4、任务累积8、任务LR1e-5/inout LR1e-3；不做旧配方后期Router联合更新，不用历史VAT任务权重初始化。

```bash
nohup env CUDA_VISIBLE_DEVICES=3 \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1_gazespot_vitl/cscwd_router/code/scripts/run_gazespot_router.sh \
  vat 20261219_vitl_v1 l \
  > /tmp/gazespot_router_vitl_vat_gpu3_20261219_v1.log 2>&1 < /dev/null &
```

沿用rate6训练/采样test按L2选一个checkpoint，最终rate1完整test报告AUC/L2/AP全部列。新VAT工件写共享原仓库`experiments/cscwd_router/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/`，小报告写新L工作树同构results目录。

启动核查（2026-12-20）：3卡主进程3575031、8个worker，任务第1/8轮，K50，日志batch1000/5661、loss0.445305，未见异常。initial.pt的65个共享tensors与本次GF选中第3轮完全相同，只新增5个in/out tensors；完整配置ggsf/sasa、block11和K50继承，骨干/Router冻结、Router LR0、任务LR1e-5/inout LR1e-3及无联合更新策略与源码匹配。initial SHA `e37a4e3301b563070f67266c3631de1ac7e78c185b7672ea7005cfa58be941e7`，manifest SHA `aa81353aa89eb12d44faa0da25e2099141d2791dc76939c13935e28f1215d69b`。见[VAT启动审核](vat/vitl/seed0/20261219_vitl_v1/startup_review.json)。当前尚无epoch checkpoint，实际Router逐位不变等训练后证据待核查。

上述启动快照后，L VAT8于2026-12-20完成并审核：按rate6 L2选第1轮，该checkpoint完整rate1 test AUC/L2/AP=`0.947309629/0.088621146/0.892322609`，31,978查询（画内20,655）。8轮Router逐位不变，任务/inout正常更新；65共享初始tensors、18项工件SHA、选中状态、身份/GT/L2/AP及聚合和独立恢复均通过。第6轮采样AP更高仍未拼入正式指标。5份小报告已经SSH直连Git回本机，PT/gzip留服务器。详见[VAT审核](vat/vitl/seed0/20261219_vitl_v1/REVIEW.md)。

并行的B计时已完成并回传，B8有时间收益，但GF B1漂移较大需复核，见[B效率审核](TIMING_REVIEW_20261220.md)。GPU2当前被其他任务占用，3卡空闲，当前先交接L的A/B/C精度复评；不将其他GPU的新B1局部拼入B原表。

## 已完成：3卡L GF/VAT A/B/C完整精度

以下命令已由用户启动，不要重复执行。使用原L执行工作树`8560767`，保持ggsf/sasa。GF选中任务第3轮，VAT选中第1轮；A使用已核实历史完整GazeSpot-L权重且不含Router；B/C使用各数据集同一个新checkpoint，只改K100/K50。统一FP32、batch4、rate1完整test，每个单元保存查询身份/预测坐标/GT/inout分数/L2/AUC/覆盖率和小型热图熵。

```bash
nohup env CUDA_VISIBLE_DEVICES=3 \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended \
  GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1_gazespot_vitl/cscwd_router/code/scripts/run_gazespot_router.sh \
  accuracy 20261219_vitl_v1 l \
  > /tmp/gazespot_router_vitl_abc_accuracy_gpu3_20261219_v1.log 2>&1 < /dev/null &
```

交接前3卡无计算进程；两数据集的evaluation报告目录、预测工件子目录及新日志均不存在，见[L_ACCURACY_HANDOFF_20261220.json](L_ACCURACY_HANDOFF_20261220.json)。

启动核查（2026-12-20 22:55，北京时间）：队列3660731、GF子进程3660733＋8worker，实际cwd/CUDA3/OMP4、FP32/batch4/rate1符合方案；3卡仅此评测进程。ggsf/sasa、RawDim1024构建正确，GF A dense已完成首批test（batch0/1196），临时预测gzip正在写入，未见异常。34份源码、原生DINOv3/预检和GF第3轮/VAT第1轮来源匹配，当前尚无完整单元JSON。启动记录见[L_accuracy_startup_review_20261220.json](L_accuracy_startup_review_20261220.json)。

上述启动快照后，2026-12-21六单元全部完成，10份小JSON经SSH直连Git回本机（服务器89e4052、本机9b098de）。A无Router且任务状态匹配历史完整权重，B/C同任务状态、六者实际骨干状态一致；C逐查询复现训练选中模型，最大差0。身份/GT、L2/AP重算及聚合通过。C比A GF Avg L2+0.36%/Min L2−0.72%，VAT L2−3.04%但AP−2.04个百分点；详见[L精度审核](L_ACCURACY_REVIEW_20261221.md)。原始权重/逐查询gzip留服务器，冻结源码未改。

## 已完成：L A/B/C CPU计算量统计

以下命令已由用户运行完成，不要重复执行。此步隐藏GPU，使用同一精度复评所登记的六个模型/选中权重，CPU前向统计实际MACs/FLOPs与token图；不是GPU速度评测。协议FP32、B1、1人/图、512²，1 MAC=2 FLOPs，包含已登记矩阵乘/卷积和CPU fused SDPA，不声称覆盖全部逐元素操作。

```bash
nohup env CUDA_VISIBLE_DEVICES="" \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended \
  GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1_gazespot_vitl/cscwd_router/code/scripts/run_gazespot_router.sh \
  complexity 20261219_vitl_v1 l \
  > /tmp/gazespot_router_vitl_complexity_20261219_v1.log 2>&1 < /dev/null &
```

输出为L工作树 `cscwd_router/results/gazespot_router_v1/{gazefollow,vat}/vitl/seed0/20261219_vitl_v1/evaluation/complexity.json`。交接前两份输出与日志均不存在，L HEAD8560767/已跟踪源码不变，shell语法通过；见[L_COMPLEXITY_HANDOFF_20261221.json](L_COMPLEXITY_HANDOFF_20261221.json)。助手未启动该实验。完成审核后才单独交接同卡B1/B8正反序完整forward耗时；不能把token减半当成整网减半，也不能沿用B或旧CSCWD加速比。

后续完成更新：GF/VAT六单元完成并回传审核，C比A MACs减少26.1337%/26.1333%，Router增加594177参数、0.337642496 GMACs。六个绝对MACs与独立整数公式、算子求和/CPU fused SDPA、参数/token图及已审accuracy来源均通过。四份JSON服务器提交2f4025b、本机e7b3275，权重不传回；详见[L计算量审核](L_COMPLEXITY_REVIEW_20261221.md)。

## 已完成：3卡L GF/VAT B1/B8真实计时

以下命令已由用户启动，不要重复执行。交接前GPU3为空闲RTX3090，UUID `GPU-87edac17-70b3-879d-62d4-826791c67e44`，没有计算进程；其他GPU有任务，主机共享条件保留。A/B/C各单元同卡、同输入、同查询人数，完整forward包含Router/Top-K/gather/scatter/回填/GGSF/SASA/decoder；RGB预处理和H2D在计时外。FP16、512²、每图1人，GF/VAT×B1/B8×正反序共8个新进程，每进程三个模型；warmup50、每repeat latency200/throughput500、repeats5，TF32与autocast cache关闭，保存原始样本/持续时间/allocated峰值及GPU UUID。

```bash
nohup env CUDA_VISIBLE_DEVICES=3 \
  GAZESPOT_PYTHON=/home/fb/anaconda3/envs/py310/bin/python \
  GAZESPOT_GF_DATA=/newhome/fb/dataset/gazefollow_extended \
  GAZESPOT_VAT_DATA=/newhome/fb/dataset/videoattentiontarget \
  OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 \
  bash /home/fb/src/paper/gazelleV1_gazespot_vitl/cscwd_router/code/scripts/run_gazespot_router.sh \
  timing 20261219_vitl_v1 l \
  > /tmp/gazespot_router_vitl_timing_gpu3_20261219_v1.log 2>&1 < /dev/null &
```

输出到L工作树两数据集 `evaluation/timing_b{1,8}_{forward,reverse}.json`。交接前八份输出和新日志不存在，GF/VAT各8张真实train RGB/GT头框SHA及PIL verify通过，B1是B8首项，来源与已审精度/算量一致；见[L_timing_readiness_20261221.json](L_timing_readiness_20261221.json)。入口在开始/各repeat/结束核对选中GPU独占条件，若后来有其他任务占用则停止，不终止他人任务。助手未启动本实验。不预设B1加速，不从26.13% MACs减少推算时间收益，L正式结果不能拼接B或旧CSCWD计时。

启动核查（2026-12-21 15:40，北京时间）：队列3935715、GF B1正序进程3935717，实际cwd为L工作树、CUDA3/OMP4，FP16及50/200/500/5正确，GPU3只有本次任务。完整ggsf/sasa、RawDim1024正常构建，日志无异常；GF第3轮/VAT第1轮与accuracy/complexity同源request、五类引用SHA、34源码/native、标注及每数据集8张输入SHA通过。当前0/8完整单元，不从未完成单元推算正式速度。记录见[L_timing_startup_review_20261221.json](L_timing_startup_review_20261221.json)。保持单队列，全部完成后回传与核查原始计时样本、吞吐、正反序漂移和显存；当前不交接其他实验。

后续完成更新：八单元18:02全部结束，10份JSON经SSH直连Git回本机（服务器5066052、本机a2c140f），24000 latency样本/吞吐聚合、token图及选中来源通过。B8 C/A加速GF1.2478×/VAT1.2565×，VAT B1 C/A1.1300×但C/B近持平；GF B1 dense两序55.235/43.745ms、跨度26.27%，正序repeat还存在56→44ms变化，名义1.2262×暂不作稳定幅度结论。B8 C peak allocated约+1.87%，没有显存节省。详见[L真实效率审核](L_TIMING_REVIEW_20261221.md)，原始八份报告全部保留。

## 已完成：同3卡GF B1独立复核

只复核原GF B1的明显漂移；同一3090 UUID、同权重/输入、同FP16/50/200/500/5，两个正反序新进程，各测A/B/C。不改checkpoint，不改warmup/预算，不新增训练或参数搜索。结果写新子目录，与原结果并列分析，不覆盖旧单元或只选择更好一次。B的GPU2仍占用，不能把L的3卡结果拼给B。

交接前GPU3无计算进程，新目录与日志不存在；输入为原B1同一张GF真实train RGB/GT头框，SHA一致，冻结L源码未改。见[L_GF_B1_RECHECK_HANDOFF_20261221.json](L_GF_B1_RECHECK_HANDOFF_20261221.json)。以下命令已由用户启动，不要重复执行：

```bash
nohup env CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1 bash -c '
  set -euo pipefail
  cd /home/fb/src/paper/gazelleV1_gazespot_vitl
  for order in forward reverse; do
    /home/fb/anaconda3/envs/py310/bin/python cscwd_router/code/scripts/eval_gazespot_router.py timing \
      --preflight cscwd_router/results/gazespot_router_v1/preflight/20261219_vitl_v1/preflight.json \
      --source-summary cscwd_router/results/gazespot_router_v1/gazefollow/vitl/seed0/20261219_vitl_v1/summary.json \
      --data-path /newhome/fb/dataset/gazefollow_extended \
      --batch-size 1 --order "$order" --precision fp16 \
      --warmup 50 --latency-iters 200 --throughput-iters 500 --repeats 5 \
      --output "cscwd_router/results/gazespot_router_v1/gazefollow/vitl/seed0/20261219_vitl_v1/evaluation/timing_gf_b1_recheck_20261221/timing_b1_${order}.json"
  done
' > /tmp/gazespot_router_vitl_gf_b1_recheck_gpu3_20261221.log 2>&1 < /dev/null &
```

只有两个新JSON都完成并审核后才判断漂移是否复现及可报告的单帧幅度；原B8结果和全部历史表不受此复核替换。

启动核查（2026-12-21 19:56，北京时间）：队列4035600、正序子进程4035601，运行90秒，L工作树8560767、CUDA3/OMP4和FP16/50/200/500/5匹配，GPU3只有本次任务。完整ggsf/sasa/RawDim1024正常构建，日志无异常；34源码/native/执行commit、原选中第3轮summary/预检SHA及B1 RGB SHA一致。当前0/2完整单元，不能推算复核结果，保持当前任务运行。助手只读核查，没有重复加载大权重或执行新forward；实际raw样本/输入/token图待完整报告核对。见[L_gf_b1_recheck_startup_20261221.json](L_gf_b1_recheck_startup_20261221.json)。

## 核查文件

- [历史完整权重只读清单](preflight/20261219_vitl_v1/weight_inventory.json)
- [本机25项集成检查](preflight/20261219_vitl_v1/local_checks.json)
- [独立服务器代码同步回执](preflight/20261219_vitl_v1/server_sync.json)
- [CPU预检与回传审核](preflight/20261219_vitl_v1/CPU_REVIEW.md)
- [完整GPU前向与回传审核](preflight/20261219_vitl_v1/GPU_REVIEW.md)

复核完成更新（2026-12-21）：两个单元20:11完成，三份JSON回本机（服务器51ed939、本机827d062），新旧共12000个latency样本及吞吐聚合、来源/同物理GPU/输入/协议通过。dense两序44.403/44.162ms，跨度0.54%，原26.27%漂移未复现；C/A1.1088×、C/B0.9948×，同权重预算变化单帧近持平。原结果全部保留，不替换原名义1.2262×。详见[GF B1复核审核](L_GF_B1_RECHECK_REVIEW_20261221.md)。

## 当前状态：必需矩阵完成并汇总

下一步证据汇总已落实为[最终B/L实验报告](FINAL_REVIEW_20261221.md)及[机器结果](FINAL_RESULTS_20261221.json)，当前没有需启动的新GPU命令。L作为第4章研究主模型的建议保持，以约26.13% MACs削减、定位保留和B8约1.25×时间收益为依据，保留AP/显存/单帧剪枝收益限制。B原GPU2 B1复核可待原卡空闲后补做；当前B1不确定结论保留，不扩展种子、搜索或其他模块。

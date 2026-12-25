# 小论文与学位论文扩展 · 历史记录

> 当前研究进度见 [research/STATUS.md](research/STATUS.md)。下文保留原始时间线。旧任务、命令和当时的判断按各自版本理解。

分支：`codex/coverage-aware-router`。更新：2026-11-26。

| 投稿线 | 目录 | 状态 |
|---|---|---|
| ACM MM 2026（GazeSpot） | `rebuttal/` | 已拒，返修材料与结果保留（供 ICASSP 复用） |
| ICASSP 2027 | `icassp2027/` | 初稿保留，在审 |
| CSCWD 新主线 | `cscwd_router/` | GF/VAT×B/L精度与效率四组齐全，GF-L效率已补回；L的GF/VAT B8相对官方speedup为1.0722/1.0652×。维护前固定K50，集中B消融、真实多人和可视化 |
| CSCWD 旧工作 | `cscwd_v0/`、`cscwd_v1/` | 全量归档（v0=STAG 时序探索；v1=ConvLSTM 时序基线 + 失败分析，均已证伪"冻结底座 + 时序"） |

## 学位论文扩展实验：完整 GazeSpot + Router v1（2026-12-15）

**GPU3 ViT-B GF B1补测完成、回传审核（2026-12-25）**：两单元15:31完成并正常退出，三份小JSON经SSH直连Git回本机（服务器8b7ff31、本机33b159f）。新增6000与原6000延迟样本、全部吞吐聚合、同源checkpoint/配置/原生树/输入/token图和原报告SHA通过。新GPU3 A/B/C几何延迟24.497/24.163/24.153ms，C/A1.0143×、C/B1.0004×；dense两序跨度从原GPU2的33.62%降至6.51%，但新正序dense/K100 repeat仍29%/30%，漂移并未消除。吞吐观察值+12.47%但两序+25.46%/+0.83%，不能选较好的FPS列宣称稳定B1收益。按近持平/不稳记录，不替换GPU2旧表、不把跨卡补充当成同卡复现或归因硬件。审核 `cscwd_router/results/gazespot_router_v1/B_GPU3_GF_B1_REVIEW_20261225.md`，最终B/L汇总与机器JSON已追加独立字段；精度/MACs/B8及主模型建议不变。旧root监控/本次单次入口已退出，无新任务或监控排队，不追加测量寻找正结果。

**旧监控清理完成，GPU3 B GF B1正常启动（2026-12-25）**：用户手动命令已执行，旧root监控2781271正常TERM退出，/usr/local/bin/gazespot_gpu_watch_v1.py已删除、旧plan封存，空取消栅栏已移除；旧队列未运行实验，旧状态failed/stop signal为主动取消记录。GPU2保持Default，不影响他人任务。新父进程2222868/计时2223618均为fb，原B ROOT/HEAD247c7d9、CUDA3/OMP4和FP16/50/200/500/5核对，ggsf/sasa/RawDim768正常构建；GPU3只有本次CUDA进程，日志无异常，快照GF B1正序0/2完整单元。启动核查 `cscwd_router/results/gazespot_router_v1/gpu_watch_v1/manual_gpu3_20261225_v1/startup_review.json`。保持当前一次性队列，完成后独立Git回传审查，不重建监控、不用GPU3替换原GPU2测量。

**用户取消GPU2监控，改为GPU3手动单次复核（2026-12-25）**：实查root监控2781271始终waiting、从未启用独占或启动计时，原2卡新输出均无文件；GPU2仍忙、GPU3空闲。普通SSH TERM被拒绝且sudo需本人认证，不能虚报root进程已清除。已即时封存fb所有的旧plan为plan.cancelled_20261225.json，并在未运行输出路径建立空目录取消栅栏，冻结入口在GPU模型构造/前向前遇已存在输出即退出，因此旧队列不能再GPU计时；无伪造计时JSON、原代码/权重/结果未动。新一次性入口gazespot_manual_gpu3_b1.py已通过小Git包部署至冻结仓库外manual_gpu3_20261225_v1，只读预检44引用/native树/新路径/GPU3空闲通过。用户本地sudo -v后nohup手动运行：先核身份并TERM旧root监控、确认退出、移除匹配SHA的安装程序及空栅栏，再以fb运行原B GF B1正反序，独立timing_gf_b1_gpu3_recheck_20261225输出，不拼回GPU2表。当前实际root终止与新GPU3任务均待用户这一步，入口不等待GPU、不注册监控。说明/取消及部署回执见 `cscwd_router/results/gazespot_router_v1/gpu_watch_v1/manual_gpu3_20261225_v1/README.md`。

**GPU2监控已由用户sudo启动，当前等待（2026-12-24）**：root管理PID2781271，安装源码SHA与发布ef0ef56匹配、root:root/0755；plan_verified通过，phase=waiting。GPU2仍Default，原计算PID1877741约3570MiB继续运行，监控尚未修改模式或启动实验，Xorg约4MiB作为基线记录。核查 `cscwd_router/results/gazespot_router_v1/gpu_watch_v1/20261224_v1/startup_review.json`。队列为一次性B GF B1正反序，空闲确认计算独占后以fb执行，结束恢复实验前模式并退出，不永久限制GPU或继续监测重跑；默认最多等待24小时。真实独占支持和新计时结果仍待该卡空闲后核验。

**GPU2自动等待与计算独占监控器已实现、部署预检（2026-12-24）**：用户指定监测原GPU2，sudo密码只由本人本地输入，Xorg基线可忽略。新增独立stdlib脚本gazespot_gpu_watch.py，按固定UUID等待连续3次无CUDA任务、显存≤64MiB/利用率≤5%，root监控器验证EXCLUSIVE_PROCESS后以fb身份执行B GF B1正反序，仍是原选中第4轮/FP16/50/200/500/5，独立timing_gf_b1_recheck_20261224输出。运行冲突仅停止自身进程组，错误/正常/TERM/INT尝试恢复旧模式，不支持独占则不开跑；进程切换空隙可能被抢先占用，等待而非混跑，不冒充全队列调度预留。计算独占不限制Xorg图形访问，已记录约4MiB基线。16项本机/服务器Python3.8 CPU检查通过，44引用与native树SHA核对；小Git包部署到冻结仓库外/home/fb/src/paper/gazelle_gpu_watch/20261224_v1，发布ef0ef56，B/L仍247c7d9/8560767不变，没有push/大文件同步。GPU2当前仍有他人计算任务，root安装、实际独占支持与监控启动待用户终端sudo动作；助手未改模式或启动GPU。当前一步复合命令、部署及检查见 `cscwd_router/results/gazespot_router_v1/gpu_watch_v1/20261224_v1/README.md`。

**ViT-L GF B1复核完成与B/L最终汇总（2026-12-21）**：正反序20:11完成，3份小JSON经SSH直连Git回本机（服务器51ed939、本机827d062），新增6000与原6000延迟样本、吞吐聚合、同物理GPU3/权重/输入/源码/协议和旧报告SHA均审核通过。dense两序44.403/44.162ms，跨度从原26.27%降至0.54%；C/A1.1088×、两序1.1111×/1.1066×，原大漂移未复现；原名义1.2262×保留标注，新旧不替换不混合。C/B0.9948×近持平且略慢，没有明显B1 token剪枝时间收益。复核审核 `cscwd_router/results/gazespot_router_v1/L_GF_B1_RECHECK_REVIEW_20261221.md`。下一步B/L证据汇总已实际完成 `FINAL_REVIEW_20261221.md` / `FINAL_RESULTS_20261221.json`：支持完整L+Router为第4章研究主模型，B为较小骨干对照；以定位保留、约26.13% MACs减少、B8约1.25×系统加速为依据，保留VAT AP−2.04pp、显存略增和B1剪枝收益不足。首轮必需矩阵已齐，当前不新增GPU任务；B原GPU2仍被其他作业占用，B1同卡复核为待空闲可补项，不跨卡拼表或继续搜索。

**ViT-L GF B1独立复核已启动（2026-12-21）**：用户nohup启动同GPU3复核，队列4035600、正序子进程4035601，19:56北京时间核查运行90秒，L工作树8560767、CUDA3/OMP4、FP16/50/200/500/5正确。GPU3仅本次任务、ggsf/sasa/RawDim1024正常构建、日志无异常；34源码/执行commit/native树、原GF第3轮summary/预检及同B1输入SHA匹配。当前0/2完整单元，使用独立timing_gf_b1_recheck_20261221目录，原八单元与结论全保留，不重复启动。核查 `cscwd_router/results/gazespot_router_v1/L_gf_b1_recheck_startup_20261221.json`。助手仅核元数据/源码与进程，不重复读大权重或新增forward；两单元完成后再核实际raw样本、输入/token及新旧漂移，不能先宣称单帧幅度已经稳定。

**ViT-L效率完成、回传与审核（2026-12-21）**：8单元/24组A/B/C于18:02北京时间全部结束，10份小JSON经SSH直连Git回本机（服务器5066052、本机a2c140f），24000原始latency样本、吞吐持续时间/中位数、token图、输入/权重/源码/选模与GF→VAT/冻结来源均审核通过。GPU3 UUID87edac17、FP16/50/200/500/5、每图1人/512²/完整forward，预处理/H2D在外；GPU独占、主机共享条件保留。B8 C/A加速GF1.2478×/VAT1.2565×，延迟−19.86%/−20.41%，吞吐+24.82%/+25.61%；C/B为1.2862×/1.2915×，两序方向一致且跨度小。VAT B1 C/A1.1300×（C/B近持平）；GF B1 dense正反序跨度26.27%、正序repeat中位56→44ms，名义C/A1.2262×暂不作稳定幅度结论。B8 C peak allocated比A高35.787MiB（约1.87%），没有显存收益。结合约26.13% MACs减少、GF Avg/Min L2+0.36%/−0.72%、VAT L2−3.04%但AP−2.04pp，支持完整L+Router作为第4章研究主模型，保留单帧稳定性/AP/显存限制，非全面无损。审核 `cscwd_router/results/gazespot_router_v1/L_TIMING_REVIEW_20261221.md`。下一步仅交接同GPU3 GF B1正反序独立复核，不改权重/协议、不覆盖旧结果，目录/日志尚不存在；助手未启动，B原GPU2仍占用不跨卡拼表。

**ViT-L真实计时已启动并核查（2026-12-21）**：用户nohup启动3卡L timing，队列3935715/首个GF B1正序进程3935717，15:40北京时间快照运行215秒，实际L工作树8560767、CUDA3/OMP4、FP16/50/200/500/5正确；GPU3只有本次任务，完整ggsf/sasa/RawDim1024已构建、日志无异常。GF第3轮/VAT第1轮与已审accuracy/complexity同源request，五类引用文件SHA、34源码/原生DINOv3、标注及每数据集8张输入SHA核对通过。当前快照0/8完整单元，尚不能审核原始计时样本或判断加速；保持单队列运行，不重复启动。核查 `cscwd_router/results/gazespot_router_v1/L_timing_startup_review_20261221.json`。其他GPU仍有任务，主机共享条件保留；全部完成后Git回传原始小报告，核对B1/B8正反序、24000 latency样本、吞吐及显存，再作L效率/主模型结论。助手只读检查，没有新增forward或启动GPU任务。

**ViT-L计算量完成、回传审核与计时交接（2026-12-21）**：用户nohup的CPU统计六单元完成、无异常，四份小JSON经SSH直连Git回本机（服务器2f4025b、本机e7b3275）。GF A/B/C GMACs=`368.967500288/369.305142784/272.542549504`，VAT=`368.973039744/369.310682240/272.548088960`；C比A减少26.1337%/26.1333%，比B减少26.2013%/26.2009%。Router增加594177参数、0.337642496 GMACs，K50参数量不减；前12层1029、后12层517 tokens、完整任务模块保留。六个绝对MACs与独立整数公式、fused SDPA QK/AV、算子求和、token图/参数及accuracy同源request均审核通过；34源码/native/权重SHA一致，冻结L代码8560767不变。审核 `cscwd_router/results/gazespot_router_v1/L_COMPLEXITY_REVIEW_20261221.md`。3卡空闲RTX3090/UUID87edac17，GF/VAT各8张真实train RGB/GT头框SHA/PIL verify通过，B1为B8首项，8份新计时JSON及日志不存在。当前只交接用户nohup执行3卡L B1/B8正反序完整forward计时，FP16/50/200/500/5，助手未启动；其他GPU有任务，主机共享条件登记。L实际加速与显存仍待测量，不从26.13% MACs推算时间，B1同卡复核也仍待2卡空闲。

**ViT-L A/B/C精度完成、回传审核（2026-12-21）**：GF/VAT六个FP32/batch4/rate1完整test单元完成，10份小JSON经服务器私有ref/SSH直连Git回本机（服务器89e4052、本机9b098de），逐份bytes/SHA一致，PT/gzip留服务器。A无Router且任务状态匹配历史完整权重，B/C任务状态相同、六模型实际骨干状态相同；C逐查询复现训练选中GF第3轮/VAT第1轮输出，最大差0。真实查询身份/GT、坐标L2、全部VAT分数AP及聚合通过，最大聚合差GF7.77e-16/VAT5.55e-15。GF A/B/C AUC=`0.960905053/0.957812073/0.959638772`、Avg L2=`0.093349625/0.099995610/0.093682214`、Min L2=`0.038234786/0.043137471/0.037961381`；VAT AUC=`0.944350305/0.933849637/0.947309629`、L2=`0.091403247/0.093426350/0.088621146`、AP=`0.912724881/0.839089743/0.892322609`。C比A GF Avg L2+0.36%/Min L2−0.72%，VAT L2−3.04%但AP−2.04个百分点；保留AP代价，不把A/C差异全归因剪枝。34源码/native/选模来源及独立CPU严格模型加载通过。审核 `cscwd_router/results/gazespot_router_v1/L_ACCURACY_REVIEW_20261221.md`。下一步只交接用户nohup执行L CPU算量，两份complexity输出和新日志不存在；助手未启动。L计算减少比例与B1/B8时间尚待实测，不能沿用B/旧CSCWD数字，第4章最终主模型选择仍待效率。

**L A/B/C精度已启动并核查（2026-12-20）**：用户3卡nohup启动，队列3660731、GF子进程3660733＋8worker，实际cwd为L工作树8560767、CUDA3/OMP4、FP32/batch4/rate1正确；ggsf/sasa、RawDim1024，GF A dense首批test正常（batch0/1196），临时预测gzip写入、无异常。34份源码/native树/预检和GF第3轮/VAT第1轮权重来源匹配；当前0/6完整单元，临时gzip不作指标。核查 `results/gazespot_router_v1/L_accuracy_startup_review_20261220.json`。保持GF A/B/C→VAT A/B/C单队列，完成后Git回传并核同权重预算/逐查询聚合，再逐步交接L算量与效率；不重复启动。

**B计时与L VAT完成、回传审核（2026-12-20）**：两任务均结束，B8份计时＋2份整合审核、L VAT5份报告经SSH直连Git回本机（B服务器8b50e0c/本机3759b68；L服务器94e1f22/本机4410852），15文件SHA一致，大工件留服务器。B完整来源/协议/24000 latency样本及吞吐聚合通过，C比A B8加速GF1.1255×/VAT1.1333×，延迟−11.15%/−11.76%，peak allocated反而约+26.4MiB；GF B1 dense正反序跨度33.62%，名义加速不作稳定结论，VAT B1近持平。L VAT8 Router逐位不变、57任务tensors/buffers每轮更新，按rate6 L2选第1轮；该checkpoint rate1 AUC/L2/AP=`0.947309629/0.088621146/0.892322609`，31978查询（20655内），GT点覆盖0.965190027。18工件SHA、65初始共享tensors、选中权重、身份/GT、坐标L2/全部分数AP及聚合核验通过（最大差4.33e-15/AP差0），独立CPU恢复通过。第6轮采样AP更高未拼列。原整合audit漏导入FORMAT，外部wrapper补齐报告常量后完成全检查；一行永久修复独立分支600b4dc未部署以保留旧指纹。报告 `TIMING_REVIEW_20261220.md`、`vat/vitl/seed0/20261219_vitl_v1/REVIEW.md`。GPU2当前被其他任务占用，B1同卡复核待空闲；空闲GPU3当前只交接L A/B/C完整精度（FP32/batch4、rate1、GF选第3轮/VAT第1轮、B/C同权重），eval目录/日志不存在，助手未启动。L算量与效率后续逐步测量，最终型号结论仍待L对照。

**B计时已启动并核对首单元（2026-12-20）**：用户手动启动2卡B timing，队列3578802；16:06核查时GF B1正序已完成、反序子进程3579517运行。原B源码247c7d9、实际cwd/CUDA2/OMP4、FP16和50/200/500/5协议核对，GPU2仅计时进程、UUID正确，无报错。首JSON A/B/C各5 repeats/1000个latency样本及throughput时长重聚合通过，实际B12层token图、同accuracy/complexity权重及输入request匹配。当前1/8单元，不从首单元数字下最终加速结论；原始8份JSON待完成后Git回传。L VAT3卡正常首轮采样test（到batch1200/1366），保持现有两任务，主机共享条件保留。检查只读小JSON/进程/GPU状态，不新增模型前向；记录 `results/gazespot_router_v1/timing_startup_review_20261220.json`。下一步等待完整B计时与L VAT，按原计划审核，不重复启动。

**ViT-L VAT启动核查与B计时2卡交接（2026-12-20）**：用户已在3卡启动L VAT8，主进程3575031＋8worker，首轮K50日志batch1000/5661、loss0.445305，无异常。initial.pt与本次新L-GF选中第3轮checkpoint逐tensor比较，65个共享tensors全同，仅新增5个in/out；完整ggsf/sasa、block11、K50和固定骨干/Router、LR0/1e-5/1e-3、无联合更新策略匹配。initial SHA `e37a4e3301b563070f67266c3631de1ac7e78c185b7672ea7005cfa58be941e7`，manifest SHA `aa81353aa89eb12d44faa0da25e2099141d2791dc76939c13935e28f1215d69b`，核查 `results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/startup_review.json`；真实训练后Router逐位不变待epoch checkpoint。用户同时指定空闲2卡做B效率，SSH确认RTX3090 GPU2无计算进程，B原247c7d9源码/选中权重/数据与已审accuracy/complexity request相同，B1为B8首项，8张/数据集输入SHA/PIL verify通过，8计时JSON与新GPU2日志不存在。当前只交接用户手动nohup的B timing（GF/VAT、A/B/C、B1/B8、正反序、FP16，50/200/500/5）；助手未启动。2卡独占但主机与3卡L训练共享，负载条件已记录。交接 `results/gazespot_router_v1/TIMING_HANDOFF_20261220.md`，等待启动后检查，不预设加速。

**ViT-L GF完成、回传与审核通过（2026-12-20）**：GF support3＋任务5全部完成，按K50完整test Min L2选任务第3轮，AUC/Avg L2/Min L2=`0.959638772/0.093682214/0.037961381`，4,782查询、512空间patch、GT点覆盖0.941843362。6份小JSON/MD经服务器私有ref/SSH直连Git回本机（服务器84edd84，本机469fc33），PT与预测gzip留服务器。初始化53共享任务tensors逐值继承；support每轮仅改12个Router tensors，任务5轮Router不变、52个任务tensors/buffers更新。单checkpoint选模、20项工件SHA、4,782身份/GT与坐标L2重算/指标聚合通过，最大差7.77e-16；第4轮AUC/第5轮Avg L2虽更好仍不拼接。独立完整L CPU严格加载、优化器恢复及65共享tensors→VAT/仅新增5个in/out结构继承通过，未执行新forward或GPU任务。34份L源码/commit/native与启动/预检来源匹配。审核 `results/gazespot_router_v1/gazefollow/vitl/seed0/20261219_vitl_v1/REVIEW.md`。下一步只交接3卡L VAT8、固定骨干/Router、K50、任务LR1e-5/inout1e-3、batch4/任务累积8，不用历史VAT初始化、不启用Router联合更新；目录/日志未存在，助手未启动。L A/B/C精度—算量—B1/B8时间及第4章结论仍待后续测量。

**ViT-L GF已启动并核对初始化（2026-12-19）**：用户3卡nohup启动GF3+5，主进程2896824及8个数据worker，support第1/3轮、K25，18:32日志batch1850/28365、loss1.783445，未见异常。initial.pt与指定完整GazeSpot-L GF权重逐tensor核对，53个共享任务tensors全部相同，仅新增12个Router tensors（594177参数），GGSF/SASA完整；配置ggsf/sasa、block11、seed0、batch4/任务累积8和冻结policy符合。初始context/config/fingerprint、预检/34份源码/native/骨干/数据SHA通过；initial SHA `a5921c58a51414fb171024a9d94cf6803601a93ac16cd20db3b174fbab4ce7e7`，manifest SHA `ca462b1a2d3cb169900ea79f5df937c49744e71f1d785b60e2769dfb9dc6828f`。核查 `results/gazespot_router_v1/gazefollow/vitl/seed0/20261219_vitl_v1/startup_review.json`。首轮checkpoint未生成，当前不声称训练后tensor变化已经核验；阶段实际更新/冻结待checkpoint核对。保持当前单一GF任务运行，完成审核后再启动VAT，无新L正式精度或速度结论。

**ViT-L GPU前向预检完成并审核（2026-12-19）**：用户3卡nohup启动的完整L GF/VAT前向均正常完成。K100相对同任务权重dense的热图/GGSF空间门/SASA权重及VAT in/out最大误差均0（atol2e-5/rtol2e-4），GGSF/SASA hook各1次；K50实际前12层1029、后12层517 tokens，512空间patch＋5特殊tokens、输出5/11/17/23、64×64热图。CPU/GPU权重/数据/源码逐项一致，34源码及native树SHA通过；两份小JSON已SSH直连Git回传审核（服务器c316b37，本机031b32b），报告SHA `1cdbc2b173025b7d3e1e65fd16d199e191bc4ec6a6fd8f25d1edc4287ed5fb15`。原B工作树仍247c7d9；3卡依据实际PID2891946环境及nvidia-smi核对。核查 `results/gazespot_router_v1/preflight/20261219_vitl_v1/GPU_REVIEW.md`。只是生成输入工程检查，无新L精度/速度。下一步仅交接3卡GF support3＋任务适配5（batch4、任务累积8，骨干冻结，任务阶段Router固定），新工件/报告目录及日志均不存在；助手未启动训练，VAT待GF完成审核。

**ViT-L CPU预检完成并审核（2026-12-19）**：用户nohup启动后日志PREFLIGHT COMPLETE。实际完整L GF/VAT任务53/58 tensors严格加载、无新增keys，ggsf/sasa、维度1024、输出5/11/17/23、当前骨干冻结均确认；GF train/test113458/4782、VAT rate6为22641/5461，四份标注SHA及首项3×512×512 RGB通过。34份源码/commit/本机L工作树、原生DINOv3和三份权重SHA一致。两份JSON经服务器私有ref/SSH直连Git回本机（服务器d505626，本机84ef741），原始报告SHA `db4b8ef2a745df08228e9e01db24294e53c722e87e8363e8f5a2a8b41baf6c29`；未下载PT，B工作树仍247c7d9。核查 `results/gazespot_router_v1/preflight/20261219_vitl_v1/CPU_REVIEW.md`。本步未执行forward，不是新L精度或耗时结果；下一步只交接用户nohup在3卡做完整尺寸dense/K100和K50前向预检，GPU共享只用于工程检查，正式计时仍等独占。

**ViT-L第二轮准备完成（2026-12-19）**：用户要求等待独占计时期间先推进L，范围扩为L seed0 GF→VAT。SSH确认完整L历史GF/VAT权重分别位于`train_gazefollow_vitl_sasa_ggsf/2026-03-22_13-49-56/epoch_14.pt`、`train_vat_vitl_sasa_ggsf/2026-03-25_14-35-38/epoch_7.pt`，SHA/任务schema核对，含GGSF/SASA，无Router；外部骨干SHA匹配seed0 L。新增size适配覆盖构建、严格配置与迁移、预检、训练、评测和24层token审核，25项本机检查通过（生成输入的小型原生DINOv3，不是完整L实际结果）。纯代码分支`codex/gazespot-router-vitl`/`8560767`通过10KB SSH Git bundle同步至独立服务器工作树`/home/fb/src/paper/gazelleV1_gazespot_vitl`；共享原有native/checkpoints/experiments，不下载大文件，不改`gazelle/`。原B服务器工作树仍为`247c7d9`，防止改变B未完成计时的源码指纹。L沿用GF3+5/VAT8、ggsf/sasa、固定骨干/任务阶段Router，L batch4/任务累积8、block11后稀疏、输出5/11/17/23。当前只交接CPU结构/数据预检`20261219_vitl_v1`的单条nohup，尚未启动任何L预检/训练/评测；报告 `results/gazespot_router_v1/VITL_HANDOFF_20261219.md`。B1/B8计时仍待独占GPU。

**计算量完成、回传与审核（2026-12-19）**：用户nohup启动的CPU复杂度统计已完成，GF/VAT A/B/C共六单元。GF GMACs=`112.620177920/112.890646016/83.852430848`，VAT=`112.625717376/112.896185472/83.857970304`；C相对原dense A分别减少25.5440%/25.5428%，相对同权重B减少25.7224%/25.7212%。Router增加463105参数、0.270468096 GMACs；前六层1029 tokens、后六层517，完整任务模块保留。六单元绝对MACs与独立整数公式、attention QK/AV、算子求和、参数、request/权重/源码SHA均通过；4份小JSON经SSH直连Git回本机（服务器6eae518，本机3d9353e），PT和预测gzip留服务器。报告 `results/gazespot_router_v1/COMPLEXITY_REVIEW_20261219.md`。下一步B1/B8正反序完整forward计时；17:52检查时四张3090均有其他任务，3卡也占用，须待可独占GPU。没有终止他人任务或自动启动新实验；25.54% MACs减少不等于实际加速，第4章主模型判断仍待计时。

**A/B/C精度完成、回传与审核（2026-12-19）**：六组rate1/FP32/batch16复评全部完成，10份小JSON经SSH直连Git回本机（服务器a037b9a，本机9b2842a），权重与预测gzip留服务器。GF A/B/C AUC=`0.957619459/0.951163420/0.956257087`、AvgL2=`0.102226584/0.114315823/0.103449469`、MinL2=`0.043668964/0.053826220/0.044907124`；VAT A/B/C AUC=`0.940229789/0.932658490/0.939373860`、L2=`0.099020201/0.103984806/0.100359675`、AP=`0.886798682/0.837507860/0.871406018`。A无Router且任务权重逐值匹配历史完整模型，B/C任务权重及三者骨干权重完全相同，C逐查询复现训练结束输出（最大数值差0），六组身份/GT与指标聚合通过，最大聚合差4.22e-15。C相对A：GF AvgL2+1.20%、MinL2+2.84%，VAT L2+1.35%、AP-1.54个百分点，负结果保留。B是适配过的同权重K100控制，不能称原始dense，A/C差异不全归因剪枝。报告 `results/gazespot_router_v1/ACCURACY_REVIEW_20261219.md`。下一步只交接CPU MACs/FLOPs与参数统计，报告及日志不存在；没有自动启动统计或GPU计时。

**A/B/C精度复评已启动（2026-12-19）**：用户手动启动GPU3 accuracy，队列脚本2748752、首个GF子进程2748754。SSH确认已进入GF原完整dense单元，日志 `TEST batch=0/299 persons=16 keep=1.0`，ggsf/sasa正常构建，首批完成未见异常；A的逐查询临时gzip已创建，当前无已完成单元JSON。按FP32、batch16、rate1依次执行GF A/B/C→VAT A/B/C。启动核查 `results/gazespot_router_v1/accuracy_startup_review_20261219.json`。下一步保持此单一任务运行，六单元完成后回传并核对相同权重/预算与逐查询聚合；当前不测计算量或耗时，不启动重复任务。

**A/B/C统一精度交接（2026-12-18）**：用户要求进入下一步，SSH确认GF第4轮/VAT第2轮选中权重、历史完整dense参照和预检SHA均匹配，源码无差异，两个evaluation目录及日志均不存在。只交接GPU3、FP32、batch16、rate1完整test的六个单元（GF A/B/C→VAT A/B/C）；A无Router，B/C保持同checkpoint仅改K100/K50预算。命令见 `results/gazespot_router_v1/RUN_SERVER.md`，日志 `/tmp/gazespot_router_abc_accuracy_gpu3_20261217_v1.log`。本机bash语法核对通过，助手未启动评测；待用户nohup启动后SSH核对，算量和真实耗时不并入本步。

**VAT完成、回传与审核通过（2026-12-18）**：VAT固定骨干/Router、K50共8轮完成，按rate6采样test L2选第2轮。该checkpoint的rate1完整test AUC/L2/AP=`0.939373860/0.100359675/0.871406018`，31978查询（画内20655/画外11323），GT点覆盖0.959331881。5份小JSON/MD经SSH直连Git回本机（服务器结果3afefcb，本机导入cdef308），不经GitHub，权重与预测gzip留服务器。18项工件SHA、65个GF共享tensors初始继承、8轮Router逐位不变及每轮57个任务tensors/buffers更新均通过；单checkpoint与rate6/rate1口径核对、31978查询身份/GT、坐标L2及全部分数AP重算通过，最大聚合差4.16e-17、AP差0。独立严格加载与优化器恢复通过；本机34份源码、执行commit和原生DINOv3镜像SHA匹配。采样AP第7轮较高，但正式AP仍来自L2选定第2轮，不拼接最佳列。报告 `results/gazespot_router_v1/vat/vitb/seed0/20261217_v1/REVIEW.md`。下一步A/B/C统一精度、算量和B1/B8计时；本次未启动新评测，尚不能判断第4章主模型价值。

**VAT已启动并核对GF继承（2026-12-18）**：用户在GPU3手动启动VAT8轮，主进程1416070，当前第1/8轮batch50/1416、loss1.379020、K50，未见异常。initial.pt与本次GF选中第4轮checkpoint逐tensor核对，65个共享tensors全部一致，仅新增5个in/out tensors；ggsf/sasa等完整配置继承、fingerprint及源码匹配。固定骨干/Router、Router LR0、任务LR1e-5/inout LR1e-3、无Router联合更新，train/test选模rate6、最终rate1。initial SHA `4880c725b49e3f60755449dca96a61332154db085a14828bf68ff2669d4003b7`，manifest SHA `d371d6941c2f0becd1bc941eb0401b2d251bf62c7ad8557d83bbbe0a399330db`；核查 `results/gazespot_router_v1/vat/vitb/seed0/20261217_v1/startup_review.json`。首个epoch尚未提交，实际Router逐位不变检查待checkpoint产生后执行；当前不作VAT精度/AP结论。下一步保持该任务运行，完成后审核选模、rate1逐查询结果及冻结状态，勿重复启动。

**GF完成、回传与审核通过（2026-12-18）**：GF support3＋任务适配5轮完整结束，按K50完整test Min L2选任务第4轮，AUC/Avg L2/Min L2=`0.956257087/0.103449469/0.044907124`，4782查询、保留512空间patch、GT点覆盖0.943540540。8份小JSON/MD通过服务器私有结果ref直接Git fetch回本机（结果提交f8a9279，本机导入db10cc7），不经GitHub，不下载权重或预测gzip。20项工件SHA、单checkpoint选模、4782查询身份/GT与坐标L2重算/指标聚合均通过，最大聚合差2.22e-16。support每轮只改12个Router tensors；任务五轮Router始终不变，GGSF/SASA等52个任务tensors/buffers正常更新。独立严格加载及65个GF共享tensors→VAT、仅新增5个in/out tensors的CPU结构迁移通过；没有自动启动VAT。报告 `results/gazespot_router_v1/gazefollow/vitb/seed0/20261217_v1/REVIEW.md`。下一步只交接GPU3固定骨干/Router、K50的VAT8轮；A/B/C统一精度/算量/耗时与论文主模型价值仍待验证。

**GF训练已启动并核对初始化（2026-12-17）**：用户在GPU3手动启动GF3+5，主进程870607；SSH确认support第1/3轮推进至batch100/7092，loss2.402448、K25，未见异常。manifest为ggsf/sasa、seed0、batch16，初始化为指定完整GazeSpot-GF。只读加载initial.pt与原权重逐tensor比较，53个共享任务tensors全部一致，仅新增12个Router tensors；initial配置/fingerprint、预检SHA和当前源码均匹配。initial SHA `465f2ee64cacf9621d4897f50c53f1aab1bd9494f22477507a7274dfe66179e1`，manifest SHA `9e897e51de0455f41d9fc929805f999d410e8d976c9578b173b3c49f3c066460`。核查位于 `results/gazespot_router_v1/gazefollow/vitb/seed0/20261217_v1/startup_review.json`。首个support epoch尚未提交，实际阶段tensor变化核对待checkpoint产生后执行；当前没有新精度或效率结论。下一步让GF继续运行，勿重复启动，完成并核对后再交接VAT。

**GPU3前向预检通过（2026-12-17）**：用户指定3卡并手动启动，SSH确认日志PREFLIGHT COMPLETE。实际完整GazeSpot-GF/VAT权重下，K100相对dense的热图、空间门、SASA层权重及VAT in/out最大绝对误差均0（atol2e-5/rtol2e-4）；GGSF/SASA hook各触发1次。K50保留512空间patch＋5特殊tokens，前六层1029、后六层517，四层输出索引2/5/8/11，热图1×64×64。CPU/GPU报告中的数据、骨干、任务权重与源码均一致；当前源码及原生DINOv3树SHA核对通过。预检报告SHA `12405477ea77015a44db66667080039e4c1b65cf7c1c1eab243b4e35b2bd27ce`，本机核查 `gpu_preflight_review_20261217.json`。这是随机输入的工程前向检查，不是精度或耗时结果。下一步只交接GPU3 GF support3＋任务适配5轮，run_id=20261217_v1，目录与日志尚不存在；VAT等待GF完成核对后再交接。

**CPU预检重试通过（2026-12-17）**：用户手动启动 retry1 后，SSH确认进程已正常结束、日志PREFLIGHT COMPLETE。完整GF/VAT任务权重53/58 tensors严格加载成功，均为ggsf/sasa、无新增任务keys，当前骨干冻结；GF train/test=113458/4782、VAT rate6=22641/5461，标注SHA与seed0一致，首项RGB均为3×512×512。报告源码35项无差异、原生DINOv3树SHA匹配。报告服务器路径 `cscwd_router/results/gazespot_router_v1/preflight/20261217_v1/preflight_cpu.json`，SHA `7e28464034e1594d43636411b41c63908f2fec22f5036595a90402727f61c9d9`；本机核查 `cpu_preflight_review_20261217.json`。本步未做模型forward或精度/速度评测；下一步全尺寸dense/K100一致性及K50 token前向预检，当前四卡均有计算进程，待用户指定可用或允许共用的GPU。

**CPU预检首轮失败与修复（2026-12-17）**：用户手动启动后，助手SSH确认首轮在骨干加载处退出：旧 `torch.load` 未指定 CPU 映射，CUDA 标记权重在隐藏GPU环境下无法恢复，未生成预检报告。新增独立 `gazespot_backbone.py`，使用 `map_location="cpu"`、`weights_only=True`、`strict=True`，继承原 dense/sparse 前向，不改 `gazelle/`。新增CUDA标记权重回归，27项本机检查通过。代码经独立纯代码分支 `codex/gazespot-router-cpu-load` 推送，服务器已快进至 `247c7d9`，与本机文件SHA核对一致；助手没有重启实验。首轮失败日志保留，下一步由用户用独立 retry1 日志手动重跑 CPU 预检。核验报告 `cscwd_router/results/gazespot_router_v1/cpu_load_fix_local_checks_20261217.json`。

**执行交接更新（2026-12-17）**：常规服务器状态、文件与日志由助手直接通过 SSH 只读检查；仅需运行实验时，每次给用户当前一步的完整 nohup 后台命令，收到结果并核对后再继续。已实查服务器停在 `4162da7`，尚无本次入口；四张3090均有计算进程。完整GF/VAT历史权重存在，含53/58个任务tensors及GGSF/SASA；已记录SHA，当前骨干与四份数据标注SHA匹配seed0。旧权重没有model_config或骨干状态，历史骨干来源与冻结状态仍不能从中恢复。未修改服务器文件、未启动forward/训练/评测；详见 `cscwd_router/results/gazespot_router_v1/server_status_20261217.json`。

**Git代码同步完成（2026-12-17）**：按用户授权，服务器从 `4162da7` 快进到已在远端的 `0bbc67a`；25份实验/依赖源码与清单的SHA和本机一致。147个同名未跟踪旧结果/图件与入站内容完全相同，更新前移入同级备份目录，更新后逐文件核对原路径及备份内容一致；服务器tracked工作区干净，其他未跟踪工件保留。没有启动forward或实验。含服务器核查元数据的两份后续文档提交被自动审批拒绝push，留本机；不影响实验代码同步。receipt见 `cscwd_router/results/gazespot_router_v1/server_sync_20261217.json`。

独立于 CSCWD `none/raw_concat + Router`，只做 DINOv3 ViT-B/16、seed0、GF→VAT。新增 `gazespot_*` 训练、严格权重加载、迁移、服务器预检、A/B/C 精度/计算量/原始 GPU 计时和 CPU audit；显式 `ggsf/sasa`，骨干始终冻结，GF support3＋任务适配5，VAT 固定 Router 8 轮。`gazelle/`、旧方法/命令/结果未改。26 项本机工程检查通过，小型原生 DINOv3 的 GF/VAT K100 与同任务权重 dense 输出误差为 0；不作为真实精度/速度结果。完整历史 GazeSpot 权重当前存在性、SHA/内部来源与真实 GPU 结果仍待服务器确认。本机不启动远程任务、不 push。配置与状态见 `cscwd_router/results/gazespot_router_v1/README.md`，完整手动命令见同目录 `RUN_SERVER.md`，核验记录见 `local_checks.json`。下一步由用户预检、GF→VAT 训练和 A/B/C 评测，回传小报告后继续核查并判断第 4 章主模型价值。

## 当前目标

在冻结的 DINOv3 ViT-B/16、ViT-L/16 多层表示上做 gaze-conditioned spatial routing：中层联合场景、头部外观和相对几何预测 support，后段只处理选中 patch，多人 max-union 共享 sparse suffix，未选位置回填以维持完整解码网格。**新贡献是人物条件化计算分配；DINOv3 和多层表示作为沿用的基础配置。** 2026-11-24按用户决定，将重点改为近期强方法的精度—成本比较，Mi ECCV2026为精度参照，TextGaze/OmniGF为可获取官方权重的推理对照；保留GazeLLE既有结果，不新增dense训练，旧matched dense保留原协议。

执行状态见 `cscwd_router/implementation_plan.md`；行文逻辑与三稿边界见 `cscwd_router/latex/PAPER_STORY.md`、`PAPER_REVIEW.md`；写作会话入口为 `cscwd_router/writing_prompts/README.md`；旧实验接力提示词保留在 `cscwd_router/codex_prompt.md`。旧 DINOv2 T1–T6 记录保留，不自动变成 DINOv3 的新命令。

当前收口清单为 `cscwd_router/PRE_SHUTDOWN_PLAN.md`：两条B消融、四组主模型/单人效率/K100、多人精度/效率和真实图均已回传。scene-head已停止；确定范围的GPU实验全部完成。多人效率见 `cscwd_router/results/W10_MULTI_EFFICIENCY_REVIEW.md`，不作稳定多人K50加速结论。效率主比较为本文K100/K50，不再安排新的第三方测速；较强相关方法保留为文献精度参照。接下来本机论文写作与排版，历史命令不重跑。

**W11维护前资产与GOO完成（2026-11-25）**：104个权重/预测/原图/标注工件及2,146张GOO test RGB已同步本机，约6.09GB；331份DINO原生Python源码、SHA清单及离线重绘/重新聚合检查齐全，入口`cscwd_router/results/OFFLINE_WRITING.md`。既有GF权重零样本测试GOO，无训练或目标域选模型；GPU0/1四单元均完成并经`34c9aa8`回传。本机/服务器各3项测试、32份源码SHA及全部2146查询核对通过。Router-B AUC/L2=0.896435/0.178415，Router-L=0.895270/0.173924；同协议官方B=0.901678/0.172190、L=0.900474/0.173867。未超过同协议官方；单独表6保留文献强方法，不作GOO SOTA结论。下一步直接使用本机资产写作，无新GPU任务。

**W12-P GOO迁移依据（2026-11-25）**：核实Mi ECCV论文的GOO0.977/0.092经过目标域轻量微调，不能与现有零样本直接排序。官方oneshot训练2,450张、test2,146张，原图路径交集0，训练头框全部有效；SHA与计数见`results/gooreal_transfer_feasibility.json`。`GOOREAL_TRANSFER_PLAN.md`记录GF→GOO、冻结骨干、K50、seed0、仅train/test的建议配方及分组表格。本次未启动迁移训练、未产生训练后指标；下一项可直接使用该官方训练划分适配Router/decoder。

**W12-G GazeLLE协议确定（2026-11-25）**：按用户要求核对正式正文11页、独立附录10页及官方代码。GOO使用GF训练模型直接测试、无微调；附录只有§15/Fig9定性图，没有GOO训练或完整测试划分/头框处理配方。当前保留已完成的四个零样本单元，GOO迁移训练不执行，W12-P配方保留为历史备选。正式PDF已存`latex/reading_gazelle/`，依据与当前实现对应见`GOOREAL_PROTOCOL.md`和`results/gazelle_goo_protocol_sources.json`。表6维持零样本分组及文献/复测区分，下一步继续本机写作，无新GPU任务。

**W13写作会话交接（2026-11-25）**：三份完整提示词及共享事实表已写入`cscwd_router/writing_prompts/`。中文稿输出`latex/chinese/`，英文按用户指定输出`latex/ieee_template/IEEEtran/`，方法图输出`latex/figures/method_design/`，均相对于`cscwd_router/`。中文按章讨论并记录人工确认，方法图生成实际AI草案和PPT重绘规范，英文在中文整体确认后推进全稿翻译/润色/编译。三输出根和21个来源入口核对通过；本次仅准备提示词和目录，未开始正文或生成图片。下一步按`writing_prompts/README.md`的启动句开启专用会话。

**W13-S写作风格补充（2026-11-26）**：三份写作提示词与共享交接共4份文件已加入重要风格约束：进展直接写完成内容、结果、下一步；正文、英文润色及图注采用准确直接的表达，具体讨论放各自工作记录。下一步使用更新后的提示词开启三个专用写作会话。

**W14-P VAT AP优化方案（2026-11-26）**：核对B/L迁移in/out初始LR均1e-3、8轮cosine，官方默认1e-2；现有两组L2选模均取第1轮，完整test AP为0.883183/0.891592。本地逐查询重聚合一致；历史采样AP最高B第4轮0.890810、L第5轮0.904636。`cscwd_router/VAT_AP_OPTIMIZATION_PLAN.md`明确先保护当前定位，冻结共享路径及inout_token，只适配inout_head并用固定特征缓存比较LR，后续再按结果推进token小步适配。数据见`results/vat_ap_planning_20261126.json`。今晚仅计划与CPU分析；下一步11月27日服务器开机后实现入口并跑AP专项。

## 工作约定

- 新代码只放 `cscwd_router/code/{data_prep,stag,scripts}/`，`gazelle/` 只 import 不改。
- 本机实现/必要检查；服务器 `fb@3090.lab` 由用户手动跑。仓库 `/home/fb/src/paper/gazelleV1`，Python `/home/fb/anaconda3/envs/py310/bin/python`。
- backbone 冻结；GazeLLE 官方 checkpoint 用于 DINOv2 基线和已有适配，DINOv3 分支分别登记自身 dense 初始化。纯 RGB、真实头框；routing 是单帧计算分配，无跨帧时序。
- 小 JSON/MD 经 Git 回传；大 NPY/PT 只留服务器，在 `cscwd_router/results/RESULT_PROVENANCE.md` 记路径和 SHA。只记录真实跑过的数字。
- 本机授权工作完成后由助手自动创建本地 Git commit，只 stage 本任务文件；push 与服务器运行不自动执行。

## 进展

**W10-C多人效率完成回传（2026-11-25）**：GPU0队列16:17结束，实际30.47分钟，六单元/18组测量/最终COMPLETE齐全，进程已退出。ac29d63→973143b经Git回传，重建request/同卡同权重/18组token图/汇总核对通过，本机9报告＋27源码SHA一致。N1/2/3共享K100延迟26.615/23.946/24.991ms，union24.140/24.109/27.723ms；union相对K100为1.1025/0.9932/0.9015×，相对独立K50为1.1201/1.0377/1.1439×。重复跨度最高30.44%，不写为稳定多人K50加速；N3 union相对独立快、相对K100慢。产出 `results/self_multi_timing_seed0/`、`W10_MULTI_EFFICIENCY_REVIEW.md`，表5已按真实值补齐。当前确定范围GPU实验完成，无新任务启动；下一步本机方法图、英文稿与排版。

**W10仅自身多人效率启动（2026-11-25）**：按用户授权，15:47在独占GPU0启动VAT-B N1/2/3×正反序六单元，三策略为同权重共享K100、逐人独立K50、max-union共享K50；不测官方模型、不重跑9个精度单元。新增入口通过9项CPU检查，服务器CPU预检经63b203a→e1aaefd回传，27份本机源码及原生DINOv3 hash/选中checkpoint一致。固定目录 `/home/fb/src/paper/gazelleV1_self_multi_timing`、代码63b203a，队列PID1719451，首个子进程1721399已占用GPU0执行N1 forward，卡上仅此计算进程；当前尚无完整计时汇总。完整nohup/日志/输出见 `RUN_SELF_MULTI_TIMING.md`。VAT-L单人效率早已完成，B8 K100/K50为181.8345/138.5573ms、加速1.3123×；当前GPU实验只余本多人队列。下一步完成后核对六单元并经Git回传、填表；运行期间不改固定目录源码。

**W9-A近期同会论文下载（2026-11-25）**：已下载两篇CSCWD 2025公开全文到 `latex/reading_cscwd_2025_2026/`：多人eye-contact/群体协作论文（HAL作者稿，6页正文＋1页封面）及视觉语言基础模型条件化适配论文（arXiv v3，6页）。出版方Crossref记录与PDF标题/作者/页数核对通过，首页渲染验收；保留原PDF、来源/版本/SHA、两条正式会议BibTeX与中文阅读指引。2026 DNE-Net已确认会议信息，但未找到公开全文，不计入下载。下一步先读基础模型论文的六页图表组织，再读多人注视论文的协作动机与热图/头框判定；没有启动GPU任务或改动方法。

**W8-A/B CPU复杂度与会议模板（2026-11-25）**：完整原生DINOv3 Router结构完成GF/VAT×B/L×K100/K50共8个CPU MACs单元，不加载权重或数据、不评精度/延迟。补齐通用计数器遗漏的CPU fused SDPA，3项算子检查通过，8单元与独立分阶段公式差值0；B/L MACs降低25.72%/26.20%，报告 `results/cpu_macs_seed0/`。效率主表按用户要求只比较本文K100/K50，K100明确为保留Router和多层解码器的同权重全token控制，不命名为官方GazeLLE。已查CSCWD 2027官网：英文、IEEE proceedings、总计6页（含图表/参考文献）；模板下载到 `latex/ieee_template/`，来源CTAN维护者IEEEtran1.8b，36个上游文件及原包SHA已记录。conference示例两次编译通过，1页Letter/10pt/双栏，Type1字体与目视验收通过。下一步多人独占计时及正式论文整理；建议协调连续1小时独占3090，估算30–45分钟。保留相关强方法，现有证据不作全局SOTA结论。

**W7-D训练收口与scene-only回传（2026-11-25）**：按用户同意于14:31停止scene-head及队列，进程组640838已无活动进程；原checkpoint保留。停止时scene-only GF已在11:23完成support3＋decoder5，VAT已在13:03完成8轮。两组小结果经e68eb93回传，25个工件、24份源码和9份本机报告SHA核对通过，逐查询重聚合差值小于1e-12，CPU配方/各自GF→VAT继承通过。GF AUC/Avg L2/Min L2为0.956205/0.101614/0.043444，VAT AUC/L2/AP为0.940565/0.100693/0.886334。表4保留scene-only、scene＋geometry、full三行；停止分支不作正式消融。产出 `results/w7d_ablation_scope_stop.json`、`w7d_scene_only_server_checks.json`、`W7D_ABLATION_REVIEW.md`。不再等待训练；下一步本机整理表图与行文，多人计时等待独占GPU。

**W7-C2真实图完成（2026-11-25）**：GPU1补充组也已完成并由c0e0cfb回传，两个三人案例的GT均在画内，包含实际support、独立/union mask与预测。两组各10案例、6张PNG/6张SVG，首批含画外案例，全部保留；本机SHA与目视检查通过。图片入口 `results/QUALITATIVE_FIGURES.md`，草稿已加图注。GPU0继续scene-only→scene-head恢复队列，末次检查decoder第2轮2450/7092 batch；多人效率仍待独占卡。

**W7-C恢复与真实图（2026-11-25）**：按用户授权GPU0已从scene-only decoder第2轮恢复（队列PID640838，子进程643229），之后自动接VAT和scene-head，训练目录c19ba93保持不变。GPU1首批10个真实案例、6张PNG/6张SVG已完成并由cf6d2ff回传；SHA与实际512/1024mask核对通过。新增全画内多人案例筛选，7项CPU检查通过，补充版本准备在GPU1导出；原图和全部画外量化查询保留。入口及日志见两份RUN_FINAL文档。

**W7-B两项任务结束（2026-11-25）**：GPU0四组同权重K100于11月24日23:59全部完成，GPU1 geometry GF→VAT于11月25日03:17结束。`7ad1de7` 回传，CPU核对40个工件及六组指标通过，本机主报告SHA一致；K100单点表 `results/final_k100_seed0/summary.md`，表4geometry行已填。补查更早GPU0训练队列发现scene-only只有support3轮＋decoder1轮完成、scene-head未开始，last可恢复；下一项等待用户确认后恢复0卡两分支队列。本轮没有启动新GPU任务；多人效率及真实图尚未完成。

**W7-A多人精度完成（2026-11-24）**：GPU0 accuracy/resume任务正常结束，5,182共同帧N=1/2/3×三策略共9个FP32单元齐全；`7c37446` 已回传，源码/工件/查询身份和逐查询指标重聚合核对通过。N3 union AUC/L2/AP为0.929907/0.112543/0.849850，coverage0.959405；独立路径为0.929747/0.112434/0.848231，官方为0.919423/0.122274/0.866136。表5精度已补齐，详见 `results/final_multi_seed0/summary.md`。GPU0仍有其他用户进程，效率计时未运行；下一项独占后补计时，GPU1保留原训练。

**W6-D部署完成（2026-11-24）**：两卡命令的5个服务器CPU预检入口全部exit0，`1fed049` 报告经Git回本地，23项记录内源码SHA一致。多人5,182帧、可视化GF/VAT各32候选及多人16候选可读取，绘图库已就绪。训练目录固定 `c19ba93`，评测目录 `gazelleV1_final_evaluation` 固定 `1fed049`。没有执行新GPU任务；用户按两份 `RUN_FINAL_*` 文档手动启动，先0卡两分支串行/1卡geometry，再0卡多人、1卡K100→可视化。

**W6-C两卡与可视化入口（2026-11-24）**：全部91项本机CPU/回归通过（含新增12项C检查），真实导出/CPU绘图、表4自动核对汇总及两卡串行队列已实现。MM式六行图展示RGB→GT→support→实际token→官方/本文热图，另有同帧换人及max-union图；小案例相对引用可离线重画。用户仅授权GPU0/1：0卡scene-only→scene-head，1卡scene-geometry；后接多人、四组同权重K100和可视化。入口和完整命令 `cscwd_router/RUN_FINAL_ABLATIONS.md`、`RUN_FINAL_EVALUATION.md`，证据 `results/w6c_final_local_checks.json`。没有新增真实GPU结果，下一项服务器CPU预检与用户手动运行。

**W6-B评测入口（2026-11-24）**：真实VAT共同帧N=1/2/3的三策略质量/效率与四组同权重K100精度已实现。32项CPU/旧效率回归通过，含原指标一致、N1共享/独立逐值一致、真实native suffix的batch/token、15-cell派发恢复与原checkpoint不变。命令 `cscwd_router/RUN_FINAL_EVALUATION.md`，证据 `results/w6b_evaluation_local_checks.json`；没有新GPU评测。可视化完成后统一部署评测目录，不更新已部署训练目录。

**W6-A条件化训练入口（2026-11-24）**：三种B输入消融与各自GF3+5→VAT8队列已实现，47项本机CPU/回归通过；full原版输出逐值一致，关闭几何也移除绝对bbox坐标。source扩展纳入恢复fingerprint，旧gazelle包未改。证据 `cscwd_router/results/w6a_conditional_local_checks.json`；完整三卡命令 `cscwd_router/RUN_FINAL_ABLATIONS.md`。没有新GPU训练结果，接续部署/CPU预检与其余评测入口。

**W5维护前收口（2026-11-24）**：删除完整预算扫描，固定K50；原表5/6改为表4/5，新增训练仅三种B打分消融（scene-only、scene＋geometry、scene＋head appearance），三卡并行，各自GF3+5→VAT8，full与L沿用现有结果。同权重K100只补一次精度参考，其他GPU任务为真实多人、可视化导出与余量B8复测。CPU统计VAT test中5,182帧至少三个真实头框，可用同帧N=1/2/3嵌套查询；三卡本次均空闲。旧B日志每条纯训练约8.25小时（不含test/IO），详细资源预算与回传顺序见 `cscwd_router/PRE_SHUTDOWN_PLAN.md`，元数据证据 `results/w5_pre_shutdown_planning_evidence.json`。本轮只更新方案、未训练或推理；下一项实现入口并提供手动运行命令。

**W4实验表落盘（2026-11-24）**：`cscwd_router/latex/CORE_DRAFT_ZH.md` 已按MM主表/勾选消融格式展开六张表，21行方法主表明确GF/VAT六指标及Params，含官方GazeLLE、近期方法、PaGE额外训练范围与Router-B/L。补表发现GF-L原有效率已完成，`5e64c45` 回传六报告与CPU检查，本地六报告SHA/25源码和服务器原生源码/权重/输入/12组trace/汇总核对通过；GF-L B1/B8相对官方 `0.9177/1.0722×`，B8相对K100 `1.3046×`。至此完整效率表填入四组24个variant×batch汇总项；另有速度/显存变化、8行预算、4行条件化消融、3行多人策略。K50行和覆盖率来自当前选中模型，未完成消融“—”。任务参数GF/VAT：B3.88/3.91M、L4.27/4.31M。GF-L审查 `results/E3_GFL_EFFICIENCY_REVIEW.md`；只核对原有结果，没有新GPU实验。后续按固定表格补预算、条件化和多人数据。

**W3中文核心稿（2026-11-24）**：新增 `cscwd_router/latex/CORE_DRAFT_ZH.md`，按用户构思压缩为动机、方法、贡献、实验矩阵与结论。核对Mi的头部外观＋眼位置→方向→FOV→多层融合流程，本文把人物条件用于编码器中途的计算选择，当前代码没有直接搬用其方向/FOV模块。DINOv3/多层仍为基础配置。稿件填入四组已审精度与三组正式效率；列明预算精度、同预算条件化消融、真实多人共享和近期方法比较应补的数据。现有结论保留VAT-L B8小幅快、B1慢及更高显存，未把“保证所有指标”写成已验证；没有新训练或GPU评测。

**E3-L VAT-L效率验收（2026-11-24）**：用户实际在GPU0运行完成，日志COMPLETE、四单元/六报告齐全，结果和CPU检查由隔离worktree提交 `afcc39e` push/pull。本机六报告SHA与25份按执行commit读取的源码、服务器27项源码hash/五来源权重/八张RGB、12组token trace、原始选模与汇总计算均核对通过。B1官方/K100/K50延迟 `33.4730/39.4368/38.7860ms`，B8 `147.5857/181.8345/138.5573ms`，相对官方speedup `0.8630/1.0652×`、相对K100 `1.0168/1.3123×`。B8延迟比官方低6.12%、吞吐57.3449 vs53.7989 FPS，峰值显存1824.21 vs1423.95MiB（高28.11%）；B1延迟高15.87%。精度仍为FP32 `0.948264/0.089676/0.891592`，效率为FP16完整forward。审查 `cscwd_router/results/E3_VATL_EFFICIENCY_REVIEW.md`，证据 `results/e3_vatl_efficiency_server_checks.json`；没有重跑GPU任务。下一项接近期强方法同机推理对照，保留B1和显存代价，不写成全面占优。

**E2-TL验收 / E3-L效率准备（2026-11-24）**：完整GF-L Router→VAT-L 8轮已由隔离worktree提交 `2eb4275` push/pull，CPU检查 `33e459a` 回传通过。seed0、仅train/test、首轮固定Router后7轮联合适配，按rate-6 test L2选第1轮，最终逐帧AUC/L2/AP **0.948264/0.089676/0.891592**，31,978查询（20,655画内）。52个GF共享张量、20个工件SHA、22项源码hash、选模/optimizer/冻结状态一致；导出AUC/L2/AP重聚合差值0。相对旧VAT-L定位改善（L2低8.47%），AP较旧L低2.50个百分点；当前L三项均优于完整GF→VAT-B。审查 `cscwd_router/results/E2TL_GFL_TO_VATL_REVIEW.md`，证据 `results/e2tl_gfl_to_vatl_server_checks.json`，文献表已同步。现有runner直接支持L，B1/B8正反序四请求CPU预检通过，GPU1完整命令 `cscwd_router/RUN_VATL_EFFICIENCY.md`。末次1卡另有作业占23,821MiB/89%，待空闲后用户手动启动；未产生新GPU效率数字。

**方向决策链（更新于 2026-11-22）**：时序路线归档 → 回到 Router 效率线 → 先完成官方 DINOv2 单层的 T1–T4 适配与实验入口 → 重新核对旧 DINOv3 正式结果和三份稿件，按用户当前意图将论文方法定为 **DINOv3 多层 + Router**。此前“DINOv3 多层又贵又弱”的概括不成立：旧 GF K50 精度接近官方 GazeLLE，批量推理相对自身 dense 有收益；跨模型速度与 VAT 适用性分别验证。

**关键依据**：
- 官方 GazeLLE 是冻结 DINOv2 + 轻量 decoder 的外部基线；少量可训练参数不等于省去编码器推理。它本身已支持多人共享场景编码。
- Router 机制复用 `gazelle/routing/` 的 DINOv3 实现；DINOv2 适配与原 K100 等价证据保留。
- novelty 定位：人物条件化 support、共同预算下的多人 sparse suffix、完整网格回填与实测权衡；不再将 ICASSP 已覆盖的多层表示和软门控作为新贡献。

**T1（2026-11-21）**：用户确认主线 decoder 为服务器 `/home/fb/src/paper/gazelleV1/checkpoints/gazelle_dinov2_vitb14.pt`。新增 `cscwd_router/code/stag/backbone_sparse_dinov2.py`：dense prefix → gather → sparse suffix → early-exit scatter，位置编码只在官方 token preparation 时加入一次，末尾 LayerNorm 的顺序与官方一致。K100 经过同一条稀疏实现路径；旧 `gazelle/` 未修改。

**T1 本机产出与数字**：本机 CPU 合成 **9/9 通过**（官方 DINOv2 源码、随机 24 维/12 blocks 小模型），448×448 的完整 32×32 网格 K100 与官方 `forward_features` 逐值一致，`max_abs_diff=0.0`、`mismatched_values=0`；另已验证稀疏 token 数、原位置、early-exit fill、梯度、checkpoint 读写和原版 decoder 多人查询。小结果在 `cscwd_router/results/t1_local_checks.json`，说明在 `results/LOCAL_CHECKS.md`；服务器复现入口和命令见执行规格第 7 节。

**T1 服务器验收（2026-11-21）**：已 pull 结果提交 `32224be` 并核对通过。实际 RTX 3090、GPU 1；B1/B2/B8 × FP32/FP16 六组 K100 backbone 与原版 decoder 全部逐值一致，最大差值 0.0、不一致元素 0；K50 suffix 实际为 513 tokens，回填逐值一致。报告 SHA 与 provenance 一致，五个相关源码 SHA 与本地一致。原始结果 `cscwd_router/results/t1_dinov2_checkpoint_checks.json`，审查记录 `results/T1_REVIEW.md`。T1 已完成。

**T2 实现与本机检查（2026-11-21）**：新增 `code/stag/router_dinov2.py`，原样复用现有 Router 和 coverage loss，将 scene/head/geometry 的输入接到 DINOv2 block-5 特征；backbone 冻结并保持 eval，support-only 只跑 prefix，完整路由按图 max-union 后只跑一次 sparse suffix。T1/T2 共 **20/20** 结构与 backward 检查通过（新增 11 项），K25/K50/K100 小模型检查通过；两图三人 K50 的 prefix/suffix batch 均为 2，后段每图实际为 8 patches + CLS。结果在 `results/t2_local_checks.json`；服务器 80-step support 拟合入口与 GPU 1 完整命令见执行规格第 9 节。本机未执行 support 拟合，loss 下降数值由服务器实际产生。

**T2 服务器验收（2026-11-21）**：已 pull 结果提交 `a08e944` 并审查通过。80 步 coverage loss `3.465735674 → 0.000011941`，soft/hard coverage `0.999988079 / 0.961666822`，scene/head/geometry 均有梯度，backbone 可训练参数和带梯度参数数均为 0；K25/K50/K100 结构检查全部通过。报告 SHA、八个源码 SHA 和与 T1 相同的 backbone SHA 均已核对。证据为 `results/t2_dinov2_support_checks.json`、`results/T2_REVIEW.md`。T2 已完成。

**T3 实现与本机检查（2026-11-21）**：新增原版单层 GazeLLE decoder 接口、固定 support 3ep → sparse decoder 5ep / matched dense 5ep pipeline、图像分组数据视图、标准指标和 compact checkpoint。两条 decoder 分支从同一官方权重开始，使用相同 epoch seed 和更新预算，支持从 last epoch 恢复；backbone 始终冻结。T1/T2/T3 共 **34/34 通过**（新增 14 项），随机小模型初始 dense/K100 与原版 GazeLLE 的最大差值 0.0、不一致元素 0。恢复调度用临时状态扰动做控制单测，本机未执行优化器更新；本轮小结果在 `results/t3_local_checks.json`。GPU 1 的训练与独立评测完整命令见执行规格第 11 节。

**T3 服务器验收（2026-11-21）**：已 pull 提交 `de1488d`。实际完成 3/5/5 更新、9/15/15 人次，两条 decoder 分支同起点/seed/预算；backbone 冻结。初始 dense/K100 与原版 GazeLLE、两个 checkpoint 往返最大差值均为 0.0；独立 sparse metrics 与训练报告完全一致。34/34 单测、十项 engineering checks、18 个源码 SHA、两个小报告 SHA 和七个 PT 的登记均核对通过。证据为 `results/t3_synthetic_seed3106/`、`results/T3_REVIEW.md`。T3 已完成。

**T4 实现与本机检查（2026-11-21）**：新增完整主入口 `code/scripts/run_main_experiment.py`、真实 RGB/GT 头框 benchmark 和 gate 汇总模块。固定 full-train/no-eval 后，对 official dense/K50/matched 各 test 一次，再执行 B1/B4/B8 正反序 dense/K100/K50 矩阵；恢复复用已核对的 test 和效率单元。primary gate 按原规格：相对 official dense AUC 掉 ≤0.002，B8 latency speedup ≥1.10x。本机共 **44/44 通过**，没有真实 T4 精度或速度数字；小结果 `results/t4_local_checks.json`，GPU 1 完整启动命令见执行规格第 13 节。

**W1 行文落盘（2026-11-22）**：完整读取 MM 9 页、rebuttal 1 页、ICASSP 5 页，核对 MM 图 2 的 PCA 内容。新增 `latex/PAPER_STORY.md` 与 `PAPER_REVIEW.md`，写入问题链、DINOv3/多层的引入方式、中英文 Introduction 工作稿、贡献边界与统一实验表。新增 `results/WRITING_EVIDENCE_20261122.json`，登记 3 份 PDF、候选图素材及 19 份旧实验 JSON 的 SHA/真实指标。MM 图 2 保留素材，当前不直接作为 Router 主动机图。未新增训练、推理或测速。

**已有证据的当前口径（2026-11-22）**：旧 DINOv3 GF K50/matched dense 的 AUC 为 `0.956462 / 0.957264`；旧 B1/B4/B8 相对自身 dense 的 latency speedup 为 `1.001525 / 1.060676 / 1.148545x`，准确率与效率使用不同 checkpoint，跨模型正式速度仍待统一测量。VAT 旧 holdout 的 K50/K75 未保持 dense 定位精度。此前会话只读核对过 DINOv2 T4 的服务器准确率，原始小报告尚未经 Git 回传，不能把本轮文档汇总视为 T4 完整验收。

**后续新训练协议（2026-11-22）**：按用户选择，全量官方 train、逐 epoch test、不另切 val；GF 按 Min L2、VAT 按 L2 选择单一 checkpoint，再报告其完整指标，登记 `test-selected`。旧 fixed-final 与 holdout 结果保留原标签。协议已写入文档，现有训练脚本尚未修改。

**W2 限时实验设计（2026-11-22）**：按用户要求完成 W1 本地提交 `2a3bcaf`（8 文件，未包含已有目录迁移）。新增 `EXPERIMENT_PLAN.md`，复用 GF 全量 support 和已有 VAT 初始化，不新增 dense/matched dense；计划新增 GF 5、VAT 3+5 个训练 epoch，其余核心对照只推理。核对 Mi et al. 公开指标 GF `0.961/0.094/0.038`、VAT `0.948/0.095/0.923` 与 ViT-L/16、离线 object-mask 设置，作为文献目标。本轮只完成计划与来源核对，没有新模型指标或测速。

**E0 双尺寸实现（2026-11-22）**：GF/VAT × B/L 的新训练统一 base seed=0。新增 7 个 Python 文件与独立 B→L 队列；四组从兼容旧 decoder 重学 support 3 epochs，再训 sparse decoder/inout 5 epochs，不继承 seed3106 Router、不重训 dense。GF 选 test Min L2、VAT 选 test L2，VAT 选中后自动逐帧 test。CPU 32/32 通过，含四种合成闭环、冻结梯度、官方指标一致性、原子恢复与错误 seed 拒绝；只读服务器核对四份初始化、两份骨干和四份数据标注。工程报告 `results/e0_dinov3_train_test_checks.json`，完整命令 `RUN_DINOV3_TRAIN_TEST.md`；未启动真实训练或 GPU 推理。

**E2 VAT 服务器结果与审查（2026-11-23）**：GPU 1 的 B/L 队列已正常结束，实际各 support 3 + decoder 5 epochs，seed 0，仅 train/test。服务器结果提交 `0fc2844` 已 push 并 pull 到本机。B/L 分别按 rate-6 test L2 选第 4/2 轮，最终 rate-1 test 均为 31,978 个查询（20,655 画内）；AUC/L2/AP 为 B `0.913548/0.110971/0.901738`，L `0.923034/0.097970/0.916599`。14 个大工件 SHA、源码/标注/选模/冻结 state 均核对通过，两组逐查询指标重聚合差值均 0。审查 `results/E2_VAT_SEED0_REVIEW.md`，CPU 工件检查 `results/e2_vat_seed0_server_checks.json`；两组 AUC 低于同规模 GazeLLE 文献参照，尚未测速。

**E2-C 初始化追溯与低 LR 续训入口（2026-11-23）**：服务器精确 W&B config/output 确认 B/L 初始化均为 GF dense→VAT dense 8 epochs，再接本轮新 Router；没有遗漏 decoder 的 GF 迁移，但 Router 未在 GF 预训练。旧 VAT decoder LR 为 `1e-5`，本轮 `1e-4`；旧末轮 rate-6 AUC/L2 为 B `0.939097/0.103012`、L `0.945401/0.093716`，仅登记历史日志值。新增独立续训入口：原第 5 轮末状态、固定 K50、新低 LR 优化器、旧 best 继续参与选模、原始 dense/K100 推理核对，计划 B/L 各追加 8 epochs。39/39 CPU 通过，旧 E0 源码 SHA 全部不变；`RUN_VAT_CONTINUE.md` 含 GPU 1 B→L 完整命令。新续训尚未运行，无新精度数字。

**E1-B / E2-C 结果回传与审查（2026-11-23）**：结果提交 `8f2ae9c` 已从服务器 push 并 pull 本地，回传 GF-B 4 份、VAT 续训 B/L 8 份及官方 GF baseline 1 份 JSON。GF-B 完成 3+5 epochs，以 Min L2 选第 5 轮；AUC/Avg/Min L2 为 `0.956236/0.101550/0.043420`，相对已有官方 GazeLLE-B 报告差 `+0.000095/-0.002586/-0.001912`，定位误差相对降低 2.48%/4.22%，AUC 基本持平。VAT 各实际新增 8 epochs、5,664 次更新、44 个 decoder tensors 改变，但最低新 rate-6 L2 `0.111874/0.102485` 未超过旧 best `0.110842/0.099612`；最终逐帧指标保持原值。原始 VAT dense 与 routed K100 的 AUC/L2/AP 差均 0。29 个工件/标注路径（21 个大型 PT/PTH/gzip）SHA 核验通过，三组逐查询重聚合差值均 0；未新增 GPU forward。详见 `results/E1_GFB_E2C_REVIEW.md` 与 `results/e1_gfb_e2c_server_checks.json`。GF-L 继续训练，不再原样延长 VAT decoder。

**E2-T 完整 GF Router→VAT 实现（2026-11-23）**：按用户要求先提升 VAT，效率等空闲卡再测。新增 3 个 Python 文件，严格继承完整 GF Router/heatmap decoder，仅新建 5 个 in/out tensors。固定 K50、冻结 backbone，8 epochs（首轮固定 Router，后 7 轮 coverage/BCE 联合适配），LR `1e-4/1e-5/1e-3`、seed 0、完整 train/test；逐轮选 test L2 最低模型，最终 rate-1 test，保存每轮 checkpoint。51/51 CPU 通过，原 E0 与续训源码 SHA 不变；报告 `results/e2t_gf_to_vat_local_checks.json`，完整 GPU 1 命令 `RUN_GF_ROUTER_TO_VAT.md`。尚未启动真实训练，没有新 VAT 指标。

**L 来源与预算决定（2026-11-23）**：两组 L 的 epoch 0/末轮投影都是 `[256,4096,1,1]`，无 SASA/GGSF，W&B 配置指向 DINOv3；不能归为普通 1024 维单层 decoder。但 GF 记录 Git 源码为 last-layer/448，与实际结构矛盾；VAT 记录选层 `[4,11,17,23]` 不同于当前 `[5,11,17,23]`，没有 runtime 源码快照，精确历史语义未闭合。此前仅凭 keys/shape 认证同配置的表述已修正。证据 `results/l_initializer_semantics_20261123.json`，取舍 `results/L_INITIALIZER_DECISION.md`。GF-B→VAT-B 已启动，优先继续；L 暂保留 warm-start 实验，看当前 K75 test，不新增两个 dense，不直接替换 GazeSpot；本轮未停止任何进程。

**E2-T 结果回传与审查（2026-11-23）**：服务器结果提交 `170ace8` 已 push 并 pull 本地，5 份原始 JSON 与新 provenance block 已归档，rebase 保留本地 L 文档及用户目录迁移。完整 GF Router/decoder→VAT-B 实际完成 8 epochs，最终逐帧 AUC/L2/AP `0.940033/0.100131/0.883183`，相对旧 VAT-B 差 `+0.026485/-0.010840/-0.018555`，L2 相对降低 9.77%。按 test L2 选择第 1 轮，此时 Router 仍为 GF 权重；后 7 轮联合适配未超过它。52 个共享 tensors 继承、20 个工件（14 个 PT/PTH/gzip）SHA、8 轮真实更新/选模均通过；31,978 条逐查询身份/标注一致，三项指标重聚合差值均 0。详见 `results/E2T_GF_TO_VAT_REVIEW.md`、`results/e2t_gfb_to_vatb_server_checks.json`。本轮未新增模型 forward 或测速；下一项优先仅适配分类头，保护定位。

**E2-W 等待期安排（2026-11-23）**：用户接受当前 VAT-B，分类头适配后移。只读 GF-L 当前 history：已提交 2 个 decoder epochs，第 2 轮训练 K75、test K50，AUC/Avg/Min L2 `0.960007/0.094061/0.037721`；第 3 轮 K50 训练中，无最终 summary。快照 `results/gfl_interim_20261123.json` 保存服务器路径、原始小报告内容/SHA 与日志尾部。等待期优先准备 B 的 K25/K50/K75/K100 预算扫描、scene-only 条件化对照及真实多人 union 分析；训练/精度不要求独占卡，正式测速等空闲卡。本轮未启动新实验。

**E1-L 中断收口与审查（2026-11-23）**：用户决定不补 GF-L 最后一轮。服务器结果 `459651a` 已 push 并 pull，实际 support 3 + decoder 4 epochs，第 5 轮途中关机，按 test Min L2 仍选第 2 轮；AUC/Avg/Min L2 `0.960007/0.094061/0.037721`。从 last 内嵌 best 导出 52 个 tensors 逐值一致的 `best_test.pt`，原 last SHA 不变；原 manifest 3+5 不改，收口报告明确 `completed=false`、实际 3+4，无独立复评或逐查询导出。6 个 PT/PTH、2 份标注、18 个源码及原生树 SHA 和实际 optimizer steps（85,095/14,184）核对通过。报告 `results/E1L_GF_INTERRUPTED_REVIEW.md`、检查 `results/e1l_interrupted_server_checks.json`。当前精度可继续效率与 VAT-L 迁移，不先新训 GF-L dense；未启动新 GPU 任务。

**E3 效率实现（2026-11-24）**：新增 DINOv3 对官方 GazeLLE 的单元/队列入口，共享旧稳定计时器；每单元新进程，official/K100/K50，B1/B8 正反序，FP16、448/512 原配置、真实 train RGB/GT 单查询，50 warmup、200×5 latency、500×5 throughput。记录逐 block tokens、实际速度/FPS/显存、GPU UUID 和源码/权重 SHA；恢复核对全部 request 后复用。效率新增 16 项 CPU 检查通过，未执行 GPU 测速。

**E2-TL 迁移接入（2026-11-24）**：共享 source reader 显式接入 GF-L 用户收口状态，核对原 last/history 与导出 best 逐值一致，保留 completed=false 和实际 3+4。VAT-L 使用原 B 配方 8 epochs K50，batch4×累积8、seed0，首轮固定 Router、后7轮联合适配，逐轮 test L2 选模、最后逐帧 test。新增合成闭环通过，含旧训练/续训/迁移回归合计 **68/68**；旧 gazelle/ 未改。完整 GPU0/1/2 命令 `cscwd_router/RUN_EFFICIENCY_VATL.md`，工程报告 `results/e3_efficiency_vatl_local_checks.json`。本轮仅本机实现/CPU 检查和服务器只读权重/GPU 核对，未启动真实训练或测速。

**E3-F1 VAT 效率入口修复（2026-11-24）**：用户报告 `KeyError: 'heads'`，原因是 VAT 顶层序列需展开 frames，旧效率采样只覆盖 GF 扁平结构。已按 dataset 复用官方 loader，补嵌套采样与队列/恢复测试，70/70 CPU 通过。修复 `29c6607` 已 push，服务器独立 worktree `/home/fb/src/paper/gazelleV1_efficiency_vat_fix` 就绪，原目录 HEAD4162da7/核心源码未变，GPU0/2 继续原任务。真实 VAT 475 序列/58,507 帧、8 个 RGB/GT 框及 B1/B8 正反序四个请求预检通过；未启动 GPU1 计时。完整重启命令 `RUN_VAT_EFFICIENCY_FIX.md`，证据 `results/e3_vat_schema_fix_checks.json`；新结果写原仓库 `_vatfix` 目录。

**E3-B 两组 B 正式效率审查（2026-11-24）**：已完成 GF-B/VAT-B 各 B1/B8 正反序，12 份 JSON/MD 经隔离 worktree 提交 `85210b5` push/pull，本机原始报告 SHA 与 50 个版本化源码检查通过。8 个单元/24 组 token trace、权重/输入/源码/GPU 和汇总核验一致，原目录 HEAD/代码保持不变。相对官方 GazeLLE 的 latency speedup 为 GF B1/B8 `0.7822/0.9918×`，VAT `0.8255/1.0251×`；B1 延迟增加27.84%/21.13%，B8 GF基本持平、VAT小幅快2.5%。相对同一路由 K100，B8为1.2519/1.2559×；B8峰值 allocated memory约857MiB，官方约538MiB，高59.5%。报告 `results/E3_B_EFFICIENCY_REVIEW.md`、检查 `results/e3_b_efficiency_server_checks.json`；本轮未新增 GPU forward 或训练。当前不支持 B 完整系统明显更快/更省显存的表述。

**E3-P0 推理与效率说明（2026-11-24）**：完整推理流程、算术缩减与硬件耗时的区别、历史B1阶段证据和优化顺序已写入 `cscwd_router/results/E3_INFERENCE_AND_OPTIMIZATION.md`，来源/SHA与推导在 `results/e3_efficiency_explanation_evidence.json`。GF-B B8的K100额外路径差额14.00ms与K50节省13.56ms相抵，解释了相对官方基本持平；旧B1中Router约占插桩时间13–14%，suffix缩短未兑现等比例时间收益。优先当前checkpoint分段profile和同权重native控制，再做保持语义的融合/复制/全一门快路径；本轮仅源码与既有报告分析，没有新GPU测量或优化结果。

**SOTA-1 近期方法与目标调整（2026-11-24）**：核对8行公开指标与4项单独标注线索，Mi/TextGaze/OmniGF/GazeVLM原表已渲染复核。GF-L三项接近Mi，均优于TextGaze-L公开值；当前B的GF/VAT六项优于TextGaze-B。Mi未找到官方代码/权重，TextGaze四个PT发布资产与OmniGF GF/VAT safetensors已由官方API确认；完整GF-L→VAT-L最终summary本轮只读未见，不填结果。表与公开链接 `cscwd_router/results/SOTA_LANDSCAPE_20261124.md`，来源/版本/SHA `sota_landscape_20261124.json`。主目标改为近期强方法的精度—成本，保留GazeLLE参照与ICASSP贡献边界；本轮没有训练、权重下载或GPU评测。

**SOTA-2 架构与框架关系（2026-11-24）**：`SOTA_LANDSCAPE_20261124.md` 第7–9节已补16项架构（含官方/本方法），9仓库29份固定commit源码的SHA与判据在 `architecture_lineage_20261124.json`。明确DINOv3多层配置的外部参照是Mi；PaGE论文明确从GazeLLE发展且有公开B/H+任务权重，但两分支各取最后一层。TextGaze、GazeHRNet、GazeLoom沿用相似解码骨架而非四层DINO融合。补入上一轮遗漏的PaGE强结果及联合训练/SFT/蒸馏范围；不预写我们胜出，未改当前配方或运行实验。

## 下一步

1. 按 `cscwd_router/PRE_SHUTDOWN_PLAN.md` 实现并启动三个B条件化消融，各自GF→VAT；主模型GF/VAT×B/L结果保持已有来源。随后完成真实多人、K100单次精度和可视化导出，维护前回传小结果。
2. 有余量优先独立复测GF-L/VAT-L的B8速度；绘图和排版在本机继续。近期强方法推理对照、阶段profile和等价优化后移，完整预算扫描取消。
3. 旧DINOv2 T4、matched dense与VAT holdout保留各自协议；本轮不扩展dense训练、L消融或其他长训练。

历史详细进度见 `cscwd_v0/PROGRESS_SNAPSHOT.md`、`cscwd_v1/implementation_plan.md`。Router 旧探索线（DINOv3 版）状态仍见 `COVERAGE_AWARE_ROUTING_IDEA_PROGRESS.md`。

### 2026-11-26 · W14：中文正式稿引言 v1

- 完成内容：读取写作交接、核心材料与三份旧稿的贡献／方法，完成第一版完整引言；建立暂定标题、六页章节目录、三条贡献、整稿阅读版、术语、图表语义 ID 与 7 条核对引用。
- 产出与结果：`cscwd_router/latex/chinese/sections/01_introduction.md` 及配套文档已提交为 `9c8d266`。引言状态 Discussing；主线为人物条件化的深层计算分配、固定预算共享稀疏执行及同权重 K100/K50 的实测权衡。引用键、25 个来源路径、整稿同步与 IEEEtran BibTeX 检查通过；方法图文字需求见中文 `TABLE_FIGURE_MAP.md` 的 FIG_ROUTING_OVERVIEW。
- 下一步：围绕标题、“注视支持分布”译名及贡献表述讨论引言；人工确认后推进相关工作。摘要和第 2–5 章尚未展开，本轮未启动训练或评测。

### 2026-11-26 · W14-R：引言首轮讨论修订

- 完成内容：按用户四点意见重排为多分支结构、GazeLLE／Mi 的冻结编码器路线、全 token 推理成本、一般空间路由及人物条件路由；强化共享中层头部外观用于计算选择的设计。
- 产出与结果：中文引言 v2 及整稿、术语、图表映射与讨论记录已同步，正文版本 `df67477`。结果段删除逐项数值，贡献收敛为两条方法贡献；7 个引用键及整稿同步检查通过。Mi 暂在引言保留，同一段按共同技术路线顺承介绍；素材主表未调整，是否纳入的讨论留在中文 STATUS。正文使用推理计算量表述，不主张已证实 Mi 直接派生于 GazeLLE 或实际延迟更高。
- 下一步：继续讨论引言 v2，章节保持 Discussing；其余章节按既定顺序推进。

### 2026-11-26 · W14-R2：补充辅助线索引用与第三条贡献

- 完成内容：为深度、姿态分别加入 Fang CVPR 2021 与 Gupta CVPR Workshops 2022 的原论文引用，按 CVF 正式页面核对 2 条 BibTeX；增加第三条实证贡献，概括同权重质量与批量计算成本权衡、固定预算目标覆盖收益。
- 产出与结果：中文引言 v3、整稿、引用和 STATUS 已同步，稿件版本 `9e89933`；9 个引用键、三条贡献同步及 IEEEtran BibTeX 检查通过，章节保持 Discussing。
- 下一步：继续讨论引言，人工确认后推进相关工作；本轮未新增实验。

### 2026-11-26 · W15：方法图 AI 草案与 PPT 重绘交接

- 完成内容：依据中文引言 v3、共享交接和 Router／backbone／decoder 实现，采用“总览＋路由／union＋回填”三面板双栏主图；内置 imagegen 实际生成 v01 并编辑至 v03，修正特征总线、回填后的深层取样、F5／S 端口和特殊 token 支路。
- 产出与结果：`cscwd_router/latex/figures/method_design/` 保存三版 PNG、逐版实际英文提示词、一页图规划、PPT 几何／配色／字号／标签／连接规范、中英 caption、生成记录与资产清单。v03 为当前 Draft；完成 178 mm／86 mm 缩小对照，采用双栏并在重绘规范中放大小字。稳定 `fig:framework` 对应中文 `FIG_ROUTING_OVERVIEW`，独立真实 `fig:union` 对应 `FIG_QUERY_UNION`。
- 下一步：按用户反馈讨论 v03 并人工 PPT 重绘，确认后导出到 `final/` 并登记 Approved；中文／英文会话可按语义 ID 接力。本轮未改正文、旧模型代码与真实案例，未运行训练或评测。

### 2026-11-26 · W16：相关工作两小节初稿

- 完成内容：按用户确认方案写成“注视目标估计”“动态视觉计算与 Token 稀疏化”两节。围绕人物／场景交互、冻结编码器、对象和语言语义归纳代表方法，再连接动态稀疏计算与本文的人物查询、共同预算和完整网格接口。
- 产出与结果：`cscwd_router/latex/chinese/sections/02_related_work.md`、整稿、引用及索引同步，正文 commit `8e92cc6`。新增 Sharingan、ViTGaze、TextGaze、OmniGF、SparseVLM 5 条核对引用，全稿 14 条；引用键、两章拼接、引言 v3 保持一致和 IEEEtran BibTeX 检查通过。引言获阶段确认，相关工作 Discussing。
- 下一步：讨论相关工作正文，确认后推进方法章；本轮没有新训练、评测或计时。

### 2026-11-26 · W15-R：方法框图 v03 审阅

- 完成内容：逐项对照 Router、稀疏后段、回填和逐人 decoder，检查 v03 原图与放大细节；总览与两处机制细节的三面板结构保留。
- 产出与结果：`cscwd_router/latex/figures/method_design/REVIEW_V03.md` 列出五项具体修正：人物外观及 support 输出连线、回填格点一致、raw／LN 符号、整数预算和优先项来源；附 Router 主图突出、共同选区和逐人 projection 标注建议，入口 README 已同步。
- 下一步：生成 v04 或 PPT 重画时落实修改，再按双栏宽度检查；图保持 Draft。本轮没有新图片、训练或推理。

### 2026-11-26 · W15-R2：落实方法框图 v03 审核

- 完成内容：按 `REVIEW_V03.md` 修正人物外观与三个 support 输出连线、优先项来源、整数 K、统一 5×5 回填及 raw／LN 公式；总览突出显式 Router 和同一 S，加入共同分数／mask，标出 Repeat per person 先于 concat／projection。
- 产出与结果：实际编辑 v04–v07，当前 `method_design/ai_drafts/fig_framework_v07.png` 为 Draft；保留历版图和实际提示词，新增 `REVIEW_RESPONSE.md`，同步 PPT 规范、中英 caption、图计划、版本记录及资产清单。回填坐标逐格一致；完成 178 mm／86 mm 缩小复查，采用双栏约 178×119 mm。
- 下一步：围绕 v07 讨论布局与标签，人工 PPT 按 9–10 pt 正文重排，确认后登记终图。

### 2026-11-26 · W17：方法章方案对齐 v07

- 完成内容：读取用户指定 v07 全图及图会话最新规划／图注，调整五小节方法方案与面板对应；区分归一化 F5 和原始路由激活，明确 S 同时控制 gather／scatter，以及四层网格按人物复制后投影的执行顺序。
- 产出与结果：中文 `STATUS.md`、`TABLE_FIGURE_MAP.md`、`TERMINOLOGY.md` 与入口说明已同步，方案 commit `00222ea`。引言和相关工作正文保持原文，相关工作获用户阶段确认；方法正文尚未创建，方案 Discussing，v07 按图会话标为 Draft。
- 下一步：讨论对齐 v07 的方法结构，确认后撰写正文；本轮未改图片或运行实验。

### 2026-11-26 · W17-M：方法章正式初稿

- 完成内容：用户确认 v07 对应方案后写成五小节方法正文和 8 组公式，覆盖人物支持分布、max-union／固定预算、共享后段／原始激活回填、按人物复制后投影及分阶段训练。
- 产出与结果：中文 `sections/03_method.md`、三章整稿、术语、图表／公式来源与 STATUS 同步，正文版本 `efe992f`。8 组公式 LaTeX 语法编译、全稿 14 个引用键、编号／引用和三章拼接检查通过；已确认两章保持原文。方法正文状态 Discussing，v07 保持图会话 Draft 状态。
- 下一步：逐段讨论方法正文，确认后进入实验设置与结果组织；本轮没有新训练、评测或图片修改。

### 2026-11-26 · W18：实验章正式初稿

- 完成内容：按用户确认的讨论范围撰写五小节实验章，集中代表性方法比较、同权重质量与效率、人物条件覆盖收益及多人共同预算；引用现有真实三人机制图并写出中文图注。
- 产出与结果：`cscwd_router/latex/chinese/sections/04_experiments.md`、四章整稿及引用／术语／图表映射同步，稿件 commit `806fe12f6a0142dcea19b99d8263104ad25e6d52`。四表分别6／8／3／6行，主表明确RGB＋真实头框、无需辅助模态预处理的代表性范围，保留完整AP；GOO和多人计时留证据池。原始JSON／文献数值、训练日程、15个引用键、IEEEtran BibTeX与拼接检查通过，已确认三章逐字保持原文。
- 下一步：方法v1获阶段确认，实验v1为Discussing；讨论表格与结果段落，确认后再推进结论。正文继续已完成正式值，计划中的VAT AP专项未填入新成绩；本轮无训练、推理、计时或图片修改。

### 2026-11-26 · W18-R：实验主表扩充与多人预算解释

- 完成内容：按用户意见删除实验正文选模段落，参考素材表补回7个传统基线并加入TextGaze-B/L、GazeHRNet，主表扩为16行并标明辅助输入；§4.5用三人3×512与共享512明确预算比较。
- 产出与结果：实验v2、四章整稿、引用／术语／来源及STATUS同步，正文commit `9add9098b3fe9def2ff3647bb815e3079d82a49d`。16行指标与素材表一致；消融、同权重与多人质量数值保持原值，新增6条引用，全稿21个引用键与IEEEtran BibTeX检查通过；已确认三章和素材原文不变。
- 下一步：实验继续Discussing。消融当前支持目标覆盖增加，最终定位增益很小；多人表支持相对逐人K50的预算复用，不能独立证明超过既有共享编码方法或稳定加速。继续讨论证据与表述，本轮无新实验，也未按预期趋势改写消融数值。

### 2026-11-26 · W18-R：中文稿实验审阅与消融重聚合

- 完成内容：通读四章，重点核对 AP、条件消融和多人预算表；六份归档预测经本地 CPU 重聚合并逐查询对齐。
- 产出与结果：`cscwd_router/latex/chinese/REVIEW_20261126.md` 与 `results/chinese_experiment_review_20261126.json`。文件 SHA、六个独立 checkpoint、四章同步及21个引用键通过，指标重聚合最大差小于5e-15。消融四位小数掩盖 GF 差异，实际均值收益也很小；full 相对 scene-only 有711个GF查询距离更低、716个更高，覆盖增加4.30个百分点。
- 下一步：先按已有方案适配 VAT 分类头；消融继续表达预算分配与覆盖，更新模型后保持全套指标和实验配方对应。本轮未改正式章节、实验数值或启动服务器任务。

### 2026-11-26 · W19：AP专项与完整无条件路由当晚开跑

- 完成内容：新增MLP-only VAT适配、完全不读取人物条件的Router及双队列；保留旧gazelle包。AP单LR1e-2／8轮，原最佳模型参与AP选模；无条件分支去掉外观、坐标、几何和head priority，保留decoder人物提示，复用已有3轮场景软打分后新训GF decoder5轮→VAT8轮。
- 产出与结果：本地代码`6e7ca32`、服务器`12b1a20`，18/18 CPU通过。19:32启动GPU0 AP-B→L（PID1923216）与GPU1 unconditional GF-B→VAT-B（PID1923217），19:34两项已完成首个batch更新，AP可训练参数33025。完整命令`cscwd_router/RUN_OVERNIGHT_REFINEMENT.md`；启动快照`results/overnight_launch_20261126.json`，新最终指标尚未产生。
- 下一步：队列继续执行，各子任务完成自动推送小报告至独立实验分支；随后本地取回审查。大权重和gzip只在服务器输出目录，完成时登记SHA；现有论文数值保持原样。

### 2026-11-26 · W20：前三章英文翻译与实验工作稿

- 任务号：W20-ENGLISH-LATEX。
- 完成内容：按用户明确授权翻译已阶段确认的引言v3、相关工作v1、方法v1；实验v2形成英文工作稿。新增IEEEtran conference入口、六个分节文件、四表、21条同步引用及翻译来源记录，摘要／结论／作者信息显式占位。
- 产出与结果：`cscwd_router/latex/ieee_template/IEEEtran/main.tex`、`main.pdf`、`TRANSLATION_NOTES.md`及`Makefile`。本机latexmk/pdfLaTeX/BibTeX完成6页10pt双栏Letter编译，150dpi六页全部目视检查；63项数值／原始JSON／引用／公式／中文源一致性检查通过，无溢出或未定义引用。
- 图与实验口径：完整引用v07 Draft方法图和真实三人机制图，未改图或数值。继续原有VAT AP、旧三条件消融及同权重K100/K50，不提前加入今晚AP或完整无条件Router的新结论。中文章节、图片、结果和上游模板保持原样；构建临时文件位于忽略的`_build/`。
- 下一步：按中文实验讨论及新结果的完整来源同步英文关联段落，接收摘要、结论、作者信息和确认终图后继续最终六页排版。

### 2026-11-27 · W20：AP／无条件消融回传审阅完成

- 完成内容：两队列均已于今早结束；四个结果提交已取回并核对权重、配置、35个工件引用SHA及完整预测，新增工件离线备份完成。
- 产出与结果：`cscwd_router/results/W20_OVERNIGHT_REVIEW.md`、两份审阅／备份JSON。AP-B/L新增8轮全部未超原模型，最终保持0.883183／0.891592；记录MLP续训LR1e-2、未累积梯度及L训练BCE升至5.18的优化结果。无条件GF-B为0.955625/0.102472/0.043785，VAT-B为0.941937/0.098811/0.871635；完整条件并非每项都更好。逐查询重聚合最大差小于3.3e-15；21个PT/gzip合计347,012,988字节已备份并登记SHA。
- 下一步：主模型和效率表保留原值；按新增消融的真实权衡讨论中英文表格与head priority说明。后续AP恢复有效batch32并降低续训LR；本轮没有新GPU任务。

### 2026-11-27 · FIG-MOTIVATION-V1：引言图一候选

- 完成内容：按用户的 Introduction 原理图需求，设计“同图不同人物的空间证据→全图前段后的深层计算分配”两层动机图；内置 imagegen 实际生成首版，和 v07 完整框架分别承担动机与实现说明。
- 产出与结果：`method_design/ai_drafts/fig_motivation_v01.png`、实际英文提示词、单栏 PPT 指南及预览页；同步图计划、中英 caption、版本记录和资产清单。当前 Draft／Schematic，建议单栏 86×约90 mm；完成缩小检查，重画时用短标签和统一网格母组。
- 下一步：讨论两层叙事，正式上部可采用归档同图两个人物的真实 support；若采用为图一，由正文会话顺延显示编号，稳定 ID 为 `fig:motivation`。

### 2026-11-27 · FIG-MOTIVATION-V2：Router 主导与真实素材重排

- 完成内容：按用户“重点展示 Router、参考 MM 图、使用本地真实实验图片裁剪”的反馈，将引言图一改为上下编码流程对照，下行 Router 居中突出；使用同一归档 RGB、头框裁剪、真实 support 和实际 K50 选区。
- 产出与结果：`method_design/ai_drafts/fig_motivation_v02.png`／SVG、三张独立真实素材及可复现脚本 `code/scripts/render_intro_router_figure.py`；同步 PPT 指南、图注、图计划、重排配方和资产清单。核对 case／RGB SHA、512 个 mask 位置与索引一致、头框裁剪像素相同；86×75 mm 单栏，600 dpi，最小字号 7.5 pt、Router 11 pt，浏览器缩小检查通过。
- 下一步：讨论 v02 的 Router 位置和照片比例，人工 PPT 重绘后确认终图；v01 留作历史布局，当前 v02 保持 Draft。

### 2026-11-27 · FRAMEWORK-V08：保留三面板并精简内部

- 完成内容：按用户明确要求保留 v07 的 a／b／c 总体架构，换用真实 RGB；(b) 将投影／池化等算子合并成人物条件、共享 predictor 和 max-union＋Top-K，(c) 删除公式，仅保留同位置蓝绿格点回填与归一化说明。
- 产出与结果：`method_design/ai_drafts/fig_framework_v08.png`／SVG、七张真实 support／heatmap／mask 素材、`code/scripts/render_framework_figure.py`。数据统一来自 `vat_multi_00::predictions.union`；max、512 个共同位置及索引一致。原生双栏178×103 mm、600 dpi、最小字号8.5 pt，模块文字与边界、浏览器三面板缩小检查通过；v07 原图与详版指南保留。
- 下一步：讨论三面板内部简化程度并人工 PPT 重绘；稳定图 ID 和 a／b／c 引用分工保持，当前 v08 为 Draft。

### 2026-11-28 · FIG-TEXT：两张当前图的英文标签核对

- 完成内容：查看动机v02／框架v08原图并逐项提取SVG文字，与方法实现及caption核对。
- 产出与结果：`cscwd_router/latex/figures/method_design/TEXT_REVIEW_20261128.md`。两图无明显拼写错误，空间patch预算和恢复后归一化顺序正确；优先统一Grid restoration、补priorities、区分Shared mask与Indices S，并明确热图输出。动机图建议将头部裁剪标识与Head-box coordinates输入分清。
- 下一步：按文字审阅表人工重画，补头框→decoder等输入说明后确认终图；本轮保留原图片与PPT，不产生新实验结果。

### 2026-11-28 · MOTIVATION-ASSET：补齐1024 patches独立素材

- 完成内容：补充引言动机图(a)右端的真实照片＋32×32网格＋红色查询框，独立导出PNG／SVG以供PPT使用。
- 产出与结果：`method_design/ai_drafts/assets/fig_motivation_v02_full_grid_p1.png`／同名SVG；PNG1200 dpi、803×451 px，检查66条网格边界。复用原面板绘制函数，原整图PNG／SVG的SHA保持不变，素材说明与清单同步。

### 2026-11-28 · MOTIVATION-ASSET：独立网格素材去红框

- 完成内容：按用户要求移除1024 patches独立素材的红色头框，保留真实照片与32×32网格。
- 产出与结果：更新同名PNG／SVG和导出脚本、PPT素材说明及资产清单；目视及SVG检查通过，整张动机图保持原SHA。

### 2026-11-29 · CHINESE-ABLATION-HANDOFF：最新消融写作接力

- 完成内容：读取当前中文实验章与已完成补充结果，编写现有中文会话的定向修订提示词。
- 产出与结果：`cscwd_router/writing_prompts/04_CHINESE_ABLATION_UPDATE.md`及入口README。包含四行原始数据、head priority列、真实正反结果、support继承说明、AP原值及章节／整稿同步要求，沿用避免防御性写作的约束。
- 下一步：中文会话执行并展示新版§4.4供用户讨论，随后英文接力；本轮未改论文正文或运行实验。

### 2026-11-29 · CHINESE-ABLATION-UPDATE：中文实验v3

- 完成内容：执行`writing_prompts/04_CHINESE_ABLATION_UPDATE.md`，依据W20及原始JSON局部更新§4.4；新增无人物条件路由行与Head priority列，区分Router条件移除与decoder真实头框提示，简述3轮support继承及GF5／VAT8适配。
- 产出与结果：实验章、四章整稿、来源映射、术语、STATUS和README同步，正文commit `07cf1b3d28216fed160301266a3c0fc456722d98`。四行32项数值、优先规则、未舍入差值、21个引用键和6个语义ID核对通过；GF定位改善、VAT AP／覆盖提高及VAT定位反向均按实测陈述。已确认前三章、其他实验小节和三张表逐字保持，主模型AP仍为B0.883183／L0.891592。
- 下一步：实验v3保持Discussing，展示新版§4.4供用户讨论；英文会话后续同步四行表、caption与权衡分析。本轮未改英文LaTeX或图像，未启动服务器训练、评测或计时。

### 2026-11-29 · CHINESE-FULL-DRAFT：摘要与结论完成

- 完成内容：按用户要求删除主表caption中的来源汇总句，写成中文摘要、5个关键词及结论；沿用工作标题和已确认的三章，整稿补齐标题、摘要及第1–5章。
- 产出与结果：`cscwd_router/latex/chinese/sections/00_abstract.md`、`05_conclusion.md`及实验表注、六部分整稿、术语／证据映射／状态／README，正文commit `cde019f0c68cb3ec81e50ade247a94c377c5b527`。摘要突出同权重质量与成本、MACs下降25.7%–26.2%和RTX3090／FP16／每图单查询／batch8的1.25–1.31×；结论概括覆盖收益、数据集／指标权衡及多人固定预算定位保持。
- 文档检查与下一步：六部分拼接、唯一标题、单段摘要／结论、5关键词、21引用键及6语义ID检查通过；实验除指定表注句外逐字不变，数值范围与原JSON一致。摘要、实验和结论为Discussing，整稿待用户讨论；本轮未改英文稿、实验数据、模型或图像。

### 2026-11-30 · CHINESE-ABSTRACT-V2：摘要结果段简化

- 完成内容：按用户意见将摘要末尾改为两句效果概述，删去具体数字、骨干规模和测速配置；突出定位质量、计算开销、批量效率、目标覆盖和多人预算共享。
- 产出与结果：摘要、整稿及来源／状态／README同步，正文commit `62e342c0950eb95f805db360b772ea65dfac1885`。摘要方法段和关键词保留，第1–5章与全部实验数据逐字保持；单段摘要、无数字结果段和拼接检查通过。
- 下一步：摘要v2继续Discussing，供用户讨论；具体数字仍留实验与来源记录。本轮未改模型、英文稿、图像或实验工件。

### 2026-11-30 · EN-LAYOUT：完整英文稿与图表页位调整

- 完成内容：同步中文摘要v2／关键词v1、实验v3及结论v1；按用户要求排入四份Bin Fan作者信息，第四位通信。新增独立图源文件，采用用户指定teaser.pdf与图会话v08框架稿，图片原文件保持原样。
- 产出与结果：英文`main.tex`／`main.pdf`及翻译记录，保持6页10pt IEEE双栏Letter。图1第1页右上、图2第3页顶部双栏、表I第5页顶部双栏；表II／III在第5页单栏靠近对应讨论，表IV和真实图3在第6页左栏。实验后设置FloatBarrier，图不再插入参考文献。
- 数据与检查：主表与效率结果保持原值，补入真实无人物条件消融及其head priority区别和指标权衡；55项表值／原始JSON／引用／公式／作者／页位／中文源检查通过，150dpi六页全部目视通过，无溢出或未定义引用。TeX上游模板、中文章节、真实图及原始结果均未修改。
- 下一步：继续按用户逐项最终排版意见微调，正式作者名单与方法终图到位后替换对应记录。

### 2026-11-30 · FRAMEWORK-V09：方法图形状与图标

- 完成内容：按用户要求借鉴pipelineV2.pdf，将全矩形模块改为编码／解码梯形、token收集、特征叠片、立体条件块、Router胶囊、选择六边形和圆形Fill；保留a／b／c和精简内部，c无公式。
- 产出与结果：`latex/figures/method_design/ai_drafts/fig_framework_v09.png`／SVG、八种可编辑形状图标页、PPT替换对照、指南与配方。原生178×103mm、600dpi、文字至少8.5pt；来源／预算／索引核对与双栏缩小检查通过，七张真实素材和v08图像保持原SHA。
- 下一步：用户按图标页和替换表在PPT重绘、讨论确认；v09保持Draft，中文／英文正文和用户PPT由各自会话维护。

### 2026-11-30 · SHARED-MASK-ASSET：导出真实共享选区照片

- 完成内容：按用户询问，为方法图Shared mask补充真实RGB叠加版与放大纯二值mask，使用同一归档三人union路由512/1024选区。
- 产出与结果：`fig_framework_v09_shared_selected.png`（768×432）和`fig_framework_v09_shared_mask_large.png`（1024×1024）；选中像素保持，未选亮度15%，无头框。像素／mask映射核对通过，既有主图与图标页SHA保持不变，素材指南和清单同步。

### 2026-11-30 · FRAMEWORK-V10：真实输出热图照片版

- 完成内容：按用户对方法图(a)末端三张近黑热图的反馈，找到同一归档共享路径的三个真实64×64预测，改为统一色阶的原照片叠加显示，保留v09并另存v10。
- 产出与结果：`fig_framework_v10.png`／SVG、三个独立768×432热图叠加PNG及并排预览；主图输出保留16:9，指南／caption／图计划与清单同步。原预测峰值／坐标、纯热图和v09图像保持；b／c及(a)其余区域逐像素一致。178mm双栏、文字边界与来源核对通过。
- 下一步：用户将三张真实叠加图替换进PPT；当前v10为Draft，英文稿与用户PPT继续由对应会话维护。

### 2026-11-30 · FIG-UNION-V02：实验图三精简与PPT排版

- 完成内容：解释原图四行与右下角共享预算说明，参考MM第7页图4共用行列标签，改为“独立support／mask”和“共享mask／输出”两组，避免独立选区与共享输出串成同一路径。
- 产出与结果：`latex/figures/method_design/ai_drafts/fig_union_v02.png`／SVG、十张PPT独立素材及17.2×14cm重绘坐标指南、配方与caption。单栏86×70mm、600dpi、文字至少7.5pt，图中文字项148→26、图片15→10；来源、1536／512预算、峰值与单栏显示核对通过。原归档图和方法图v10保持原SHA。
- 下一步：用户在PPT重排后确认图三，再由英文会话同步新图片与两面板caption。当前v02为Draft，英文稿、用户PPT及原始实验工件保持。

### 2026-11-30 · FIG-UNION-V03-ASSETS：四个不同输入的16张素材

- 完成内容：按用户修正改为四列案例、四行阶段，只准备Input＋queries／Learned support／Shared mask／最终热图；多人最终热图合在同一张图中。
- 产出与结果：`latex/figures/method_design/ai_drafts/fig_union_v03_materials/`恰好16张1024×576 PNG及ZIP，三个单人场景与一个三人场景，按行列编号，无标题或指标。四例来源、共同512选区、预测峰值、画面比例与16项打包核对通过；内部QA已逐张查看，原预测／GT／既有图稿保持。
- 下一步：用户直接用16张素材PPT排版；现有v02作为历史，待人工稿确认后同步实验正文与图注。当前只交付素材，英文稿和用户PPT保持。

### 2026-12-01 · FIG-UNION-V03-TRIM：第一列四张去白边

- 完成内容：按用户要求去掉16张实验素材中第一列四张的左右人工白边，同名更新为857×576，并更新ZIP。
- 产出与结果：完整画面和标记像素逐一保持，其他12张PNG的SHA不变；ZIP核对仍为16张一致素材。导出脚本、素材说明和资产清单同步。

### 2026-12-01 · EN-FINAL-FIGURES：三张更新PDF接入英文稿

- 完成内容：统一引用`final/teaser.pdf`、`method.pdf`、`exp.pdf`；移除方法v08草稿回退和旧单案例PNG。实验文字／图注同步为四个真实输入（前三单人、末列三人）的输入、support、实际mask与热图，预测叉号和未绘GT按新图说明。
- 产出与结果：英文`main.pdf`仍为6页，图1第1页右上、图2第3页顶部双栏、图3第6页单栏，表I第5页顶部；浮动边界保持，图不进入参考文献。三张用户PDF原样保存为编译输入。
- 检查：21项输入SHA／实际编译引用／四表不变／公式引用／页位栏宽等检查通过，150dpi六页全部目视检查，无溢出或未定义引用；所有实验数值保持原值。
- 下一步：继续按用户逐项排版意见调整，同名最终图更新后重新编译检查。

### 2026-12-01 · EN-TABLE-RANKING：实验表格最优／次优标记

- 完成内容：四表按指标方向加入最优加粗和次优下划线，显示值并列同等处理。主表按指标列，效率表按同一数据／模型的K100／K50，消融按数据集，多人按相同查询人数排名；表注同步比较范围。
- 产出与结果：208个数值及行标签保持，62处最优加粗、52处次优下划线；234项数值／排名／方向／并列校验通过。本地编译仍为6页，150dpi六页全部目视通过，图表页位保持，无溢出或未定义引用。
- 下一步：继续按用户后续逐项排版意见调整。

### 2026-12-01 · EN-CORRESPONDING-AUTHOR：更新Yalan Ye通信作者

- 完成内容：按用户提供信息，将第四位作者替换为Yalan Ye、邮箱yalanye@uestc.edu.cn，沿用所给UESTC计算机学院及Chengdu／Sichuan／China地址；保留通信星号并同步PDF作者元数据。
- 产出与检查：本地编译仍为6页，首页150dpi目视通过，作者／邮箱／通信脚注核对通过；第2–6页PNG与上一版逐字节一致，前三位临时作者及正文图表保持。

### 2026-12-01 · EN-ENGINE-FIX：七页源于编译器与字体回退

- 定位结果：同一份含Wenqing Ji、Zhixiang Fu的源码，pdfLaTeX实编6页、XeLaTeX实编7页。用户七页PDF由xdvipdfmx生成，日志显示TU/ptm未定义并回退Latin Modern，字宽差异造成分页变化。
- 完成内容：保留四位作者及邮箱，更新PDF作者元数据，加入pdfLaTeX编辑器提示与项目`.latexmkrc`，忽略临时xdv；Makefile继续显式pdfLaTeX。原始七页文件及双引擎对照放忽略的诊断目录。
- 验证结果：恢复6页，无字体替换或溢出；作者、邮箱和通信标记正确，首页150dpi目视通过，第2–6页与既有六页版本PNG逐字节一致。正文、图表、字号和边距均未改动。

### 2026-12-01 · EN-ABLATION-GROUPING：覆盖解释与实验表分组

- 完成内容：按用户意见补清GT覆盖率与深层更新的关系，以及未选位置仍可通过路由层回填和早层稠密特征参与解码；保留GF覆盖增加4.06个百分点与轻微定位收益、VAT覆盖／AP收益及定位权衡。引言的人物条件收益统一限定到预算分配／目标覆盖，最终精度按数据集和指标陈述。
- 表格调整：表II各指标的K100／K50成组并增加3pt组间留白；表IV的N=1／2／3之间增加横线。两表只加粗组内最优，移除次优下划线；表I／III保持既有标记。
- 产出与验证：本地pdfLaTeX编译仍为6页，图表页位保持；150dpi六页全部目视检查，无溢出或未定义引用。234项表值／方向／排名核对通过，208个数值保持；八项消融差值与归档原始JSON一致。仅精简重复表述并调整实验图浮动声明，模板字号／边距、中文稿和真实工件保持。
- 下一步：继续按用户逐项最终排版意见调整。

### 2026-12-01 · EN-REFERENCE-AUDIT：21条参考文献逐项复核

- 完成内容：对照会议／出版社官网、作者arXiv及出版方Crossref记录，核查全部21条作者顺序、题名、年份、出处、卷期、页码／文章号、已有DOI和版本；正文／表格引用键与最终编号同步核对。
- 修订结果：Mi等由arXiv更新为已核实的ECCV2026正式章，156–174、DOI10.1007/978-3-032-36839-3_9；ViTGaze31、GazeHRNet4799、Jin等104924改显为文章编号。其余书目信息一致；DINOv3保留技术报告、OmniGF保留固定v2，NeurIPS2015官方页码空缺保持。全部21条一手来源及处理结果写入英文翻译记录。
- 验证结果：143项元数据／完整作者顺序／引用对应／编号／输出核对通过；本地pdfLaTeX仍为6页，无BibTeX警告或未定义引用。第1–5页渲染与已检查版本逐字节一致，第6页重新目视通过。正文、表值、图文件、作者信息与上游模板保持，原始网页及核对工件放忽略的构建目录。
- 下一步：继续按用户意见推进最终稿核查与排版。

### 2026-12-01 · EN-CAPTION-ABLATION-EXPLANATION：图三删句与消融说明

- 完成内容：按用户要求删除图三caption的GT is not drawn，保留Colored crosses mark predictions；核对现有消融正文／表III及原始结果，准备中文解释四组配置、训练继承、覆盖率与最终指标、GF收益及VAT权衡，正文与表值保持。
- 验证结果：本地pdfLaTeX编译仍为6页，无溢出或未定义引用；第1–5页150dpi渲染与既有检查稿逐字节一致，第6页重新目视通过。图文件、实验数值、参考文献与模板均保持。
- 下一步：按用户后续讨论继续修改消融表述和最终版面。

### 2026-12-01 · EN-GF-ABLATION-SCOPE：GF消融主文范围与正向表述

- 完成内容：在GF／VAT结果审阅后，按用户要求将主文表III和对应小节收窄为GazeFollow；删除覆盖／定位不同步的解释段，直接报告GF覆盖94.58%、相对U增加4.06个百分点及AUC／L2实测收益。摘要、引言和结论同步限定GF范围，四配置及head priority区别继续保留。
- 结果保留：表III全部16个GF值及显示标记保持，移除冗余Data／AP列；既有VAT四组完整数据及定位权衡写入英文翻译记录，GF／VAT原始工件保持。主实验、效率与多人实验的VAT结果保持。
- 编译与排版：本地pdfLaTeX仍为6页，150dpi六页目视通过，无溢出或未定义引用。43项数值／标记／范围／工件／输出检查通过；方法、公式、参考文献、图源保持。表IV延后声明，与实验图共同留在第6页左栏，其余图表既定页位保持。
- 下一步：继续按用户最终稿意见调整，条件消融结论沿用明确的GF范围。

### 2026-12-01 · EN-NEUTRAL-CONDITION-SUMMARY：三处概述统一省略数据集名称

- 完成内容：按用户最新要求，摘要、引言实验概述／贡献和结论统一概括人物条件提高固定预算下的目标覆盖，不再单独写GF；结论中相对无条件Router的定位增益概述删去，总体实验介绍仍并列GF／VAT。
- 保持内容：表III与具体消融小节、全部表值、方法、引用及VAT归档结果均保持。
- 编译与检查：本地pdfLaTeX仍为6页Letter，六页150dpi目视通过；16项定向核对通过，无溢出或未定义引用，交付PDF与当前构建一致。
- 下一步：继续按用户逐项最终稿意见修改。

### 2026-12-01 · EN-TABLE3-REFERENCES-LAYOUT：表三放大与文献右栏起排

- 完成内容：表III由8pt放大至9pt，铺满单栏宽度并略增行距；四种Router、16个数值及显示标记保持。结论后换栏，References标题和全部21条文献从第6页右栏顶部开始。
- 编译与检查：本地pdfLaTeX仍为6页Letter，无溢出或未定义引用。第1–4页渲染与既有检查稿逐字节一致，第5／6页重新目视通过；24项数值／字体尺寸／右栏坐标／输出检查通过。正文、其他表格、图源、文献内容与上游模板保持。
- 下一步：继续按用户最终排版意见微调。

### 2026-12-15 · REPO-SYNC：整理当前修改并同步远端

- 任务号：REPO-SYNC-20261215。
- 完成内容：按旧实验归档、已撤下VAT复选流程清理、论文与PPT源文件、ICASSP审稿材料四类整理当前修改；旧`cscwd/`迁至`cscwd_v1/`，保留历史运行路径；删除已撤下的epoch比较入口与对应说明，保留既有结果。停止跟踪Finder的`.DS_Store`，本地文件继续保留。
- 产出与核对：旧目录28个已有文件迁移前后逐字节一致（README随后补充归档说明）；论文`main.pdf`改名为`cscwdV1.pdf`，SHA256为`944abb02740577be453f9b694be208fe0a5de033d7e06fe72b501dca72383631`且内容不变；三份PPT归档完整性通过。论文目录说明与生成文件忽略规则同步。候选文本扫描40份，未发现匹配的凭据；待推送的既有75个提交中没有超过10MB的blob。未新增训练、评测或实验数字，大型工件与缓存继续忽略。
- 下一步：将分类整理提交与既有本地提交一并push到`origin/codex/coverage-aware-router`，核对远端HEAD与工作区状态。

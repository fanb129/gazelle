# ChildPlay 零样本执行与提速交接

用户已确认 ViT-L 四组，官方 GF Gaze-LLE-L、历史完整 GS-L、完整 GR-L 同权重 K100/K50。SR 暂不测。用户启动原运行 `20261228_vitl_seed0` 后，2026-12-29 明确授权本会话实施提速，允许切换本次评测并继续，不训练。

[执行说明与命令](../../cscwd_router/CHILDPLAY_ZERO_SHOT.md) 是本任务入口。模型固定 GF 来源，GR 为 `20261219_vitl_v1` 选中第 3 轮。实现独立 L 构造器，以当前通用模型 forward 加载归档 L 权重，保留既有 B 训练入口。预处理按 test CSV 的片段内帧号从已下载 MP4 取帧，统一四组数据身份，报告 full/child/adult AUC/L2 和 GR 点覆盖。AP、P.Head 不测。

代码、测试及说明的九个文件在现有分支 `codex/coverage-aware-router` 单独提交，不包含分章表格。服务器使用执行说明中的 `git pull --ff-only`。无需手工解压 `clips.zip`，脚本逐个临时取出所需 test MP4，解码后自动清理临时视频。

原准备提交为 `c27e5de`。本地现有 9 项测试通过，包含生成视频的完整四组输出/恢复、微型原生 DINOv3 的 L 路由、SSD 原 PNG/视频重建的 SHA 一致、同帧张量逐值相等、残缺 gzip 恢复及固定 batch 的结果一致。提速代码已独立提交并推送 `b270528`、`3b91146`、`80f3105`，均只含本任务代码、测试与说明。

## 2026-12-29 服务器切换

原缓存共 9,883 帧、21,390 条有效画内查询，child/adult 为 12,806/8,584。PNG 共 13.19 GiB，位于机械盘 `/newhome`。45 个 test MP4 合计仅 87.74 MiB，因此从原 ZIP 在 `/tmp/fb-childplay-ssd-v1` 重建 PNG，逐帧 SHA 与原清单相等。8 个 CPU 片段并行的最终准备耗时 413.43 秒，原评测在准备期间继续。

服务器六项输入抽查覆盖三个帧的 448²/512²，原变换输出逐值相等，最大误差 0。全部固定权重及关键源码 SHA 与父 manifest 一致。校验记录位于服务器 `logs/childplay/20261229_{source_check,ssd_input_check,ssd_switch}.json`。

切换只停止原 ChildPlay shell/main/两 worker，PID 为 `2779080/2475656/1970213/1970214`。K100 旧 `.gz.tmp` 保留原样，恢复 10,303 条完整 JSON，按 batch=4 保留前 10,300 条，末尾 3 条重新计算。official、gs_dense 的完整报告及预测保持原样，续算入口复核 SHA、查询/GT 摘要及汇总后引用。

新运行 `20261229_vitl_ssd_v1`，启动 PID `3618745`，GPU2，FP32、TF32 关闭、batch=4、4 个 worker、每 worker 最近 64 帧张量 LRU。日志为服务器 `logs/childplay/20261229_vitl_ssd_v1.log`，小报告与逐查询输出在对应新 run_id 下。新 manifest、每单元报告记录父运行、SSD 回执、旧前缀和完成结果引用。K50 随后由同一进程执行。

23:45:29 的[提速快照](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/acceleration_audit.json)中，K100 已到 12,104/21,390。排除首批 CUDA 初始化后，1,800 个新增查询的速度为 15.656 条/秒，原 K100 历史平均为 0.604 条/秒，约 25.92×。对应 114.97 秒窗口中，数据等待为 0.140 秒，GPU2 为 90%。这是数据供给优化前后的运行观察，不是受控模型效率对比。快照时仍在运行，尚未得到 K100/K50 最终指标。

下一次先看 `cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/summary.json` 是否完整，再以逐查询 gzip 复核四组 GT 身份和分母，维护相应章节数据表。缺结果时不得填入第 3、4 章实测。SSD 位于 `/tmp`，重启或系统清理后须重新准备。提速日志仅为排障证据，不作为论文 GPU 效率测量。

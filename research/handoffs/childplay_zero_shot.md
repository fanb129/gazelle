# ChildPlay 零样本代码准备交接

用户已确认 ViT-L 四组，官方 GF Gaze-LLE-L、历史完整 GS-L、完整 GR-L 同权重 K100/K50。SR 暂不测，用户自行启动服务器，本会话不运行真实预处理、推理或训练。

[执行说明与命令](../../cscwd_router/CHILDPLAY_ZERO_SHOT.md) 是本任务入口。模型固定 GF 来源，GR 为 `20261219_vitl_v1` 选中第 3 轮。实现独立 L 构造器，以当前通用模型 forward 加载归档 L 权重，保留既有 B 训练入口。预处理按 test CSV 的片段内帧号从已下载 MP4 取帧，统一四组数据身份，报告 full/child/adult AUC/L2 和 GR 点覆盖。AP、P.Head 不测。

代码、测试及说明的九个文件在现有分支 `codex/coverage-aware-router` 单独提交，不包含分章表格。服务器使用执行说明中的 `git pull --ff-only`。无需手工解压 `clips.zip`，脚本逐个临时取出所需 test MP4，解码后自动清理临时视频。

本轮仅准备代码与本地生成数据检查。8 项测试、脚本语法、Python AST 通过，测试包含生成视频的完整四组输出/恢复及微型原生 DINOv3 的 L 路由；8 个关键模型源码 SHA 与归档一致。真实有效查询数、服务器大权重加载、实际视频帧对应和 CUDA 集成仍待运行。下一次先看 `results/childplay_zero_shot_v1/<run_id>/summary.json` 是否完整，再以逐查询 gzip 复核四组 GT 身份和分母，维护相应章节数据表。缺结果时不得填入第 3、4 章实测。

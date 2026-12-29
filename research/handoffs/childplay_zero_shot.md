# ChildPlay 四组零样本已完成并归档

用户确认 ViT-L 四组，官方 GF Gaze-LLE-L、历史完整 GS-L、完整 GR-L 同权重 K100/K50，SR 暂不测。用户先自行启动原运行，2026-12-29 授权本会话提速，2026-12-30 授权同步结果、更新第 3/4 章纯数据表、来源映射与本交接，单独提交推送。本轮不改论文正文、全局状态或其他会话文件。

## 当前证据入口

- [最终四组 JSON](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/summary.json)，运行 `20261229_vitl_ssd_v1`，**2026-12-30 00:18:57 +08:00 完成**，评测进程已退出。
- [核对说明](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/VERIFICATION.md)、[本地机器核对](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/verification.json)、[服务器只读核对](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/provenance/server_readonly_verification.json)。
- [路径与 SHA 映射](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/archive_manifest.json)，22 份原始文件共 11.375 MiB 已同步，包括四份逐查询 gzip、准备清单、父报告、K100 旧前缀、SSD 回执与执行日志。原 JSON 中的服务器路径保持不变。
- [第 3 章纯数据表](../../thesis/tables/03_gazespot.md) 新增 2 表 8 行，[第 4 章纯数据表](../../thesis/tables/04_router.md) 新增 3 表 22 行，编号 `CP-ZS-01`，对应[来源映射](../../thesis/tables/SOURCES.md)。第 3 章的 official / GS 与第 4 章为同一批预测，跨章复用。

## 协议与固定来源

GF 直接测试 ChildPlay test，无 VAT 权重、ChildPlay 训练或目标域选模。全部权重冻结，FP32、TF32 关闭、batch 4、每模型输入一人。头框取标注方框，仅对有效画内查询报告 full/child/adult AUC、归一化 L2，GR 另报告 GT 点覆盖。AP、P.Head 未测。原论文文献值与本次项目适配结果分别保留。

| 变体 | 骨干与输入 | GF 来源 | 权重 SHA 前缀 |
|---|---|---|---|
| official | DINOv2 ViT-L/14，448² | 官方 GF | abb2950b3f |
| A GS-L dense | DINOv3 ViT-L/16，512² | 历史 epoch_14 | 835ffc33fa |
| B GR-L K100 | DINOv3 ViT-L/16，512² | GR-02 GF 第 3 轮 | 6bb34775fa |
| C GR-L K50 | DINOv3 ViT-L/16，512² | 与 B 相同 | 6bb34775fa |

45 个 test 片段，共 9,883 帧、21,390 条有效画内查询。child/adult 为 12,806/8,584 条查询、8,978/7,946 帧，子集帧可重叠。原 test 共有 25,030 条查询，另有 1,259 条画外、2,381 条排除状态，本次未推理。准备清单记录 13 次画内坐标边界限制。

## 结果与核对

| 变体 | full AUC | full L2 | full GT 点覆盖 |
|---|---:|---:|---:|
| official | 0.947573734 | 0.101886738 | — |
| A GS-L dense | 0.955063804 | 0.093097413 | — |
| B GR-L K100 | 0.950074552 | 0.092880992 | 1.000000000 |
| C GR-L K50 | 0.953551456 | 0.093809536 | 0.988733053 |

GS 的全体 AUC 最高，K100 的全体 L2 最低。K50 相对同权重 K100 的 AUC 增加 0.003476903，L2 增加 0.000928543，约 1.00%。K50 的 GT 点未命中为 241 条，其中 child 162、adult 79。官方与 GS 的骨干、输入不同，不能将差值单独归因于某一组件。

本地已校验 85,560 条预测。四份完整 gzip 的 SHA、CRC、查询唯一性、顺序、GT 与分组分母均通过。共同查询/GT SHA 为 `b53ea5959cd6e797e314401da9e6535cf3e50b81797ff1effbcde414c740c68f`。重新汇总各子集指标的误差小于 1e-14；L2 独立复算最大误差不超过 1.12e-16。AUC 是重新聚合已保存的逐查询值，完整热图未归档，不宣称独立重算每条 ROC AUC。全部模型权重与关键源码、45 个 test CSV 已由服务器只读检查核实。

官方 / GS 在 `c27e5de / 20261228_vitl_seed0` 已完成，报告与预测原样复用。K100 旧 `.gz.tmp` 中 10,303 条完整 JSON 按 batch 边界保留 10,300 条，`80f3105 / 20261229_vitl_ssd_v1` 续算 11,090 条，末尾 3 条重算重叠逐条完全一致。K50 在新运行执行全部 21,390 条。K50 首批 trace 前 12 块为 1029、后 12 块为 517 token，含 5 个特殊 token；原运行逐批核对实际预算。

提速使用 SSD 同字节 PNG、4 个 worker 和同帧张量 LRU。9,883 帧在准备时 SHA 全部匹配，服务器六项输入抽查逐值相等。原[提速快照](../../cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/acceleration_audit.json)的 `status=running` 仅描述快照时刻，25.92× 为排障观察，不并入论文模型效率表。最终状态看最终报告。

## 复核与后续

从仓库根可离线重复核对，仅需 Python 标准库，不启动模型或连接服务器。

```bash
python3 -B cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/verify_archive.py
```

原准备提交 `c27e5de`，提速代码为 `b270528`、`3b91146`、`80f3105`，提速交接与快照为 `a17ad67`。[执行说明](../../cscwd_router/CHILDPLAY_ZERO_SHOT.md)保留历史入口；四组已收口，无需继续执行。SSD 属于临时缓存，本次归档和离线核对已不依赖缓存或服务器在线。

本任务关闭。交给 Master 归并实验索引、全局状态与章节论证，本轮未改这些文件。SR、目标域微调、多人或条件化消融均需用户另行确认后实施，不从本轮四组推导未测指标。

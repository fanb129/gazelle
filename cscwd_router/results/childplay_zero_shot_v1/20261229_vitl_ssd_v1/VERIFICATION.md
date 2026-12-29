# ChildPlay 四组零样本结果归档与核对

实验编号为 `CP-ZS-01`，最终运行 `20261229_vitl_ssd_v1` 于 **2026-12-30 00:18:57 +08:00** 完成。四组均为固定 GF 权重直接测试 ChildPlay，不使用 VAT 权重，不在 ChildPlay 训练或选模。全部使用 FP32、TF32 关闭、batch 4、每次模型输入一人。原始报告与预测已同步回本地并保留服务器原字节。

## 结果与样本

| 变体 | 源权重 SHA 前缀 | full AUC | full L2 | full GT 点覆盖 |
|---|---|---:|---:|---:|
| 官方 Gaze-LLE-L | abb2950b3f | 0.9475737337963085 | 0.10188673810523302 | — |
| A GS-L dense | 835ffc33fa | 0.9550638039437641 | 0.09309741279724776 | — |
| B GR-L K100 | 6bb34775fa | 0.9500745524533362 | 0.09288099225274193 | 1.0 |
| C GR-L K50 | 6bb34775fa | 0.9535514556797624 | 0.0938095356462664 | 0.9887330528284245 |

共 45 个 test 片段、9,883 帧、21,390 条有效画内查询。child 为 8,978 帧、12,806 条查询，adult 为 7,946 帧、8,584 条查询，两组帧可重叠。原 test CSV 共 25,030 条查询，画外 1,259 条、排除状态 2,381 条，本次不对这两部分执行模型。预处理记录有 13 次画内坐标边界限制。

## 核对结果

[本地核对记录](verification.json) 为 `passed=true`，[服务器只读核对](provenance/server_readonly_verification.json) 核实全部固定权重、骨干、关键源码和 45 个 test CSV。服务器检查于 2026-12-30 00:47:17 +08:00 完成，原、新评测 PID 均未匹配到仍在运行的本任务。

| 核对项 | 结果 |
|---|---|
| 同步原始文件 | 22 份，11.375 MiB；逐文件 SHA 和字节数一致 |
| 完整预测 | 4 × 21,390 = 85,560 条，四份 gzip CRC 与长度通过 |
| 查询与 GT | 身份唯一、顺序与准备清单一致，四组摘要相同 |
| 共同 GT SHA256 | b53ea5959cd6e797e314401da9e6535cf3e50b81797ff1effbcde414c740c68f |
| 子集汇总 | 从逐查询记录重新汇总 full/child/adult，误差小于 1e-14 |
| L2 独立复算 | 从原生 64² 网格预测和 GT 复算，最大误差不超过 1.12e-16 |
| official / GS 复用 | 原完成报告、预测和完整指标保持一致 |
| K100 续算 | 原前缀 10,300 条完全一致；另 3 条重算重叠逐条完全一致 |
| K50 实际执行 | 前 12 块 1029 token，后 12 块 517 token，含 5 个特殊 token |
| K50 GT 点覆盖 | full 21,149/21,390；child 12,644/12,806；adult 8,505/8,584 |
| SSD 帧回执 | 9,883 项路径/SHA 与原准备清单一致 |

K100 的历史 gzip 缺少 trailer，按原计划仅恢复完整 JSON 行并保留原 batch 边界，完整新预测的 gzip 则已通过 CRC。官方与 GS 的实际执行版本为 `c27e5de`，GR 续算执行版本为 `80f3105`。本次同步时服务器 HEAD 为 `a17ad67`，随后仅在本地增加归档与章节表。

AUC 核对为重新聚合已保存的逐查询 AUC；原始全热图未归档，不宣称独立重算每条 ROC AUC。L2 已独立复算。路由预算依据保存的首批执行 trace 及原运行逐批断言，GT 点覆盖由逐查询布尔值重算。模型权重与原 CSV 由服务器只读检查，未下载模型、图像或视频。

## 本地重复核对与路径映射

[archive_manifest.json](archive_manifest.json) 将服务器绝对路径映射到本仓库文件，记录原始和归档 SHA、字节数、压缩方式及原 mtime。原 JSON 内的服务器路径保持不变。四份预测位于 [predictions/](predictions/)，准备清单及 SSD 回执以 gzip 保存，解压字节与原 JSON 相同。父运行的 manifest 和两份完成报告位于同级 `../20261228_vitl_seed0/`。

从仓库根执行，仅需 Python 标准库，不启动模型或连接服务器。

```bash
python3 -B cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/verify_archive.py
```

服务器只读检查的实际执行源码已保存为 [check_server_sources.py](provenance/check_server_sources.py)，SHA 写入服务器核对记录。若需重查原权重与 CSV，可从仓库根执行以下命令，不启动推理。

```bash
ssh -o BatchMode=yes fb@3090.lab \
  'cd /home/fb/src/paper/gazelleV1 && PYTHONPATH="$PWD/.cscwd_eval_deps:$PWD" /home/fb/anaconda3/envs/py310/bin/python -B -' \
  < cscwd_router/results/childplay_zero_shot_v1/20261229_vitl_ssd_v1/provenance/check_server_sources.py
```

[第 3 章纯数据表](../../../../thesis/tables/03_gazespot.md) 复用 official / GS 两组，[第 4 章纯数据表](../../../../thesis/tables/04_router.md) 收录同一批四组及 GT 点覆盖，详见[来源映射](../../../../thesis/tables/SOURCES.md)。GF 直接跨域文献值、ChildPlay 目标域微调文献值与本次实测分别保留。SR、AP 和 P.Head 不属于本次四组。

原[提速快照](acceleration_audit.json)继续保留，其 `status=running` 描述快照时刻。25.92× 是数据供给优化前后的运行观察，不作为论文 GPU 效率测量。最终完成状态以 [summary.json](summary.json) 和本次核对为准。

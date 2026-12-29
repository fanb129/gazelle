# VR-02 CPU 回放

冻结 GR-02 C 与 VR-01 B3。任务与预设门槛见 [PLAN](PLAN.md)，正式结果见 [20261229_vr02_cpu_v1/REPORT](results/20261229_vr02_cpu_v1/REPORT.md)。A、B 都已实现并通过完整性核查，预设效果门槛均未通过。

原始交付提交为 `b8ab86c`。[执行记录](results/20261229_vr02_cpu_v1/execution.json) 中的 `git_head` 指执行起点，`run.py` 的 SHA 对应原始交付。验收修订补齐区间导出，区分 A、B 的视频簇数，并补充未恢复事件的事后分组。核验细节见 [VERIFICATION](results/20261229_vr02_cpu_v1/VERIFICATION.md)。

## 输入与复现

从仓库根运行。使用既有 `/opt/anaconda3/bin/python`；不需要 GPU、模型权重或视频图像，不重新拟合。VR-01 缓存路径与 SHA 来源见 [VR-01 REPRODUCE](../vr01/results/20261229_review/REPRODUCE.md)。需要：

- `../vr01/inputs/{train,test}_preprocessed.json`
- `../vr01/inputs/c_k50_predictions.jsonl.gz`
- `../vr01/inputs/20261229_gpu0_features/{train,test}_features.jsonl.gz` 与 `export_manifest.json`
- `inputs/test_preprocessed_tracks.json`：T1 记录的官方 test 原生逐人轨迹。
- `inputs/native_test_annotations.tar.gz`：原生 `annotations/test` 全部 298 人物 CSV，用于重建 legacy 平滑框并建立身份映射。

本轮本地缺少后两项，按当次授权只读服务器取得，未写服务器：

```bash
mkdir -p cscwd_router/vr02/inputs
scp -q -o BatchMode=yes fb@3090.lab:/newhome/fb/dataset/videoattentiontarget/cscwd_tracks/test_preprocessed_tracks.json cscwd_router/vr02/inputs/test_preprocessed_tracks.json
ssh -o BatchMode=yes fb@3090.lab 'tar -C /newhome/fb/dataset/videoattentiontarget -czf - annotations/test' > cscwd_router/vr02/inputs/native_test_annotations.tar.gz
```

数据缓存不入 Git；track SHA、按路径和内容计算的原生标注 manifest SHA 必须匹配 T1。完整包 tar 的封装 SHA 记录本轮输入身份，重新封装时以规范化的 CSV manifest SHA 核验内容。B 同帧匹配只用框，匹配后再独立校验 gaze/inout；框不唯一或缺失即报错停止，不猜测跨帧身份。

在独立输出目录复现；`run.py` 拒绝覆盖已有 `execution.json` 的完成运行：

```bash
vr02_output_dir=cscwd_router/vr02/results/NEW_RUN_ID
/opt/anaconda3/bin/python -m unittest discover -s cscwd_router/vr02 -p 'test_vr02.py' -v
/opt/anaconda3/bin/python cscwd_router/vr02/run.py --output-dir "$vr02_output_dir"
/opt/anaconda3/bin/python cscwd_router/vr02/audit.py "$vr02_output_dir"
MPLCONFIGDIR=/private/tmp/vr02_mpl /opt/anaconda3/bin/python cscwd_router/vr02/report.py "$vr02_output_dir"
```

`run.py` 先在 train rate-6 未报点集合选择阈值并写入 `train_selection.json`，随后才载入 test rate-1。`--stage A` 可在无轨迹时只交付 A；完整报告需 A、B 及独立审核。`audit.py` 用独立的标量计算和逐轨循环重算全部决策与事件，不调用主脚本的评分/事件函数。

## 产物

| 文件 | 用途 |
|---|---|
| `execution.json` | 提交、输入核验、底座身份、源码与协议 SHA |
| `train_selection.json` | 全精度阈值、train 分母和分组结果 |
| `A_results.json`、`A_risk_coverage.csv`、`A_per_video.csv` | 状态混淆计数、全部预设风险曲线和视频统计 |
| `B_identity_audit.json`、`B_identity_map.csv` | T1 输入核验与原生人物映射 |
| `B_results.json`、`B_events.csv`、`B_per_video.csv` | 误报、时延、未恢复、覆盖、正确点损失及配对区间 |
| `B_query_decisions.csv` | 每查询 B3、确认、EMA 分数与动作 |
| `independent_audit.json` | 独立复算、逐事件一致性和 B3 未恢复事件分组 |
| `REPORT.md`、PNG/PDF | 可读结论与独立图表 |
| `ARCHIVE_MANIFEST.json` | 本轮脚本、输入与结果的最终 SHA 清单 |

既有底座为 test-selected；train-only 只描述新增阈值选择。原 benchmark 头框有中心 11 帧平滑，回放仅证明“给定缓存预测后”的决策因果性。VAT 重入不等于真实遮挡恢复。本轮未验证在线开销、真实跟踪或外部数据泛化。

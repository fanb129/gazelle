# CSCWD 时序探针 v2 · 给 codex 的任务书（原始特征层时序）

> 状态：探针，非正式方案。目的：用最小改动验证"时序接在 DINOv3 原始多层特征（而非单帧成品特征）上，能否在去模块 GazeSpot 上提升 VAT 指标"。
> 前置：`cscwd_v1`（已归档）的 ConvLSTM 是接在 256 维单帧成品特征上失败的。本探针只改接入点，不改任务、不改数据、不改评测。

## 0. 目标（一句话）

在**去掉 GGSF/SASA 的 GazeSpot**（= DINOv3 冻结 + 四层特征 raw_concat + 冻结解码器）上，把时序适配器从"256 维成品特征"改接到"DINOv3 原始四层特征"，验证是否能把 VAT 的 AUC/L2/AP 相对该底座单帧明显改善。

## 1. 底座

- 模型：`gazelle_dinov3_vitb16_inout`（ViT-B，先做 B；L 后续再说）。
- 配置：`spatial_prior="none"`（无 GGSF）+ `fusion="raw_concat"`（无 SASA，四层直接 concat → linear 到 256）。
- 即论文 component ablation 的 baseline 行。checkpoint 用已有的 `train_vat_baseline/.../epoch_?.pt`（**路径和 epoch 先向用户确认**；init 自 `train_gazefollow_baseline` 的 GazeFollow 预训练）。
- 单帧底座全程 eval、参数冻结。

## 2. 接入点与结构（核心改动）

- 冻结 DINOv3 逐帧输出 4 层特征 `F = [f0, f1, f2, f3]`，每层 `[B, C, H, W]`，C=768、H=W=32（ViT-B @512）。
- 新增 4 个（或共享权重的 1 个）时序适配器，每层独立跑：

```
f'_k,t = f_k,t + conv1x1_{64→C}( ConvLSTM( conv1x1_{C→64}(f_k,t), state_k ) )
```

- `conv1x1_{C→64}` 降维、`conv1x1_{64→C}` 升维残差，残差投影**零初始化**（从单帧输出开始学习）。
- 4 层增强后的 `F'` 直接喂给原 `raw_concat` + linear + 冻结 decoder（heatmap_head / inout_head），结构不变。
- 复用 cscwd_v1 的 `ConvLSTMCell`（已过合成测试），把 `TemporalAdapter` 从"1 个 256 维特征"改成"逐层处理 C 维特征"。

## 3. 严格因果与状态

- 只用当前帧 + 过去帧，禁止未来帧、双向层。
- 同人物轨迹内保序；人物切换、原帧号缺口处清空 hidden/cell；跨 chunk 保留状态并 detach。
- 纯 RGB、真实头框，不进深度/未来帧/检测框。
- GT 只进训练监督和离线计分，不进模型观察或记忆。

## 4. 训练

- 冻结：DINOv3 backbone、GazeSpot 的 linear/transformer/heads。
- 只训：4 个时序适配器（降维/升维/ConvLSTM）。
- 损失：`L = heatmap_MSE + 0.1 * inout_BCE`（定位损失只用 GT 画内帧，状态损失用全部有效人物帧）。
- 首轮：seed=0, epochs=10, clip_frames=16, batch_size=4, hidden_channels=64, AdamW, lr=1e-4, wd=0.01, grad_clip=1.0（沿用 cscwd_v1 已验证配置）。
- 官方 train 全量训练，每 epoch 完整 test，按 AUC→L2→AP→较早 epoch 选一整轮。
- 特征缓存：沿用 cscwd_v1 的冻结特征缓存思路，但缓存的是 **DINOv3 原始四层特征**（不是 256 维成品特征）。

## 5. 对照与判据（pass/fail）

- 主对照：**去模块 GazeSpot 单帧 vs 去模块 GazeSpot + 时序**，同一 checkpoint、同一 test、同一评测脚本。
- 指标：AUC↑ / 归一化 L2↓ / In-Out AP↑（沿用 gazelle 标准协议）。
- **判死阈值（至少一项，且超过）：L2 降 ≥0.002，或 AUC 升 ≥0.002，或 AP 升 ≥0.003。否则判死，停止，如实记录。**

## 6. 交付

1. 本地合成验证：零初始化时输出=底座单帧、适配器梯度正常、base/decoder 冻结、因果状态与重置正确、训练/评测读写走通。
2. 服务器 nohup 命令（GPU、python 路径、全部参数、日志、输出路径）+ 小结果 git 回传命令。
3. 真实结果回写 `implementation_plan.md` + `PROGRESS.md`，数字只写真实跑过的。

## 7. 待用户确认（开工前）

- 去模块底座的 VAT checkpoint 确切路径 + epoch（`train_vat_baseline`）。
- 时序接 4 层（本任务书默认）还是先只接最后一层做最小验证。
- ViT-B 先做（本任务书默认），L 是否并行。

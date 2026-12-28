# 服务器数据集索引

服务器 `fb@3090.lab`，数据根目录 **`/newhome/fb/dataset/`**。2026-12-25 按服务器日期只读核实。代码主目录为 `/home/fb/src/paper/gazelleV1`。数据和缓存留在服务器，各次实验的实际输入按对应 manifest 追溯。

| 数据集 | 服务器路径 | 当前状态 |
|---|---|---|
| GazeFollow（GF） | `/newhome/fb/dataset/gazefollow_extended/` | 已使用。图像在 `train/` 和 `test2/` |
| VideoAttentionTarget（VAT） | `/newhome/fb/dataset/videoattentiontarget/` | 已使用。图像在 `images/`，另有 `annotations/`、`test_preprocessed_subsets/` 和旧时序缓存 |
| GOO-real | `/newhome/fb/dataset/gooreal_data/` | 已使用。图像在 `gooreal.zip`，完整测试标注为 `gooreal_test_preprocessed.json` 与 `testrealhumansNew.pickle` |
| ChildPlay Gaze | `/newhome/fb/dataset/ChildPlay/` | 2026-12-24 已下载，视频在 ZIP 内，标注已解压。尚未接入或评测 |

GF 和 VAT 使用各自目录的 `train_preprocessed.json`、`test_preprocessed.json`。本次标注文件 SHA-256 与 [GF](../../cscwd_router/results/gazespot_router_v1/gazefollow/vitl/seed0/20261219_vitl_v1/manifest.json)、[VAT](../../cscwd_router/results/gazespot_router_v1/vat/vitl/seed0/20261219_vitl_v1/manifest.json) 及 [GOO-real](../../cscwd_router/results/gooreal_zero_shot_seed0/vitb/k50/summary.json) 对应记录一致。

## ChildPlay 下载状态

- 早期 MM 材料中的“未下载”已过时。`clips.zip` 含 401 个 MP4，均通过 ZIP 成员 CRC 检查。`annotations/{train,val,test}/` 中有 330、26、45 份对应的 CSV，片段名和划分与 `clips.csv`、`splits.csv` 一致。另有 `videos.csv`、`README.md` 和原包 `ChildPlay-gaze.tar.gz`。
- 清单共 120,549 帧，实际标注 257,927 个人物帧。其中 2,164 行 `inside_visible` 的坐标为 `(-1, -1)`，分布在 train 和 val。此处仅记录实物情况，尚未逐帧解码或确定评测口径。

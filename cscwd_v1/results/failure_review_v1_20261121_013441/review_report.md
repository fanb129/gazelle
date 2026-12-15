# GazeSpot 人工案例包

官方 train 和 test 均用于人工分析/方法开发；无 validation。后续 test 不是独立验证。

Package: `gazespot-review-75c32f5e927b0d2f8cff`。打开 `/home/fb/src/paper/gazelleV1/experiments/cscwd_failure_review_v1/failure_review_v1_20261121_013441/index.html`，无需网络或服务。

默认只显示当前帧，不揭示 GT/类别/L2。先填写当前判断，再展开历史记录证据，最后揭示 GT。

浏览器本地保存标注；请主动导出 JSON/CSV 备份。JSON 可导回同一 package。

| Split | Category | Candidates | Requested | Selected | Shortfall |
|---|---|---|---|---|---|
| train | large_l2 | 8893 | 16 | 16 | 0 |
| train | inout_false_negative | 2757 | 8 | 8 | 0 |
| train | inout_false_positive | 13847 | 8 | 8 | 0 |
| train | medium_l2 | 17793 | 8 | 8 | 0 |
| train | correct_control | 51709 | 8 | 8 | 0 |
| test | large_l2 | 2066 | 16 | 16 | 0 |
| test | inout_false_negative | 1782 | 8 | 8 | 0 |
| test | inout_false_positive | 4459 | 8 | 8 | 0 |
| test | medium_l2 | 4132 | 8 | 8 | 0 |
| test | correct_control | 11698 | 8 | 8 | 0 |

按类别抽样的比例不代表总体失败占比。所有帧来自同一人物的连续原帧，包含当前和过去，无未来帧。

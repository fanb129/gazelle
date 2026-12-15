# GazeSpot + ConvLSTM：结果来源

2026-11-20，基线代码已实现并完成本机合成检查，尚无本轮真实VAT缓存、训练或评测结果。

- 原始checkpoint：`/home/fb/src/paper/gazelleV1/experiments/train_vat_sasa_ggsf/2026-03-12_19-24-13/epoch_7.pt`。
- 服务器仓库：`/home/fb/src/paper/gazelleV1`；数据根：`/newhome/fb/dataset/videoattentiontarget`。
- 旧实验来源记录完整保存在 `cscwd_v0/results/RESULT_PROVENANCE.md`。旧源码/报告内的原路径和SHA不作批量改写，历史复现对应归档前提交 `a77c8be`。
- 新作业完成后在此记录实际命令、代码/数据/checkpoint SHA、结果报告和服务器大型工件路径。
- `code/scripts/train_convlstm.py` 在实际运行时自动追加输入checkpoint/轨迹、两split缓存及每轮checkpoint/selected/last的服务器路径和SHA；小报告位于 `results/<run_id>/`，大型缓存/checkpoint留服务器。首次训练开始时登记缓存，之后每轮追加checkpoint。
- 本机检查记录见 [LOCAL_CHECKS.md](LOCAL_CHECKS.md)。合成工件位于临时目录，未作为VAT结果登记。

## convlstm_v1_seed0_20261120_130802 / 2026-11-20T06:26:00.307413+00:00

- Code commit: `5bebdb9affe1fcb13649bb402089a0f3d955e4c7`.
- Command: `/home/fb/anaconda3/envs/py310/bin/python cscwd/code/scripts/run_baseline.py --data-root /newhome/fb/dataset/videoattentiontarget --train-tracks /newhome/fb/dataset/videoattentiontarget/cscwd_tracks/train_preprocessed_tracks.json --test-tracks /newhome/fb/dataset/videoattentiontarget/cscwd_tracks/test_preprocessed_tracks.json --checkpoint /home/fb/src/paper/gazelleV1/experiments/train_vat_sasa_ggsf/2026-03-12_19-24-13/epoch_7.pt --cache-root /newhome/fb/dataset/videoattentiontarget/cscwd_task_features_v1/convlstm_v1_seed0_20261120_130802 --output-dir /home/fb/src/paper/gazelleV1/experiments/cscwd_convlstm_v1/convlstm_v1_seed0_20261120_130802 --report-dir /home/fb/src/paper/gazelleV1/cscwd/results/convlstm_v1_seed0_20261120_130802 --provenance /home/fb/src/paper/gazelleV1/cscwd/results/RESULT_PROVENANCE.md --device cuda:0 --cache-batch-size 4 --num-workers 4 --seed 0 --epochs 10 --clip-frames 16 --batch-size 4 --hidden-channels 64 --learning-rate 0.0001 --weight-decay 0.01 --gradient-clip-norm 1.0 --log-every 100`.
- CUDA_VISIBLE_DEVICES: `1`; internal device: `cuda:0`.
- Reports: `/home/fb/src/paper/gazelleV1/cscwd/results/convlstm_v1_seed0_20261120_130802`; checkpoints: `/home/fb/src/paper/gazelleV1/experiments/cscwd_convlstm_v1/convlstm_v1_seed0_20261120_130802`.
- Protocol: complete official train; complete official test every epoch; no validation. Test selects one epoch by AUC descending, L2 ascending, AP descending, earlier epoch.

| Artifact | Server path | SHA256 |
|---|---|---|
| Base checkpoint | `/home/fb/src/paper/gazelleV1/experiments/train_vat_sasa_ggsf/2026-03-12_19-24-13/epoch_7.pt` | `058793f58a1ad3f6e08a721d776a2a0412a2f0ebc5917b11dd0f78b29672f9ea` |
| Backbone | `/home/fb/src/paper/gazelleV1/checkpoints/dinov3_vitb16_pretrain.pth` | `73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c` |
| train tracks | `/newhome/fb/dataset/videoattentiontarget/cscwd_tracks/train_preprocessed_tracks.json` | `96e2392c6b4470c6101525921b8e2ab5b03f326a26bb0fccf7b2650099a78fff` |
| train index | `/newhome/fb/dataset/videoattentiontarget/cscwd_task_features_v1/convlstm_v1_seed0_20261120_130802/train/index.json` | `e816b0d31b3ec48b5dc65c95fbfffeaed98756506dad823c1c371fbed391c550` |
| train x | `/newhome/fb/dataset/videoattentiontarget/cscwd_task_features_v1/convlstm_v1_seed0_20261120_130802/train/x.npy` | `feec6a59bcec1226d3f37df4e1eed826a24f5ef4e3b630e9cfd5a4ca98803271` |
| train z | `/newhome/fb/dataset/videoattentiontarget/cscwd_task_features_v1/convlstm_v1_seed0_20261120_130802/train/z.npy` | `1e1e4b1de2768f33b8e4c04415bc72ed2d1a9bbcaae431b3f07b93c0d1dd7c82` |
| train heads | `/newhome/fb/dataset/videoattentiontarget/cscwd_task_features_v1/convlstm_v1_seed0_20261120_130802/train/heads.pt` | `2a97a43018215800caacdb00e14b8418dbad854e9712eb19de26ffc5b44b2d5f` |
| test tracks | `/newhome/fb/dataset/videoattentiontarget/cscwd_tracks/test_preprocessed_tracks.json` | `ee3a7514aa72507849c04c299f0394ee4b31721c3fbb1d05147708196cc4de82` |
| test index | `/newhome/fb/dataset/videoattentiontarget/cscwd_task_features_v1/convlstm_v1_seed0_20261120_130802/test/index.json` | `bb08bc3c9c6585a7e1c3bfb3618db5a6530a049a532c76a413af9ec49685e858` |
| test x | `/newhome/fb/dataset/videoattentiontarget/cscwd_task_features_v1/convlstm_v1_seed0_20261120_130802/test/x.npy` | `239f904f22430760dbf842c262c473e8d1ba0520cc779ac13b9dd744906381b1` |
| test z | `/newhome/fb/dataset/videoattentiontarget/cscwd_task_features_v1/convlstm_v1_seed0_20261120_130802/test/z.npy` | `5f9b1e09aab5e731c1fdf68ddb2f8b9f21e3e8d767ebcac8990dee60f9e03fd2` |
| test heads | `/newhome/fb/dataset/videoattentiontarget/cscwd_task_features_v1/convlstm_v1_seed0_20261120_130802/test/heads.pt` | `2a97a43018215800caacdb00e14b8418dbad854e9712eb19de26ffc5b44b2d5f` |
| Epoch 1 | `/home/fb/src/paper/gazelleV1/experiments/cscwd_convlstm_v1/convlstm_v1_seed0_20261120_130802/epoch_01.pt` | `f0f374a6db24cf98cb11836fdff409b45f3710f4d452b1db22238805fad1165a` |
| Epoch 2 | `/home/fb/src/paper/gazelleV1/experiments/cscwd_convlstm_v1/convlstm_v1_seed0_20261120_130802/epoch_02.pt` | `d8d36aedc528a1f235b936da61da87e55a51c05c55526b7f8d9cdc8c1a53940e` |
| Epoch 3 | `/home/fb/src/paper/gazelleV1/experiments/cscwd_convlstm_v1/convlstm_v1_seed0_20261120_130802/epoch_03.pt` | `b105fe3d4204ee9956b51e4b17d45047d1f6ecbbaa2fa9ac033179bc099155b3` |
| Epoch 4 | `/home/fb/src/paper/gazelleV1/experiments/cscwd_convlstm_v1/convlstm_v1_seed0_20261120_130802/epoch_04.pt` | `5995b9bfae097f81071d6fe8b3ab4efdd78ec777cefc59d43441fbfe4805612c` |
| Epoch 5 | `/home/fb/src/paper/gazelleV1/experiments/cscwd_convlstm_v1/convlstm_v1_seed0_20261120_130802/epoch_05.pt` | `d38510d492aa3264f79287cadab3d0013cbb6d79f93b16d961ec4d93e6111d95` |
| Epoch 6 | `/home/fb/src/paper/gazelleV1/experiments/cscwd_convlstm_v1/convlstm_v1_seed0_20261120_130802/epoch_06.pt` | `d019e67bf7fb42c3ac9baf2d7c79e14089a1472b233b6508b75655084e693936` |

## failure_review_v1_20261121_013441 / 人工失败案例包

- Code: `97b3fab7fcae4d9cd34bd96b90e7add5dc658397`; command: `/home/fb/anaconda3/envs/py310/bin/python cscwd/code/scripts/build_failure_review.py --data-root /newhome/fb/dataset/videoattentiontarget --train-cache /newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/r1_train_predictions --test-cache /newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/test --output-dir /home/fb/src/paper/gazelleV1/experiments/cscwd_failure_review_v1/failure_review_v1_20261121_013441 --report-dir /home/fb/src/paper/gazelleV1/cscwd/results/failure_review_v1_20261121_013441 --provenance /home/fb/src/paper/gazelleV1/cscwd/results/RESULT_PROVENANCE.md --seed 0 --history-frames 16 --max-history-frames 64 --large-l2-cases 16 --fn-cases 8 --fp-cases 8 --medium-cases 8 --control-cases 8 --score-threshold 0.5 --large-l2-quantile 0.9 --max-per-track 2 --max-per-video 6 --image-max-side 768 --jpeg-quality 85 --archive`.
- Train and test both used for manual analysis and method development; no validation.
- Package: `gazespot-review-75c32f5e927b0d2f8cff`; case count: 96.
- Manifest: `/home/fb/src/paper/gazelleV1/experiments/cscwd_failure_review_v1/failure_review_v1_20261121_013441/case_manifest.json`; SHA256: `72afc7a1cf55377b27733b7d670e4a9c2c01253738ca2e4420b9ade2a6d2a71b`.
- Viewer: `/home/fb/src/paper/gazelleV1/experiments/cscwd_failure_review_v1/failure_review_v1_20261121_013441/index.html`; SHA256: `860c3749f851108bd71211e0b0bb2cd571d19c7aa0cbe0062f02f046d5c9c98f`.
- train prediction index: `/newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/r1_train_predictions/index.json`; SHA256: `aadb2646d5b99ac57191025f88155e767fc203999b71ee05ea60edce72da7770`.
  - heatmap: `/newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/r1_train_predictions/heatmap.npy`; SHA256: `a26d901918e5969cea32d3e1d22f6fcc84ebef47d44baff742a7672ef6d9b0a6` (verified).
  - inout: `/newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/r1_train_predictions/inout.npy`; SHA256: `9910c4811b1ac24d4a7f444ded3e77c301f54817657e648d06fe12b2381ce533` (verified).
  - argmax_xy: `/newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/r1_train_predictions/argmax_xy.npy`; SHA256: `56f7743df02018f7570911e2d3b59fef4fe749104911854bb88753956e33ce6c` (verified).
- test prediction index: `/newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/test/index.json`; SHA256: `57b161c434a0760322c1707a2e57269b0977f3bd58b3f7814cfd7618c2f175f6`.
  - heatmap: `/newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/test/heatmap.npy`; SHA256: `092fef89534b93892fa6d5caa3cfb22dc136d91a93869f4a3f99287a8a0ce01c` (verified).
  - inout: `/newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/test/inout.npy`; SHA256: `234dbab7f8310e9f330b3d1ea21a2066de576d1277f69a34e5df2b6a9335fcbd` (verified).
  - argmax_xy: `/newhome/fb/dataset/videoattentiontarget/cscwd_cache/gazespot_vitb_epoch7/test/argmax_xy.npy`; SHA256: `1bb588501a83258e6854f98836d2662fd386caa01571b034281ea4bd7729c9cc` (verified).
- Archive: `/home/fb/src/paper/gazelleV1/experiments/cscwd_failure_review_v1/failure_review_v1_20261121_013441.zip`; SHA256: `019f5451093185a1c260498343196864ded44b50ffbf46de4cbbe8eb41dd49be`.

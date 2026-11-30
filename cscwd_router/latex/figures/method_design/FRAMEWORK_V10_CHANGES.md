# FRAMEWORK-V10 · 真实热图叠加显示

2026-11-30，Draft。当前 `ai_drafts/fig_framework_v10.png`／SVG。

- 按用户反馈改善(a)末端三张热图的可读性。v09使用真实64×64预测的纯色热图，低值背景占比大；v10将同一预测叠加原RGB显示。
- P1／P2／P3继续来自 `vat_multi_00::predictions.union.heatmaps`，三人共用vmin=0、vmax=0.8226649761199951的线性色阶和turbo色图，50%RGB＋50%热图。64×64到768×432只作双线性显示重采样。
- 主图输出缩略图改为11.5×6.46875mm，保留原图16:9，重排输出支路；a其余模块和b／c保持v09设计。输入、support、选择和所有预测值均沿用归档案例。
- 提供三个独立 `fig_framework_v10_heatmap_overlay_p*.png` 和并排预览 `fig_framework_v10_heatmaps.png`／SVG；保留纯色热图、v09主图和v09指南。

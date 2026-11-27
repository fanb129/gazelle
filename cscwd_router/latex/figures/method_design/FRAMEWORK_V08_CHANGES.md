# 框架图 v08 · 保留 a／b／c，精简内部

日期：2026-11-27。当前 `ai_drafts/fig_framework_v08.png`／SVG，状态 **Draft**。按用户澄清，保持与 v07 相近的三面板总体架构。

| 面板 | v08 修改 | 保留的关键关系 |
|---|---|---|
| (a) 总览 | 换成真实 RGB 与三人共享输出；多层融合与逐人解码合入一个 decoder 框 | Dense prefix→Gather→Sparse suffix→Grid restore→Decoder；Router 向 Gather 与 restore 提供同一 S；raw 中层激活回填 |
| (b) Router | 三路投影／池化／打分细节合并成人物条件框和共享 predictor；max-union 与 Top-K 合为一框 | 逐人 support、共同排序、一次 Top-K、K=512、实际共享 mask |
| (c) 回填 | 删除所有公式，保留三张蓝绿格点示意和一个 Fill | 同一位置 S 替换，未选位置用中层激活，完整网格随后归一化 |

真实数据统一使用 VAT `vat_multi_00` 的 `predictions.union`：三人 support、共同 mask／索引、三个热图与 in/out 来自同一共享路径。模块与 (c) 格点为原理示意；输入和 (b)／输出数组均为真实归档。

细节去向：special tokens、原位置 RoPE、投影算子、head／escape 优先项、回填公式仍由方法正文说明。回填后 LN、四层特征先 repeat 再 projection 的顺序保持实现，图中以 decoder 与 caption 概括。

稳定 ID 仍为 `fig:framework`／`FIG_ROUTING_OVERVIEW`，(a)/(b)/(c) 引用保持对应。原 v07 图片和 `ppt_guides/fig_framework_v07.md` 留作详细历史版，当前指南为 `ppt_guides/fig_framework.md`。

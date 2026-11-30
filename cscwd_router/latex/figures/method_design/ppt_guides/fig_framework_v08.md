# fig:framework · 真实素材精简版 v08

日期：2026-11-27。状态 **Draft**。当前 `ai_drafts/fig_framework_v08.png`／SVG。**保留 v07 的 a／b／c 三面板架构，精简各面板内部。** 历史详版指南为 `fig_framework_v07.md`；相对路径以 `method_design/` 为基准。

## 三面板分工

| 面板 | 保留 | 精简 |
|---|---|---|
| (a) 总体框架 | 共享全图前段、Gather、共享稀疏后段、回填、逐人解码；Router 在下方提供同一 S | 四层网格、repeat／concat／projection 合入多层逐人 decoder；RoPE 与特殊 token 说明移入图注／正文 |
| (b) 人物条件路由 | 人物条件→共享 support 预测→三人 support→max-union＋一次 Top-K→共享 S | 场景、头部外观／坐标、相对几何用一个条件框概括；省去独立投影层、池化子节点、tanh／softmax 等算子展开 |
| (c) 网格恢复 | 深层格点、中层格点、按同一 S 回填、完整网格、归一化 | 保留蓝绿色位置示意，移除全部公式 |

## 真实素材与示意

- 输入使用 `../final_inframe3_seed0/assets/vat_multi_00.jpg` 和三个真实头框，原 P1／P2／P3 色彩保持红／蓝／绿。
- 三幅支持图、共同 mask 与三个输出热图均来自 `../../../results/final_visualizations_inframe3_seed0/cases/vat_multi_00.json::predictions.union`，对应同一共享三人路径。
- 真实 support／heatmap／mask 素材另存 `ai_drafts/assets/fig_framework_v08_*.png`，可直接用于 PPT。
- (c) 为机制示意：三张 5×5 网格的选中位置严格相同，标 Schematic。1-based 青绿坐标为 (1,2)、(2,4)、(2,5)、(3,1)、(4,3)；实际预算仍是 512/1024。

## 页面与字号

最终双栏 **178×103 mm**；PPT 使用 **35.6×20.6 cm**，缩小 50%。正文至少 8.5 pt，模块 8.8–9.7 pt，面板标题 10.2–10.4 pt；PPT 字号乘 2。

Prefix 浅蓝 `#DEECF8`／`#608EB7`，Router 浅紫 `#EEE2F8`／`#7946AE`，suffix 青绿 `#DFF2EC`／`#258C79`，decoder 浅橙 `#FCE6CB`。人物身份色 `#E64B35`／`#4DBBD5`／`#00A087`。

## 布局坐标

最终图 mm，左上为原点；PPT 乘 2：

| 区域／模块 | x, y, w, h |
|---|---|
| (a) 外框 | 1, 1, 176, 55 |
| (b) 外框 | 1, 58, 120.5, 43 |
| (c) 外框 | 124, 58, 53, 43 |
| (a) RGB | 2, 16.5, 24, 13.5 |
| Dense prefix | 31, 15, 20, 18 |
| Gather | 56, 19, 12, 10 |
| Sparse suffix | 74, 15, 21, 18 |
| Grid restore (c) | 104, 15, 21, 18 |
| Multi-level per-person decoder | 136, 15, 21, 18 |
| Router (b) | 45, 38, 39, 13 |
| (a) 三个真实热图 | x=166，y=10.5/23/35.5，8.5×8.5 |
| (b) 合并条件框 | 4, 72, 18, 20 |
| (b) 共享 predictor | 26, 72, 21, 20 |
| (b) 真实支持图 | x=61，y=67/77.5/88，13×约7.31 |
| (b) max-union＋Top-K | 82, 72, 23, 20 |
| (b) 真实共享 mask | 111, 77.5, 8, 8 |
| (c) Deep／Mid-layer | x=127，y=68/85，各11×11 |
| (c) Fill | 145, 77, 13, 9 |
| (c) Full grid | 163, 76, 11, 11 |

## 必要连线

(a) 中 RGB→prefix→Gather→suffix→restore→decoder→逐人输出。Router 分别接受中层特征与头框，S 向上进入 Gather，同一 S 向右进入 restore。上方蓝线来自 raw 路由层激活，用于 Intermediate fill；该线在归一化前取值。

(b) 一个条件框连接同一个 shared predictor，输出干线分成三路进入真实 support；三幅图再连入合并的 max-union＋Top-K，输出实际共享 S。头部／escape 优先项仍在总预算内，具体规则放正文，不另拆小框。

(c) Deep 仅选中格有青绿激活，Mid-layer 全蓝；两者接 Fill，S 接 Fill 顶部。输出在相同位置用青绿，其余蓝色；下方写 Then normalize，保留操作顺序。

## 英文标签

- (a)：Overall framework; RGB + queries; Shared dense prefix; 1024 patches; Gather; Shared sparse suffix; 512 patches; Person-conditioned Router (b); Head boxes; S; Same S; Intermediate fill; Grid restore (c); Multi-level per-person decoder; P1/P2/P3; VAT in/out; Draft。
- (b)：Person-conditioned routing; Scene; Head cues; Geometry; Shared support predictor; Max-union + Top-K; K = 512; Shared S。
- (c)：Grid restoration; Deep; Mid-layer; Fill; S; Full grid; Then normalize; Schematic。

## 分组与引用

按 A_Overall／B_Router／C_Restore 分组；B 内只用 Cues／Predictor／Supports／Selection 四组，C 内三个网格复制同一母组。避免特征线穿过 1024 patches、身份标签或输入框。

稳定 ID 保持 `fig:framework`，(a)/(b)/(c) 引用仍有效。脚本为 `../../../code/scripts/render_framework_figure.py`；重排记录见 `generation_prompts/fig_framework_v08_recipe.md`。当前 PNG／SVG 为 Draft，确认后登记终图。

# 动机 v02／框架 v08 图中文字审阅

2026-11-28。任务号 FIG-TEXT-REVIEW-20261128。逐字查看两张 PNG，并从对应可编辑 SVG 提取标签，与当前方法正文、图注和实现核对。

**结论：两图没有明显拼写错误，1024／512／K=512 的空间预算正确。主要修改是让标签准确指向数据和操作：头框坐标、预算内优先项、索引与mask、网格恢复。维持现有简化布局，不需要恢复 v07 的全部内部模块。**

## 1. fig_motivation_v02.png

### 建议修改的标签

| 位置／当前文字 | 建议英文 | 原因与画法 |
|---|---|---|
| 头部裁剪下 `Query` | `Queried person` | 裁剪用于标识人物；这个标签更明确。若保持短标签，`Query` 本身也正确 |
| 从裁剪通向 Router 的红色虚线 `Head box` | `Head-box coordinates` | 头框坐标是真实条件输入。箭头最好从原图中的红框或坐标端口出发，避免看成向 Router 额外输入头部 RGB 裁剪；头部外观来自 prefix 网格池化 |
| 两端执行图下 `1024 patches`／`512 patches` | `Suffix: 1024 patches`／`Suffix: 512 patches` | 当前数字正确。增加更新阶段的限定，可明确右图显示深层执行位置；未选位置仍经过全图前段，并用于后续回填。PPT中可分两行，也可保留现有短标签并在图注交代 |
| `RGB + query` | 可保留；更具体可用 `RGB + GT head box` | 当前为单个人物，query单数正确；明确GT头框有助于说明输入接口 |

`Head box` 不是拼写或语法错误，主要是图中“头部裁剪→Router”的连线语义容易被理解为独立头部输入分支。现有图注已经正确说明裁剪仅作身份图标，建议图内与之统一。

### 可以保留的文字

- `(a) Full-token encoding`、`(b) Person-conditioned routing`：与两行对照含义一致。
- `Dense prefix`、`Dense suffix`、`Sparse suffix`：前后段术语正确。
- `All patches`、`Full-image deep processing`：对应上行全空间深层执行。
- `Router`、`Support + Top-K`、`Router support`：动机层面的简写可用，具体优先项在方法图和正文展开。
- `Select before deep execution`：正确，图中指进入编码后段之前选择。若希望严格对应模块，可用 `Select before the suffix`，不是必须修改。
- `K = 512`：正确，是空间patch的整数预算。

图一上行没有写官方GazeLLE或独立dense baseline，当前是全token执行范式示意，与现有图注一致。512／1024统计空间patch，不包含另外保留的5个特殊token；这项说明保留在caption即可。

## 2. fig_framework_v08.png

### 优先修改

| 位置／当前文字 | 建议英文 | 说明 |
|---|---|---|
| (a) `Grid restore (c)` | `Grid restoration (c)` | 使用名词模块名，与(c)的标题统一；原写法能理解，但表达不够自然 |
| (b) `Max-union + Top-K` | `Max-union + priorities + Top-K` | 实际顺序是逐位置max、加入head／escape优先项，再做一次Top-K。可以保留一个框、拆成三行，不增加细粒度模块 |
| (b) mask图下 `Shared S` | `Shared mask` 或 `Shared mask m_S` | 该图显示二值选中mask；上方端口可写 `Indices S`。S是索引集合，mask是同一选择的网格表示，不能作为两套独立选择理解 |
| (a) 输出旁只有 `VAT in/out` | 增加 `Per-person heatmaps`，保留 `VAT in/out`；或合并为 `Heatmaps + VAT in/out` | 三幅彩色图展示的是热图；`VAT in/out`这个标签本身正确，但不能单独作为三张图的名称 |

优先项与预算对应实现 `q(p)=max_i s_i(p)+3H(p)+2E(p)`、`S=TopK(q)`。当前caption已经写对，将框内文字补齐即可。`K=512`继续保持，不在Top-K后额外增加head／escape位置。

### 可选精确化：现有词语并非拼写错误

| 当前文字 | 更精确的选择 | 使用建议 |
|---|---|---|
| `Intermediate fill`（上方旁路线） | `Route-layer activations` 或 `Raw route tokens` | 旁路线携带原始路由层激活，填充操作发生在(c)；这两个名称更像数据线标签 |
| `Multi-level per-person decoder` | `Multi-layer fusion + per-person decoder` | 当前词组可用；后者明确“四层特征融合＋逐人解码”，与正文的四层通道拼接一致 |
| `Scene / Head cues / Geometry` | `Scene features / Pooled head appearance / Box + relative geometry` | 现有三个总称正确。需要展开时按左列改，换行适配框宽；也可继续用短标签，由caption解释池化、四维框和六维相对几何 |
| (c) `Deep` | `Selected deep activations` | 对应选中位置的深层原始激活 |
| (c) `Mid-layer` | `Route-layer activations` | 对应回填来源，和Router所用归一化特征作区分；caption说明是raw激活 |
| (c) `Fill` | `Scatter + fill` | 更明确选中深层激活按原位置回写，其余位置保留路由层激活 |
| (c) `Then normalize` | `Then apply LayerNorm` | 当前英文和顺序正确；新标签仅更明确归一化算子 |
| `RGB + queries` | 可保留；也可用 `RGB + GT head boxes` | 这里有三个人物，queries复数正确 |

`Shared dense prefix`、`Gather`、`Shared sparse suffix`、`Person-conditioned Router`、`Shared support predictor`、`Same S`、`Full grid`、`Schematic`以及P1/P2/P3均可保留。Shared predictor表示参数共享、逐人应用；不是只计算一个所有人物相同的support。`Max-union`指逐位置最大值，不是将各自Top-K集合做并集。

### 两处数据连接与文字对应

1. **补头框到逐人decoder的输入。** 目前(a)的头框虚线只接到Router。decoder实际也使用头框嵌入，见 `gazelle/model.py:308`；给橙色模块增加同源头框支路，能解释共享图像特征如何输出不同人物的结果。
2. **多层融合保留前段特征来源。** 四层不是全部由最后一个恢复网格产生。前两层来自prefix，后两层恢复后再融合；如果将橙色框改为fusion＋decoder，可加一条 `Early features` 短注支路，或继续在caption明确2/5/8/11（B）。不需要重新展开整个特征库。

## 3. 数字与最终排字

- 输入512×512、patch16，对应32×32=1024个空间patch；K50选择512个，编码后段另外保留5个特殊token。两图现有patch数量没有错误。
- 框架(c)三张5×5概念网格的选中坐标一致，恢复后再归一化的顺序正确；这次不需要重画格点。
- 两图的 `Draft` 是状态标签，人工确认后的论文导出版本移除。
- 优先保留短标签，按上面“优先修改”补语义；可选长标签通过换行或caption说明，避免为了展开术语缩小字号。

本轮产出是文字审阅与替换建议，PNG／SVG、真实案例和PPT文件均保持原版本。

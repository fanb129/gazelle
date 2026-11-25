# AI 草案生成与审阅记录

日期：2026-11-26。阶段 W15-FIG-V1，当前讨论入口 **fig_framework_v03.png**，全部版本均为 **Draft**。

## 实际生成

使用内置 `image_gen.imagegen`，未使用 CLI／API fallback。首次从英文规格生成，随后两次以本地上一版 PNG 为编辑目标；三个版本均保留原图字节，未通过绘图脚本改写 AI 图像。

| 版本 | 实际提示词 | 输入参考／目标 | 输出 | 本版变化 |
|---|---|---|---|---|
| v01 | `generation_prompts/fig_framework_v01.txt` | 新图生成，无工具输入参考图 | `ai_drafts/fig_framework_v01.png` | 建立总览、Router、回填三面板 |
| v02 | `generation_prompts/fig_framework_v02.txt` | v01，图像编辑目标 | `ai_drafts/fig_framework_v02.png` | 深层 8/11 先回填；特征库移至下方；增加匹配的 F5／S 端口和头框坐标输入 |
| v03 | `generation_prompts/fig_framework_v03.txt` | v02，图像编辑目标 | `ai_drafts/fig_framework_v03.png` | F5 从 block-5 单独分支；补齐特殊 token 支路；回填经四层特征库再进入 projection |

生成原始文件位于 `/Users/fanb/.codex/generated_images/01a213bf-43da-7a71-bec2-1090b7729fe2/`，原始 basename 和 SHA 登记在 `ASSET_MANIFEST.json`。项目交接使用本目录副本。

风格参考为本地 MM PDF 第 4 页图 3，目视采用“总览＋模块细节”、白底、浅色块、细箭头的组织；该 PDF 没有作为 imagegen 图片参数上传。真实案例机制图用于核对语义与后续定性图，不是 AI 编辑底图。

## 文字与机制审阅

逐版查看生成结果，当前 v03 已包含：

- 全图 dense prefix、block-5 路由点和单条 sparse suffix；输入为 RGB＋真实头框。
- 中层场景、头部区域池化、头框坐标和相对几何；逐人 softmax→pointwise max→预算内优先项→一次 Top-K。
- K50 的 512/1024 空间预算，另保留 5 个特殊 token；selected patches 保持原始 RoPE。
- raw block-5 激活回填、两个深层取样点 8/11、归一化和四层 2/5/8/11 特征库；逐人 decoder 的头框条件接口。
- S 与 F5 使用匹配命名端口；独立 3×512 与共享 512 标为空间槽位。
- 概念输入、support 与回填缩略网格标 Schematic；图中保留 Draft。图内未添加实验曲线、精度或速度倍数。

PPT 连接规范额外明确两个实现细节：scatter 与 Gather 复用同一 S；Router 输入 F5 已归一化，而未选位置回填源是归一化前 raw block-5 激活。回填面板重画时使用 `T_l`／`F_l=LN(T_l)`，与正文符号统一。

## 缩小检查与重绘安排

- 原图尺寸：1683×935 px；宽 178 mm 时约高 98.9 mm。PPT 预留 178×105 mm，增加文字与连线留白。
- 使用 `ai_drafts/fig_framework_v03_print_check.html` 在浏览器检查双栏 178 mm 与单栏 86 mm；两张图均成功加载。DOM 实测显示尺寸分别为 672.75×373.75 CSS px、325.04×180.57 CSS px；已查看整页截图。
- 双栏主流程、三面板关系与颜色可辨。Router 左侧小标签、总线长字和 ViT-L 索引在缩小后偏小：人工重画正文采用 9–10 pt，辅助注至少 7.5 pt；删除冗长总线标签，将 ViT-L 索引移入图注，并给条件模块增宽。
- 单栏完整图不采用；单栏需拆面板并重新排字。保留对照 HTML，可本地直接打开，无需运行模型。

## 交接

当前可讨论图：`ai_drafts/fig_framework_v03.png`。配套有一页规划、PPT 分区与形状规范、全部英文标签、逐项连接表、中英 caption 和真实 union 图的重排方案。

稳定 ID 为 `fig:framework`，对应中文 `FIG_ROUTING_OVERVIEW`；独立真实图使用 `fig:union`，对应 `FIG_QUERY_UNION`。本轮不改中文正文与英文模板。`ppt_sources/` 和 `final/` 等待人工重绘稿；确认后登记 Approved 与最终 PDF／SVG／PNG 路径。

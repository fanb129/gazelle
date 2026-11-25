# fig:union · 与主图合并及真实图重排

日期：2026-11-26，Draft。本轮优先使用主图 (b) 的机制示意，单独真实图用于实验定性分析。下列相对素材路径以 `method_design/` 为基准。

- 主图机制：三个 support→逐位置 max→预算内优先项→一次 Top-K→一条共享 suffix；槽位对比写 Independent: 3 x 512 suffix patch slots 与 Shared: 512 suffix patch slots。
- 真实图来源：`../final_inframe3_seed0/vat_multi_00_mechanism.png` 及同名 SVG；完整可追溯入口在 `../../../results/QUALITATIVE_FIGURES.md` 和 `../../../results/final_visualizations_inframe3_seed0/manifest.json`。不要使用 AI 重造照片、GT、预测和 support。
- 若单独排版：建议双栏 178 mm，保留“同图不同查询／support／实际选区／共享输出”四种信息；要改列数或字体时由原便携 case 与 CPU renderer 重排，保留原图不覆盖。
- 单栏 86 mm 只选同图两人查询及一张共享选区，标签重新排大；不能把现有四列真实机制图整体缩小。
- 人物身份颜色沿用真实图 P1 珊瑚红、P2 蓝、P3 绿；与主图保持一致。星号为 GT，叉号为预测；不能将 support 峰值当作预测点。
- 跳过位置仅表示 suffix 不更新该 patch；dense prefix 仍全图执行，未选位置随后用路由层激活回填。槽位关系与完整模型耗时分别表达。

若真实图独立出现，使用 `fig:union`；若只保留方法图 (b)，引用 `fig:framework`(b)。显示图号由排版决定。

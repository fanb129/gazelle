# fig:union · 与主图合并及真实图重排

日期：2026-11-27，Draft。精简主图 v08 的 Router 区概括多人机制，独立真实图用于实验定性分析。下列相对素材路径以 `method_design/` 为基准。

- 主图机制：三个 support→max-union＋一次 Top-K→一条共享 suffix；预算内优先项由正文说明。Independent: 3 x 512 suffix patch slots 与 Shared: 512 suffix patch slots 的槽位关系在独立真实机制图／实验中表达。
- 真实图来源：`../final_inframe3_seed0/vat_multi_00_mechanism.png` 及同名 SVG；完整可追溯入口在 `../../../results/QUALITATIVE_FIGURES.md` 和 `../../../results/final_visualizations_inframe3_seed0/manifest.json`。不要使用 AI 重造照片、GT、预测和 support。
- 若单独排版：建议双栏 178 mm，保留“同图不同查询／support／实际选区／共享输出”四种信息；要改列数或字体时由原便携 case 与 CPU renderer 重排，保留原图不覆盖。
- 单栏 86 mm 只选同图两人查询及一张共享选区，标签重新排大；不能把现有四列真实机制图整体缩小。
- 人物身份颜色沿用真实图 P1 珊瑚红、P2 蓝、P3 绿；与主图保持一致。星号为 GT，叉号为预测；不能将 support 峰值当作预测点。
- 跳过位置仅表示 suffix 不更新该 patch；dense prefix 仍全图执行，未选位置随后用路由层激活回填。槽位关系与完整模型耗时分别表达。

真实图独立出现时使用 `fig:union`；精简方法图整体使用 `fig:framework`，描述 Router 区域即可。显示图号由排版决定。

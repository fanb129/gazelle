# 现有中文稿会话：按补充消融更新实验章

你在 `/Users/fanb/src/gazelle`，分支 `codex/coverage-aware-router`。这是当前中文稿的局部修订任务。补充实验已完成并回传审核，请直接修改实验章、消融表及整稿阅读版，完成后给我具体修订文本讨论。

## 风格要求（很重要）

- 避免防御性写作：进展记录不写“风险／待解决问题”清单，不反复强调“可能不对／需验证”；直接写做了什么、结果、下一步。
- 正文采用正式论文语言，说明实验设置、观察到的结果和解释；内部审核、SHA、失败调参过程和版本讨论放工作备注。
- 通过具体数字直接表达结论，完整保留两个数据集的结果。GF定位改善和VAT定位的反向结果都正常陈述，不用反复自我否定或写成所有指标一致提升。
- 本轮以已有中文稿为基础，完成局部修订并保留已确认章节的行文风格。

## 先读这些本地资料

1. `/Users/fanb/src/gazelle/cscwd_router/writing_prompts/SHARED_CONTEXT.md`。
2. `/Users/fanb/src/gazelle/cscwd_router/latex/chinese/STATUS.md`、`sections/04_experiments.md`、`manuscript_zh.md`、`TABLE_FIGURE_MAP.md`和`TERMINOLOGY.md`。
3. `/Users/fanb/src/gazelle/cscwd_router/results/W20_OVERNIGHT_REVIEW.md`：补充实验结论、继承关系和写作接力说明。
4. `/Users/fanb/src/gazelle/cscwd_router/results/final_ablation_seed0/summary.json`：旧的三个已完成条件；只读取completed行。
5. `/Users/fanb/src/gazelle/cscwd_router/results/overnight_20261126/unconditional/gazefollow/vitb/summary.json`与`/Users/fanb/src/gazelle/cscwd_router/results/overnight_20261126/unconditional/vat/vitb/summary.json`：新增无人物条件路由结果。
6. `/Users/fanb/src/gazelle/cscwd_router/results/overnight_20261126/unconditional/inherited_support.json`：新增条件的support继承与训练安排。需要精确差值时读`/Users/fanb/src/gazelle/cscwd_router/results/overnight_review_20261127.json`。

使用已回传小报告完成本轮写作，不启动服务器任务。现有三章的贡献边界和文献沿用已确认内容。

## 本轮要落实的修改

### 1. 更新§4.4及TAB_CONDITION_ABLATION

将原三个配置保留，增加“无人物条件路由（unconditional）”一行。表格增加一列“头部优先项（Head priority）”，明确以下区别：

- `unconditional`：只用场景打分，不读取头部外观、绝对头框和相对几何，也不加入head priority。
- `scene_only`：学习打分只用场景，但保留head priority。
- `scene_geometry`：学习打分使用场景、绝对头框和相对几何，不使用池化头部外观；保留head priority。
- `full`：场景、头部池化外观、绝对头框和相对几何全部启用；保留head priority。

四者均保留固定escape规则，在同一K50空间预算下比较。**四者的decoder都保留真实头框提示，用于指定被预测人物。** 新增行移除的是Router人物条件。

核对用数值如下。正式表可延续统一四位小数，覆盖率保留两位；差值按原JSON未舍入值计算。

| 配置 | Head priority | GF AUC ↑ | GF Avg L2 ↓ | GF Min L2 ↓ | GF覆盖率 ↑ | VAT AUC ↑ | VAT L2 ↓ | VAT AP ↑ | VAT覆盖率 ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 无人物条件路由 | × | 0.955625 | 0.102472 | 0.043785 | 90.52% | 0.941937 | 0.098811 | 0.871635 | 95.92% |
| 仅场景打分 | ✓ | 0.956205 | 0.101614 | 0.043444 | 90.27% | 0.940565 | 0.100693 | 0.886334 | 94.95% |
| 场景＋空间几何 | ✓ | 0.956018 | 0.101514 | 0.043611 | 91.39% | 0.940438 | 0.100879 | 0.886571 | 95.27% |
| 完整人物条件 | ✓ | 0.956236 | 0.101550 | 0.043420 | 94.58% | 0.940033 | 0.100131 | 0.883183 | 96.33% |

重写设置和caption，将原“所有配置采用相同头部优先规则”改为与四行匹配的说明。区分“固定优先规则下的学习打分输入消融”与“完整去除Router人物条件”，保留`TAB_CONDITION_ABLATION`语义ID。

### 2. 根据实际差异重写分析

完整条件相对新增unconditional的结果：

- GF：AUC增加0.000612，Avg L2降低0.000922，Min L2降低0.000365，目标点覆盖增加4.06个百分点。
- VAT：AP增加约1.15个百分点，覆盖增加约0.41个百分点；unconditional的AUC更高0.001904、L2更低0.001320。

分析围绕“固定预算分配、目标位置保留和不同指标的权衡”展开。直接说明完整条件在GF定位、两数据集覆盖及VAT画内／画外判别上的收益，同时保留VAT无人物条件配置定位更好的观察。新增对照同时移除了打分条件与head priority，其差值不能单独归因于头部外观。旧的三个保留head priority配置仍用于讨论学习打分输入。

§4.4建议采用一段设置、四行表及一至两段分析，保持六页论文对应体量。

### 3. 补充必要的训练来源说明

新增unconditional复用旧scene-only已学习3轮的support，从该support checkpoint中尚未做稀疏适配的原decoder开始重新适配5轮，再迁移VAT8轮。head priority仅影响离散选择，原support阶段可微损失由相同的场景软分布计算，因此复用已有打分权重。

GF新报告的`training_epochs.support=0`表示本次没有重复训练support，已有3轮学习来自继承；这不是未训练Router。正文仅保留理解对照所需的简短设置说明，完整继承和原始选模协议记入`TABLE_FIGURE_MAP.md`及工作备注，沿用之前对详细选模段落的篇幅取舍。

### 4. 主模型及其他表保持原始对应

AP专项中B/L新增8轮均未超过原模型，最终权重及预测与原模型相同。主模型VAT AP继续为B `0.883183`、L `0.891592`，主表、同权重K100/K50质量与效率、多人表均沿用现有模型和数字。

主模型训练设置继续使用原GF→VAT配置；MLP专项的`1e-2`设置与失败分析仅放工作备注。新unconditional的定位指标属于消融行，与完整条件主模型分别报告。

## 输出与交接

修改范围以 `/Users/fanb/src/gazelle/cscwd_router/latex/chinese/` 为主：

1. 更新`sections/04_experiments.md`及同步拼接的`manuscript_zh.md`。
2. 更新`TABLE_FIGURE_MAP.md`：新增两份原始summary路径、head priority区别、继承记录、差值来源；需要时补充`TERMINOLOGY.md`中“无人物条件路由”的定义。
3. 更新`STATUS.md`和入口README，记录实验修订版本、完成内容及英文接力事项；本轮实验状态为Discussing，等待我讨论修订正文。
4. 引言、相关工作和方法三章沿用阶段确认版本。英文LaTeX由英文会话后续同步，本轮给出修改摘要即可。
5. 检查四行指标与原JSON、caption与优先规则、整稿与章节源的一致性。保持当前引用键和语义ID。
6. 按既有约定同步`implementation_plan.md`及`PROGRESS.md`；自动本地Git提交本轮文件，逐项暂存，保留工作区已有用户修改。

完成后直接展示新版§4.4设置、表格和结果分析，说明其他主结果保持原值，列出产出文件与commit供我继续讨论。

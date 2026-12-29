# 材料与版本索引

## 取证顺序

- 还原投稿用原 PDF，版本对应的 LaTeX 用于定位公式与表，审稿答复、中文草稿和后续代码分别保留。
- 解释实验用 run_id 对应 manifest、原始 JSON 和审核。核对运行时的 commit、权重与输入。需要精确值时使用原始记录，稿中舍入值用于引用该稿。
- 研究选择看 [决策](DECISIONS.md) 与用户最新指令。聊天记录用来还原缘由，不能代替实验或投稿凭证。
- 目录移动后按文件名、内容 SHA 和历史提交定位。不按 mtime 认定哪一份已提交。

## 三份投稿材料

| 研究 | 冻结文件和定位 | SHA-256 |
|---|---|---|
| GS · MM 2026 | [匿名稿](../rebuttal/2026ACMMM-fanb-final-3.pdf) 第 3–5 页方法，第 4 页图 3，第 8 页消融 | `48fb0bd2bdacd69437442a3765e5a6bb36602137a2fec12164c4a4329d80fdb9` |
| GS · ICASSP 2027 | [改投稿](../icassp2027/Fan.pdf) 第 1 页 [21]、第 2 页图 2、第 3–4 页实验 | `4c5b37bc7409d6cb080e38aa062dc687c41570e86f520e95cb8907c1c94ad26e` |
| SR · CSCWD 2027 | [用户指定终稿](../cscwd_router/latex/ieee_template/IEEEtran/cscwdV1.pdf) 第 3 页图 2、第 5 页表 I–IV、第 6 页图 3。归档 `3c7229d` | `944abb02740577be453f9b694be208fe0a5de033d7e06fe72b501dca72383631` |

- MM 的 [附录](../rebuttal/Appendix%20of%20GazeSpot.pdf)、[OpenReview 作者侧存档](../rebuttal/Gaze%20in%20the%20Crowd_%20Frustum-Aware%20Feature%20Aggregation%20for%20Robust%20Gaze%20Target%20Estimation%20_%20OpenReview.pdf)、[答复](../rebuttal/rebuttal.pdf) 分别支持补充结果、提交时间和答复内容。
- ICASSP 的 [原始评审](../icassp2027/rebuttal/reviews.pdf)、[争议追溯](../icassp2027/rebuttal/reviews_analysis_zh.md)、[回复工作稿](../icassp2027/rebuttal/reviews_zh.md) 和 [数字来源](../icassp2027/RESULT_PROVENANCE.md) 各有用途。回复工作稿不等同于系统提交回执。
- CSCWD 的 [英文源文件](../cscwd_router/latex/ieee_template/IEEEtran/main.tex) 和 [中文稿状态](../cscwd_router/latex/chinese/STATUS.md) 可作写作参考。用户指定的技术版本确定。历史对话出现过投稿入口关闭及补交咨询，正式成果清单若需投稿号、接收或收录证明，单独核实，不据文件名推断。
- [Mi 等人，ECCV 2026](https://arxiv.org/abs/2606.29334) 及 [方法全文](https://arxiv.org/html/2606.29334v1) 用于第 2、3 章。`icassp2027/main.tex` 使用 `mi2026objectaware`。其他文献从 [早期调研](../cscwd_v0/literature_review.md)、[数据集说明](../cscwd_v0/datasets_and_metrics.md) 和 [CSCWD 参考文献](../cscwd_router/latex/ieee_template/IEEEtran/references.bib) 找线索，引用前查原文。

Mi 等人的论文在本机另有 `gazelle/tmp/pdfs/multiscale_object_aware.pdf` 阅读缓存，核对第 3.2–3.5 节时可用。该缓存未由 Git 跟踪，跨设备以 arXiv 原文为准。

## 第二个根目录

本机 `~/Documents/毕业论文/`。工作区主根 `~/src/gazelle/`。服务器和其他克隆可能只有主根。

- `开题相关-题目不能变-后续内容可以调整/` 下自己的文件为 `学术学位研究生学位论文开题报告表-范彬.docx`、`学术学位研究生学位论文开题报告表-范彬(1).docx`、`学术学位研究生学位论文中期考评表-范彬.docx` 及 `学术学位研究生学位论文中期考评表-范彬_打印.docx`。同目录含 `开题-范彬.pptx` 和 `开题整体逻辑闭环设计.docx`。详见 [承诺差异](../thesis/REQUIREMENTS.md)。
- `师兄论文/` 有 xks、wcz、yxl、jhy 等 PDF、肖望的跨域识别学位论文、mxx 子目录的论文与答辩材料。适合比较章节衔接、篇幅和图表组织。保留在本机，不搬运他人源码或结论。
- `其余文献/基于多策略方法的注视目标估计_高升.pdf` 可作中文领域术语与选题结构参考。该目录旧 `PROGRESS.md` 仅追溯早期规划。

第 5 章结构参照 `师兄论文/面向未知类别的跨域辐射源个体识别方法研究与实现_肖望.pdf`。正文第 5 页图 1-2 为两项算法与系统的关系，第 58–68 页为动机及机制，第 69–77 页含回放输入、实现和五项测试，第 78 页结束（PDF 页码加 8）。参考论证方式，架构和篇幅不作学校要求。

## 可追溯的项目对话

会话名称仅供追查，以下要点已落到项目文件。日常接手不依赖聊天权限。

| 历史会话 | 带入的研究信息 |
|---|---|
| Master | 固定题目、工作划分、第五章问题、train/test 约定、两根协作方式 |
| 第5章｜选题调研与骑行驾驶场景评估 | 可靠性与实例辨识候选。Master 对照肖望论文后按 D014 收束，最终以用户确认方案为准 |
| 撰写中期报告指定部分 | 当时引用带 (1) 的开题版本，研究进展按完成工作概括，数据采集尚不确定 |
| 实现 T1 时序轨迹恢复、实现 CSCWD 时序基线 | 停止 D7，转向 ConvLSTM 试验，随后保留失败分析，重新研究空间路由 |
| cscwd_router主、中文稿、英文稿、画图 | SR 的研究、投稿 PDF 和可编辑源文件分开保留，旧中文确认只针对当时版本 |
| ICASSP2027 | 强调头框提供空间先验，解释方向推断与掩码监督，追查跨表口径 |
| 大论文-router+gazespot | 从 B 扩展到 L，冻结执行版本，GF→VAT，B/L 已完成审核。最后的 GPU3 补测已回传 |

首次梳理的范围为项目可见的相关对话、仓库与本机学校文件。补充外部反馈时注明来源和确认范围。

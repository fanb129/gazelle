# CSCWD近两年相关论文阅读

按CSCWD 2025–2026会议发表筛选，已下载两篇CSCWD 2025公开全文。两者的会议、标题、作者、DOI和页码已核对出版方提交的Crossref记录；PDF已检查标题、作者、页数，并渲染目视检查。原PDF不作修改，版本与SHA见 [sources.json](sources.json)，正式会议引用见 [references.bib](references.bib)。

| 推荐阅读顺序 | 论文与本地PDF | 对我们的用途 | 下载版本 |
|---|---|---|---|
| 1：先看六页论文如何组织 | [Customizing Visual-Language Foundation Models for Multi-Modal Anomaly Detection and Reasoning](CSCWD2025_Customizing_VLM_Anomaly_Detection.pdf) | 视觉基础模型的条件化适配；适合参考动机、方法图、消融和定性案例在六页中的安排 | CSCWD 2025，pp.1443–1448；作者arXiv v3，2025-05-20更新，6页 |
| 2：再看与注视最接近的应用落点 | [Recognition of Group Actions from Individual Actions in Brainstorming Sessions](CSCWD2025_Group_Actions_Eye_Contact.pdf) | 多人会议中的eye contact与群体协作，直接连接注视目标检测热图和人物头框 | CSCWD 2025，pp.1362–1367；HAL作者存档，正文6页＋仓库封面1页 |

## 1. 视觉基础模型论文：重点看什么

作者为Xiaohao Xu、Yunkang Cao、Huaxin Zhang、Nong Sang、Xiaonan Huang。看PDF第1页如何从具体应用需求引出通用基础模型与条件信息，再看第3–4页如何安排条件组合、实验设置和结果表；第5–6页有解释性案例。它研究工业异常检测及多模态prompt，不是注视目标估计，也没有我们的稀疏suffix，可作为同会行文和图表的参考。

会议年份为2025；arXiv编号始于2024，不把预印本首次上传年份当作会议年份。所下载v3的作者名单与2025会议记录一致。

来源：[正式DOI](https://doi.org/10.1109/CSCWD64889.2025.11033177)、[作者公开v3](https://arxiv.org/abs/2403.11083v3)、[作者项目](https://github.com/Xiaohao-Xu/Customizable-VLM)。

## 2. 多人注视论文：重点看什么

作者为Shigeru Fujita、Kenji Sugawara、Thierry Gidel、Claude Moulin、Insaf Setitra。PDF第1页是HAL封面，从第2页开始正文。建议读第2页的会议协作动机、第4页的Attention Target Detection介绍，以及第5–6页的流程图、互看判定算法与热图。

全文明确调用现有Attention Target Detection模块生成注视热图，再结合头框判断人物是否互看；它并非只有头姿规则，也没有训练本文这种条件化稀疏Router。适合支撑“会议协作分析需要知道参与者看向哪里”的应用动机，不能作为我们的同任务精度或速度对照。现有模块中的时序机制不属于本项目的单帧方法。

来源：[正式DOI](https://doi.org/10.1109/CSCWD64889.2025.11033359)、[作者HAL存档](https://hal.science/hal-05388863v1)、[会议官方议程](https://cscwd2025.hds.utc.fr/files/CSCWD2025-Preliminary-Program-0326i.pdf)。

## 关于2026年的直接相关论文

已确认DNE-Net发表于CSCWD 2026，DOI为 [10.1109/CSCWD68734.2026.11582113](https://doi.org/10.1109/CSCWD68734.2026.11582113)，[官方议程](https://fyust.edu.cn/gjhyqk/cscwd2026/program.pdf)列出该题目。此次未找到可公开获取的全文，故未用摘要、会议议程或其他同名论文代替PDF。

这两份存档用于阅读论证和图表组织；正式稿格式继续使用本目录上级已核对的CSCWD 2027 IEEE conference模板。

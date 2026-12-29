# 范彬硕士研究导航

**《基于视觉基础模型的注视目标估计方法研究与实现》**

研究对象是给定 RGB 场景和指定人物头框，预测注视目标热图，适用时判断画内外。主线从复杂场景定位，推进到单帧深层计算分配，再研究连续视频中的可靠输出。两项算法研究支撑第 3、4 章，第 5 章以系统框架、原型和任务验证收束。

先读 [当前状态](STATUS.md)。数字从 [实验索引](experiments/INDEX.md) 进入原始记录。服务器数据位置、划分与 ChildPlay 下载核查见 [数据集索引](experiments/DATASETS.md)。投稿、学校文件和历史对话从 [来源](SOURCES.md) 查找。全文结构见 [三级目录](../thesis/OUTLINE.md)。

## 研究与章节对应

| 任务 | 必读 | 需要解决的核心问题 |
|---|---|---|
| Master 总体规划、开题答辩 | [阶段承诺](../thesis/REQUIREMENTS.md) · [决策](DECISIONS.md) · [协作](WORKFLOW.md) | 分清固定题目、可调整路线和已验证工作 |
| 第 1、2 章 | [绪论](../thesis/chapters/01_introduction.md) · [相关工作](../thesis/chapters/02_related_work.md) · [术语](TERMINOLOGY.md) | 概括贡献，引用原论文，比较同类方法 |
| 第 3 章、MM、ICASSP | [章节](../thesis/chapters/03_gazespot.md) · [GazeSpot](works/gazespot.md) · [交接](handoffs/ch03_gazespot.md) | 头部条件门控与多层融合，核对复杂场景证据 |
| 第 4 章、CSCWD | [章节](../thesis/chapters/04_router.md) · [单帧 Router](works/spatial_router.md) · [完整模型扩展](works/gazespot_router.md) · [交接](handoffs/ch04_router.md) | 先说明路由机制，再验证它能否接入第三章模型 |
| 第 5 章 | [章节](../thesis/chapters/05_video.md) · [早期时序](works/temporal_exploration.md) · [VR-01 归档](handoffs/ch05_feasibility.md) · [VR-02 任务](handoffs/ch05_vr02.md) | 保留 B3，判断未报点时的状态价值与重入恢复 |
| 第 6 章、答辩 | [总结](../thesis/chapters/06_conclusion.md) · [实验协议](experiments/PROTOCOLS.md) | 逐项核对结论与适用范围 |
| 正文、排版、图表 | [写作规范](../thesis/WRITING_GUIDE.md) · [LaTeX 方案](../thesis/latex/README.md) | 章节档案保存论证过程，定稿源文件集中维护 |

## 快速辨认版本

| 标识 | 说明 | 首选材料 |
|---|---|---|
| GS | MM 原稿与 ICASSP 改投，同一研究。空间门 GGSF 后称 HCSG，随后 SASA | [ICASSP](../icassp2027/Fan.pdf) 第 2–4 页 |
| SR | CSCWD 单帧多人共享路由，`none/raw_concat` | [最终稿](../cscwd_router/latex/ieee_template/IEEEtran/cscwdV1.pdf) 第 3–6 页 |
| GR | 学位论文完整模型，`ggsf/sasa` 加路由，和 SR 共享代码目录 | [汇总及独立补测](../cscwd_router/results/gazespot_router_v1/FINAL_REVIEW_20261221.md) |
| TM | STAG 与 ConvLSTM 已归档，旧文档的下一步已过期 | [历史结论](works/temporal_exploration.md) |
| VR | 连续视频可靠输出，已完成 VAT 单帧对照 | [数据](../thesis/tables/05_reliability.md) · [下一步](handoffs/ch05_vr02.md) |
| VD | 旧预算复核方案，暂缓 | [VD-01 备查](handoffs/ch05_vd01.md) |

## 维护方式

研究档案解释方法，章节档案说明如何论证，实验登记指向原记录，交接只记下一步。不同粒度的文档相互链接。旧 [PROGRESS](../PROGRESS.md) 按关键词检索，避免把历史命令当作待办。

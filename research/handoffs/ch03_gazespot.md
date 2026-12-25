# 第 3 章交接 · 先定证据，再写实验

**当前**　MM 原稿和 ICASSP 改投均在 [GS 档案](../works/gazespot.md)。已核对主方法与投稿表，尚未撰写学位论文正文。没有待执行训练。

## 接手任务

先读 [第 3 章](../../thesis/chapters/03_gazespot.md)、[ICASSP 第 4 页](../../icassp2027/Fan.pdf) 表 3 / 4(b) 及 [评审追溯](../../icassp2027/rebuttal/reviews_analysis_zh.md)。输出可进入学位论文的表项、需要脚注的位置和未解决项。

1. VAT ≥4 人子集共 2,167 帧、9,525 个头部查询。[零扰动结果](../../rebuttal/results/p0/vat_crowd_bbox_noise_test_crowd_ge4.json) 为 0.1339071269 → 0.1241311517。由未舍入值计算相对降幅约 7.30%。投稿表 3 的 7.5% 来源于展示值，引用时说明口径。表 4(b) 基线 0.139 对应运行仍待追溯，不能拿它作分母。
2. [复杂度原记录](../../rebuttal/results/p0/complexity_latency.json) 见 448 和 512 两种输入，区别系统比较与受控模块比较。若要做同分辨率对照，先列缺项，避免把历史实验写成已经对齐。
3. [相关工作](../../thesis/chapters/02_related_work.md) 与第 3 章统一术语。GS 条件门与 Mi 等人的显式方向视场按数据流区分。

**交付**　每项给出稿件页表、原文件和可支持结论。若缺配置就停在待核实，是否新增实验由 Master 讨论。影响第 1、2、3、6 章。

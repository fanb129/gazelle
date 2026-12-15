# ICASSP 2027 审稿意见与讨论提要

更新：2026年12月9日。

阅读方式：评分仅列原文与分数，不作分析；总述、优点合并为中文段落；Weaknesses／修改建议按整条意见给出英文原文、中文翻译，再用 `> ` 写简短分析、对应位置与回复思路。英文保持原文，仅合并PDF换行。批注属于内部讨论材料，先说明论文已有的设计和证据，再明确需补充呈现的内容。

## 先讨论的几件事

- **已定位：表3基线身份与笔误。**作者已确认，表3使用Gazelle／Gaze-LLE的DINOv2 last-layer baseline，L2应为0.133，原0.134为笔误；表4(b)中的0.139属于DINOv3 last-layer baseline，不需更改。两者是不同骨干的结果。按表内0.133→0.124计算，相对下降约6.8%，正文原7.5%也需同步更正。
- **P1：集中用已有证据回应。**表4(b)已经做DINOv3 last-layer对照，表4(a)已经分解多层、SASA和HCSG的增量；表1用于主基准比较，表4用于方法与骨干分析。
- **P2：补充呈现与表述。**四档头框扰动、模型配置标注、图注和贡献表述，可以让已有结果更容易被读者看到。

**last-layer对照的回复主线：**先引用表4(b)已有的DINOv3 last-layer baseline与GazeSpot结果，再承诺将表4的基线对照集中纳入表1，方便直接比较。内部修订安排是同时呈现DINOv3的ViT-B与ViT-L设置，数值按作者最终实验记录填列；正式rebuttal只说明表格调整，不展开具体型号安排。

**本次更新范围：**修正本讨论稿中的分析，并在文末附初步rebuttal；论文源码尚未同步修改。审稿原文及其译文仍保留评审当时看到的0.134和7.5%，更正放在批注与回复中。表3表头／表注应明确DINOv2 baseline与DINOv3 GazeSpot，§3.2–3.3及结果来源说明应同步标注；最终百分比以该次DINOv2实验的未舍入结果核定，约6.8%为按现有三位小数计算的数值。

## Scores

Small scores follow the previously checked [28-point community convention](https://gist.github.com/wizicer/3edf35044f1c8461608804580c2d3954). Q1–Q8 maxima: 2, 4, 4, 3, 5, 3, 3, 4. The official Q1–Q8 labels sum to 36; their total is shown for reference. These sums are not an official acceptance formula.

Overall evaluation follows the [SPS five-level rubric](https://signalprocessingsociety.org/sites/default/files/uploads/conferences_events/docs/SPS_Conference_Organizer_Guidelines.pdf#page=87): Definite reject=1; Marginal reject=2; Borderline=3; Marginal accept=4; Definite accept=5. It is independent of the small-score total.

| Reviewer | Small score /28 | Official label total /36 | Overall /5 | Overall evaluation |
| --- | ---: | ---: | ---: | --- |
| A63D（第1位审稿人，大分4/5） | **20** | 28 | **4** | Marginal accept |
| BDD0（第2位审稿人，大分4/5） | **21** | 29 | **4** | Marginal accept |
| AAEB（第3位审稿人，大分5/5） | **24** | 32 | **5** | Definite accept |
| 3262（第4位审稿人，大分3/5） | **20** | 28 | **3** | Borderline |
| Arithmetic mean | **21.25** | 29.25 | **4.00** | — |

## Paper and response information

Source: [reviews.pdf](/Users/fanb/src/gazelle/icassp2027/rebuttal/reviews.pdf), 9 pages. Printed on 3 December 2026, 00:56.

Paper Number: 16524.

Paper Title: GAZESPOT: HEAD-CONDITIONED SPATIAL GATING AND MULTI-LEVEL FUSION FOR ROBUST GAZE TARGET ESTIMATION.

Authors: Bin Fan; Tongjie Pan; Huiyu Zhai; Tao Zhou; Yalan Ye.

Affiliation: University of Electronic Science and Technology of China.

Author Response to Paper Reviews

Submit your reviewer response by writing text only in the box at the bottom of the page. One response should be written, addressing as many reviews as you choose. You may identify each review by the 4-character code in the red boxes.

Response limit: 400 words in total. The PDF does not display the response deadline.

## Reviewer A63D（第1位审稿人，大分4/5）

### Ratings

| Question | Reviewer selection | Score |
| --- | --- | ---: |
| Is the work within the scope of the conference and relevant to ICASSP 2027? | Scope relevance is marginal | 1/2 |
| Is the manuscript technically correct? | Some minor concerns that should be easily corrected without altering the contribution or conclusions | 3/4 |
| Is the technical contribution novel? | Substantial novelty, with clearly identifiable new methods/concepts | 3/4 |
| Is the level of experimental validation sufficient? | Limited but convincing | 2/3 |
| Is the technical contribution significant? | Substantial contribution, with a clear potential for impact | 4/5 |
| Are the references appropriate, without any significant omissions? | A largely complete list of references with only minor omissions that would not affect the novelty of the submission | 2/3 |
| Are there any references that do not appear to be relevant? | Some of the references are of limited relevance | 2/3 |
| Is the manuscript properly structured and clearly written? | Some minor structural, language, or other issues of exposition that would be easily rectified | 3/4 |
| Overall evaluation | Marginal accept | 4/5 (overall) |

Small-score total: 1 + 3 + 3 + 2 + 4 + 2 + 2 + 3 = **20/28**. Official label total: 28/36. Overall: **4/5**. Source pages: 1–4.

### 总述与优点

本文研究了注视目标估计中的一个相关问题，并提出一个简单而有效的框架，将头部条件空间门控与自适应多层特征融合相结合。该方法不依赖外部检测、分割或深度估计模块，因此在计算上具有实用性，整体流程也相对简洁。多个数据集上的评估、拥挤场景分析、消融研究及鲁棒性实验，为该方法的有效性提供了令人鼓舞的证据。

### Weaknesses／不足与建议

#### A63D-W1（第1位审稿人，大分4/5） [P1] 1. 组件新颖性

**原文：**Limited novelty of individual components: The HCSG module and adaptive multi-level fusion appear to rely on relatively conventional spatial gating and feature-attention mechanisms. The paper does not sufficiently establish the methodological novelty beyond combining these components for gaze target estimation.

**译文：**各个组件的新颖性有限：HCSG 模块和自适应多层融合似乎依赖相对常规的空间门控与特征注意力机制。除将这些组件组合用于注视目标估计之外，论文尚未充分确立其方法层面的新颖性。

> **分析 [P1]：**本文的贡献是冻结VFM条件下的任务设计：在解码前加入头部条件空间重加权，再自适应选择特征层级。创新应结合任务动机、信息流设计和验证结果说明；表4(a)已分步展示多层、SASA和HCSG的作用。
>
> **对应论文：**§1贡献句；§2.2–2.3；图2；表4(a)。
>
> **回复思路：**先说明上述设计针对last-layer-only的定位问题，再引用逐步消融：GF为0.107→0.103→0.102→0.101，VAT为0.106→0.103→0.101→0.099。突出各阶段的可观察收益，简单先验对照可作为进一步支撑。

#### A63D-W2（第1位审稿人，大分4/5） [P1] 2. 提升幅度

**原文：**Limited magnitude of improvement: Improvements over Gaze-LLE are relatively modest on GazeFollow, particularly in AUC (0.958 to 0.961). The authors should establish whether these improvements are statistically significant and consistently observed across different runs.

**译文：**提升幅度有限：相较于 Gaze-LLE，GazeFollow 上的提升较小，尤其是 AUC 从0.958提高到0.961。作者应当证明这些提升是否具有统计显著性，以及是否在不同运行中都能稳定观察到。

> **分析 [P1]：**主表同时改善AUC和平均／最小L2，Crowd分析也直接对应定位动机，回应时应完整呈现这些收益。评审要求跨运行可靠性，需要与已有的跨数据集结果区分。
>
> **对应论文：**表1；§3.3；表3。
>
> **回复思路：**从定位误差而非单一AUC说明效果：GF平均L2为0.099→0.093，VAT为0.103→0.092；再强调拥挤场景表现。表1为文献配置比较，方法增量另引表4；统计显著性只引用已核实的统计结果。

#### A63D-W3（第1位审稿人，大分4/5） [P1] 3. 统计验证

**原文：**Insufficient statistical validation: The experimental results are presented without confidence intervals, standard deviations, or repeated-run analysis. The reliability of the reported performance gains therefore remains unclear.

**译文：**统计验证不足：实验结果没有提供置信区间、标准差或重复运行分析。因此，所报告性能提升的可靠性仍不明确。

> **分析 [P1]：**已有证据显示在多个数据集和设置下方向一致，可以先说明这种一致性；多种子方差与置信区间是另一类统计证据。
>
> **对应论文：**表1–4；§3.2。
>
> **回复思路：**先概括GF、VAT、GOO-real和Crowd中已有的定位收益。若有训练重复记录，补mean±std；若有逐样本预测，可报告配对区间，并说明固定检查点重采样与多种子训练衡量的对象不同。

#### A63D-W4（第1位审稿人，大分4/5） [P1] 4. Spotlight Mask的作用解释

**原文：**Weak validation of the Spotlight Mask: The mask is learned without direct supervision, and its interpretation as a head-conditioned spatial prior is not sufficiently validated. More quantitative analysis is needed to establish whether it genuinely suppresses irrelevant regions or merely acts as an additional learned attention mechanism.

**译文：**对Spotlight Mask的验证较弱：该掩码没有直接监督，其作为头部条件空间先验的解释尚未得到充分验证。需要更多定量分析，以确定它是否确实抑制了无关区域，还是仅仅充当了一个额外的可学习注意力机制。

> **分析 [P1]：**头部条件先验由输入和公式明确规定，并通过最终注视任务损失学习。§2.2已解释它与视觉解码器的分工：前者提供空间偏置，后者结合图像证据推断方向。
>
> **对应论文：**§2.2公式(1)(2)及末段；图2(b)、图3；表4(a)。
>
> **回复思路：**先解释空间先验与视觉解码的分工，再引用最终MM rebuttal中已完成的固定Gaussian对照：Crowd≥4上，固定Gaussian的L2为0.2122，HCSG（旧名GGSF）为0.1240。与表4(a)的组件增量一起说明可学习空间条件化的作用。

#### A63D-W5（第1位审稿人，大分4/5） [P1] 5. SASA权重分析

**原文：**Limited analysis of adaptive fusion: The paper does not adequately analyze the learned SASA weights across different scenes, crowd densities, or gaze-target configurations. Visualization and quantitative analysis of feature-level weights would strengthen the justification for adaptive fusion.

**译文：**对自适应融合的分析有限：论文没有充分分析不同场景、拥挤密度或注视目标配置下学习到的SASA权重。对各特征层权重进行可视化与定量分析，将有助于增强采用自适应融合的合理性。

> **分析 [P1]：**SASA的动态权重机制和增量效果已有公式与消融支撑；这条意见主要要求把学到的选择行为呈现得更直观。
>
> **对应论文：**§2.3公式(3)–(5)；图2(c)；表4(a)。
>
> **回复思路：**引用表4(a)增量，并补最终MM rebuttal已有的等权融合对照：Crowd≥4上，equal weight的L2为0.1405，SASA为0.1239。权重分布可作为解释性展示，现有性能对照先直接用于支撑自适应选择。

#### A63D-W6（第1位审稿人，大分4/5） [P2] 6. 头框扰动范围

**原文：**Limited robustness evaluation: Head-box perturbation is reported only for moderate noise. More comprehensive testing with varying perturbation magnitudes, different noise types, inaccurate head detections, and severe localization errors would be beneficial.

**译文：**鲁棒性评估有限：头部框扰动实验只报告了中等程度的噪声。如果能针对不同扰动幅度、不同噪声类型、不准确的头部检测以及严重定位错误开展更全面的测试，将更有帮助。

> **分析 [P2]：**原始记录包含0%、5%、10%、20%四档噪声幅度，正文只呈现了20%端点。完整记录是可以直接补充的已有证据。
>
> **对应论文：**§3.3表3后段；附录E1b。
>
> **回复思路：**说明四档平移与缩放扰动下的定位结果，并解释百分比相对头框宽高。将结论对应到该测试范围；先核对配置后再使用“matched”描述。

#### A63D-W7（第1位审稿人，大分4/5） [P2] 7. 跨域评估

**原文：**Cross-dataset validation is limited: Although GOO-real is used for OOD evaluation, the analysis is limited in scope. Broader cross-domain evaluation would be required to substantiate claims of robust generalization.

**译文：**跨数据集验证有限：尽管使用GOO-real进行分布外（OOD）评估，但分析范围仍然有限。需要更广泛的跨域评估，才能支撑关于鲁棒泛化的主张。

> **分析 [P2]：**GOO-real评估的价值在于GF训练后直接迁移，没有目标域微调；它验证了一个与原训练域不同的真实场景，不只是重复同域测试。
>
> **对应论文：**§3.1；§3.3表2；摘要及结论。
>
> **回复思路：**明确训练域、测试域和无微调协议，引用AUC 0.8583→0.8833、L2 0.1997→0.1761的已报告结果。把结论具体表述为该跨域设置下的迁移能力。

#### A63D-W8（第1位审稿人，大分4/5） [P1] 8. 基线比较

**原文：**Baseline comparison concerns: The main comparison relies substantially on reported results from prior papers. Differences in implementation, training procedures, backbone configurations, and evaluation protocols may affect the fairness of the comparison. More reproduced or controlled comparisons are desirable.

**译文：**基线比较存在疑虑：主要比较很大程度上依赖先前论文报告的结果。实现方式、训练过程、骨干网络配置和评估协议的差异，可能影响比较的公平性。希望看到更多复现结果或受控比较。

> **分析 [P1]：**论文并非只有文献报告值：表1负责与已发表方法比较，表4(b)已经提供DINOv3 last-layer与GazeSpot的骨干内对照，表4(a)还分解了模块作用。
>
> **对应论文：**表1；表4(a)(b)；§3.2–3.4。
>
> **回复思路：**先引用表4中GF L2为0.107→0.101、VAT为0.106→0.099的已有结果，再说明将表4的基线对照集中纳入表1，方便直接比较。表1修订时同时列出DINOv3的ViT-B与ViT-L设置，采用作者最终实验数值；rebuttal不展开这一型号安排。

#### A63D-W9（第1位审稿人，大分4/5） [P1] 9. 计算开销

**原文：**Computational overhead: The proposed model increases computational cost compared with the last-layer baseline, from 107.2 to 141.1 GFLOPs and from 18.4 to 22.8 ms per image. The trade-off between improved localization performance and added computation should be discussed more thoroughly.

**译文：**计算开销：相较于仅使用最后一层特征的基线，所提出模型的计算量从107.2增加到141.1 GFLOPs，单张图像延迟从18.4增加到22.8 ms。应当更充分地讨论定位性能提升与额外计算开销之间的权衡。

> **分析 [P1]：**成本已在§3.4主动报告；方法的实用性还体现在无需外部深度、姿态、检测、分割模型，并保持单分支冻结骨干。
>
> **对应论文：**§2.1；§3.4；附录E2。
>
> **回复思路：**说明定位精度与推理成本的取舍，并给出测量条件下GazeSpot约22.82ms/图、43.8 FPS的GF配置表现。额外计算由输入尺寸和融合等共同决定，配置说明放准确，避免把全部差异归于单个模块。

#### A63D-W10（第1位审稿人，大分4/5） [P2] 10. 定性与失败案例

**原文：**Limited qualitative analysis: The qualitative examples are useful but insufficient to demonstrate consistent behavior across difficult scenarios. More failure cases, challenging distractors, and examples where the proposed method fails would provide a more balanced evaluation.

**译文：**定性分析有限：定性示例有一定帮助，但不足以证明该方法在困难场景中具有一致的行为。增加失败案例、具有挑战性的干扰物，以及所提出方法失效的示例，将有助于提供更均衡的评估。

> **分析 [P2]：**图3已经展示多组拥挤样例，并把Spotlight Mask、baseline和完整模型逐行对应；这些案例与Crowd定量结果相互支撑。
>
> **对应论文：**图3；表3；§3.3。
>
> **回复思路：**先说明现有可视化如何对应拥挤干扰问题。如有真实失败样例，可补充其触发条件与改进方向，作为行为解释，而不是用个别失败否定总体结果。

#### A63D-W11（第1位审稿人，大分4/5） [P2] 11. 可复现细节

**原文：**Reproducibility details: Although some implementation details are provided, further details regarding hyperparameter selection, checkpoint selection, training configurations, and reproducibility of the reported results would improve the paper.

**译文：**可复现性细节：尽管已给出一些实现细节，进一步说明超参数选择、检查点选择、训练配置以及所报告结果的可复现性，将使论文更加完善。

> **分析 [P2]：**§3.2已有冻结骨干、输入／输出尺寸、优化器、解码维度和硬件等设置；本地记录也能定位部分检查点与评估配置。回应应先把这些已有信息集中说明。
>
> **对应论文：**§3.2；表2–4；附录E1–E3。
>
> **回复思路：**按数据集列出实际训练预算、选点规则、层索引和随机种子，给出可追溯的配置对应关系。重点是让已有结果容易复核，而不是笼统承诺重新做全部实验。

#### A63D-W12（第1位审稿人，大分4/5） [P1] 12. 鲁棒性论证

**原文：**Claims of robustness need stronger evidence: The paper's claims concerning robust gaze estimation in crowded scenes and cross-domain conditions are promising but somewhat stronger than the current experimental evidence supports.

**译文：**关于鲁棒性的主张需要更强证据：论文关于拥挤场景和跨域条件下鲁棒注视估计的主张很有潜力，但其表述强度略高于当前实验证据所能支持的程度。

> **分析 [P1]：**论文从Crowd分层、头框扰动和GOO-real迁移三个角度评估鲁棒性，回复可以把这三组已有证据集中呈现，说明它们分别对应的应用条件。
>
> **对应论文：**表2、表3；§3.3；摘要与结论。
>
> **回复思路：**把“robust”具体解释为这三类已测试条件下的定位表现，并逐一指向已有结果。涉及跨域、扰动与in/out分类时分别给出相应指标，保持主张与证据对应。

## Reviewer BDD0（第2位审稿人，大分4/5）

### Ratings

| Question | Reviewer selection | Score |
| --- | --- | ---: |
| Is the work within the scope of the conference and relevant to ICASSP 2027? | Clearly within scope | 2/2 |
| Is the manuscript technically correct? | Some minor concerns that should be easily corrected without altering the contribution or conclusions | 3/4 |
| Is the technical contribution novel? | Moderate novelty, with clear extensions of existing methods/concepts | 2/4 |
| Is the level of experimental validation sufficient? | Limited but convincing | 2/3 |
| Is the technical contribution significant? | Moderate contribution, with the possibility of an impact on the field | 3/5 |
| Are the references appropriate, without any significant omissions? | Complete list of references without any significant omissions | 3/3 |
| Are there any references that do not appear to be relevant? | All references are directly relevant to the contribution of the manuscript | 3/3 |
| Is the manuscript properly structured and clearly written? | Some minor structural, language, or other issues of exposition that would be easily rectified | 3/4 |
| Overall evaluation | Marginal accept | 4/5 (overall) |

Small-score total: 2 + 3 + 2 + 2 + 3 + 3 + 3 + 3 = **21/28**. Official label total: 29/36. Overall: **4/5**. Source pages: 4–6.

### 总述

本文提出GazeSpot，一个基于冻结视觉基础模型（DINOv3）的单分支注视目标估计框架。GazeSpot不仅解码最后一层特征，而是提取四个层级，使用由头部相对坐标生成的头部条件空间门控（HCSG）Spotlight Mask进行调制，再通过尺度感知语义聚合（SASA）融合，最后送入轻量级Transformer解码器。在GazeFollow、VideoAttentionTarget（VAT）和零样本GOO-real上的实验表明，该方法带来一致的定位提升，尤其是在拥挤场景中。

### 优点

设计简洁且自成体系：保留紧凑的冻结VFM范式，不需要外部深度、姿态、目标检测或分割模型。实证分析较全面：除标准基准外，还评估按拥挤密度分层的表现、头框扰动鲁棒性、零样本OOD泛化（GOO-real），并比较DINOv2与DINOv3骨干。如实报告消融结果：清楚地区分多层特征访问与SASA、HCSG的贡献，并透明地报告参数量、浮点运算量和延迟开销。

### Weaknesses／不足与建议

#### BDD0-C1（第2位审稿人，大分4/5） [P1] 1. HCSG的功能定位

**原文：**Image-agnostic spatial gating (HCSG): Because $G(p) = [x-c_x, y-c_y, w, h]$ depends solely on the head box without visual appearance or head-pose cues, the Spotlight Mask can only learn a geometry/dataset-level spatial prior around the head rather than a gaze-aware spotlight; this also explains why its standalone gain in Table 4(a) is modest (-0.001 $L_2$ on GazeFollow, -0.002 on VAT).

**译文：**不依赖图像内容的空间门控（HCSG）：由于$G(p)=[x-c_x,y-c_y,w,h]$仅依赖头框，不包含视觉外观或头姿线索，Spotlight Mask只能学习头部周围的几何／数据集层面空间先验，而不是感知注视方向的聚光区域；这也解释了它在表4(a)中单独带来的增益较小（GF上$L_2$降低0.001，VAT上降低0.002）。

> **分析 [P1]：**这实际上与§2.2对HCSG的定位一致：它是头部条件空间先验，方向仍由图像特征推断。评审所称standalone gain是完整多层+SASA上的边际增量，并非HCSG-only结果。
>
> **对应论文：**§2.2公式(1)(2)及末段；表4(a)末两行。
>
> **回复思路：**强调该分工是有意设计：HCSG提供低成本的头部相对空间偏置，SASA／decoder处理视觉内容；引用新增HCSG后的GF/VAT定位收益。Spotlight Mask名称保留，并准确解释其含义。

#### BDD0-C2（第2位审稿人，大分4/5） [P1] 2. 多层收益与骨干依赖

**原文：**Incremental module gains and backbone dependency: As Table 4(a)–(b) shows, most of the improvement comes from simply exposing multi-level DINOv3 features (compensating for DINOv3's weaker last-layer localization), whereas on DINOv2 the overall gain over the last-layer baseline is very small (e.g., 0.133 → 0.132 $L_2$ on Crowd $\ge 4$).

**译文：**模块增益有限且依赖骨干：如表4(a)–(b)所示，大部分提升来自简单引入多层DINOv3特征，弥补了其最后一层定位较弱的问题；在DINOv2上，相对最后一层基线的整体提升很小，例如Crowd $\ge4$上$L_2$仅从0.133降至0.132。

> **分析 [P1]：**GF上多层访问占表中总下降约2/3，但VAT上SASA+HCSG的顺序增量合计约57%；“大部分都来自多层访问”不能同时概括两个数据集。表4(b)也显示DINOv2的GF与VAT均有收益。
>
> **对应论文：**表4(a)(b)；§3.4。
>
> **回复思路：**先指出多层访问本就是框架的一部分，再用VAT的0.106→0.103→0.101→0.099说明后续模块的实际贡献；补充DINOv2下GF 0.104→0.102、VAT 0.107→0.104。比例仅用于描述表中顺序增量。

#### BDD0-C3（第2位审稿人，大分4/5） [P1] 3. 表1、表4的分工与近期方法比较

**原文：**Table 1 comparison fairness: GazeSpot (ViT-L, DINOv3) is compared against Gaze-LLE (ViT-L, DINOv2) without a DINOv3 last-layer ViT-L baseline row, and the closely related recent DINOv3 method [21] is not included in Table 1.

**译文：**表1比较公平性：GazeSpot（ViT-L、DINOv3）与Gaze-LLE（ViT-L、DINOv2）进行比较，却没有DINOv3 ViT-L最后一层基线；与本文密切相关、近期提出的DINOv3方法[21]也未纳入表1。

> **分析 [P1]：**表4(b)已有DINOv3 last-layer对照，可以直接引用。作者决定在修订后的表1同时呈现DINOv3 ViT-B与ViT-L设置，并加入[21]报告的结果，使基线与近期方法的比较集中可见。
>
> **对应论文：**表1；表4(b)及表注；§3.2；§1对[21]的讨论。
>
> **回复思路：**简洁说明“将表4的基线对照纳入表1，方便直接比较”；再说明将[21]原文报告的结果加入表1，注明其额外物体掩码与方向监督。具体ViT-B／ViT-L列法留到修订稿，不占rebuttal字数。

#### BDD0-C4（第2位审稿人，大分4/5） [P1] 4. 数值与展示口径（原因已定位）

**原文：**Minor inconsistencies & typos: The Crowd ($\ge 4$) last-layer baseline $L_2$ is reported as 0.134 in Table 3 but 0.139 in Table 4(b). Additionally, the caption of Fig. 1 is truncated at the end ("near the an-"), and Table 2 does not explicitly state which backbone is used for the reproduced Gaze-LLE baseline.

**译文：**轻微的不一致和笔误：Crowd（$\ge4$）最后一层基线的$L_2$在表3为0.134，在表4(b)却为0.139。此外，图1图注末尾被截断为“near the an-”，表2也没有明确说明复现的Gaze-LLE基线使用哪种骨干。

> **分析 [P1]：**作者已确认表3使用DINOv2-based Gaze-LLE，正确值0.133对应表4(b)的DINOv2列；表4(b)的0.139为DINOv3 baseline。表3的0.134为笔误，这一解释能直接回应评审的跨表疑问。
>
> **对应论文：**表3合并行；表4(b)Crowd行；图1图注；表2。
>
> **回复思路：**明确“表3的DINOv2 baseline为0.133；表4的DINOv3 baseline为0.139”，并说明将更正笔误及相关百分比、在表头／表注标明骨干。图注和表2的标注单独修订；不再将此问题写成实验来源未查清。

## Reviewer AAEB（第3位审稿人，大分5/5）

### Ratings

| Question | Reviewer selection | Score |
| --- | --- | ---: |
| Is the work within the scope of the conference and relevant to ICASSP 2027? | Clearly within scope | 2/2 |
| Is the manuscript technically correct? | Some minor concerns that should be easily corrected without altering the contribution or conclusions | 3/4 |
| Is the technical contribution novel? | Substantial novelty, with clearly identifiable new methods/concepts | 3/4 |
| Is the level of experimental validation sufficient? | Sufficient validation/theoretical paper | 3/3 |
| Is the technical contribution significant? | Substantial contribution, with a clear potential for impact | 4/5 |
| Are the references appropriate, without any significant omissions? | Complete list of references without any significant omissions | 3/3 |
| Are there any references that do not appear to be relevant? | All references are directly relevant to the contribution of the manuscript | 3/3 |
| Is the manuscript properly structured and clearly written? | Some minor structural, language, or other issues of exposition that would be easily rectified | 3/4 |
| Overall evaluation | Definite accept | 5/5 (overall) |

Small-score total: 2 + 3 + 3 + 3 + 4 + 3 + 3 + 3 = **24/28**. Official label total: 32/36. Overall: **5/5**. Source pages: 6–7.

### 总述

作者提出了《GAZESPOT：通过头部条件空间门控与多层特征融合实现鲁棒注视目标估计》。论文的想法看起来不错。不过，还有一些问题需要处理，例如：

### 修改建议（原文未单列Weaknesses）

#### AAEB-C1（第3位审稿人，大分5/5） [P2] 1. 最新文献

**原文：**The author should refer latest literature papers.

**译文：**作者应当参考最新的文献。

> **分析 [P2]：**§1已引用并专门讨论近期直接相关的[21]，可以先把这段已有内容指给评审。
>
> **对应论文：**§1 Mi等人段落；参考文献[21]。
>
> **回复思路：**说明已覆盖直接相关近期工作，并突出其与本文在外部对象信息、方向监督和整体流程上的区别；补数值呈现时与BDD0-C3（第2位审稿人，大分4/5）合并处理。

#### AAEB-C2（第3位审稿人，大分5/5） [P2] 2. 突出贡献

**原文：**Authors are suggested to highlight the contributions in the paper.

**译文：**建议作者突出论文的贡献。

> **分析 [P2]：**§1已写贡献，但可把任务动机、设计和验证结果组织得更集中，帮助评审快速定位。
>
> **对应论文：**§1末段；图1、图2；§2.2–2.3。
>
> **回复思路：**突出三个已有内容：解码前的头部条件空间重加权、动态多层融合、围绕Crowd与迁移的验证。按“解决什么问题—如何实现—证据在哪”说明。

#### AAEB-C3（第3位审稿人，大分5/5） [P1] 3. 与先进方法比较

**原文：**Compare your results with state-of-the art methods and incorporate the same in the manuscript.

**译文：**请将结果与当前最先进的方法比较，并将比较加入论文。

> **分析 [P1]：**表1已经比较多类已发表方法，表4还有骨干内对照；这条建议可以通过汇总现有比较并补齐[21]的数值呈现回应。
>
> **对应论文：**表1；表4(b)；§1与§3.3。
>
> **回复思路：**先概括表1中的定位表现，再补充[21]的已报告指标与不同信息需求。将主基准比较和方法增量对照分开说明，使读者容易看出优势对应的设置。

#### AAEB-C4（第3位审稿人，大分5/5） [P2] 4. 设计取舍与改进方向

**原文：**Is there any drawback of the proposed method? If yes please mention the problem and its probable solution.

**译文：**所提出的方法是否存在缺点？如果有，请说明这些问题及其可能的解决方案。

> **分析 [P2]：**可以从设计取舍回答：本文选择只用头框和冻结视觉特征，省去外部模型；其适用条件与计算代价都有明确含义。
>
> **对应论文：**§2.1–2.2；§3.4；结论。
>
> **回复思路：**说明简洁输入与轻量可训练模块带来的实用价值，同时交代头框条件先验的作用范围。外观条件化或更高效融合可作为未来方向，不必新增独立limitation小节。

#### AAEB-C5（第3位审稿人，大分5/5） [P1] 5. 方法为何有效

**原文：**Why the proposed approach showed improved results. Justify and incorporate the same in the manuscript.

**译文：**为什么所提出的方法能够取得更好的结果。请给出解释，并将其加入论文。

> **分析 [P1]：**论文已有连贯的机制解释与分步消融：多层保留局部定位线索，SASA选择层级，HCSG注入头部相对空间偏置。
>
> **对应论文：**图1；§2.2–2.3；表4(a)。
>
> **回复思路：**把机制与数据并列说明：逐步加入模块后GF和VAT的L2均继续下降。以这些已有结果解释为何有效，进一步的对照用于细化机制归因。

### 接收建议

在完成上述建议的修改后，论文可以被接收。

## Reviewer 3262（第4位审稿人，大分3/5）

### Ratings

| Question | Reviewer selection | Score |
| --- | --- | ---: |
| Is the work within the scope of the conference and relevant to ICASSP 2027? | Clearly within scope | 2/2 |
| Is the manuscript technically correct? | Some minor concerns that should be easily corrected without altering the contribution or conclusions | 3/4 |
| Is the technical contribution novel? | Limited novelty, not clearly differentiated from existing methods/concepts | 1/4 |
| Is the level of experimental validation sufficient? | Limited but convincing | 2/3 |
| Is the technical contribution significant? | Moderate contribution, with the possibility of an impact on the field | 3/5 |
| Are the references appropriate, without any significant omissions? | Complete list of references without any significant omissions | 3/3 |
| Are there any references that do not appear to be relevant? | All references are directly relevant to the contribution of the manuscript | 3/3 |
| Is the manuscript properly structured and clearly written? | Some minor structural, language, or other issues of exposition that would be easily rectified | 3/4 |
| Overall evaluation | Borderline | 3/5 (overall) |

Small-score total: 2 + 3 + 1 + 2 + 3 + 3 + 3 + 3 = **20/28**. Official label total: 28/36. Overall: **3/5**. Source pages: 7–9.

### 总述

GazeSpot使用冻结的DINOv3特征、自适应多层融合（SASA）以及以头框为条件的空间门控（HCSG），进行注视目标定位。论文报告了在GazeFollow、VAT和GOO-real上的提升，尤其是在拥挤场景中（表1–3）。

### 优点

模型不需要辅助的物体分割、深度和姿态输入。ViT-B组件消融、GOO-real跨数据集评估、按拥挤密度细分的结果以及头框扰动研究，提供了主要指标之外的有价值验证。

### 主要疑虑

#### 3262-C1（第4位审稿人，大分3/5） [P1] 1. 跨表基线来源（原因已定位）

**原文：**Resolve a cross-table baseline discrepancy. For VAT frames with at least four heads, Table 3 reports last-layer L2 = 0.134 and GazeSpot L2 = 0.124, while Table 4(b) lists 0.139 for the DINOv3 last-layer baseline and the same 0.124 for GazeSpot. Please identify the checkpoint/backbone used in Table 3 and explain whether the baseline protocols differ. This matters for interpreting the quoted 7.5% crowd-error reduction.

**译文：**解决不同表格之间的基线差异。对于至少含四个头部的VAT帧，表3报告最后一层基线L2=0.134、GazeSpot L2=0.124；表4(b)列出的DINOv3最后一层基线为0.139，GazeSpot则同为0.124。请明确表3使用的检查点／骨干，并解释基线协议是否存在差异。这会影响对文中所述拥挤场景误差降低7.5%的解读。

> **分析 [P1]：**表3比较DINOv2-based Gaze-LLE与DINOv3 GazeSpot，baseline应为0.133；表4(b)同时列DINOv2 baseline 0.133和DINOv3 baseline 0.139。因此，骨干标注和表3笔误解释了评审看到的差异，表4的DINOv3结果保留。
>
> **对应论文：**表3、表4(b)、§3.3；附录E1。
>
> **回复思路：**先直接说明DINOv2／DINOv3对应关系和0.134→0.133的笔误更正，再补充表4(b)已有两种骨干下的last-layer对照。将原7.5%同步修正为按表内数值计算的约6.8%；正式定稿时以DINOv2该次原始精度计算。扰动JSON是另一个实验，不用它替代表3的来源。

#### 3262-C2（第4位审稿人，大分3/5） [P1] 2. 新模块的独立收益

**原文：**Separate the new modules from multi-level access. In Table 4(a), multi-level features already reduce GazeFollow L2 from 0.107 to 0.103; SASA and HCSG then reach 0.102 and 0.101. Most of the gain therefore precedes the two modules. Please add HCSG-only and crowded-subset ablations, preferably with multiple seeds, and compare HCSG against a simple hand-crafted head-centered spatial prior.

**译文：**将新模块的作用与多层特征访问的作用分开。表4(a)中，仅使用多层特征已将GF L2从0.107降至0.103；随后SASA和HCSG分别进一步达到0.102和0.101。因此，大部分提升在引入这两个模块之前就已经出现。请增加仅使用HCSG的消融和拥挤子集消融；最好使用多个随机种子，并将HCSG与简单的、手工设计的头部中心空间先验比较。

> **分析 [P1]：**表4(a)本来就用于分开多层访问和两个模块：GF后续仍有0.103→0.102→0.101的收益，VAT后续从0.103降到0.099。多层访问也是本文框架的组成部分。
>
> **对应论文：**表4(a)；§2.2–2.3；Crowd表3。
>
> **回复思路：**先用表4(a)说明模块增量，再直接给出最终MM rebuttal中已有的固定Gaussian及等权融合对照；这些实验由作者实际完成，作为现有证据引用。HCSG-only的命名与呈现按最终实验配置处理，不从顺序增量另推新数字。

#### 3262-C3（第4位审稿人，大分3/5） [P1] 3. 已有last-layer对照与计算预算

**原文：**Matched baselines and efficiency. The main ViT-L results in Table 1 are not accompanied by a directly reproduced, fully matched ViT-L last-layer control. The ViT-B model also raises cost from 107.2 to 141.1 GFLOPs and latency from 18.4 to 22.8 ms (Sec. 3.4). Clarify how much improvement persists under matched backbone and compute budgets.

**译文：**设置匹配的基线与效率。表1主要的ViT-L结果，没有配套直接复现、设置完全匹配的ViT-L最后一层对照。ViT-B模型的计算量也从107.2增加到141.1 GFLOPs，延迟从18.4增加到22.8 ms（§3.4）。请说明，在骨干和计算预算匹配的条件下，还能保留多少性能提升。

> **分析 [P1]：**同DINOv3骨干的last-layer对照已在表4(b)，可先用现有结果回答方法增量；作者已确定把这些对照内容加入表1，并在表1呈现DINOv3 ViT-B与ViT-L设置。效率部分继续结合实际配置说明。
>
> **对应论文：**表4(a)(b)；表1；§3.2、§3.4。
>
> **回复思路：**先引用表4已有的GF、VAT和Crowd结果，然后明确“将表4的基线对照纳入表1以方便比较”。[21]的结果也一并补入表1；型号细节不在rebuttal展开，计算取舍按最终实验配置报告。

## 论文位置与内部核对备忘

| 位置 | 内容 |
| --- | --- |
| [§1与图1](/Users/fanb/src/gazelle/icassp2027/main.tex:25) | 动机、已有工作、[21]的区别与贡献 |
| [§2.2–2.3](/Users/fanb/src/gazelle/icassp2027/main.tex:61) | HCSG能力定位、SASA及公式(1)–(5) |
| [表1](/Users/fanb/src/gazelle/icassp2027/table_sota.tex:1) | ViT-L主基准与文献报告结果 |
| [§3.2–3.3](/Users/fanb/src/gazelle/icassp2027/main.tex:125) | 模型设置、GOO-real、Crowd与扰动 |
| [表4与§3.4](/Users/fanb/src/gazelle/icassp2027/main.tex:179) | ViT-B组件与骨干对照、复杂度 |

实验与结果以作者确认的最终MM rebuttal为准，相关实验均由作者实际运行。最终文档中已给出的对照作为现有结果使用，不因本地缺少某个独立结果文件而改写成待验证实验。

- **E1｜表3／表4（已确认）。**依据作者2026年12月8日对原实验的核对：表3的baseline为DINOv2-based Gazelle／Gaze-LLE，0.134应为0.133，对应表4(b)DINOv2列；0.139对应表4(b)DINOv3列。GazeSpot为DINOv3、L2为0.124。按展示值计算为(0.133−0.124)/0.133≈6.8%，替代原7.5%；最终用这次DINOv2运行的未舍入指标核定。当前[RESULT_PROVENANCE.md](/Users/fanb/src/gazelle/icassp2027/RESULT_PROVENANCE.md:22)把Crowd表的baseline记成DINOv3，后续应同步纠正。
- **E1b｜头框扰动（独立实验）。**[原始JSON](/Users/fanb/src/gazelle/rebuttal/results/p0/vat_crowd_bbox_noise_test_crowd_ge4.json)明确标记DINOv3 last-layer baseline，含0/5/10/20%扰动、2,167帧和9,525个头部查询。0%时L2为0.1339071269→0.1241311517；这组记录用于扰动分析，不作为表3DINOv2 baseline的数值来源，也不随表3更正而改名为DINOv2。
- **E2｜成本配置。**[复杂度JSON](/Users/fanb/src/gazelle/rebuttal/results/p0/complexity_latency.json)记录baseline 448×448、GazeSpot 512×512；GF延迟18.3657/22.8200ms，VAT为18.2932/23.1668ms。讨论方法收益时，骨干、输入和训练配置分别写清；骨干相同与计算预算相同是不同要求。
- **E3｜实验依据。**以作者确认的[最终MM rebuttal](/Users/fanb/src/gazelle/rebuttal/rebuttal.pdf)及最终实验配置为准；本地代码用于辅助定位实现，不以代码当前默认值替代作者实际执行的配置。
- **表达边界。**定位与in/out分类分开呈现。E1b中Crowd≥4的无扰动in/out AP为baseline 0.9316、GazeSpot 0.9264；这不影响该组定位误差下降的事实，也不应把定位收益泛化到所有指标。
- **E4｜已完成的先验与融合对照。**最终MM rebuttal记录VAT Crowd≥4上：固定Gaussian为AUC 0.8360／L2 0.2122，GGSF（现名HCSG）为0.9260／0.1240；equal weight的L2为0.1405，SASA为0.1239。按作者确认，直接作为已完成实验写入回复与修订安排。
- **表1修订安排。**同时列DINOv3 ViT-B与ViT-L设置，并把表4的基线比较集中呈现；加入[21]原文报告指标及额外输入／监督说明。正式回复只承诺“将表4的比较内容纳入表1，方便比较”，不展开具体型号。正文表格按作者最终数值另行修订，本次仅更新讨论稿与rebuttal。

## Response form and footer

Provide your Response here

Provite your text-only response here. You may identify each review by the 4-character code in the red boxes.

0 / 400 words

Submit Response

Contact | Accessibility | Nondiscrimination Policy | IEEE Ethics Reporting | IEEE Privacy Policy | Terms | Signal Processing Society

©2026 IEEE – All rights reserved. A public charity, IEEE is the world's largest technical professional organization dedicated to advancing technology for the benefit of humanity.

Use of this website signifies your agreement to the IEEE Terms and Conditions.

Last updated Last updated 02 December 2026. Support: webmaster@2027.ieeeicassp.org. Host: https://cmsworldwide.com/.

Original page: https://cmsworkshops.com/ICASSP2027/Papers/author_response.php


## 初步rebuttal：以第4位审稿人的三条疑虑为主线

回复以3262（第4位审稿人，大分3/5）的三条Main concerns为骨架。每一点先点明“回应哪些评审、关于什么问题”，再集中给出证据；其他评审仅在提出同类问题时并列带上。

| 回复段落 | 第4位审稿人的问题 | 合并回应的评审 |
| --- | --- | --- |
| 1. 表3／表4数值差异 | 3262（第4位审稿人，大分3/5）的第1点 | BDD0（第2位审稿人，大分4/5）也指出同一数字问题 |
| 2. 多层访问、模块贡献与手工先验 | 3262（第4位审稿人，大分3/5）的第2点 | BDD0（第2位审稿人，大分4/5）关于HCSG及增量；A63D（第1位审稿人，大分4/5）关于新颖性及机制；AAEB（第3位审稿人，大分5/5）关于贡献及为何有效 |
| 3. 对照集中到表1、近期工作与效率 | 3262（第4位审稿人，大分3/5）的第3点 | BDD0（第2位审稿人，大分4/5）关于主表对照及[21]；A63D（第1位审稿人，大分4/5）关于公平性及计算代价；AAEB（第3位审稿人，大分5/5）关于近期方法比较 |

**初稿范围：**英文正文共 **379 words**，将连字符等拆分的计数约396词，均低于400词。后续增补需同步控制词数。英文使用CMS提供的四字符评审编号，不写评审分数；中文保留评审顺序与大分，方便讨论。提交时只复制英文正文。

**本轮修订依据：**先验与融合对照按作者确认的最终MM rebuttal直接引用，作为已完成实验呈现。表1内部修订安排包括DINOv3的ViT-B与ViT-L，但英文回复不展开型号，只明确将表4的基线对照纳入表1，方便比较，并加入[21]报告结果。与[21]的参数比较采用GazeSpot ViT-L的3.8M可训练参数和对方原文报告的7.1M。效率回应引用§3.4已有计算开销，并说明将明确测量分辨率、结合表4(b)的定位收益进一步讨论精度与成本权衡。6.8%仍注明按表内展示值计算；“will”表示后续论文修订安排，本次尚未更改主文表格或提交回复。

### English draft (379 words)

We thank all reviewers for their careful reading and constructive feedback.

For 3262 and BDD0 on the Table 3/Table 4 discrepancy: Table 3 uses Gaze-LLE with DINOv2. The Crowd L2 should be 0.133; 0.134 is a typographical error. This matches the DINOv2 entry in Table 4(b), while 0.139 belongs to the DINOv3 last-layer baseline. The reduction to 0.124 is approximately 6.8% using the displayed values. We will correct the percentage and label both backbones explicitly.

For 3262, BDD0, A63D and AAEB on module contributions:

(a) Table 4(a) shows that multi-level access provides most of the improvement on GazeFollow, reducing L2 from 0.107 to 0.103. This supports our starting point of combining local structure with deep semantics. Our two modules address how these features are used: SASA adapts layer weights to the input, while HCSG provides head-conditioned spatial gating. Adding SASA and then HCSG further reduces GazeFollow L2 to 0.102 and 0.101. On VAT, multi-level access reduces L2 from 0.106 to 0.103, followed by 0.101 with SASA and 0.099 with HCSG.

(b) To further assess these designs, we additionally report controlled ablations on VAT Crowd ≥4: HCSG achieves L2 0.1240 and AUC 0.9260, compared with 0.2122 and 0.8360 using a fixed Gaussian prior. SASA achieves L2 0.1239 versus 0.1405 with equal-weight fusion. Both comparisons retain multiple feature levels. We will add the fixed-Gaussian versus HCSG and equal-weight versus SASA comparisons to the revised ablation section.

(c) As Section 2.2 explains, HCSG supplies a spatial prior, while visual evidence and the decoder infer gaze direction. The Spotlight Mask is optimized through the gaze objective without separate mask labels.

For 3262, BDD0, A63D and AAEB on comparisons and efficiency:

(a) Table 4(b) already compares last-layer decoding and GazeSpot under both DINOv2 and DINOv3; DINOv3 Crowd L2 decreases from 0.139 to 0.124. We will incorporate these baseline comparisons and [21]'s reported results into Table 1 for direct comparison. GazeSpot (ViT-L) achieves competitive localization with 3.8M trainable parameters, compared with 7.1M reported in [21], without external object masks or direction supervision.

(b) Regarding computational cost, Sec. 3.4 already reports 141.1 GFLOPs and 22.8 ms/image on an RTX 3090, versus 107.2 GFLOPs and 18.4 ms for the baseline. We will clarify the profiling resolutions and discuss these costs alongside the localization gains in Table 4(b).

### 中文对照

感谢各位评审的认真审阅和建设性意见。

对于3262（第4位审稿人，大分3/5）和BDD0（第2位审稿人，大分4/5）关于表3／表4数值差异的问题：表3使用采用DINOv2的Gaze-LLE。Crowd L2应为0.133，0.134是笔误。这与表4(b)中的DINOv2结果一致，而0.139属于DINOv3最后一层基线。按表中展示的数值计算，降至0.124对应约6.8%的相对下降。我们将同步更正百分比，并明确标注双方的骨干。

对于3262（第4位审稿人，大分3/5）、BDD0（第2位审稿人，大分4/5）、A63D（第1位审稿人，大分4/5）和AAEB（第3位审稿人，大分5/5）关于模块贡献的问题：

(a) 表4(a)显示，GazeFollow上的主要提升来自多层特征访问，L2从0.107降至0.103。这支持了我们的设计出发点，即结合局部结构与深层语义。两个模块进一步解决如何使用这些特征的问题：SASA根据输入调整各层权重，HCSG则提供以目标头部为条件的空间门控。依次加入SASA和HCSG后，GazeFollow的L2进一步降至0.102和0.101。在VAT上，多层特征使L2从0.106降至0.103，加入SASA后降至0.101，再加入HCSG后降至0.099。

(b) 为进一步检验这两项设计，我们在此补充报告VAT Crowd≥4上的对照消融结果：HCSG的L2为0.1240、AUC为0.9260，而固定Gaussian先验对应的结果分别为0.2122和0.8360；SASA的L2为0.1239，优于等权融合的0.1405。这两组对照均保留多层特征。我们将在修订稿的消融部分补充固定Gaussian与HCSG、等权融合与SASA的对照结果。

(c) 如§2.2所述，HCSG提供空间先验，注视方向则由视觉证据与解码器共同推断。Spotlight Mask通过注视任务目标优化，无需额外的掩码标注。

对于3262（第4位审稿人，大分3/5）、BDD0（第2位审稿人，大分4/5）、A63D（第1位审稿人，大分4/5）和AAEB（第3位审稿人，大分5/5）关于比较与效率的问题：

(a) 表4(b)已经在DINOv2和DINOv3下比较了最后一层解码与GazeSpot；采用DINOv3时，Crowd L2从0.139降至0.124。我们将把这些基线对照和参考文献[21]原文报告的结果纳入表1，方便直接比较。GazeSpot（ViT-L）以3.8M可训练参数取得了有竞争力的定位性能，而[21]报告的参数量为7.1M；同时，GazeSpot无需外部物体掩码或方向监督。

(b) 关于计算开销，§3.4已经报告：GazeSpot在RTX 3090上需要141.1 GFLOPs和22.8ms/图，baseline对应为107.2 GFLOPs和18.4ms。我们将明确效率测量时的输入分辨率，并结合表4(b)中的定位收益进一步说明精度与计算成本之间的权衡。

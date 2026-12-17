# 摘要、讨论、结论与图注：旧结果路线

这些是本地建议文字，不是共享主稿的逐句红线稿。Overleaf 浏览器接入受当前桌面版本限制，未读到最新 `cas-dc-template.tex`；合并时需保留学长的现有标签、Case 2 内容和参考文献键。

## 摘要：推荐不将旧分数用作主性能证据

> Case 1 illustrates the integration of cached visual features and vibration descriptors into workstation activity timelines. Its archived results are reported as retrospective, label-assisted segment-level validation, rather than an independent assessment of deployment accuracy or the isolated contribution of dynamic-window attention.

若摘要必须列旧数值，限定语不能只藏在 Discussion：

> In the retrospective Case 1 illustration, the archived full-frame and multimodal configurations obtained mean segment-level validation accuracies of 90.24% and 91.31%, respectively. Because the historical processing used activity-label-assisted synchronization and dependent validation splits, these values are descriptive and do not establish an independent fusion benefit.

## Highlights：可保留的实现贡献

- A documented pipeline converts cached workstation observations into activity timelines.
- Two-round signal-driven attention reuses one temporal classifier across both rounds.
- The case study distinguishes reproducible historical outputs from independently validated performance.

不写“proved superior generalization”“significant capacity improvement”“validated at over 90% on unseen recordings”。若 middleware 的复用性还有 Case 2 证据，按 Case 2 自身协议论述；这里没有审计或代替 Case 2 的结果。

## Discussion：可直接替换

> The TGIF results demonstrate that the archived implementation and its saved outputs can be reproduced, but their evidential scope is limited. Temporal alignment used activity annotations before the segment-level split; the fixed visual normalization was not documented as split-exclusive; and validation chunks had same-source training counterparts, including known overlapping crops. Checkpoints were also selected and summarized on the same validation data. These conditions prevent interpretation of the reported percentages as independent deployment accuracies.
>
> The full-frame and multimodal configurations differed in ROI inputs, gating, vibration features, fusion and temporal initialization. The 1.08-percentage-point Accuracy difference therefore cannot be attributed specifically to DWA. The archived dual-ROI video configuration was already close to the multimodal Accuracy and had a higher Edit score. A matched ablation is required to separate the effects of ROI, gating, initialization, sensor information, the second pass and signal-based resizing; such an ablation is not supplied by these historical comparisons.
>
> The additional frozen-checkpoint diagnostics retained all five models and the same validation chunks without retraining. Masking vibration lowered mean F1@0.50, while disabling signal-based resizing increased it. These interventions do not support a claimed resizing benefit and cannot replace independently retrained, matched component comparisons.
>
> The separate retrospective workstation-held-out video audit obtained 72.30% mean Accuracy for the dual-ROI model across three training seeds. This uses a different data-exclusion and evaluation protocol, so it is not paired with the historical 91.31% multimodal score. It nevertheless provides a reason to avoid presenting the historical near-90% values as evidence of unseen-workstation generalization.
>
> Activity durations derived from these predictions are possible middleware outputs, not evidence that individual-item cycle time or production capacity has been validated. Original acquisition-session metadata, independently supported synchronization and appropriately separated evaluation data remain necessary for those claims. The present case supports an implementation illustration with explicit limitations; it does not establish universal superiority of the multimodal configuration.

若篇幅限制，第三段可移补充材料，但不能声称所有严谨验证均达到约 90%，也不能删除现有低分运行档案。

## Conclusion：可直接替换

> Case 1 provides a reproducible retrospective illustration of how visual and vibration representations can be combined to generate workstation activity timelines. The saved comparison is descriptive because of label-assisted preprocessing, dependent validation splits and differences between the compared model configurations. Independent generalization, isolated DWA gains and downstream production-capacity benefits are not established by this case.

## Figure 5

> **Historical repeated segment-level validation of two system configurations.** The full-frame baseline uses a 768-dimensional global VideoMAE stream and scratch initialization; the multimodal configuration uses global and operator streams, vibration descriptors and transferred WEAR temporal-residual layers. Each of five split seeds selects six validation chunks from a pool of 66. Bars show the mean of the five split-level values after averaging six chunks within each split; error bars show the population standard deviation across splits. Checkpoints were selected on these same validation data. Historical preprocessing used activity-label-assisted sensor alignment and shared visual normalization, and same-source or overlapping crops could occur in training and validation. These are descriptive validation results, not an independent test or an isolated fusion ablation. Accuracy and F1 are percentages; Edit is a score on a 0–100 scale, with higher values better.

保留 90.24/91.31 等全部原数值；可用本包从零起画纵轴的修订图。不能把误差线改称 95% confidence interval、五个工位或五个训练种子的方差。

## Figure 6

> **Historical pooled validation confusion matrices.** Each matrix contains 67,380 valid prediction instances from the same five repeated validation draws. The 30 chunk appearances comprise 27 distinct chunk IDs, with repeated selections retained; distinct IDs do not establish physical independence between crops. Rows indicate reference labels and columns predicted labels, ordered Idle, Sewing and Handling. Cell percentages are row-normalized, and both panels use the same color scale. Counts and percentages are retained from the archived experiment. The label-assisted preprocessing, checkpoint-selection and dependence limitations described in Figure 5 apply.

## Case 1 方法图

> **Implemented historical Case 1 processing flow.** A gated projection maps two cached 768-dimensional visual streams to 512 dimensions. Each round uses video queries and sensor keys with six-dimensional sensor values, concatenates the resulting context with the visual vector, and applies the same four-stage MS-TCN. The first round starts from an approximately ±2-second candidate support; the second starts from detached first-round predicted segments. The signal controller adjusts support in both rounds. The upper preprocessing branch explicitly records the historical use of activity annotations for time alignment and interpolation of missing sensor features. The classifier's use of predicted segments must not be confused with the upstream label-assisted preprocessing. Zero sensor context applies to unavailable caches; the historical masks did not identify all raw gaps inside available caches. This is an implementation diagram, not evidence of independent predictive validity.

## 若保留旧 30 分钟时序示例

> Qualitative reconstruction of the station3 timeline with the saved split-43 checkpoints. Only station3_seg02 belonged to that split's validation set; the other displayed chunks were used for training. This mixed training/validation timeline is not a fully held-out 30-minute evaluation.

必须在图内标明训练与验证区间；如果不能清楚标示，缩小到已确认的验证段，或将整图移至实现示例。不得改称“unseen video”。

## 全文检索和统一

| 搜索内容 | Case 1 中的正确处理 |
|---|---|
| test / unseen recording / four test segments | 改成 five repeated segment-level validation splits；说明每次 60/6，没有独立最终测试 |
| 32 segments / 200 epochs / five model seeds | 实跑为 66 chunks、150 epochs 上限、五个划分种子且模型种子固定 0 |
| synchronized / label-free / no leakage | 旧路线不能这样写；必须说明用整段 Sewing 标签辅助对齐 |
| per-frame missing mask / gaps were excluded | 旧缓存按文件存在置全真，内部空缺经过插值；只能说明模型具备显式掩膜接口 |
| fixed-window first round | 第一次以固定候选窗开始，但仍经过信号调窗 |
| independent pre-classifier / 2→64 / 256-D residual fusion | 删除；改为两轮共享 MS-TCN、video 512 + sensor context 6 = 518 |
| Edit Distance | 指标名称为 Edit score，0–100，越高越好 |
| DWA improves by 1.08% | 1.08 个百分点是两套系统配置的描述性差异，不是 DWA 因果增益 |
| cycle time / capacity improvement | 区分观测窗活动时长和单件周期；无独立实测则写为下游用途 |
| both cases were evaluated on independent test sets | 分别描述 Case 1、Case 2，不能用总括句把 Case 2 的协议套到 Case 1 |

# 旧多模态权重：不训练的冻结诊断结果

**完成：0 次训练、0 次优化器更新，5 份权重、30 次历史验证块出现。** 完整模型在 67,410 个锚点上与存档预测零类别差异；有效标签为 67,380。权重文件、归一化文件及所有模型状态张量均未改变。14 次无缓存块出现中，四种输出完全一致。

这是 2026-12-17 的事后推理诊断，不是独立重训消融。运行前固定了四种输出、全部五份权重、两个子集和完整六指标，全部结果保留。历史标签辅助同步、共享视觉归一化、相关划分及验证选模限制继续适用。

## 全体历史验证片段

每次划分六块等权平均，再对五次划分等权平均。完整六指标和总体 SD 见 [summary.csv](frozen_diagnostics/summary.csv)，逐块及逐划分结果也一并提供。

| 输出/干预 | Accuracy (%) | Macro-F1 (%) | Edit | F1@0.50 (%) |
|---|---:|---:|---:|---:|
| 完整两轮 DWA | 91.3132 | 64.4947 | 90.2536 | 88.6456 |
| 读取第一轮输出 | 91.3458 | 64.5083 | 90.2275 | 88.3314 |
| 所有振动行置无效 | 91.2776 | 64.4346 | 89.7069 | 87.4672 |
| 两轮关闭信号调窗 | 91.3280 | 64.5081 | 91.0706 | 89.0263 |

## 历史振动缓存存在子集

共 16 次块出现；各划分符合条件的块数可能不同。每次划分先在该子集内平均，再等权平均五次划分。仅表示文件存在，不代表原始振动连续或同步独立有效。不可把本表数字和上表数字跨子集相减。

| 输出/干预 | Accuracy (%) | Macro-F1 (%) | Edit | F1@0.50 (%) |
|---|---:|---:|---:|---:|
| 完整两轮 DWA | 90.1706 | 63.1662 | 89.9520 | 89.3763 |
| 读取第一轮输出 | 90.2099 | 63.1755 | 90.0066 | 88.8920 |
| 所有振动行置无效 | 90.0134 | 62.9833 | 88.9107 | 86.9738 |
| 两轮关闭信号调窗 | 90.1736 | 63.1722 | 91.3767 | 90.1036 |

## 可以写出的结论

- **振动输入敏感性：** 全体上无振动上下文的 F1@0.50 比完整模型低 1.1784 个百分点，缓存存在子集低 2.4025。Accuracy 差很小。可以描述当前冻结模型对振动输入的依赖，不能当成“多模态训练比最优视频训练提高这些百分点”。
- **第二轮输出差异：** 全体第一轮 F1@0.50 比最终输出低 0.3142 个百分点，但 Accuracy 略高。结果并不表明所有指标统一改善，也不是独立训练的一轮模型比较。
- **调窗没有获益证据：** 关闭信号调窗后，全体 F1@0.50 反而高 0.3807，缓存存在子集高 0.7273，Edit 也更高。不能宣称本次诊断证明信号调窗有效。最终保留两轮 DWA 是保留已经训练的系统实现，不是因为本诊断证明其最佳。
- **缺失退化的身份：** 全假掩膜保留原多模态分类器，不能将其 91.2776% 改名为重新训练的纯视频 baseline；真实历史纯视频参照另表报告。

所有干预可能引起相对训练输入/计算过程的变化。没有重新优化、重新选择阈值或重新挑选 checkpoint。不能由这些对比推断独立组件因果效果、统计显著性或部署精度。没有因某一干预得分更高就换成它并仍引用原完整模型分数。

## 英文补充段落

> A post-hoc frozen-checkpoint diagnostic evaluated all five archived models on the same 30 validation-chunk appearances without optimization or recalibration. Masking all vibration inputs reduced mean F1@0.50 from 88.65 to 87.47, while the first-round output obtained 88.33. Disabling signal-based resizing in both rounds increased F1@0.50 to 89.03 and Edit from 90.25 to 91.07. Thus the saved model showed some sensitivity to sensor input, but these diagnostics did not demonstrate a benefit from signal-based resizing. They are inference interventions, not independently retrained component ablations, and retain the historical preprocessing and validation dependencies.

## 数值与复现

- [执行前固定的诊断计划](reports/frozen_diagnostic_plan.json)
- [逐块结果](frozen_diagnostics/by_chunk.csv) / [逐划分结果](frozen_diagnostics/by_split.csv) / [全部指标与差值](frozen_diagnostics/summary.csv)
- [权重及脚本哈希、零差异与不变性记录](frozen_diagnostics/verification.json)
- [六指标诊断图](figures/frozen_diagnostic_differences.svg)
- [执行脚本](../../scripts/evaluate_tgif_frozen_diagnostics.py)

图注：Mean differences from the full frozen model under three inference interventions. Circles use all 30 historical validation-chunk appearances; diamonds use the 16 appearances with a stored vibration cache. Each cohort averages eligible chunks within a split and then five split means equally. Positive values favor the intervention; there are no confidence intervals or significance claims. The displayed six metrics and both cohorts were specified before execution of this post-hoc diagnostic. Historical label-assisted preprocessing, dependent validation and checkpoint selection still apply.

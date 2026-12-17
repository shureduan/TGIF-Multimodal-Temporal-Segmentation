# 可选补充：从历史预测重建活动时长

**只读复算，没有重新训练或选择模型。结果只属于历史标签辅助、重复片段验证，不能用来声称独立时长或产能验证。**

| 活动 | 全帧视频平均绝对误差，秒/历史片段 | 旧多模态平均绝对误差，秒/历史片段 |
|---|---:|---:|
| Idle | 7.46 | 6.28 |
| Sewing | 11.42 | 8.72 |
| Handling | 9.92 | 7.74 |

每个历史块的完整锚点支持约 299.8329–299.8996 秒；排除未知标签后，共同有效覆盖为 295.8956–299.8996 秒。不能把这张表标成严格完整 300 秒观测窗误差，也没有将不足覆盖的数据放大换算成 300 秒。

做法：读取每个已保存验证片段的原时间戳，以相邻锚点中点为边界；累计相同有效标签位置上各类别的预测和标注秒数。每块三类时长均与其有效覆盖相加守恒。先对每次划分的六块求平均，再对五次划分等权平均。重复出现的片段保留，以与原历史抽样口径一致；不是独立工位层级的估计。

Handling 描述性平均误差由 9.92 秒变为 7.74 秒，差值 -2.18 秒/历史片段。该差值同时受模型配置差异、标签辅助对齐、同源/重叠划分和同验证集选轮影响，不能归因于 DWA，也不代表独立评估的改善。

可选英文补充段落：

> As an exploratory post-hoc reconstruction, we integrated the archived chunk predictions over timestamp-midpoint intervals shared with valid annotations. The mean absolute Handling-duration discrepancy was 9.92 s for the full-frame configuration and 7.74 s for the multimodal configuration per historical approximately-five-minute chunk. Unknown-label intervals were excluded from both prediction and reference totals. These estimates inherit the label-assisted preprocessing, dependent validation selections and model-configuration differences of the historical experiment; they are not an independent duration-validation result or a measurement of per-item cycle time.

取数文件：`reports/exploratory_chunk_durations.csv` 与 `reports/exploratory_duration_summary.csv`。建议放附录，并在主文保持同样限定语；不要用这一补充绕过原主要指标或替换已完成的严格留工位结果。

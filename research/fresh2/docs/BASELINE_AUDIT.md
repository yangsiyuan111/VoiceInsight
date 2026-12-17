# 闭源端到端基线的盲人审对照（Baseline Audit）

日期：2026-12-17 · 预注册：`docs/PREREGISTRATION_BASELINE_AUDIT.md` · 包：`baseline_primary`

**样本**：160 / 160 条已标注（40 packs；每 pack 4 个来源匿名 A–D，顺序随机，来源对标注者隐藏）。

## 1. 各来源人审结果（strict=yes；lenient=yes+partial）

| 来源 | n | yes/partial/no | strict rate [Wilson 95%] | lenient rate [Wilson 95%] | 均长(字) | 限定词占比 | 自动 Qwen 支持率 | auto−human strict | auto vs human strict κ |
|---|---:|---|---|---|---:|---:|---:|---:|---:|
| local_pipeline | 40 | 30/7/3 | 0.750 [0.598,0.858] | 0.925 [0.801,0.974] | 23.9 | 0.850 | 0.900 | +0.150 | 0.5 |
| deepseek-v4.1-flash-1214 | 40 | 39/1/0 | 0.975 [0.871,0.996] | 1.000 [0.912,1.000] | 41.7 | 0.300 | 0.950 | -0.025 | -0.0345 |
| qwen3.8-flash | 40 | 40/0/0 | 1.000 [0.912,1.000] | 1.000 [0.912,1.000] | 48.4 | 0.425 | 0.950 | -0.050 | 0.0 |
| kimi-k3.1-pro | 40 | 40/0/0 | 1.000 [0.912,1.000] | 1.000 [0.912,1.000] | 56.6 | 0.325 | 0.950 | -0.050 | 0.0 |

## 2. 配对比较（同一 pack 内；本地流水线 − 基线；pack-clustered bootstrap 10,000 次，seed=42）

| 指标 | 比较 | Δ（本地−基线） | 95% CI | McNemar p（配对 pack） |
|---|---|---|---|---|
| strict | 本地 vs 平均基线 | -0.2417 | [-0.3833, -0.1083] | — |
| strict | 本地 vs deepseek-v4.1-flash-1214 | -0.2250 | [-0.3750, -0.0750] | 0.011719 |
| strict | 本地 vs qwen3.8-flash | -0.2500 | [-0.4000, -0.1250] | 0.001953 |
| strict | 本地 vs kimi-k3.1-pro | -0.2500 | [-0.4000, -0.1250] | 0.001953 |
| lenient | 本地 vs 平均基线 | -0.0750 | [-0.1750, +0.0000] | — |
| lenient | 本地 vs deepseek-v4.1-flash-1214 | -0.0750 | [-0.1750, +0.0000] | 0.25 |
| lenient | 本地 vs qwen3.8-flash | -0.0750 | [-0.1750, +0.0000] | 0.25 |
| lenient | 本地 vs kimi-k3.1-pro | -0.0750 | [-0.1750, +0.0000] | 0.25 |

## 3. 解释与边界

- 主终点为 strict 支持率（yes vs partial/no）的本地流水线相对基线平均差值；若 CI 跨 0，只能报“未确认差异”，不能证明无差异。
- 自动 Qwen judge 与人工 strict 的一致率/κ 用于检验自动对比（95% vs 76.5%）是否被 judge/风格偏差放大；自动分数见 `results/fresh2/e2e_baseline/auto_comparison_summary.json`。
- 人审只判断“被引用评论是否直接支持 claim”，不评价信息覆盖/可行动性；基线输入是原始评论而流水线输入是聚合统计+证据池，prompt 不同；160 claims、单一标注者（除非另有第二标注者），不能声称“闭源模型全面更好”或“流水线无用”。

## 4. 第二标注者敏感性与两标注者 IAA（2026-12-17）

- 第二标注者（同一 160 claims，独立盲审）：local_pipeline 31/6/3 → strict 0.775 [0.625,0.877]、lenient 0.925；DeepSeek 40/0/0 = 1.000；qwen3.8-flash 37/3/0 = 0.925；Kimi 38/2/0 = 0.950。本地 − 基线平均 strict Δ = **−0.1833** [−0.325,−0.050]（显著）；vs DeepSeek p=0.0039，vs qwen3.8-flash Δ −0.150 [−0.300,0.000] p=0.109，vs Kimi Δ −0.175 [−0.325,−0.025] p=0.065；lenient Δ 同为 −0.075 [−0.175,0.000]。
- 两标注者 IAA（160 claims）：exact 0.9563 [0.925,0.988]；strict κ 0.6966 [0.4698,0.8823]；lenient κ 1.000（两人都不判 no 的正好同为 3 条）；QWK 0.8251 [0.5814,0.9432]；分歧 7/160；local_pipeline 子集 exact 0.975 / strict κ 0.931。
- 来源：`results/fresh2/e2e_baseline/baseline_audit_results_second.json`、`baseline_iaa.json`；脚本 `149`、`152`；完整表见 `BASELINE_AUDIT_SECOND.md`。

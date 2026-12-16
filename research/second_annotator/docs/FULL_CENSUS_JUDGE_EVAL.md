# 169 条全量 census 上的 Judge 评估与 CRA 敏感性

日期：2026-12-17。使用既有 `judge_scores.jsonl`（无新推理）+ A/B/census 合并的 169 条全量人审标签；同一标注者分批（含 batch drift）。

匹配行：844 / 844（169 claims；P4 少 1 条无效）。

## 1. Judge vs 全量 census 人审（strict = yes；lenient = yes+partial）

| judge | strict acc | strict κ [95% CI] | lenient acc | lenient κ [95% CI] |
|---|---|---|---|---|
| qwen | 0.744 | 0.4973 [0.4127, 0.5799] | 0.748 | 0.4044 [0.3119, 0.4899] |
| bert | 0.572 | 0.17 [0.0758, 0.2634] | 0.756 | 0.3441 [0.2333, 0.4516] |
| roberta | 0.569 | 0.1674 [0.0736, 0.257] | 0.793 | 0.4075 [0.2887, 0.5174] |

### 按版本分

| 版本 | judge | strict κ | lenient κ |
|---|---|---|---|
| original | qwen | 0.4025 | 0.2484 |
| original | bert | 0.0404 | 0.1854 |
| original | roberta | -0.0019 | 0.2318 |
| P1_remove | qwen | 0.609 | 0.5168 |
| P1_remove | bert | 0.1776 | 0.4084 |
| P1_remove | roberta | 0.2156 | 0.4713 |
| P2_replace | qwen | 0.4981 | 0.4243 |
| P2_replace | bert | 0.1646 | 0.3747 |
| P2_replace | roberta | 0.1959 | 0.4185 |
| P3_paraphrase | qwen | 0.4037 | 0.2293 |
| P3_paraphrase | bert | 0.0357 | 0.1788 |
| P3_paraphrase | roberta | 0.0193 | 0.2232 |
| P4_weaken | qwen | 0.3399 | 0.1866 |
| P4_weaken | bert | 0.1093 | 0.1328 |
| P4_weaken | roberta | 0.0362 | 0.1896 |

## 2. CRA sensitivity（全量 169 条 census）

| 口径 | evidence break (P1/P2 | 原支持) | wording break (P3 | 原支持) | wording fix (P4 | 原不支持) |
|---|---|---|---|
| human_strict | 0.5941 (n=202) | 0.0099 (n=101) | 0.0294 (n=68) |
| human_lenient | 0.2579 (n=318) | 0.0 (n=159) | 0.1 (n=10) |
| judge_qwen | 0.4187 (n=246) | 0.065 (n=123) | 0.2174 (n=46) |
| judge_bert | 0.3158 (n=266) | 0.0226 (n=133) | 0.0556 (n=36) |
| judge_roberta | 0.3237 (n=278) | 0.0144 (n=139) | 0.0667 (n=30) |

说明：evidence break = 原始支持 claim 在 P1/P2 后变为不支持的比例；wording break = P3 同义改写后 break；wording fix = 原始不支持 claim 在 P4 后变为支持的比例。人审侧使用全量 census 标签；judge 侧使用其原始二分类输出。
注意：census 是同一标注者分批标注（A/B 100 条 + 剩余 69 条），存在 batch drift；本表为全量描述，不替代 A/B 独立口径。

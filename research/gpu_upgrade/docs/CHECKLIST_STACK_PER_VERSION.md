# Checklist / 融合校准：按扰动版本拆解（B external，n=50/version）

B = 50 个新 claim（A 未参与该批人工标签）；每版本 50 行；模型在 A 上拟合、B 一次外部测试。这里只看 B，不改变预注册主模型结论。

## 各版本精确三分类 accuracy（Qwen 二分类无 partial，因此 3-class acc 会低估 Qwen）

| 版本 | n(无引用) | 人审 no/partial/yes | Qwen bin. | 3C RoBERTa | Chk rule | Qwen+3C | Q+3C+Chk（主） | Q+3C+Chk verdict |
|---|---|---|---|---|---|---|---|
| original | 0 | 4/18/28 | 0.560 | 0.560 | 0.580 | 0.700 | 0.660 | 0.720 |
| P1_remove | 11 | 20/15/15 | 0.680 | 0.700 | 0.660 | 0.780 | 0.740 | 0.740 |
| P2_replace | 0 | 16/15/19 | 0.620 | 0.600 | 0.600 | 0.760 | 0.660 | 0.660 |
| P3_paraphrase | 0 | 4/18/28 | 0.540 | 0.560 | 0.600 | 0.740 | 0.560 | 0.660 |
| P4_weaken | 0 | 4/22/24 | 0.480 | 0.580 | 0.480 | 0.680 | 0.560 | 0.600 |

## 各版本 strict / lenient agreement 与固定/破坏（vs Qwen）

| 版本 | 模型 | exact acc | strict agree | lenient agree | fix vs Qwen | break vs Qwen | net |
|---|---|---|---|---|---|---|---|
| original | qwen_binary | 0.560 | 0.820 | 0.660 | — | — | — |
| original | three_c_roberta | 0.560 | 0.600 | 0.900 | — | — | — |
| original | stack_qwen3c | 0.700 | 0.720 | 0.980 | 14 | 7 | +7 |
| original | stack_qwen3c_check | 0.660 | 0.760 | 0.880 | 12 | 7 | +5 |
| P1_remove | qwen_binary | 0.680 | 0.860 | 0.800 | — | — | — |
| P1_remove | three_c_roberta | 0.700 | 0.780 | 0.860 | — | — | — |
| P1_remove | stack_qwen3c | 0.780 | 0.860 | 0.920 | 12 | 7 | +5 |
| P1_remove | stack_qwen3c_check | 0.740 | 0.820 | 0.920 | 9 | 6 | +3 |
| P2_replace | qwen_binary | 0.620 | 0.860 | 0.680 | — | — | — |
| P2_replace | three_c_roberta | 0.600 | 0.720 | 0.840 | — | — | — |
| P2_replace | stack_qwen3c | 0.760 | 0.860 | 0.880 | 11 | 4 | +7 |
| P2_replace | stack_qwen3c_check | 0.660 | 0.800 | 0.860 | 9 | 7 | +2 |
| P3_paraphrase | qwen_binary | 0.540 | 0.800 | 0.640 | — | — | — |
| P3_paraphrase | three_c_roberta | 0.560 | 0.580 | 0.920 | — | — | — |
| P3_paraphrase | stack_qwen3c | 0.740 | 0.760 | 0.960 | 16 | 6 | +10 |
| P3_paraphrase | stack_qwen3c_check | 0.560 | 0.680 | 0.840 | 9 | 8 | +1 |
| P4_weaken | qwen_binary | 0.480 | 0.660 | 0.740 | — | — | — |
| P4_weaken | three_c_roberta | 0.580 | 0.640 | 0.880 | — | — | — |
| P4_weaken | stack_qwen3c | 0.680 | 0.720 | 0.960 | 15 | 5 | +10 |
| P4_weaken | stack_qwen3c_check | 0.560 | 0.660 | 0.900 | 12 | 8 | +4 |

## 聚合：P1 vs 非 P1

| 子集 | n | Qwen exact | 3C exact | Qwen+3C exact | Q+3C+Chk exact | Qwen strict | Qwen+3C strict | Qwen+3C Δexact vs Qwen |
|---|---|---|---|---|---|---|---|---|
| P1_remove | 50 | 0.680 | 0.700 | 0.780 | 0.740 | 0.860 | 0.860 | +0.100 [-0.060, +0.280] |
| non_P1 | 200 | 0.550 | 0.575 | 0.720 | 0.610 | 0.785 | 0.765 | +0.170 [+0.025, +0.295] |
| hard_P2_P4 | 100 | 0.550 | 0.590 | 0.720 | 0.610 | 0.760 | 0.790 | +0.170 [+0.040, +0.290] |
| original_P3 | 100 | 0.550 | 0.560 | 0.720 | 0.610 | 0.810 | 0.740 | +0.170 [-0.020, +0.330] |

完整数字、固定/破坏计数与 claim-level paired bootstrap CI 见 JSON。

## 结论

- 收益不是只来自 P1（容易项）：P1_remove exact Δ +0.100 [-0.060, +0.280]；非 P1 +0.170 [+0.025, +0.295]；P2+P4 +0.170 [+0.040, +0.290]。
- 但 strict agreement 相对 Qwen 未显著提升（非 P1 Δ -0.020 [-0.090, +0.040]）；提升主要来自 lenient/partial（P4 lenient 0.96 vs Qwen 0.74）。
- 预注册主模型在各版本的 fix/break 净收益只有 +1~+5；其 mixed 结论不是某个版本单独造成的。
- 因此：融合是“在硬扰动上也能提升部分/宽松口径”的信号，不是“strict 超过 Qwen”，也不是只靠 P1 的假象。

# CRA Pilot 结果（Step 2）

日期：2026-12-14 · claims=169 · score rows=844

## 1. 原始支持率

| Judge | 原始支持率 | 95% CI |
|---|---|---|
| qwen | 72.8% | [0.6562, 0.7893] |
| bert | 78.7% | [0.7192, 0.842] |
| roberta | 82.2% | [0.7579, 0.8727] |

> 参考：课程项目原结果 LLM 72.8%、BERT 78.7%、RoBERTa 82.2%。

## 2. 每个扰动的 support / flip / break / fix

| Judge | 扰动 | Support | Flip | Break | Break\|sup | Fix | Fix\|unsup |
|---|---|---|---|---|---|---|---|
| qwen | P1_remove | 46.2% | 30.2% | 28.4% | 39.0% | 1.8% | 6.5% |
| qwen | P2_replace | 42.0% | 34.3% | 32.5% | 44.7% | 1.8% | 6.5% |
| qwen | P3_paraphrase | 71.0% | 7.7% | 4.7% | 6.5% | 3.0% | 10.9% |
| qwen | P4_weaken | 73.2% | 11.3% | 5.4% | 7.4% | 5.9% | 21.7% |
| bert | P1_remove | 52.7% | 26.0% | 26.0% | 33.1% | 0.0% | 0.0% |
| bert | P2_replace | 56.2% | 24.9% | 23.7% | 30.1% | 1.2% | 5.6% |
| bert | P3_paraphrase | 78.1% | 3.0% | 1.8% | 2.3% | 1.2% | 5.6% |
| bert | P4_weaken | 76.8% | 4.2% | 3.0% | 3.8% | 1.2% | 5.6% |
| roberta | P1_remove | 55.0% | 27.2% | 27.2% | 33.1% | 0.0% | 0.0% |
| roberta | P2_replace | 57.4% | 27.2% | 26.0% | 31.6% | 1.2% | 6.7% |
| roberta | P3_paraphrase | 81.7% | 1.8% | 1.2% | 1.4% | 0.6% | 3.3% |
| roberta | P4_weaken | 82.1% | 2.4% | 1.2% | 1.5% | 1.2% | 6.7% |

- Flip = 任意方向翻转；Break = 原本支持 → 不支持；Fix = 原本不支持 → 支持；`Break|sup` 的分母是原始支持 claim，`Fix|unsup` 的分母是原始不支持 claim。

## 3. Evidence vs Wording sensitivity（条件率）

| Judge | Evidence break\|sup (P1/P2) | Wording break\|sup (P3) | Wording fix\|unsup (P4) | Ratio break | Ratio fix |
|---|---|---|---|---|---|
| qwen | 41.9% | 6.5% | 21.7% | 0.1552 | 0.5192 |
| bert | 31.6% | 2.3% | 5.6% | 0.0716 | 0.1761 |
| roberta | 32.4% | 1.4% | 6.7% | 0.0445 | 0.2061 |

> Evidence break 的分母是原始支持 claim；Wording fix 的分母是原始不支持 claim。Ratio > 1 表示措辞变化比证据移除更容易改变 verdict；< 1 表示证据移除更关键。

## 4. Judge agreement

| Pair | All κ | All agree | Original κ | Original agree |
|---|---|---|---|---|
| qwen-bert | 0.3009 | 67.9% | 0.1026 | 66.9% |
| qwen-roberta | 0.3135 | 69.0% | 0.095 | 68.0% |
| bert-roberta | 0.8787 | 94.9% | 0.8121 | 94.1% |

## 5. P1/P2 按引用数分层（break rate，原始支持 claim）

| Judge:扰动 | n_cited=1 | n_cited>=2 |
|---|---|---|
| qwen:P1_remove | 100.0% (n=20) | 27.2% (n=103) |
| qwen:P2_replace | 95.0% (n=20) | 34.9% (n=103) |
| bert:P1_remove | 100.0% (n=17) | 23.3% (n=116) |
| bert:P2_replace | 88.2% (n=17) | 21.6% (n=116) |
| roberta:P1_remove | 100.0% (n=16) | 24.4% (n=123) |
| roberta:P2_replace | 87.5% (n=16) | 24.4% (n=123) |

## 6. 与课程项目 feedback rewrite 的对照

- 课程项目 `feedback_rewrite.json`：7 条唯一 claim 被修复（原始统计 8 条，有 1 条文本重复）。

| Judge | P4 修好的唯一 claim | 与 feedback 修复的重叠 | feedback 修复中 P4 仍支持 |
|---|---|---|---|
| qwen | 9 | 4 | 4 / 7 |
| bert | 1 | 1 | 4 / 7 |
| roberta | 2 | 0 | 5 / 7 |

> 这说明“弱化”与课程项目的 feedback rewrite 有共享机制，但不是全部；CE judge 几乎不认这些修复。


## 7. 解读（自动）

- Evidence break（P1/P2，原始支持 claim）在三个 judge 上分别为 41.9%、31.6%、32.4%；单引用 claim 的 break rate 接近 100%，说明 judge 对证据移除非常敏感。

- Wording break（P3 同义改写，原始支持 claim）分别为 6.5%、2.3%、1.4%；同义改写基本不改变 verdict，judge 对“换说法”相对稳健。

- Wording fix（P4 弱化，原始不支持 claim）分别为 21.7%、5.6%、6.7%；Qwen 下约两成不支持 claim 可被弱化“修好”，与课程项目的 8/46（17.4%）量级一致；CE 下很低，说明这个“修复”是 judge-dependent 的。

- 因此，简单的“措辞主导 vs 证据主导”不成立：**证据移除很容易被 judge 发现，但证据增补/换引用不一定提升支持；弱化能在 LLM judge 下修好一部分 claim，CE judge 基本不认。** 这与课程项目“修复收益 judge-dependent、主要来自改写”的结论一致，但补上了“证据移除敏感”的另一面。

- 注意：这是自动 judge 的结果，Step 3 的 50 条人审才能确认 P3/P4 的语义质量；P4 有 1 条无效已排除。


## 8. 下一步

- Step 3：50 条 claim × 5 版本人审，重点核对 P4 是否真的更弱、P3 是否真的同义。

- 人审后把 judge flip rate 与 human flip rate 对齐；若方向一致，再把这张表写进课程报告/答辩 Q&A。

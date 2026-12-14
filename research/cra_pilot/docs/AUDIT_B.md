# 第二批人审（B）与合并 100 条

日期：2026-12-14 · A=50 claims（第一批）· B=50 claims（第二批）· merged=100 claims / 500 judgments

## A：50 claims / 250 judgments
- 标签分布：{'yes': 89, 'partial': 112, 'no': 49}

| Version | Human strict | Human lenient |
|---|---|---|
| original | 50.0% | 90.0% |
| P1_remove | 16.0% | 64.0% |
| P2_replace | 16.0% | 66.0% |
| P3_paraphrase | 50.0% | 90.0% |
| P4_weaken | 46.0% | 92.0% |

| Judge | strict κ / acc | lenient κ / acc |
|---|---|---|
| qwen | 0.4227 / 72.4% | 0.2896 / 61.2% |
| bert | 0.3026 / 62.4% | 0.2907 / 70.4% |
| roberta | 0.2675 / 60.0% | 0.3643 / 74.4% |

- P4 fix：human strict 0.0%、lenient 20.0%；Qwen 0.0%、BERT 40.0%、RoBERTa 40.0%。

## B：50 claims / 250 judgments
- 标签分布：{'yes': 114, 'no': 48, 'partial': 88}

| Version | Human strict | Human lenient |
|---|---|---|
| original | 56.0% | 92.0% |
| P1_remove | 30.0% | 60.0% |
| P2_replace | 38.0% | 68.0% |
| P3_paraphrase | 56.0% | 92.0% |
| P4_weaken | 48.0% | 92.0% |

| Judge | strict κ / acc | lenient κ / acc |
|---|---|---|
| qwen | 0.6014 / 80.0% | 0.393 / 70.4% |
| bert | 0.0968 / 53.6% | 0.3464 / 73.6% |
| roberta | 0.09 / 52.8% | 0.4369 / 79.2% |

- P4 fix：human strict 0.0%、lenient 0.0%；Qwen 25.0%、BERT 50.0%、RoBERTa 50.0%。

## merged：100 claims / 500 judgments
- 标签分布：{'yes': 203, 'partial': 200, 'no': 97}

| Version | Human strict | Human lenient |
|---|---|---|
| original | 53.0% | 91.0% |
| P1_remove | 23.0% | 62.0% |
| P2_replace | 27.0% | 67.0% |
| P3_paraphrase | 53.0% | 91.0% |
| P4_weaken | 47.0% | 92.0% |

| Judge | strict κ / acc | lenient κ / acc |
|---|---|---|
| qwen | 0.5189 / 76.2% | 0.3387 / 65.8% |
| bert | 0.2037 / 58.0% | 0.3182 / 72.0% |
| roberta | 0.185 / 56.4% | 0.3992 / 76.8% |

- P4 fix：human strict 0.0%、lenient 11.1%；Qwen 11.1%、BERT 44.4%、RoBERTa 44.4%。

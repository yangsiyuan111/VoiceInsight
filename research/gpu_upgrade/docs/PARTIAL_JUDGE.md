# 3-class Partial-Aware Judge（50 条人审，claim-level 5-fold OOF）

日期：2026-12-14 · 250 行 = 50 claims × 5 versions · GroupKFold 按 claim_id 切分，同一 claim 的 5 个版本不跨折

| Judge | 3-class acc | macro-F1 | QWK | no R | partial R | yes R | strict κ | lenient κ |
|---|---|---|---|---|---|---|---|---|
| binary_qwen | 0.444 | 0.3812 | 0.4502 | 0.9796 | 0.0 | 0.7079 | 0.4227 | 0.2896 |
| binary_bert | 0.44 | 0.3641 | 0.3884 | 0.6735 | 0.0 | 0.8652 | 0.3026 | 0.2907 |
| binary_roberta | 0.448 | 0.3762 | 0.404 | 0.7143 | 0.0 | 0.8652 | 0.2675 | 0.3643 |
| full_bert | 0.516 | 0.5141 | 0.389 | 0.551 | 0.625 | 0.3596 | 0.1716 | 0.4673 |
| full_roberta | 0.552 | 0.552 | 0.5007 | 0.6122 | 0.4643 | 0.6292 | 0.3954 | 0.4044 |
| full_ensemble | 0.532 | 0.5335 | 0.4534 | 0.5918 | 0.5268 | 0.5056 | 0.3092 | 0.4109 |
| logreg_bert | 0.508 | 0.4785 | 0.3239 | 0.3265 | 0.5446 | 0.5618 | 0.3479 | 0.1562 |
| logreg_roberta | 0.468 | 0.4647 | 0.4278 | 0.4082 | 0.4375 | 0.5393 | 0.264 | 0.3003 |
| logreg_ensemble | 0.46 | 0.4393 | 0.318 | 0.3265 | 0.5 | 0.4831 | 0.2522 | 0.175 |
| all_ensemble | 0.536 | 0.5304 | 0.4618 | 0.5102 | 0.5268 | 0.5618 | 0.3623 | 0.3523 |

最佳 3-class 模型：**full_roberta**，QWK=0.5007，partial recall=0.4643，strict κ=0.3954，lenient κ=0.4044。
- Bootstrap（按 claim 重采样 1000 次）：QWK 95% CI [0.313, 0.6436]，partial recall 95% CI [0.3032, 0.6221]。
- 二分类 baseline 永远不会预测 partial，所以 3-class QWK/partial recall 是它们的主要短板；strict/lenient κ 仍需与它们对比。
- **局限**：50 条 claim、单人标注、OOF 仍是在同一批 claim 上；这是 calibration pilot，不是外部测试集。
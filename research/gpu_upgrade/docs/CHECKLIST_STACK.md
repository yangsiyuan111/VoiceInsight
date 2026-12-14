# Checklist + 自一致性 + 多视图校准 Judge（A 开发 / B 外部测试）

日期：2026-12-14 · A = 50 claims / 250 rows · B = 50 new claims / 250 rows（claim 零重叠）

## 方法

- 用现有 vLLM Qwen3-8B，对每条 (claim, version) 做 4 项二元 checklist（aspect / polarity / strength / scope），每行采样 N=5（temperature=0.7），得到 rule 三分类概率；同时记录模型自报 verdict。
- 在 A 上拟合 5-fold claim-level GroupKFold 的 stacking / calibration；B 只做一次外部测试。
- 主模型预注册：`stack_qwen3c_check`（Qwen binary + 3C RoBERTa + checklist rule + has_cited）。

## 主结果：A OOF 与 B 外部

| 模型 | A QWK | A partial R | A strict κ | A lenient κ | B QWK | B partial R | B strict κ | B lenient κ |
|---|---|---|---|---|---|---|---|---|
| Qwen binary | 0.4502 | 0.0 | 0.4227 | 0.2896 | 0.6066 | 0.0 | 0.6014 | 0.393 |
| BERT binary | 0.3884 | 0.0 | 0.3026 | 0.2907 | 0.2557 | 0.0 | 0.0968 | 0.3464 |
| RoBERTa binary | 0.404 | 0.0 | 0.2675 | 0.3643 | 0.2922 | 0.0 | 0.09 | 0.4369 |
| 3C RoBERTa | 0.5007 | 0.4643 | 0.3954 | 0.4044 | 0.5342 | 0.6023 | 0.304 | 0.6708 |
| Checklist Qwen (rule) | 0.6463 | 0.2321 | 0.4201 | 0.7045 | 0.5187 | 0.1477 | 0.3504 | 0.5341 |
| Checklist Qwen (verdict) | 0.6322 | 0.0179 | 0.4376 | 0.522 | 0.5055 | 0.0341 | 0.3551 | 0.4657 |
| stack_qwen3c | 0.4683 | 0.5804 | 0.3843 | 0.2835 | 0.7275 | 0.7727 | 0.5596 | 0.7917 |
| stack_three_check | 0.6636 | 0.5089 | 0.478 | 0.6232 | 0.6213 | 0.4886 | 0.4272 | 0.6006 |
| stack_three_rates | 0.6527 | 0.4911 | 0.4804 | 0.5809 | 0.6227 | 0.4659 | 0.4042 | 0.621 |
| stack_qwen3c_check *(primary)* | 0.627 | 0.4732 | 0.406 | 0.6035 | 0.6407 | 0.5795 | 0.4803 | 0.6006 |
| stack_qwen3c_check_rates | 0.6215 | 0.4554 | 0.4088 | 0.5779 | 0.6231 | 0.5455 | 0.4571 | 0.5906 |
| stack_qwen3c_check_verdict | 0.5928 | 0.4911 | 0.4117 | 0.5063 | 0.7051 | 0.625 | 0.4811 | 0.7679 |
| stack_all | 0.609 | 0.5089 | 0.3672 | 0.6133 | 0.6171 | 0.6023 | 0.4189 | 0.6107 |
| stack_all_verdict | 0.5777 | 0.5089 | 0.3533 | 0.5499 | 0.6378 | 0.6932 | 0.4275 | 0.6927 |

完整指标、混淆矩阵、bootstrap CI 与 ECE/Brier 见 JSON。

## 自一致性消融（checklist rule）

- A：单次采样 exact acc = 0.5896 → 5 次多数投票 0.604
- B：单次采样 exact acc = 0.5792 → 5 次多数投票 0.584
- rule 与 model verdict 样本级一致率：A 0.8504，B 0.8896

## 选择性审计：主模型 B 风险-覆盖

| coverage | 自动接受 n | 升级人审 | exact acc | strict agreement | lenient agreement | exact acc 95% CI (claim bootstrap) |
|---|---|---|---|---|---|---|
| 50% | 125 | 50.0% | 0.720 | 0.864 | 0.856 | [0.592, 0.824] |
| 60% | 150 | 40.0% | 0.713 | 0.840 | 0.873 | [0.5933, 0.8133] |
| 70% | 175 | 30.0% | 0.697 | 0.811 | 0.880 | [0.5714, 0.7829] |
| 80% | 200 | 20.0% | 0.655 | 0.790 | 0.855 | [0.555, 0.75] |
| 90% | 225 | 10.0% | 0.653 | 0.773 | 0.871 | [0.5467, 0.7333] |
| 100% | 250 | 0.0% | 0.636 | 0.744 | 0.880 | [0.5299, 0.72] |

## 外部 B 的配对比较（claim-level paired bootstrap，400 次）

| 比较（左 − 右） | ΔQWK (95% CI) | Δexact acc (95% CI) | Δstrict κ | Δlenient κ |
|---|---|---|---|---|
| stack_qwen3c vs qwen_binary | +0.1208 [+0.001, +0.222] | +0.1560 [+0.020, +0.264] | -0.0418 [-0.165, +0.069] | +0.3987 [+0.159, +0.584] |
| stack_qwen3c vs three_c_roberta | +0.1933 [+0.075, +0.307] | +0.1320 [+0.008, +0.252] | +0.2556 [+0.042, +0.446] | +0.1210 [-0.078, +0.289] |
| stack_qwen3c_check vs qwen_binary | +0.0341 [-0.058, +0.115] | +0.0600 [-0.072, +0.172] | -0.1211 [-0.251, -0.007] | +0.2075 [-0.018, +0.414] |
| stack_qwen3c_check vs three_c_roberta | +0.1065 [-0.054, +0.266] | +0.0360 [-0.108, +0.156] | +0.1763 [-0.056, +0.381] | -0.0702 [-0.275, +0.153] |
| stack_qwen3c_check_verdict vs qwen_binary | +0.0985 [+0.006, +0.178] | +0.1000 [-0.028, +0.204] | -0.1203 [-0.250, +0.001] | +0.3749 [+0.174, +0.535] |
| stack_qwen3c_check_verdict vs three_c_roberta | +0.1709 [+0.033, +0.300] | +0.0760 [-0.064, +0.192] | +0.1771 [-0.059, +0.389] | +0.0972 [-0.052, +0.245] |

## 风险-覆盖：简单 Qwen+3C 融合（B，非主模型，作为最强消融）

| coverage | 自动接受 n | 升级人审 | exact acc | strict agreement | lenient agreement | exact acc 95% CI |
|---|---|---|---|---|---|---|
| 50% | 125 | 50.0% | 0.768 | 0.784 | 0.984 | [0.64, 0.856] |
| 60% | 150 | 40.0% | 0.767 | 0.787 | 0.980 | [0.6365, 0.8467] |
| 70% | 175 | 30.0% | 0.731 | 0.771 | 0.960 | [0.6114, 0.8259] |
| 80% | 200 | 20.0% | 0.735 | 0.780 | 0.950 | [0.6224, 0.805] |
| 90% | 225 | 10.0% | 0.729 | 0.782 | 0.938 | [0.6311, 0.8023] |
| 100% | 250 | 0.0% | 0.732 | 0.784 | 0.940 | [0.644, 0.804] |

## 解读（自动生成，需人工复核）

- 主模型 `stack_qwen3c_check` 在 B 外部测试：QWK=0.6407，partial recall=0.5795，strict κ=0.4803，lenient κ=0.6006。
- 对照：Qwen binary B strict κ=0.6014；3C RoBERTa B QWK=0.5342，lenient κ=0.6708；Checklist Qwen (rule) B QWK=0.5187。
- **简单 Qwen+3C 融合（非主模型）** 在 B 上更强：QWK=0.7275，strict κ=0.5596，lenient κ=0.7917，partial recall=0.7727；但它在 A OOF 上只有 QWK=0.4683，说明这个小样本融合对 batch/标签分布敏感，不能宣称稳定 SOTA。
- Checklist Qwen 单独在 B 上偏弱（QWK=0.5187，partial recall=0.1477，ECE=0.3656）；它的价值主要是作为融合时的稳定化特征，而不是单独 judge。
- 自一致性：A 单次采样 exact acc=0.5896 → 5 次多数 0.604；B 0.5792 → 0.584，提升很小。

**局限**：B 只有 50 claims / 250 rows，且是按 Qwen 分层抽取（29 支持 / 21 不支持），不是随机样本；A 上的 stacker OOF 使用的是已有 3C OOF 特征，严格意义上仍不是完全独立的 meta-CV；所有结论只针对这批人工审计，不外推到总体。

## Per-version 诊断

B 外部按 original/P1–P4 拆解：融合收益不是只来自 P1（非 P1 / P2+P4 exact +17pp），但 strict 未显著超过 Qwen，提升主要在 lenient/partial；详见 `research/gpu_upgrade/docs/CHECKLIST_STACK_PER_VERSION.md`。

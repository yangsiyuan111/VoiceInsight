# P2：多视图选择性审计（Selective Audit，Qwen + 3C + 10 CE + 百炼）

日期：2026-12-15 · A 开发 / B 外部 / fresh（P1 盲审）外部验证

**协议**：每个 claim-version 行使用 4 个视图：(1) 本地 Qwen3-8B binary `verify_attribution`；(2) 3C RoBERTa 三分类概率（A OOF / B 外部；fresh 使用 A-only 3C）；(3) 10 CE mean / std / min；4) 百炼 3 模型面板（DeepSeek-v4.1-flash、qwen3.8-flash、Kimi-k3.1-pro）的 mean / std。`p2_stack` 用 A 的 250 行训练 multinomial logistic regression（standardized；claim-level 5-fold OOF 给 A 指标；全量 A 拟合后一次性评 B 与 fresh）。CE/Bailian binary 阈值在 A 上按 strict F1 校准（CE 0.32，Bailian 0.05）。

**数据**：A 250 行/50 claims {'yes': 89, 'partial': 112, 'no': 49}；B 250 行/50 claims {'yes': 114, 'no': 48, 'partial': 88}；fresh 92 行/50 claims {'yes': 73, 'partial': 18, 'no': 1}

## 1) 三分类 / strict / lenient 指标

| split | 视图 | exact acc | macro-F1 | QWK | strict κ | strict acc | lenient κ | partial R | ECE |
|---|---|---|---|---|---|---|---|---|---|
| A (OOF) | qwen_binary | 0.444 | 0.381 | 0.450 | 0.4227 | 0.724 | 0.2896 | 0.0 | 0.556 |
| A (OOF) | three_c_roberta | 0.552 | 0.552 | 0.501 | 0.3954 | 0.720 | 0.4044 | 0.4643 | 0.108 |
| A (OOF) | ce10_binary | 0.456 | 0.383 | 0.424 | 0.2852 | 0.608 | 0.3767 | 0.0 | 0.544 |
| A (OOF) | bailian_binary | 0.508 | 0.430 | 0.599 | 0.566 | 0.784 | 0.3662 | 0.0 | 0.492 |
| A (OOF) | p2_stack | 0.572 | 0.548 | 0.547 | 0.4788 | 0.764 | 0.3088 | 0.6071 | 0.132 |

| B | qwen_binary | 0.576 | 0.452 | 0.607 | 0.6014 | 0.800 | 0.393 | 0.0 | 0.424 |
| B | three_c_roberta | 0.600 | 0.619 | 0.534 | 0.304 | 0.664 | 0.6708 | 0.6023 | 0.073 |
| B | ce10_binary | 0.464 | 0.370 | 0.252 | 0.0624 | 0.516 | 0.3896 | 0.0 | 0.536 |
| B | bailian_binary | 0.616 | 0.481 | 0.709 | 0.784 | 0.892 | 0.384 | 0.0 | 0.384 |
| B | p2_stack | 0.792 | 0.808 | 0.796 | 0.6565 | 0.832 | 0.8498 | 0.8636 | 0.079 |

| fresh | qwen_binary | 0.793 | 0.295 | 0.000 | — | 0.793 | — | 0.0 | 0.206 |
| fresh | three_c_roberta | 0.587 | 0.344 | 0.116 | 0.1159 | 0.609 | -0.0177 | 0.4444 | 0.122 |
| fresh | ce10_binary | 0.674 | 0.268 | -0.170 | -0.1785 | 0.674 | -0.0203 | 0.0 | 0.326 |
| fresh | bailian_binary | 0.772 | 0.353 | 0.544 | 0.5958 | 0.880 | 0.1154 | 0.0 | 0.228 |
| fresh | p2_stack | 0.837 | 0.517 | 0.585 | 0.5842 | 0.848 | — | 0.7778 | 0.094 |

## 2) 选择性审计 risk–coverage（p2_stack）

| split | coverage | 自动接受 n | 升级人审 | exact acc | strict agr | lenient agr | exact acc 95% CI |
|---|---|---|---|---|---|---|---|
| B | 50% | 125 | 0.500 | 0.840 | 0.864 | 0.976 | [0.736, 0.936] |
| B | 60% | 150 | 0.400 | 0.827 | 0.853 | 0.973 | [0.740, 0.920] |
| B | 70% | 175 | 0.300 | 0.823 | 0.846 | 0.977 | [0.737, 0.917] |
| B | 80% | 200 | 0.200 | 0.820 | 0.845 | 0.970 | [0.730, 0.900] |
| B | 90% | 225 | 0.100 | 0.818 | 0.844 | 0.969 | [0.733, 0.893] |
| B | 100% | 250 | 0.000 | 0.792 | 0.832 | 0.956 | [0.708, 0.870] |
| fresh | 50% | 46 | 0.500 | 0.978 | 0.978 | 1.000 | [0.894, 1.000] |
| fresh | 60% | 56 | 0.391 | 0.929 | 0.946 | 0.982 | [0.841, 1.000] |
| fresh | 70% | 65 | 0.293 | 0.908 | 0.923 | 0.985 | [0.794, 0.985] |
| fresh | 80% | 74 | 0.196 | 0.865 | 0.878 | 0.987 | [0.764, 0.961] |
| fresh | 90% | 83 | 0.098 | 0.855 | 0.868 | 0.988 | [0.762, 0.926] |
| fresh | 100% | 92 | 0.000 | 0.837 | 0.848 | 0.989 | [0.750, 0.912] |

（对照：3C RoBERTa 的 risk–coverage 见 JSON；B 上旧 checklist-stack 的 50% coverage exact=0.720，可作为历史参照。）

## 3) 百炼远程 judge 面板（非人审）

| 模型 | split | n | strict acc | strict κ | lenient acc | lenient κ | 支持率 |
|---|---|---|---|---|---|---|---|
| deepseek-v4.1-flash-1214 | A | 250 | 0.756 | 0.4796 | 0.588 | 0.2717 | 0.392 |
| deepseek-v4.1-flash-1214 | B | 250 | 0.872 | 0.7416 | 0.640 | 0.3233 | 0.448 |
| deepseek-v4.1-flash-1214 | fresh | 92 | 0.848 | 0.5531 | 0.783 | 0.0716 | 0.772 |
| kimi-k3.1-pro | A | 250 | 0.848 | 0.6685 | 0.544 | 0.2239 | 0.356 |
| kimi-k3.1-pro | B | 250 | 0.852 | 0.6972 | 0.564 | 0.2468 | 0.372 |
| kimi-k3.1-pro | fresh | 92 | 0.859 | 0.6449 | 0.685 | 0.0444 | 0.674 |
| qwen3.8-flash | A | 250 | 0.788 | 0.5566 | 0.612 | 0.2896 | 0.424 |
| qwen3.8-flash | B | 250 | 0.880 | 0.7588 | 0.664 | 0.3504 | 0.472 |
| qwen3.8-flash | fresh | 92 | 0.870 | 0.5684 | 0.848 | 0.1068 | 0.837 |

## 4) 结论与局限

- **p2_stack B 外部**：exact acc 0.792、macro-F1 0.808、strict κ 0.6565、lenient κ 0.8498；50% 覆盖 exact 0.840 / strict 0.864，100% 覆盖 exact 0.792 / strict 0.832。
- **p2_stack fresh 外部**：exact acc 0.837、macro-F1 0.517、strict κ 0.5842、lenient κ None（全部预测 lenient 正类时 κ 无定义）；50% 覆盖 exact 0.978 / strict 0.978，100% 覆盖 exact 0.837 / strict 0.848。
- **与单视图比较**：在 B 上 p2_stack vs Qwen 的 exact acc 提升 +0.216（配对 bootstrap 95% CI [0.076, 0.352]），但 strict agreement 提升 +0.032（CI [−0.044, 0.128]）不显著；fresh 上 vs Qwen exact +0.044（CI [−0.067, 0.160]）、strict +0.054（CI [−0.063, 0.171]）均不显著。
- **重要对冲**：百炼 binary 单视图的 strict 更强（B strict acc 0.892 / κ 0.784；fresh strict acc 0.880 / κ 0.596），p2_stack 的优势主要在三分类 exact/partial/lenient 与 risk–coverage 排序；若只关心 strict support，应直接用百炼或与 Qwen 组合，不能宣称 p2_stack 全面超过百炼。
- 定位：这是多视图选择性审计的校准 pilot；A 只有 50 claims/250 行，B 与 fresh 各 50 claims；fresh 的 92 行来自 42 changed×2 + 8 unchanged，非全新 corpus（73 yes/18 partial/1 no，类别不均衡）；B 在项目中已被多次分析；百炼是自动远程 judge，不是人审金标；不能宣称 SOTA。
- 若新鲜数据/新标注者可得，应优先复验 risk–coverage 曲线与阈值稳定性；当前最稳妥的用途是“把低置信样本转人审”的工程建议，而非替换 judge。

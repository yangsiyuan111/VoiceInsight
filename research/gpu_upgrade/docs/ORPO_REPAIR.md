# 单次修复策略蒸馏：ORPO 把 Rerank-Repair 压缩成一次生成（Experiment 3）

日期：2026-12-15 · 训练集：audit A（50）+ remaining（69）=119 条 claim，B 的 50 条完全留出；共 248 个偏好对（chosen = A-only 主选择器的修复，rejected = 原 claim / 更低分或违反 guard 的候选）。动作分布：{"evidence_first": 17, "ce_add": 17, "minimal_edit": 9, "existing_recite": 13, "add_cite": 12, "existing_rewrite": 8, "atom_preserving": 7}。

**方法**：Qwen3-8B 4-bit QLoRA + ORPO（reference-free 的单阶段偏好优化）：NLL(chosen) + λ·log-sigmoid(log-odds(chosen) − log-odds(rejected))。训练配置：λ=0.2, epochs=1, lr=0.0001, max_len=2048, 单卡 4090，用时 8.3 分钟。输入为原 claim + 原引用 + 证据池（紧凑证据摘要），输出为 JSON `claim` + `review_ids`。

## 1) B 上单次生成（自动指标）

- 50 条 B claim；有效 JSON 50/50（100.0%）；改动 34 条；改动中 guard 通过 32，违规 2，weakening 0，strengthening 1。
- 原始生成输出：严格单 JSON 可解析 34/50 （68.0%）；其余为贪心解码重复 JSON（出现次数分布 {3: 10, 1: 34, 4: 2, 2: 4}），评测按第一个 JSON 对象解析。
- 10 CE 自动代理（非人审）：原 claim 均值 0.7944，生成均值 0.8123，Δ 0.018；改善/变差/持平 = 11/12/27。
- Qwen verify_attribution 自动代理：原 claim supported 58.0%，生成 supported 56.0%；improved 3 / lost 4（n=50）。

## 2) 已有 B 人审候选上的偏好排序一致性（使用现有人审，无新标注）

- B 上已有候选（原 claim + Rerank-Repair 人审过的改动候选）去重后 135 个；策略 log-prob 对 human `strict yes & preserved` vs 其他候选的成对正确率：0.6774（21/31）；对 human `strict yes` vs 其他：0.5926（16/27）。

## 结论与局限

- **能完成什么**：证明 Rerank-Repair 的候选偏好可以被蒸馏进一个单次生成的 LoRA 策略；训练/生成代码、数据、guard 已打通；B 上输出 validity、guard 和自动 verifier 行为可度量。
- **不能宣称什么**：（1）没有对 ORPO 新生成的 B 输出做新的人审，因此不能声称 human strict 提升；（2）已有 B 人审候选的成对排序一致性只是“偏好模型对齐”的旁证，且样本小（B 50 claims / 85 个改动候选）；（3）用于构造 chosen 的 verifier 分数与自动评估存在同源/circularity 风险；（4）训练仅 248 对、1 epoch（或配置中的 epoch 数）、Qwen3-8B 的评测只做一次前向生成；（5）ORPO 可能学到缩短/模板化输出，需用更多随机 claim 与新人工审复核。

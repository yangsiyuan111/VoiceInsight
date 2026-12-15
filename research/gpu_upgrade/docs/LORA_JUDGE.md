# 3C-Qwen3-LoRA：序数 partial-aware 8B judge（Experiment 1）

日期：2026-12-15 · 模型：Qwen3-8B + 4-bit QLoRA（r=8, alpha=16, target q/k/v/o/gate/up/down） + 2 个 CORAL 阈值 logits（y>=partial, y>=yes）· max_len=512

**训练协议**：（1）合成 4,000 条 claim-review 对（从 12,799 train 中按原正例比例采样）做 1 epoch 二值预训练；（2）在 audit A 的 250 行（50 claims × 5 versions，no/partial/yes）上用 CORAL 序数 BCE + 类别权重微调 3 epoch；A 使用 claim-level GroupKFold 5 折 OOF（同一 claim 的 5 个版本不跨折），B（50 个新 claims，250 行）为外部测试。B 从不用于训练/调参。2 seeds（42,43）平均概率。

训练/评估耗时约 40.0 分钟（4090，4-bit QLoRA；训练期间临时停 vLLM，结束后恢复）。合成 val/test：{"n_train": 4000, "n_val": 2572, "n_test": 3075, "val": {"n": 2572, "accuracy": 0.9568, "f1": 0.9492, "auc": 0.9858}, "test": {"n": 3075, "accuracy": 0.9642, "f1": 0.9572, "auc": 0.9884}}

## 主表：A OOF 与 B external

| Judge | A OOF acc / QWK / strict κ / lenient κ / partial R | B acc / QWK / strict κ / lenient κ / partial R |
|---|---|---|
| Qwen3-8B binary prompt | 0.444 / 0.4502 / 0.4227 / 0.2896 / 0.0% | 0.576 / 0.6066 / 0.6014 / 0.3930 / 0.0% |
| 3C RoBERTa (binary->3-class) | 0.552 / 0.5007 / 0.3954 / 0.4044 / 46.4% | 0.600 / 0.5342 / 0.3040 / 0.6708 / 60.2% |
| Checklist + Qwen + 3C (primary stack) | 0.592 / 0.6270 / 0.4060 / 0.6035 / 47.3% | 0.636 / 0.6407 / 0.4803 / 0.6006 / 58.0% |
| Qwen + 3C simple fusion | 0.544 / 0.4683 / 0.3843 / 0.2835 / 58.0% | 0.732 / 0.7275 / 0.5596 / 0.7917 / 77.3% |
| 3C-Qwen3-LoRA (ours) | 0.596 / 0.5461 / 0.3291 / 0.6348 / 50.9% | 0.580 / 0.5236 / 0.3410 / 0.5621 / 67.0% |

## 结论

- **3C-Qwen3-LoRA 的 B external**：QWK = 0.5236、strict κ = 0.3410、lenient κ = 0.5621、partial recall = 67.0%；A OOF QWK = 0.5461、strict κ = 0.3291、lenient κ = 0.6348。
- 与 Qwen binary B（QWK 0.6066, strict 0.6014, lenient 0.3930）和 3C RoBERTa B（0.5342, 0.3040, 0.6708）对比；与 checklist primary B（0.6407, 0.4803, 0.6006）对比。LoRA 的相对变化见上表；paired claim bootstrap (LoRA − baseline) 见 `lora_judge_analysis.json`。

**解释与定位**：这是项目第一次把 8B judge 端到端训练成 3 类 partial-aware 序数判别器；它把合成预训练（18k 原始合成对中的 4k 子采样）与人类 A 审计的序数标签连接起来，B 完全不参与训练。成对 bootstrap 与基线差值的 95% CI 见 JSON；若 CI 跨 0，应诚实写成“未显著超过”，不能宣称 SOTA。

**局限**：（1）A 只有 50 个 claims / 250 行；B 也来自同一批 169 cited claims 的采样，不是新的随机 corpus；（2）只训练 4k 合成子集、1 epoch、单 LoRA rank；没有做更广的超参搜索；（3）CORAL 2-logit head 是简化序数建模；（4）B 的 2/3 类分布与 A 不同（B yes 114 / partial 88 / no 48），外部迁移仍有 domain/label shift；（5）该 judge 尚未接入 Rerank-Repair 选择器重新盲审。

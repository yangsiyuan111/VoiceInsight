# Faithful Claim Repair：重引用 vs 改写的因果分解

> 本文件记录 2026-12-13 GPU 实验的结果。核心问题：报告层 claim 修复的 +7–8pp 提升，究竟来自“换引用”，还是来自“改写 claim（可能变弱）”？

## 1. 动机

此前的 2×2 实验显示，claim 级核验+修复把有引用 claim 的归因支持率从 70.2%/75.3% 提升到 78.6%/78.8%（合并 11 修复 / 1 退化，McNemar p=0.0063）。但该修复 prompt 同时允许**改写 claim** 和**重选引用**，因此存在两个致命混淆：

1. **Claim weakening**：模型可以把 claim 改窄、改弱，使其更容易被引用支持；
2. **Same-model judge**：归因判断由 Qwen3-8B 自己完成，存在 self-preference。

我们用一个 GPU 训练的**跨模型归因验证器**（BERT / RoBERTa cross-encoder）做独立审计，并把修复拆成三个单动作：只换引用、只改 claim、丢弃。

## 2. 方法

### 2.1 合成 VoC 报告与程序化引用标签

- 从 `splits_seed42.csv` 的 9 个报告品类各采样 500 条**未参与真实报告**的评论（共 4,468 条），用 Qwen3-8B 抽取方面三元组；
- 按 review 划分 train/val/test，组 450 个 100 条评论的 pack，用与真实报告**完全相同**的 `generate_report` prompt 生成带引用的 claim；
- 对每条 claim，按“方面关键词 + 极性方向”给证据池内每条评论打支持/不支持标签；
- 得到 **18,446 条 (claim, review) 对**（12,799/2,572/3,075），正例 7,874、负例 10,572。

### 2.2 跨模型归因验证器（GPU）

- `bert-base-chinese` / `hfl/chinese-roberta-wwm-ext` 单序列 cross-encoder；
- 输入：claim + 评论原文 + 候选方面/极性/证据；输出：该评论是否支持该 claim；
- 2 epochs、batch 32、max_len 384、bf16；**每个模型训练 87 秒**；
- 合成 held-out 结果：

| 模型 | val F1 | test accuracy | test F1 | test AUC |
|---|---|---|---|---|
| BERT | 0.9786 | 0.9889 | 0.9869 | 0.9978 |
| RoBERTa | 0.9705 | 0.9763 | 0.9721 | 0.9946 |

> 注意：这是**合成 held-out** 上的指标，说明模型学会了“方面+极性匹配”；不代表它在真实 aggregate claim 上的语义判断与 LLM judge 一致。

### 2.3 三臂干预（169 条真实有引用 claim）

| 干预 | claim 文本 | 引用 |
|---|---|---|
| 原始 | 不变 | 原始 |
| LLM 重选引用 | **完全不变** | Qwen 从 24 条证据池重选 1–3 条 |
| CE 重选引用 | **完全不变** | BERT 打分取 top-1（替换） |
| 仅改写 | 允许改写 | 保持不变 |
| 引用增补（ce_add） | **完全不变** | 原始引用 + BERT top-1 |
| 反馈改写（46 条不支持） | 允许改写 | 保持不变，附带归因反馈 |

### 2.4 两个 judge

- **LLM 整体归因**：现有 `verify_attribution`，判断“被引用评论集合是否整体支持该 claim”；
- **CE 原子归因**：BERT/RoBERTa 验证器，判断“证据池中是否有评论在方面/极性上支持该 claim”。

## 3. 结果

### 3.1 主表

| 干预 | LLM 整体归因 | BERT 原子归因 | RoBERTa 原子归因 | BERT 引用精确率 |
|---|---|---|---|---|
| 原始 | 123/169 (72.8%) | 133/169 (78.7%) | 139/169 (82.2%) | 0.597 |
| LLM 重选引用 | 123 (72.8%)；10/10，p=1.0 | 143 (84.6%)；1/11，p=0.006 | 147 (87.0%)；1/9，p=0.021 | 0.614 |
| CE 重选引用（替换） | **74 (43.8%)**；55/6，p<1e-10 | **155 (91.7%)**；0/22，p<1e-6 | **157 (92.9%)**；0/18，p<1e-6 | 0.917 |
| 仅改写 | 121 (71.6%)；9/7，p=0.80 | 128 (75.7%)；17/12，p=0.46 | 136 (80.5%)；18/15，p=0.73 | 0.609 |
| 引用增补（ce_add） | 126 (74.6%)；1/4，p=0.375 | 155 (91.7%) | — | 0.661 |
| 反馈改写（46 条不支持） | **8/46 修复 (17.4%)**；0/8，p=0.0078 | — | — | — |

> McNemar 记法：原始正确→干预错误 / 干预正确→原始错误，p 值。

### 3.2 三个关键发现

**发现 1：归因是 judge-dependent 的。**
- 原始 claim 上，LLM judge 与 BERT CE judge 的 Cohen's κ = **0.103**，与 RoBERTa CE judge 的 κ = **0.095**，几乎等于随机一致；
- CE 重选引用在 LLM judge 下**显著变差**（55 条从支持变不支持，仅 6 条反向），在 CE judge 下**显著变好**（0/22、0/18）；
- 这说明两个 judge 测的不是同一个“归因”：LLM 看整体语义支持，CE 看原子方面/极性匹配。**任何“修复有效/无效”的结论都必须注明 judge。**

**发现 2：只换引用无法在原 judge 下复现修复收益。**
- LLM 重选引用：10 条修复 / 10 条破坏，p=1.0，净收益为 0；
- CE 替换：LLM judge 下 55/6 显著变差（丢掉了原来的多引用上下文）；
- CE 清洗（只保留高分引用）：30/7 显著变差；
- **唯一不伤整体归因的引用动作是“增补”**：ce_add 从 72.8% 升到 74.6%（+1.8pp，p=0.375），同时 BERT 引用精确率从 0.597 升到 0.661、CE 归因从 78.7% 升到 91.7%。

**发现 3：原修复收益主要来自“带反馈的 claim 改写”，其中包含一定 weakening。**
- 在 46 条原始不支持的 claim 上，固定引用、只做反馈改写：**8 条被修复（17.4%），0 条退化，p=0.0078**；
- 改写平均长度比 0.98、方面 Jaccard 0.866、43.5% 文本完全不变；
- 但修复样例中出现明显的**收窄/弱化**：
  - “性价比较高，价格合理” → “价格合理且实惠”（丢掉“性价比”）；
  - “外观满意度较高，但部分评论指出与预期不符” → “外观满意度存在分歧”（把“较高”弱化为“分歧”）；
  - “停车和交通便利性是主要关注点，需优化” → “交通便利性被提及，停车设施存在不便”（弱化建议）。
- 8/46 的修复率与原始修复的 11/169 净增益量级一致，说明**原 +7–8pp 主要是“反馈改写”贡献的，而不是“换引用”**；其中一部分来自 claim 变弱。

## 4. 结论与建议

1. **不要把原修复讲成“引用修复”**：在原 LLM judge 下，纯引用动作（重选/替换/清洗）不提升，甚至显著变差；提升主要来自带反馈的 claim 改写。
2. **推荐“增补而非替换”**：`ce_add` 是唯一在两种 judge 下都不伤、且能提升引用精确率的引用动作（0.597→0.661）。它保持 claim 文本不变，是真正“faithful”的修复。
3. **报告双 judge**：原子归因（跨模型验证器）与整体归因（LLM judge）一致性仅 κ≈0.10；单 judge 结论不可靠。建议把“两个 judge 都同意”作为修复有效的标准。
4. **监控 claim drift**：反馈改写即使长度不变，也可能通过丢方面/弱化措辞来“修复”；报告必须给出长度比、方面 Jaccard 和样例。

## 5. 局限

- 合成验证器只覆盖 8 个电商方面；真实 claim 中的“品牌/促销”等不在 taxonomy 内，CE judge 对这些 claim 不可靠（14/169）；
- LLM judge 与抽取器同源（Qwen3-8B），仍有 self-preference；
- 169 条 claim 样本较小，Wilson CI 较宽；
- 没有人工归因金标，两个 judge 都只是代理；
- 反馈改写只在 46 条不支持 claim 上做，未测试“改写+重引用”的组合。

## 6. 复现

```bash
# 1) 合成数据（vLLM，不停机）
python scripts/35_sample_synth_reviews.py
python scripts/05_run_absa.py --input data/interim/synth_reviews.csv \
  --config single_pass --taxonomy ecommerce --out results/absa_synth_single_pass.jsonl
python scripts/36_build_synth_reports.py --workers 6

# 2) GPU 训练（需短暂停 vLLM）
python scripts/38_train_claim_verifier.py --pairs results/claim_pairs.jsonl \
  --model bert-base-chinese --out results/models/claim_verifier_bert
python scripts/38_train_claim_verifier.py --pairs results/claim_pairs.jsonl \
  --model hfl/chinese-roberta-wwm-ext --out results/models/claim_verifier_roberta

# 3) 干预与评估（vLLM 开启，CE 用 CPU）
python scripts/39_recite_claims.py --workers 6
CUDA_VISIBLE_DEVICES="" python scripts/40_eval_faithful_repair.py \
  --model results/models/claim_verifier_bert --max-len 256 --calib-n 500
CUDA_VISIBLE_DEVICES="" python scripts/42_citation_set_repair.py
python scripts/43_feedback_rewrite.py
```

结果文件：`results/faithful_repair_bert.json`、`faithful_repair_roberta.json`、`citation_set_repair.json`、`feedback_rewrite.json`、`claim_pairs.jsonl`、`synth_reports.jsonl`。

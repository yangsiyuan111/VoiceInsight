# 数字真源（Canonical Numbers）

> 报告、PPT、README、答辩包、Demo 中出现的数字，以本表为准。
> 最后更新：2026-12-14。来源：`results/`、`research/cra_pilot/results/` 与 `results/gpu_upgrade/judge_eval.json`。

## 1. 文档级情感（测试集 9,403；2k 子集）

| 方法 | 全测试集 Macro-F1 | 2k 子集 Macro-F1 | 来源 |
|---|---|---|---|
| BERT-base-chinese 微调（15k，2 epoch，CPU） | **0.9420** | 0.9408 | `results/exp_bert.json` |
| TF-IDF 字符 n-gram + LR | 0.9336 | 0.9323 | `results/exp_tfidf.json` |
| Qwen3-8B zero-shot | — | 0.8847 | `results/exp_llm_*.json` |
| Qwen3-8B few-shot (k=6) | — | 0.8827 | 同上 |

- BERT 训练：10,754.6s，15,000 条训练样本，2 epoch；val 0.9322→0.9377。
- 说明：Qwen 只在 2k 子集上跑；不要把 0.8847 与 0.9420 直接比较。

## 2. ASAP 方面级（n=4,940，18 类）

| 配置 | 方面 P | 方面 R | 方面 F1 | 极性 acc | 宽松三元组 F1 | 证据合法率 |
|---|---|---|---|---|---|---|
| single_pass | 0.7398 | 0.6036 | **0.6648** | 0.6903 | 0.4589 | 0.9897 |
| verify_only | 0.7480 | 0.5887 | 0.6589 | 0.6987 | 0.4604 | 1.0000 |
| evidence_only | 0.7403 | 0.5995 | 0.6625 | 0.6912 | 0.4579 | 1.0000 |
| full | 0.7442 | 0.5973 | 0.6627 | 0.6960 | **0.4612** | 1.0000 |

- 验证器（verify_only）：拒绝 821/23,150（3.5%）；拒绝精确率 81.6%；错误召回 5.1%（极性）/ 6.6%（方面）；误拒 151（18.4%）。
- 严格验证器（500 子集）：拒绝 15.3%；精确率 83.2%；错误召回 **26.1%**；P 0.7826 / R 0.5764 / F1 0.6639 / loose 0.4819。
- 操作点：full 覆盖 97.57%、错误召回 4.05%；strict 覆盖 86.12%、错误召回 24.1%。
- 修复收益：23,150 初始 → 22,775 最终；初始正确 11,818 → 最终 11,791（**净 -27**）；修复正确 59、新增正确 18、丢掉正确 104、新增错误 38、删掉错误 334。

## 3. 报告级 2×2（9 品类、882 条、36 报告、317 claims）

| 条件 | claims | groundedness | 归因（修复前） | 归因（修复后） |
|---|---|---|---|---|
| unverified_uncited | 78 | 79.5% | — | — |
| unverified_cited | 84 | 83.3% | 70.2% | **78.6%** |
| verified_uncited | 70 | 77.1% | — | — |
| verified_cited | 85 | 87.1% | 75.3% | **78.8%** |

- 未验证 cited：7 修复 / 0 退化，McNemar p=0.0156。
- 验证 cited：4 修复 / 1 退化，p=0.375。
- 合并 169 条：**11 修复 / 1 退化，p=0.0063**。
- 强制引用后仍有 25%–30% 的引用不支持结论。

## 4. Faithful repair（GPU，169 条真实 cited claims）

合成数据：4,468 条评论 → 450 个合成报告 → **18,446 条 (claim, review) 对**（train/val/test = 12,799/2,572/3,075；正/负 = 7,874/10,572）。

| 模型 | 合成 test acc | test F1 | test AUC |
|---|---|---|---|
| BERT | 0.9889 | 0.9869 | 0.9978 |
| RoBERTa | 0.9763 | 0.9721 | 0.9946 |

| 干预 | LLM 整体归因 | BERT 原子归因 | RoBERTa 原子归因 | BERT 引用精确率 |
|---|---|---|---|---|
| 原始 | 72.8% | 78.7% | 82.2% | 0.597 |
| LLM 重选引用 | 72.8%（10/10，p=1.0） | 84.6%（1/11，p=0.006） | 87.0%（1/9，p=0.021） | 0.614 |
| CE 替换引用 | 43.8%（55/6，p<1e-10） | 91.7%（0/22，p<1e-6） | 92.9%（0/18，p<1e-6） | 0.917* |
| 仅改写 | 71.6%（9/7，p=0.80） | 75.7%（17/12，p=0.46） | 80.5%（18/15，p=0.73） | 0.609 |
| 引用增补 | 74.6%（1/4，p=0.375） | 91.7% | — | 0.661 |
| 反馈改写（46 条不支持） | 8/46 修复（17.4%，0/8，p=0.0078） | — | — | — |

- Judge 一致性：LLM vs BERT κ=0.103；LLM vs RoBERTa κ=0.095。
- * CE 替换按构造选择最高分候选，0.917 不是公平对比；引用增补 0.661 才是。
- 反馈改写：长度比 0.98，方面 Jaccard 0.866，43.5% 文本完全不变；样例存在 weakening。
- GPU：BERT/RoBERTa 各 87.1s；vLLM 停机约 4 分钟。

## 4b. 人审校准（50 条 pilot，2026-12-14）

- 50 claims × 5 versions = 250 judgments；yes 89 / partial 112 / no 49。
- Human support strict/lenient：原始 50.0/90.0；P1 16.0/64.0；P2 16.0/66.0；P3 50.0/90.0；P4 46.0/92.0。
- Human conditional break（strict/lenient）：P1 68.0/28.9；P2 68.0/28.9；P3 0.0/0.0；P4 12.0/0.0。
- Human P4 fix：strict 1/25=4.0%（原始 strict 不支持口径）；strict-no **0/5**；lenient 1/5。
- Judge-human κ/acc（all 250）：strict Qwen 0.423/72.4%、BERT 0.303/62.4%、RoBERTa 0.268/60.0%；lenient Qwen 0.290/61.2%、BERT 0.291/70.4%、RoBERTa 0.364/74.4%。
- Qwen 原始不支持 25 条：人审 8 yes / 12 partial / 5 no。
- 人审 no 的 49 行：Qwen 判支持 2.0%、BERT 32.6%、RoBERTa 28.6%。
- 来源：`research/cra_pilot/results/human_audit_results.json`。
- **禁止表述**：不要把 P4 说成“人审验证了弱化修复”；strict-no 只有 5 条，CI 很宽。

## 4c. Judge 稳健性（GPU，2026-12-14）

- 10 个 cross-encoder：BERT-base 3 seeds、RoBERTa-base 3 seeds、RoBERTa-large 2 seeds、BERT/RoBERTa hard-neg 各 1；3 种 late-fusion 集成。
- 种子 strict κ：BERT 0.250–0.332（均值 0.296）；RoBERTa 0.247–0.288（均值 0.267）。
- RoBERTa-large strict/lenient κ：0.256 / 0.357
- Ensemble（full）strict/lenient κ：0.268 / 0.364
- Qwen 参考：strict κ=0.423，lenient κ=0.290。
- CRA evidence/wording break（单模型范围）：30.4%–32.1% / 0.8%–1.8%。
- 来源：`results/gpu_upgrade/judge_eval.json`；模型在 `results/models/gpu_upgrade/`。
- **禁止表述**：不要说“换了模型/集成后 judge 依赖消失”；如果集成未超过 Qwen，要明确说“只降低种子方差，没有解决 strict/partial 目标错配”。

## 4d. 部分感知 judge（3-class，50 条人审，2026-12-14）

- 250 行、50 claims、5-fold GroupKFold OOF；最佳模型：3C RoBERTa。
- 最佳 3-class：QWK=0.5007，partial recall=46.4%，strict κ=0.3954，lenient κ=0.4044。
- 二分类最好：Qwen bin.，QWK=0.4502。
- Bootstrap：QWK 95% CI [0.313, 0.6436]；partial recall CI [0.3032, 0.6221]。
- 来源：`results/gpu_upgrade/partial_judge.json`；脚本 `scripts/88_train_partial_judge.py`。
- **禁止表述**：不要说“三分类解决了 partial”；50 条 pilot、单人标注，只能说“在这个小样本上 QWK/partial recall 有/没有改善”。

## 4e. 第二批人审 B 与合并 100 条（2026-12-14）

- A=50 claims / B=50 claims / merged=100 claims；500 judgments；B labels yes 114 / partial 88 / no 48。
- Merged human support strict/lenient：original 53.0/91.0；P1 23.0/62.0；P2 27.0/67.0；P3 53.0/91.0；P4 47.0/92.0。
- Merged judge-human κ：Qwen strict 0.519 / lenient 0.339；BERT 0.204 / 0.318；RoBERTa 0.185 / 0.399。
- Merged P4 strict-no 0/9、lenient 1/9；Qwen 1/9；BERT/RoBERTa 4/9。
- External 3C A→B：QWK 0.5342、partial 60.2%、strict 0.3040、lenient 0.6708；B 上 Qwen QWK 0.6066、strict 0.6014、lenient 0.3930。
- 来源：`results/gpu_upgrade/audit_b_results.json`、`partial_judge_external_b.json`。
- **禁止表述**：不要说“3C 在 B 上超过 Qwen”（B 上 Qwen QWK 0.607 > 3C 0.534）；不要说“100 条人审是随机样本”（B 是按 Qwen 分层，29/21）。

## 4f. C 真实硬负样本 verifier（B 外部测试，2026-12-14）

- 训练：合成 train 12,799 + A 50 条人审真实 pairs（strict 245 / lenient 460；human no 权重 2.5）。
- 测试：B 50 条（250 行，零重叠）。
- C strict 最好：C lenient BERT，strict κ 0.1519、acc 0.564。
- C lenient 最好：C lenient RoBERTa，lenient κ 0.5075、acc 0.812。
- 对照（B）：Qwen strict 0.601 / lenient 0.393；3C strict 0.304 / lenient 0.671；base CE lenient 0.346/0.437。
- **禁止表述**：不要说 C 超过 3C 或 Qwen strict；C 没有解决 strict，只是 lenient 略好于 base CE。

## 4g. Checklist + 自一致性 + 多视图校准（A 开发 / B 外部，2026-12-14）

- 100 条人审（A 50 + B 50，500 行）；checklist 4 项二元检查，Qwen3-8B N=5、T=0.7；stacking 在 A 用 claim-level 5-fold GroupKFold OOF，B 只测一次。
- 预注册主模型 `stack_qwen3c_check`：B QWK 0.6407、partial 58.0%、strict κ 0.4803、lenient κ 0.6006、ECE 0.039。
- 对照 B：Qwen QWK 0.6066 / strict 0.6014 / lenient 0.3930；3C QWK 0.5342 / strict 0.3040 / lenient 0.6708；Checklist 单独 QWK 0.5187 / partial 14.8% / ECE 0.366。
- 简单 Qwen+3C 融合（非主模型）B：QWK 0.7275、partial 77.3%、strict 0.5596、lenient 0.7917、acc 0.732；但 A OOF QWK 0.4683、strict 0.3843、lenient 0.2835；ECE 0.143。
- 配对 bootstrap（B，400 次）：主模型 vs Qwen ΔQWK +0.034 [-0.058, +0.115]、Δstrict -0.121 [-0.251, -0.007]；Qwen+3C vs Qwen ΔQWK +0.121 [+0.001, +0.222]、Δacc +0.156 [+0.020, +0.264]；Qwen+3C vs 3C ΔQWK +0.193 [+0.075, +0.307]、Δstrict +0.256 [+0.042, +0.446]。
- 自一致性：A 单次 0.590 → 5 次多数 0.604；B 0.579 → 0.584。
- 选择性审计（主模型 B）：50% 覆盖 exact 0.720 / strict agreement 0.864；80% 覆盖 exact 0.655（全量 0.636）/ strict 0.790（全量 0.744）。
- Per-version（B，n=50/版本）：Qwen+3C 的 exact acc 在 P1_remove 为 0.780 vs Qwen 0.680（+0.100，CI [-0.060, +0.280]）；非 P1 +0.170 [+0.025, +0.295]；P2+P4 +0.170 [+0.040, +0.290]。收益不是只来自 P1。
- Per-version strict：Qwen+3C 相对 Qwen 的 strict agreement 在非 P1 为 -0.020 [-0.090, +0.040]（不显著）；提升主要来自 lenient/partial（P4 lenient 0.96 vs Qwen 0.74）。主模型各版本净收益 +1~+5。
- 来源：`results/gpu_upgrade/checklist_stack/checklist_stack_eval.json`、`checklist_stack_per_version.json`；脚本 `scripts/97–102`。
- **禁止表述**：不要说预注册 checklist 融合显著超过 Qwen strict（它显著更差）；不要把简单 Qwen+3C 融合的 B QWK 0.728 说成稳定 SOTA（A OOF 0.468、ECE 0.143、B 只有 50 个分层 claim）；不要说 checklist 单独解决了 partial（B partial recall 14.8%）。

## 4h. Rerank-Repair 盲审（B 50 claims，2026-12-14）

- 生成：169 claims；4 策略 ×2 采样 = 1,352 次 Qwen3-8B 调用；815 条候选含 original；去重 706；abstain 18；加 ce_add 138、旧基线 146 后 1,081 条候选 / 2,117 pair。
- 打分：10 CE + 3C RoBERTa（B 盲审用的 3C 只在 A 250 行训练）+ Qwen verify_attribution。
- 选择器：`primary_rerank = argmax min(Qwen, CE 10-model mean, 3C p_yes)`，硬 guard（aspect/数字/强度保持、引用 1–3、长度比 0.70–1.35），原 claim 兜底。
- 主结果（B 50）：original strict 28/50 = 56.0%；primary 32/50 = 64.0%（+8.0pp，CI [+2.0, +16.0]pp，fix/break 4/0，p=0.125）；strict yes & preserved 30/50 = 60.0%（fix/break 3/1，p=0.625）；preserved 率 89.7%。
- 对照：single_shot strict 26/50 = 52.0%（fix/break 1/3）；ce_argmax strict 28/50 = 56.0%（fix/break 3/3）。
- 目标子集（原 human strict-not-yes n=22）：primary strict 4/22 = 18.2%、strict&preserved 3/22 = 13.6%；single_shot 1/22 = 4.5%；CE-only 3/22 = 13.6%。
- 按动作（primary）：ce_add 7/8 strict，add_cite 6/7，evidence_first 6/7（2 preserved=no），atom 2/2，minimal 1/2，existing 2/3。
- 来源：`results/gpu_upgrade/rerank_repair/rerank_audit_results.json`、`human_audit_rerank_b.csv`；脚本 `scripts/104–110`。
- **禁止表述**：不要说 Rerank-Repair 显著超过原 claim（McNemar p=0.125，4 修复/0 退化，样本 50 条）；不要说它是 SOTA（同批 B claim、同一标注者、无新随机复验）；不要说 4 条 human no 被修复（是 0/4）。

## 5. 成本

| 运行 | n | 三元组 | 调用 | 墙钟 |
|---|---|---|---|---|
| ASAP single_pass | 4,940 | 23,150 | 4,940 | 1,685.7s |
| 电商报告样本 single_pass | 500 | 847 | 500 | 74.9s |
| 电商完整验证+修复 | 500 | 819 | 1,003 | 82.7s |

## 6. 禁止出现的旧数字

以下为历史版本，不得在最终报告/PPT 中使用：

- 77.8% → 86.7%（45 claims，p=0.125）
- 77.8% → 91.1%
- 合并 92 条，9 修复/0 退化，p=0.0039
- “5 品类 / 20 份报告”
- “p=0.031”

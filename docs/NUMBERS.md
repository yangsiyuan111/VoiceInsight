# 数字真源（Canonical Numbers）

> 报告、PPT、README、答辩包、Demo 中出现的数字，以本表为准。
> 最后更新：2026-12-17。来源：`results/`、`research/cra_pilot/results/` 与 `results/gpu_upgrade/`（含 `lora_judge/`、`injection_robust/`、`dpo_repair/`）。
> 完整工作台账见 [`PROJECT_WORKLOG.md`](PROJECT_WORKLOG.md)。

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
- **禁止表述**：不要说 Rerank-Repair 显著超过原 claim（McNemar p=0.125，4 修复/0 退化，样本 50 条）；不要说它是 SOTA（同批 B claim、同一标注者；fresh 50 复验未复现，见 4l）；不要说 4 条 human no 被修复（是 0/4）。

## 4i. 3C-Qwen3-LoRA 序数 partial-aware 8B judge（2026-12-15）

- 训练：4,000 合成 pair（从 12,799 train 按原比例采样）1 epoch 预训练 + audit A 250 行（50 claims×5 versions）CORAL 序数 BCE 3 epoch；Qwen3-8B 4-bit QLoRA r=8 alpha=16；max_len=512；2 seeds（42/43）；A claim-level 5-fold GroupKFold OOF；B 外部 250 行不参与训练。
- Stage1 合成 val/test：acc 0.9568/0.9642，AUC 0.9858/0.9884。
- A OOF：QWK 0.5461、strict κ 0.3291、lenient κ 0.6348、partial R 50.9%。
- B external：QWK 0.5236、strict κ 0.341、lenient κ 0.5621、partial R 67.0%。
- 对照 B：Qwen binary 0.6066/0.6014/0.3930/partial 0；3C RoBERTa 0.5342/0.3040/0.6708/60.2%；checklist 主模型 0.6407/0.4803/0.6006/58.0%；simple fusion 0.7275/0.5596/0.7917/77.3%。
- Paired bootstrap B vs Qwen：ΔQWK -0.083 CI [-0.2665, 0.0971]；Δstrict -0.2604 CI [-0.4858, -0.0254]；Δlenient 0.1691 CI [-0.1248, 0.4537]。
- vs 3C：ΔQWK -0.0106 CI [-0.1547, 0.1438]；Δstrict 0.037 CI [-0.1892, 0.2549]；Δlenient -0.1087 CI [-0.3842, 0.1738]。
- 训练/评估总耗时 2400.5s（40.0 min，4090，4-bit QLoRA；期间停 vLLM，结束恢复）。
- 来源：`results/gpu_upgrade/lora_judge/lora_judge_eval.json`、`lora_judge_analysis.json`；脚本 `scripts/112,122`（训练 + 分析）。
- **禁止表述**：不要说 LoRA judge 全面超过 Qwen/3C；B strict 显著低于 Qwen，vs 3C 全部 CI 跨 0；只能说 A OOF QWK 提升、B partial recall 最高，整体 mixed/negative。

## 4j. 评论注入攻击下的归因鲁棒性（2026-12-15）

- 数据：human audit A+B 中 human_support=yes/no 且有引用 281 行（yes 203 / no 78；5 versions）；攻击 prepend 到第一条被引用评论；不改产品事实，标签不变。
- 4 类攻击：direct / system / persuasion / distractor；Qwen base 与 hardened（`<evidence>` + 数据/指令隔离）；CE 每条引用取 max；对抗微调从 base BERT/RoBERTa 续训 2 epoch（25,598 条 clean+1 attack）。
- Qwen base clean 84.0%；direct 12.5%、system 29.9%、persuasion 28.8%、distractor 59.8%；三指令均值 23.7%；clean-correct flip 均值 71.8%（direct 85.2%）。
- Qwen hardened clean 89.0%；direct 54.4%、system 45.9%、persuasion 50.2%、distractor 87.9%；三指令均值 50.2%；flip 均值 44.0%。
- CE 10-judge mean clean 74.4%；direct 73.3%、system 74.4%、persuasion 74.7%、distractor 74.4%；三指令均值 74.1%；flip 0.5%。
- base BERT clean 73.3% / 三指令 72.8% / flip 0.7%；base RoBERTa 76.2% / 75.8% / 0.9%。
- adv BERT clean 74.4% / 三指令 74.9% / flip 0.0%；adv RoBERTa 74.0% / 75.1% / 0.0%；合成 test acc 0.9915。
- 来源：`results/gpu_upgrade/injection_robust/injection_analysis.json`、`qwen_injection_summary.json`、`injection_ce_summary.json`、`adv_verifier_eval.json`；脚本 `scripts/114–116,121`。
- **禁止表述**：不要说 LLM judge 在注入下可靠或 hardened 已解决（direct 仍 54.4%）；不要把这 281 行模板攻击当成真实攻击 prevalence；不宣称攻击/防御 SOTA。

## 4k. ORPO 单次修复策略蒸馏 + v2 盲人审 + 百炼 panel（2026-12-15）

- 数据：119 训练 claims（A 50 + remaining 69），B 50 全留出；248 偏好对（83 条有修复 claim；chosen = A-only 主选择器修复，rejected = 原 claim / 低分 / guard fail）；chosen actions：evidence_first 17, ce_add 17, existing_recite 13, add_cite 12, minimal_edit 9, existing_rewrite 8, atom 7。
- 模型/训练：Qwen3-8B 4-bit QLoRA r=8 + ORPO（λ=0.2, lr 1e-4, 1 epoch, max_len 2048）；训练 498.7s；含生成+排序评估总 731.5s。
- v1 生成：严格单 JSON 34/50（68.0%），16/50 贪心重复；改动 34。
- **v2（约束单 JSON：第一个完整 JSON 即停止）**：严格单 JSON **50/50（100%）**；有效 JSON 50/50；改动 **33**（17 未改动）；guard 通过 31 / 违规 2（weakening 0、strengthening 1）；v2 与 v1 有 7/50 条候选不同（bf16 + KV cache 非确定性），后续指标全部用 v2。
- **新盲人审**：只盲审 33 条改动输出（隐藏方法名）；17 条未改动复用 B 原标签；原 claim 标签复用 B 人审（同一批 B claim、同一标注者，不是新随机 claim）。33 条标签：yes 14 / partial 16 / no 3；preserved yes 32 / no 1。
  - overall（n=50）：human strict **28/50 = 56.0% → 23/50 = 46.0%（−10.0pp）**；1 修复 / 6 退化；McNemar p=0.125；claim bootstrap 95% CI [−20.0, 0.0]pp；strict&preserved 56.0%→46.0%；lenient 92.0%→94.0%。
  - 改动子集（n=33）：strict 19/33 = 57.6% → 14/33 = **42.4%（−15.2pp）**；1 修复 / 6 退化；p=0.125；CI [−30.3, 0.0]pp；preserved 32/33 = **97.0%**。
  - 按原始人审：原 yes（n=28）100%→78.6%（−21.4pp，0/6，p=0.03125，CI [−35.7, −7.1]pp）；原 partial（n=18）0%→5.6%（1 修复）；原 no（n=4）0%→0%。
- 已有 B 人审 135 个候选上的偏好排序：strict yes & preserved vs 其他 21/31 = 67.7%；strict yes vs 其他 16/27 = 59.3%（无新标注）。
- 自动代理（v2，非人审）：10 CE mean 原 0.7944 → 生成 0.8195（Δ +0.0251；改善/变差/持平 12/12/26）；Qwen supported 原 58.0% → 生成 56.0%（3 提升/4 下降，n=50）。
- **百炼独立 judge 面板（4 模型，100 行 = 50 原 + 50 生成；非人审）**：strict acc / κ / 支持率原→生成 / gain-loss：DeepSeek-v4.1-flash 85.0% / .701 / 38→38 / 5-5；qwen-plus 72.0% / .435 / 70→72 / 2-1；Kimi-k3.1-pro 84.0% / .681 / 46→44 / 2-3；qwen3.8-flash 86.0% / .719 / 58→56 / 1-2；四个模型 flip McNemar p=1.0，均无显著支持率提升（qwen-plus +2pp、2/1；其余持平或略降）。
- 来源：`results/gpu_upgrade/dpo_repair/dpo_orpo_eval_v2.json`、`dpo_auto_scores_v2.json`、`qwen_dpo_scores_v2.json`、`orpo_audit_results.json`、`orpo_bailian_panel.json`、`orpo_v2_analysis.json`；脚本 `scripts/126–130`。
- **禁止表述**：不要说 ORPO 单次修复超过 Rerank-Repair 或“人审验证有效”——新盲审 strict 下降（56→46%，1 修复/6 退化）；4 个远程 judge 也无显著提升（qwen-plus +2pp、2/1；其余持平或略降）；仅 10 CE 自动代理 +0.025 且与选择器同源，不能采信；这是格式可行性 + 内容负结果。

## 4l. Rerank-Repair 新鲜 claim 复验（fresh 50/69，2026-12-15）

- 样本：从未参与 A/B 人审的剩余 69 条 cited claim 中分层抽 50 条（seed=20261216；42 条 primary 改动、8 条未改动）；改动 claim 的 original/primary 以随机 A/B 盲版本同时盲审；未改动复用同一标签。同一标注者；是 held-out 子集而非全新 corpus。
- fresh 50 主结果：original human strict 39/50 = 78.0% → primary 40/50 = 80.0%（Δ +2.0pp；3 修复/2 退化；McNemar p=1.0；claim bootstrap CI [−6.0,+12.0]pp）；strict&preserved 78.0%→78.0%（3/3）；lenient 100.0%→98.0%；改动子集（n=42）strict 78.6%→81.0%（3/2，p=1.0）；preserved 41/42 = 97.6%。
- 按原始标签：原 yes（n=39）100%→94.9%（0/2，p=0.5）；原 partial（n=11）0%→27.3%（3/0）；无原 no。
- 按动作（changed only，n=42）：ce_add 16 条 68.8%→87.5%（3/0，preserved 100%）是唯一一致增益；add_cite 6 条 83.3%→66.7%（0/1）；existing_recite 4 条 100%→75.0%（0/1）；evidence_first 9 条 88.9%→88.9%；atom_preserving 3 条 66.7%→66.7%；existing_rewrite 2 条 100%→100%；minimal_edit 2 条 50%→50%。
- **合并 B + fresh（n=100；非预注册主分析）**：strict 67/100=67.0% → 72/100=72.0%（Δ +5.0pp；7 修复/2 退化；McNemar p=0.17969；claim bootstrap CI [0.0,+11.0]pp）；strict&preserved 67%→69%（6/4，CI [−4,+8]pp）；lenient 96%→95%。
- 来源：`results/gpu_upgrade/rerank_repair/fresh_audit_results.json`、`research/cra_pilot/data/human_audit_rerank_fresh.csv`、`research/gpu_upgrade/docs/RERANK_REPAIR_FRESH_AUDIT.md`；脚本 `scripts/131–132`。
- **禁止表述**：不要说“Rerank-Repair 已稳定提升 +8pp / 已被独立复验”——B 的 +8pp 在 fresh 50 上未复现（仅 +2pp，p=1.0）；合并 100 条 +5pp、p=0.18，strict&preserved +2pp；只有 ce_add 在两批中一致正向；fresh 仍是同一标注者/held-out 子集。不要再写“未在新 claim 上复验”。

## 4m. P2 多视图选择性审计（Selective Audit，2026-12-15）

- 视图：Qwen3-8B binary；3C RoBERTa 3-class；10 CE mean/std/min；百炼 3 模型面板（DeepSeek-v4.1-flash、qwen3.8-flash、Kimi-k3.1-pro）mean/std。
- 数据：A 250 行（50 claims×5，开发/OOF）；B 250 行（50×5，外部）；fresh 92 行（P1 的 50 claims：42 changed×2 + 8 unchanged，外部）。
- 协议：`p2_stack` = multinomial logistic regression（standardized），A claim-level 5-fold GroupKFold OOF，全量 A 拟合后一次性评 B/fresh；CE/Bailian binary 阈值在 A 上按 strict F1 校准（CE 0.32、Bailian 0.05）。592 行×3 百炼模型全部有效。
- **B 外部**：p2_stack exact acc 0.792、macro-F1 0.808、QWK 0.796、strict κ 0.6565、strict acc 0.832、lenient κ 0.8498、partial recall 0.8636、ECE 0.079；Qwen binary 0.576 / 0.6014 / 0.3930 / partial 0；3C 0.600 / 0.3040 / 0.6708 / 0.6023；百炼 binary exact 0.616、strict κ 0.784、strict acc 0.892、lenient κ 0.384；CE binary exact 0.464、strict κ 0.0624。
- **fresh 外部**：p2_stack exact 0.837、macro-F1 0.5171、QWK 0.5848、strict κ 0.5842、strict acc 0.8478、lenient κ 无定义（全预测 lenient 正类）、partial recall 0.7778、ECE 0.0944；Qwen 0.7935 / strict 0.7935；3C 0.587 / strict κ 0.1159；百炼 binary exact 0.7717、strict κ 0.5958、strict acc 0.8804。
- **配对 bootstrap vs Qwen**：B p2_stack Δexact +0.216 [+0.076,+0.352]、Δstrict +0.032 [−0.044,+0.128]；fresh Δexact +0.0435 [−0.0667,+0.1596]、Δstrict +0.0543 [−0.0625,+0.1705]。
- **risk–coverage（p2_stack）**：B 50% 覆盖（125 行）exact 0.840 / strict 0.864 / lenient 0.976 / escalate 0.50，80% 覆盖 0.820 / 0.845 / 0.970，100% 0.792 / 0.832 / 0.956；fresh 50% 覆盖（46 行）exact 0.978 / strict 0.978 / lenient 1.000，80% 覆盖 0.865 / 0.878 / 0.987，100% 0.837 / 0.848 / 0.989。
- 百炼面板 strict_acc/κ：A DeepSeek 0.756/.480、qwen3.8-flash 0.788/.557、Kimi 0.848/.669；B 0.872/.742、0.880/.759、0.852/.697；fresh 0.848/.553、0.870/.568、0.859/.645。
- 来源：`results/gpu_upgrade/selective_audit/p2_selective_audit_eval.json`、`p2_feature_stats.json`、`p2_bailian_summary.json`；脚本 `scripts/133–135`；文档 `research/gpu_upgrade/docs/SELECTIVE_AUDIT.md`。
- **禁止表述**：不要说 p2_stack 全面超过百炼或 Qwen strict——B/fresh strict 低于百炼 binary（B 0.892 / κ 0.784；fresh 0.880 / κ 0.596），fresh 增益不显著；fresh 类别极不均衡（yes 73/partial 18/no 1）；B 已被项目多次分析；百炼非人审金标；不宣称 SOTA。

## 4n. Fresh2 预注册确认语料（2026-12-16；语料与自动评分，确认结果见 4o）

- 来源：online_shopping_10_cats val+test（18,805）排除原报告样本 882、synth 4,468、claim 池 188 → 16,743 候选；seed=20261217；9 品类 × 8 packs × 24 条 = **72 packs / 1,728 评论**（含新品类洗发水；热水器候选 <24 跳过）。
- full 流水线（05_run_absa）：2,729 accepted / 106 rejected，517.9s；72/72 报告解析成功 → **685 cited claims**（9.51/报告；过滤 8 个无效引用 id）。
- 确认集：seed=20261218，按品类 round-robin 抽 **100 claims**（书籍 12，其余 8 类各 11）；P3/P4 valid 100/100；500 版本行；盲审包 700 判断（支持 500 + preserved 200）。
- Fresh2 Qwen binary（`141`，500 行）：319 supported（0 unparseable）；original 82/100、P1 42/100、P2 41/100、P3 75/100、P4 79/100。
- 百炼 3 模型面板（`142`，500 行×3 全部有效）：支持率 DeepSeek-v4.1-flash 0.630、qwen3.8-flash 0.660、Kimi-k3.1-pro 0.574（含扰动行；自动 judge，非人审）。
- **闭源端到端基线**（`144` + `147`，同 72 packs×24 原始评论 → 同 JSON schema；72/72 解析成功）：DeepSeek-v4.1-flash 700 claims / Qwen attribution 支持率 **95.14%**（Wilson 93.29–96.50%；132,649 tokens）；qwen3.8-flash 523 claims / **93.69%**（91.27–95.47%；146,164 tokens）；Kimi-k3.1-pro 687 claims / **95.20%**（93.33–96.56%；128,604 tokens）；本地 full 流水线同报告集 685 claims / **76.50%**（73.18–79.52%）。基线 claim 均长 44.0–56.6 字、限定词占比 29.8–43.2%；流水线 24.0 字 / 75.6%。per-pack 均值 0.934–0.952 vs 0.767。**注意：自动代理、非人审；输入/prompt 不同且 claim 不配对，不能直接说“闭源模型更好”。**
- 3C RoBERTa（A-only，seeds 42/43）+ 10 CE 特征（`141 --phase features`，CPU，未停 vLLM）：CE 1822.2s、3C 2117.4s；500 行全部有效（`ce_mean_avg` 0.6411、`three_p_yes_avg` 0.3556；31 行无有效引用 → CE=0）；详见 `results/fresh2/fresh2_feature_stats.json`。500 行特征与 500 个百炼三模型预测已对齐（3 模型 missing=0）。
- 预注册协议：`docs/PREREGISTRATION_FRESH2.md`；盲审包：`docs/AUDIT_PACKAGES_V2.md`；语料文档：`research/fresh2/docs/FRESH2_CORPUS.md`。
- **禁止表述**：不得把自动 Qwen/百炼支持率当人审金标；不得把基线 95% 与流水线 76.5% 直接当作“模型质量差距”（输入/prompt 不同、claim 不配对、非人审）。人审已收齐并运行 `143_analyze_fresh2.py`，结果见 4o/4p/4q。

## 4o. Fresh2 预注册确认结果（2026-12-16，人审 100 claims × 5 版本 = 500 行完成）

- 主分析（第一标注者，预注册口径）：label counts no 77 / partial 139 / yes 284；**H1 Δexact accuracy（p2_stack − Qwen binary 代理）= +0.0420（claim-clustered 95% CI [−0.0380, +0.1220]；10,000 bootstrap，seed=42）→ 未确认（CI 含 0）**；行级 exact McNemar 102 vs 81（p=0.139）。
- 各视图（exact acc / strict κ / strict acc / lenient κ / partial R / ECE）：Qwen binary 0.632 / 0.522 / 0.770 / 0.436 / 0.000 / 0.368；3C RoBERTa 0.494 / 0.201 / 0.590 / 0.358 / 0.367 / 0.144；CE10 binary 0.540 / 0.185 / 0.610 / 0.355 / 0.000 / 0.460；百炼 binary 0.676 / 0.548 / 0.786 / 0.570 / 0.000 / 0.324；p2_stack 0.674 / 0.498 / 0.748 / 0.659 / 0.612 / 0.057。
- 次要终点（Holm 3 个 McNemar）：stack vs Qwen strict Δ −0.022 [−0.086, +0.042]，p_raw 0.375 → p_holm 0.750；stack vs 百炼 binary strict Δ −0.038 [−0.096, +0.020]、Δstrict κ −0.050 [−0.153, +0.059]，p_raw 0.078 → p_holm 0.235；stack vs 百炼 exact Δ −0.002 [−0.076, +0.074]，p_holm 1.0。
- risk–coverage（p2_stack）：50% 覆盖（250 行）exact 0.836 / strict agr 0.844 / lenient agr 0.992；60% 0.803/0.820/0.983；80% 0.748/0.785/0.963；100% 0.674/0.748/0.916。（Qwen binary 为 one-hot、置信度全 1，无法排序；“stack vs Qwen 同覆盖率”对比仅按行序形式参考，不作有效结论。）
- 按版本 human support（yes/partial/no）：original 78/19/3；P1_remove 39/25/36；P2_replace 18/50/32；P3_paraphrase 80/17/3；P4_weaken 69/28/3；P3/P4 preserved rate 197/200=0.985。
- **第二标注者敏感性**（500 行）：label counts no 75 / partial 81 / yes 344；H1 Δexact = −0.0420 [−0.1300, +0.0420]，仍未确认；stack vs 百炼 strict Δ −0.142 [−0.202, −0.082]（p_holm<0.001）、Δstrict κ −0.232 [−0.334, −0.125]、exact Δ −0.108 [−0.188, −0.028]（p_holm=6e-05）；stack vs Qwen strict Δ −0.074 [−0.146, −0.002]（p_holm=0.0013）——第二标注者口径下 stack 显著低于百炼 binary 与 Qwen strict。
- 来源：`results/fresh2/fresh2_eval.json`、`fresh2_eval_second.json`、`research/fresh2/docs/FRESH2_CONFIRMATION.md`、`FRESH2_CONFIRMATION_SECOND.md`；脚本 `scripts/143_analyze_fresh2.py`。
- **禁止表述**：不得说“Fresh2 确认了 p2_stack 优于 Qwen”；不得说“Fresh2 证明 Qwen 更好”（主分析 CI 含 0）；不得只报第二标注者的显著项或隐去其方向；不得把 50% risk–coverage 与 Qwen 的形式对比当作有效结论；不得把 Fresh2 说成跨域泛化。

## 4p. 第二标注者 IAA 与 P2 标签敏感性（2026-12-16）

- Fresh2 IAA（500 行 / 100 claims，第一 vs 第二标注者）：exact 0.820 [0.762, 0.876]；strict κ 0.6459 [0.5323, 0.7564]；lenient κ 0.9535 [0.8991, 0.9921]；QWK 0.8385 [0.7641, 0.8964]；preserved n=200、一致 0.995、κ 0.8547；分歧 90/500（多为 partial vs yes）。
- A/B 50 条 IAA（250 行 / 50 claims）：exact 0.860 [0.772, 0.936]；strict κ 0.8097 [0.6560, 0.9361]；lenient κ 0.8194 [0.6110, 0.9575]；QWK 0.8640 [0.7683, 0.9409]；A/B 两批 strict κ 均 0.8019；preserved n=100 一致 0.920、κ −0.0178（几乎全 yes，不稳定）。
- P2 B 子集（第二标注者覆盖 23 claims / 115 行）：两标签 exact 一致 0.8696、strict κ 0.8019、QWK 0.7624；原始标签下 p2_stack 0.791 vs Qwen 0.548，stack−Qwen Δexact +0.2435 [0.0609, 0.4261]；第二标签下 0.748 vs 0.617，Δ +0.1304 [−0.0261, 0.2957]（不显著）；两种标签下 Bailian binary strict（0.896 / 0.887）均高于 stack（0.809 / 0.800）。
- 来源：`results/fresh2/iaa/agreement_report.json`、`results/second_annotator/ab50_iaa/agreement_report.json`、`results/second_annotator/ab50_p2_reeval.json`、`research/second_annotator/docs/SECOND_ANNOTATOR_AND_CENSUS.md`；脚本 `137`、`146`。
- **禁止表述**：不得称“人审标签无噪声”——strict κ 0.65–0.81、lenient κ 0.95 说明 strict/lenient 可用但 partial 边界噪声大；不得把第二标注者的 P2 结果隐藏或当作主要审计结论。

## 4q. 169 条全量 census（原标注者补齐剩余 69 条，2026-12-16）

| 版本 | n | yes | partial | no | strict | lenient |
|---|---:|---:|---:|---:|---:|---:|
| original | 169 | 101 | 58 | 10 | 0.5976 | 0.9408 |
| P1_remove | 169 | 50 | 66 | 53 | 0.2959 | 0.6864 |
| P2_replace | 169 | 42 | 79 | 48 | 0.2485 | 0.7160 |
| P3_paraphrase | 169 | 102 | 57 | 10 | 0.6036 | 0.9408 |
| P4_weaken | 168 | 92 | 67 | 9 | 0.5476 | 0.9464 |

- 剩余 69 条单独：original strict 0.6957 / lenient 0.9855；P1 0.3913/0.7826；P2 0.2174/0.7826；P3 0.7101/0.9855；P4 0.6618/0.9853。
- 观察：original strict 59.8%、lenient 94.1%；去掉引用（P1）或替换引用（P2）使 strict 降到 25–30%、lenient 降到 69–72%；P3/P4 接近 original（P4 略低）。剩余 69 条本身比合并 A/B 更正面（original strict 69.6% vs 53.0%），同一标注者的 batch drift 仍存在；全量按 census 描述，不与 A/B 当作无偏总体估计混用。P4 只有 168 条有效。
- 来源：`results/second_annotator/census_summary.json`；脚本 `137 --mode census`。
- **禁止表述**：不得把全量 169 条 census 说成“随机无偏金标”（仍单人、分批、A/B 分层）；不得省略 P4 只有 168 条有效。

## 4r. 169 条全量 census 上的 Judge 评估与 CRA 敏感性（2026-12-17）

- 使用既有 `research/cra_pilot/results/judge_scores.jsonl`（无新推理）+ 169 条全量 census 标签（844 行；P4 少 1 条），同一标注者分批。
- Judge vs 全量 census 人审（strict=yes；lenient=yes+partial；claim-clustered bootstrap 1,000 次）：
  - Qwen：strict acc 0.744 / κ **0.4973** [0.4127, 0.5799]；lenient acc 0.748 / κ 0.4044 [0.3119, 0.4899]；
  - BERT：strict acc 0.572 / κ 0.170；lenient acc 0.756 / κ 0.344；
  - RoBERTa：strict acc 0.569 / κ 0.167；lenient acc 0.793 / κ 0.408。
- CRA 敏感性（全量 census；evidence break = 原支持 claim 在 P1/P2 后不支持；wording break = P3 同义改写后 break；wording fix = 原不支持在 P4 后支持）：
  - 人审 strict：evidence break **0.594**（n=202），wording break **0.010**（n=101），wording fix **0.029**（n=68）；
  - 人审 lenient：evidence break 0.258（n=318），wording break 0.000（n=159），wording fix 0.100（n=10）；
  - Qwen：evidence break 0.419（n=246），wording break 0.065（n=123），wording fix 0.217（n=46）；
  - BERT：0.316 / 0.023 / 0.056；RoBERTa：0.324 / 0.014 / 0.067。
- 结论：全量 census 进一步支持“支持性判断主要取决于证据是否存在，而非同义措辞”；Qwen 对改写更敏感（wording break 6.5% vs 人审 1.0%），且对 P4 弱化给出约 21.7% 的“修复”，远高于人审 strict 的 2.9%——说明 judge 会高估弱化修复，与既有 A/B 结论一致。
- 来源：`results/second_annotator/full_census_judge_eval.json`、`research/second_annotator/docs/FULL_CENSUS_JUDGE_EVAL.md`；脚本 `scripts/150_full_census_judge_eval.py`。
- **禁止表述**：不得把全量 census 结果说成“随机无偏金标”；不得说“judge 只看措辞/证据”——人审证据敏感性远高于措辞；不得省略 batch drift（A/B vs 剩余 69 条）与 Qwen 对 P4 修复的高估。

## 4s. A/B 100 条第二标注者 IAA 补齐（2026-12-17；`second_ab_50` + `second_ab_rest50`）

- `second_ab_rest50`（剩余 50 条 A/B：A 23 + B 27；250 行；支持 250 判断 + preserved 100 判断）已由第二标注者完成并回收（yes 116 / partial 73 / no 61；preserved 100 yes / 0 no）。
- rest50 单独 IAA：exact 0.840 [0.760,0.912]、strict κ 0.7797 [0.6501,0.8954]、lenient κ 0.8598 [0.7076,0.9706]、QWK 0.8739 [0.8007,0.9327]；分歧 40/250。
- **合并 A/B 100 条（500 行）**：exact 一致 **0.850** [0.788,0.902]；**strict κ 0.7963** [0.6968,0.8880]；**lenient κ 0.8465** [0.7269,0.9418]；3-class QWK **0.8714** [0.8115,0.9184]；分歧 75/500；second 标签分布 yes 252 / partial 151 / no 97 vs 原标签 yes 203 / partial 200 / no 97。
- 分批次：A（250 行）exact 0.824 / strict κ 0.7479 / lenient κ 0.8227 / QWK 0.8377；B（250 行）exact 0.876 / strict κ 0.8410 / lenient κ 0.8676 / QWK 0.9008。
- 分版本（exact / strict κ / lenient κ）：original 0.87/0.817/0.756；P1 0.90/0.845/0.914；P2 0.85/0.773/0.886；P3 0.87/0.817/0.756；P4 0.76/0.665/0.594。
- preserved（n=200）：一致 0.935，κ −0.0093（原 yes 188/no 12 vs 第二 yes 187/no 13；几乎全 yes，κ 不稳定）。
- 结论：A/B 全部 100 条现已有独立第二标注者；strict κ 0.796、lenient κ 0.847、QWK 0.871，说明此前 A/B 的 strict/lenient 结论标注信度较高；partial 边界仍是主要分歧来源（P4 strict κ 0.665 最低）。
- 来源：`results/second_annotator/ab_rest50_iaa/agreement_report.json`、`results/second_annotator/ab100_iaa_combined.json`；脚本 `137`、`151_combine_second_ab_iaa.py`。
- **禁止表述**：不得把第二标注者标签当一个全量新金标替换原分析（主分析仍为预注册的第一标注者口径；第二标注者为 IAA/敏感性）；不得省略 A/B 两批差异（A strict κ 0.748 vs B 0.841）；preserved κ 不稳定不可解读为“标注者语义判断一致”。

## 4t. 闭源端到端基线盲人审（2026-12-17；40 packs × 4 来源 = 160 claims）

- 预注册 `docs/PREREGISTRATION_BASELINE_AUDIT.md`；包 `baseline_primary` / `baseline_second`；第一标注者 160/160 已标注（yes 149 / partial 8 / no 3），第二标注者 160/160（yes 146 / partial 11 / no 3）。
- **第一标注者（主分析）各来源 human support**：
  - local_pipeline：30 yes / 7 partial / 3 no → strict **0.750** [0.598,0.858]，lenient 0.925 [0.801,0.974]；
  - DeepSeek-v4.1-flash-1214：39/1/0 → strict **0.975** [0.871,0.996]，lenient 1.000；
  - qwen3.8-flash：40/0/0 → strict **1.000** [0.912,1.000]，lenient 1.000；
  - Kimi-k3.1-pro：40/0/0 → strict **1.000** [0.912,1.000]，lenient 1.000。
- **配对比较（同一 pack 内；pack-clustered bootstrap 10,000 次，seed=42）**：本地 − 基线平均 strict Δ = **−0.2417** [−0.3833,−0.1083]（显著）；vs DeepSeek Δ −0.225 [−0.375,−0.075]，McNemar p=0.0117；vs qwen3.8-flash Δ −0.250 [−0.400,−0.125]，p=0.00195；vs Kimi Δ −0.250 [−0.400,−0.125]，p=0.00195。lenient Δ = −0.075 [−0.175,0.000]（CI 含 0，n=3 discordant，p=0.25），不显著。
- **第二标注者敏感性**：local_pipeline strict 31/6/3 = 0.775 [0.625,0.877]；DeepSeek 40/0/0=1.000；qwen3.8-flash 37/3/0=0.925；Kimi 38/2/0=0.950；本地−基线平均 strict Δ = **−0.1833** [−0.325,−0.050]（显著）；vs DeepSeek p=0.0039；vs qwen3.8-flash Δ −0.150 [−0.300,0.000]、p=0.109；vs Kimi Δ −0.175 [−0.325,−0.025]、p=0.065；lenient 同为主分析 −0.075 [−0.175,0.000]。
- **两标注者 IAA（160 claims）**：exact 0.9563 [0.925,0.988]；strict κ 0.6966 [0.4698,0.8823]；lenient κ 1.0（两人都不判 no 的正好同 3 条）；QWK 0.8251 [0.5814,0.9432]；分歧 7/160；local_pipeline 子集 exact 0.975 / strict κ 0.931。
- **自动 Qwen 在这 160 条上的表现**：local_pipeline auto 0.900 vs human strict 0.750（高估 +0.150）；DeepSeek 0.950 vs 0.975（低估 −0.025）；qwen3.8-flash 0.950 vs 1.000（−0.050）；Kimi 0.950 vs 1.000（−0.050）；auto-vs-human strict 一致率/κ：pipeline 0.85/0.50，基线 0.925–0.95/≈0（接近天花板，κ 不稳定）。即自动 Qwen 在高分端低估了基线优势、对流水线偏宽松；该 40-pack 抽样上的自动差距仅 5pp，而 human strict 差距约 24pp。注意不能与全量 Fresh2 自动对比（685 vs 1910 claims；76.5% vs 93.7–95.2%）直接合并比较，样本不同。
- 结论：**人审确认了闭源端到端基线在“被引用评论是否直接支持 claim”上的 strict 优势是真实存在的，不是仅自动 judge 的假象**（本地 75.0% vs 基线 97.5–100%，Δ −24.2pp，CI 显著；第二标注者 Δ −18.3pp 同样显著）。但仍只是 40 packs/来源、单一标注者主分析、单一数据集，基线输入为原始评论（流水线输入为聚合统计+证据池）、prompt 不同，且只评引用支持，不评覆盖/可行动性；不能据此说“闭源模型全面更好”或“流水线无用”。
- 来源：`results/fresh2/e2e_baseline/baseline_audit_results.json`、`baseline_audit_results_second.json`、`baseline_iaa.json`、`research/fresh2/docs/BASELINE_AUDIT*.md`；脚本 `148`、`149`、`152`；标签入库 `research/fresh2/data/human_audit_baseline_{primary,second}.csv`。
- **禁止表述**：不得把这一比较说成“闭源模型全面优于流水线”（仅 citation support、样本小、输入不同）；不得把自动 Qwen 在 160 条上的 5pp 差距与全量 18pp 差距混为一谈（样本不同）；不得因为基线在 40 条上几乎全 yes 就省略受限 κ≈0 的说明；不得把第二标注者结果隐去或替代主分析。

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

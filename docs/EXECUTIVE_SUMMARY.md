# 执行摘要（一页版）

> 用途：报告/答辩的开头主线页；完整数字以 `docs/NUMBERS.md` 为准，完整工作见 `docs/PROJECT_WORKLOG.md`。

## 我们做了什么

VoiceInsight（TrustVoC）是一个分类体系参数化的**抽取 → 验证 → 修复**多智能体流水线，并在聚合报告层强制每条 claim 引用 review_id、做 claim 级 groundedness / attribution 核验与修复。系统覆盖公开基准 ASAP（4,940 条、18 类、28,362 标签）与电商评论（online_shopping_10_cats，62,774 条；9 品类 882 条 → 36 份报告 → 317 claims，其中 169 条有引用）。

## 三条核心结论（按证据强度排序）

1. **修复收益是 judge-dependent 的，主要来自“改写”而不是“换引用”。**  
   原修复把 169 条 cited claim 的支持率提高 11 修复/1 退化（p=0.0063），但因果分解显示增益来自带反馈的改写；只换引用在原 Qwen judge 下不提升（10/10，p=1.0），而跨模型 CE judge 的结论相反（43.8% vs 91.7%）。100 条 claim / 500 判断的人审（A+B）显示 Qwen 与 strict 人审 κ=0.519、RoBERTa 与 lenient κ=0.399：分歧一部分是 strict vs partial 的目标错配，而不是单纯的模型噪声（10 个 CE 集成 strict κ 0.268 < Qwen 0.423）。P4 弱化没有把人审 strict-no 修成 yes（0/9）。

2. **多数“更硬核”的升级如实报告为 mixed / negative，而非 SOTA。**  
   - Rerank-Repair 在 B 上 human strict +8.0pp（4 修复/0 退化，p=0.125），但在未参与 A/B 的 50 条 fresh 复验中仅 +2.0pp（3/2，p=1.0），合并 B+fresh n=100 为 +5.0pp（7/2，p=0.18）；只有 `ce_add` 在两批一致正向。  
   - 3C-Qwen3-LoRA：A OOF QWK 0.546，但 B QWK 0.524、strict 显著低于 Qwen（mixed/negative）。  
   - ORPO v2：严格单 JSON 50/50、preserved 97.0%，但新盲审 human strict 56.0%→46.0%（−10.0pp；1/6，p=0.125），4 个百炼 judge 无显著提升；负结果。  
   - 评论注入（281 行）：Qwen base clean 84.0%→direct 12.5%，hardened 仍 54.4%；10 CE mean 74.4%→74.1%，对抗微调 flip=0%——LLM judge 不应与不可信评论原文混在同一上下文。

3. **可落地的工程形态是“选择性人审/校准层”，不是替换 judge。**  
   P2 多视图（Qwen + 3C + 10 CE + 百炼 3 模型）在 A 250 行上校准：B 上 p2_stack exact 0.792 vs Qwen 0.576（Δ +0.216，95% CI [+0.076,+0.352]），strict κ 0.656、lenient κ 0.850；但 fresh 92 行 exact 0.837 vs 0.793 不显著（Δ +0.044，CI [−0.067,+0.160]），且百炼 binary 单视图 strict 更强（B 0.892/κ 0.784）。风险–覆盖 50% 覆盖 exact：B 0.840、fresh 0.978。最稳妥用法是“低置信转人审”的路由与置信排序。

## 我们不声称什么

- 不声称 SOTA、不声称“已解决 partial”、不声称“修复方法已被人审验证”（单人、小样本、同批 claim）。
- 不声称 Rerank-Repair 的 B +8pp 已被独立复现；不声称 ORPO 或 LoRA judge 有效。
- 不把百炼远程 judge 当作人审金标；不把 B 上的结果当作独立外部泛化（B 已被多次分析）。

## 短板修复结果（2026-12-16 完成）

- **Fresh2 预注册确认（全新语料，100 claims × 5 版本 = 500 行）**：主终点未确认——`p2_stack` vs Qwen binary 的 exact accuracy Δ = **+0.042，95% CI [−0.038, +0.122]**（claim-clustered 10,000 bootstrap，seed=42）；行级 McNemar 102 vs 81（p=0.139）。各视图 exact：Qwen 0.632、3C 0.494、CE10 0.540、百炼 binary 0.676、p2_stack 0.674；百炼 binary strict acc 0.786 / κ 0.548 略高于 p2_stack 0.748 / 0.498。独立第二标注者标签下 H1 为 −0.042 [−0.130, +0.042]（也未确认），且 p2_stack 在 strict/exact 上显著低于百炼 binary 与 Qwen strict。**结论：Fresh2 没有确认 p2_stack 的 exact 优势；可说的仍只是三分类/partial 与置信度排序的校准价值。**
- **第二标注者 IAA**：Fresh2 500 行 exact 0.820、strict κ 0.646 [0.532, 0.756]、lenient κ 0.954、QWK 0.839；A/B 全部 100 条（500 行，`second_ab_50` + `second_ab_rest50` 合并）exact 0.850、strict κ 0.796 [0.697, 0.888]、lenient κ 0.847 [0.727, 0.942]、QWK 0.871（A/B 两批 strict κ 0.748 / 0.841）。strict/lenient 信度较高，但 partial 边界有噪声（Fresh2 分歧 90/500 多为 partial vs yes；P4 strict κ 最低 0.665）。
- **169 条全量 census**（原标注者补齐 69 条）：original strict 59.8% / lenient 94.1%；P1_remove 29.6% / 68.6%；P2_replace 24.9% / 71.6%；P3 60.4% / 94.1%；P4 54.8% / 94.6%（n=168）。剩余 69 条 original strict 69.6%，高于合并 A/B 的 53.0%——单人分批的 batch drift 仍在，按 census 描述不当作无偏金标。
- **P2 标签敏感性**：B 子集 23 claims/115 行，第二标签下 stack−Qwen Δexact 从 +0.2435 [0.0609, 0.4261] 降为 +0.1304 [−0.0261, 0.2957]（不显著）；两标签下百炼 binary strict 均高于 stack（0.896/0.887 vs 0.809/0.800）。
- **闭源端到端基线（自动 judge + 盲人审，2026-12-17）**：全量自动 Qwen 对比为 DeepSeek 95.14% / qwen3.8-flash 93.69% / Kimi 95.20% vs 本地流水线 76.50%；随后按预注册在 40 packs × 4 来源 = 160 claims 上盲人审：人审 strict 支持率本地 **75.0%** vs DeepSeek **97.5%** / qwen3.8-flash **100%** / Kimi **100%**，本地 − 基线平均 **−24.2pp（95% CI [−38.3, −10.8]）**，McNemar vs 各基线 p=0.012/0.002/0.002；lenient 92.5% vs 100%（Δ −7.5pp，CI 跨 0 不显著）；第二标注者下本地 77.5% vs 100/92.5/95%，Δ −18.3pp [−32.5,−5.0] 仍显著；两标注者 exact 一致 0.956、strict κ 0.697。自动 Qwen 在这 160 条上（90% vs 95%）低估了差距（对流水线高估 15pp、对基线低估 2.5–5pp）。**结论：基线的 citation-support 优势是人审确认的真实差距，不是自动 judge 假象**；但仅限引用支持、40 packs/来源、输入/prompt 不同，不能推“闭源模型全面更好”。
- **全量 census judge 评估（2026-12-17）**：Qwen 在全量 169 条 census 上 strict κ 0.497 / lenient κ 0.404，BERT 0.170/0.344，RoBERTa 0.167/0.408；CRA 全量人审 strict 证据 break 59.4% vs 措辞 break 1.0%、P4 修复 2.9%，而 Qwen 的 P4 ‘修复’ 21.7%——全量数据进一步支持“证据主导、judge 高估改写/弱化修复”。
- **呈现与复现**：报告新增第 0 节执行摘要并更新至 Fresh2 结果（39 页）；`scripts/145_verify_headline_numbers.py` 134 项断言通过；`pytest -q tests` 10 项通过 + CI smoke；盲审包、标签 CSV、分析输出与预注册全部入库（原始评论/HTML 仍 server-only）。

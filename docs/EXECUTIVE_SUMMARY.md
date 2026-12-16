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

## 正在收尾的短板修复（预注册，2026-12-16）

- **第二标注者 / 全量 census**：已生成盲审包（`docs/AUDIT_PACKAGES_V2.md`），包括 A/B 第二标注者（50 条最小包与 100 条完整包）与剩余 69 条 census 包；IAA 与敏感性分析脚本 `scripts/137/146` 已就绪。
- **Fresh2 全新确认语料**：在从未用于任何报告/claim/合成的评论上重建 9 品类 × 8 packs = 72 份报告 / 1,728 条评论 / 685 条 cited claims（含新品类洗发水），按预注册抽 100 条 × 5 版本 = 500 行；`docs/PREREGISTRATION_FRESH2.md` 固定 H1 主终点（p2_stack vs Qwen exact accuracy，claim-clustered 10,000 bootstrap）与次要终点；人审标签收齐后由 `scripts/143_analyze_fresh2.py` 一次性分析。
- **外部基线与公开复算**：百炼端到端报告基线脚本 `scripts/144`；`scripts/145_verify_headline_numbers.py` 用已提交结果 JSON 复算 80 项 headline 数字（不依赖原始评论），并有 `pytest` + GitHub Actions smoke CI。

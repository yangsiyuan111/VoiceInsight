# VoiceInsight：基于多智能体验证与证据归因的可信客户之声分析

> 《自然语言处理》课程期末工程项目报告（初稿）
> 团队：David Zhu、组员 A、组员 B

## 摘要

大语言模型能够从海量用户评论中快速生成"客户之声"洞察，但生成结果常常缺乏可核验的依据：抽取的方面可能并不在原文中，证据可能不足以支撑所声称的极性，聚合报告中的结论也可能无法追溯到具体评论。本文将问题从"能否分析评论"推进到"分析结果是否可信、是否可追溯"，提出一个分类体系参数化的**抽取—验证—修复**多智能体流水线，并在聚合报告层面引入 **claim 级证据归因核验与修复**。

方法上，抽取智能体输出（方面，极性，证据子串）三元组；验证智能体先用程序检查证据是否为原文连续子串，再用 LLM 判断证据是否支持该方面与极性；修复智能体依据反馈做最多两轮修订。报告阶段要求每条结论引用 1–3 个 review_id，并对 claim 做 groundedness 与 attribution 两级核验，对未通过者进行修订或删除。

数据上，我们在公开人工标注基准 **ASAP**（4,940 条中文餐厅评论、18 个方面类别、28,362 条方面-极性标签）上做定量评测，并在清洗后的电商评论数据集 online_shopping_10_cats（62,774 条）上做系统演示与文档级情感实验。实验表明：（1）在文档级情感任务上，BERT-base 微调 macro-F1 为 0.9420，优于 TF-IDF 基线的 0.9336；本地 Qwen3-8B 零样本为 0.8847，few-shot 未带来提升；（2）ASAP 方面级结果见第 7 节；（3）在报告层面，即使强制引用，仍有约 25%–30% 的引用不能直接支撑结论；claim 级核验+修复把未验证报告的引用支持率从 70.2% 提升到 78.6%（7 条修复、0 条退化，p=0.016），验证报告从 75.3% 提升到 78.8%（4 条修复、1 条退化，p=0.375）；合并 169 条有引用 claim 的配对检验 p=0.0063，groundedness 不降反升。但我们进一步用合成报告训练 BERT/RoBERTa 跨模型归因验证器、把修复拆成“只换引用/只改 claim/丢弃”后发现：这一收益主要来自**带反馈的 claim 改写**（46 条不支持 claim 修复 8 条，p=0.0078），而不是换引用；只换引用在原 LLM judge 下不提升（10/10，p=1.0），且跨模型 judge 与原 judge 的一致性仅 κ≈0.10。进一步做 100 条 claim、500 个判断的人工三态审计（A 50 + B 50）后发现：合并口径下 Qwen 与 strict 人审更一致（κ=0.519），CE 与 lenient 人审更一致（RoBERTa κ=0.399），说明 κ≈0.10 部分是 strict vs partial 的目标错配；P4 弱化没有把人审 strict-no 修成 yes（0/9，lenient 1/9）。我们据此提出**双 judge 协议**与“**增补而非替换**”的忠实修复建议，并把“改写修复”限定为 judge-dependent。为排除“judge 分歧只是随机种子或模型容量”的解释，我们进一步训练了 10 个 cross-encoder：BERT/RoBERTa 各 3 个种子、RoBERTa-large 2 个种子、硬负样本 2 个，并做 3 种集成。种子间 strict κ 极差为 BERT 0.250–0.332、RoBERTa 0.247–0.288；full ensemble 的 strict κ 为 0.268，Qwen 为 0.423。种子噪声不可忽略，但即使集成也未达到 Qwen 的 strict κ；规模/集成的影响见表 9，strict/partial 的目标错配仍是重要来源。进一步用 A 的 250 条人审训练 3-class partial-aware judge（claim-level 5-fold OOF），QWK 从 binary 最好的 0.450 提升到 0.501，partial recall 46.4%；strict κ 0.395 接近 Qwen 0.423，lenient κ 0.404 高于 Qwen 0.290。但在外部 B 测试中 3C 的 QWK 为 0.534（Qwen B 0.607）、partial recall 60.2%、strict κ 0.304、lenient κ 0.671；3C 更适合作为 partial/lenient 校准层，而不是替代 Qwen strict。进一步用 A 的真实硬负样本训练二分类 CE（C），B 外部测试 strict κ 仅 0.127–0.152、lenient 最好 0.508，未超过 3C/Qwen；真实硬负样本不是免费提升。进一步用 100 条人审做 checklist + 自一致性 + 多视图校准（7.10）：预注册的 Qwen+3C+checklist 融合在 B 外部 QWK 0.641、partial recall 58.0%、strict κ 0.480，QWK 与 Qwen 0.607 差异不显著、strict 显著低于 Qwen 0.601；简单 Qwen+3C 融合在 B 外部达到 QWK 0.728、lenient κ 0.792、partial recall 77.3%，但 A OOF 仅 QWK 0.468，说明该融合对 batch 敏感、不能宣称稳定 SOTA；checklist 单独在 B 上 QWK 0.519、partial recall 14.8%，N=5 自一致性只带来约 +0.5–1.4pp。进一步做 Rerank-Repair（生成—重排—盲人审，7.11）：在 B 的 50 条人审 claim 上盲审 85 个改动候选，预注册主选择器把 human strict 从 56.0% 提到 64.0%（+8.0pp；4 修复/0 退化，McNemar p=0.125；bootstrap CI [+2.0,+16.0]pp），strict yes & preserved 56.0%→60.0%（3/1）；但在未参与 A/B 人审的 50 条剩余 claim 上做新鲜复验时，strict 仅从 78.0% 到 80.0%（+2.0pp；3 修复/2 退化，p=1.0；CI [−6.0,+12.0]pp），strict&preserved 78.0%→78.0%（3/3）；合并 B+fresh（n=100）为 67.0%→72.0%（+5.0pp；7/2，p=0.18），strict&preserved 67%→69%（6/4）。因此 B 的 +8pp 未被独立复现；Rerank-Repair 是小样本方向性信号，ce_add 是较一致的增益来源（fresh 16 条 68.8%→87.5%，3/0），尚未达到稳定修复或 SOTA。进一步把 GPU 用于三个深度实验（7.12）：（1）用 4-bit QLoRA 在 4,000 条合成对 + 250 条 A 人审上训练 CORAL 序数 partial-aware 8B judge（3C-Qwen3-LoRA，2 seeds，5-fold claim-level OOF，B 外部）：A OOF QWK 0.546（3C 0.501），B partial recall 67.0%（最高）、strict κ 0.341，但 B QWK 0.524 / lenient κ 0.562 未超过 3C，strict 显著低于 Qwen（Δ −0.260，95% CI [−0.486,−0.025]），是 mixed/negative result；（2）在 281 条有引用人审行上做 label-preserving 评论注入压力测试：Qwen base clean 84.0%，direct 攻击降到 12.5%（clean-correct flip 85.2%）；hardened prompt clean 89.0% 但 direct 仍为 54.4%；10 个 CE 均值 clean 74.4%→攻击均值 74.1%（flip 0.5%），对抗微调 BERT/RoBERTa 的 flip=0%，说明不应把不可信评论原文与 LLM judge 指令混在同一上下文；（3）用 QLoRA+ORPO 把 Rerank-Repair 的 248 个偏好对蒸馏成单次生成修复策略，并在 B 的 50 条上补做盲人审：v2 约束单 JSON 解码后严格单 JSON 50/50，改动 33 条，guard 违规 2 条；33 条改动候选盲审显示 human strict 从 56.0% 降到 46.0%（−10.0pp；1 修复/6 退化，McNemar p=0.125），strict yes & preserved 同为 46.0%，preserved 率 97.0%；4 个百炼远程 judge 面板（DeepSeek/qwen-plus/Kimi/Qwen3.8-flash）也均未显示显著支持率提升（qwen-plus +2pp、2/1；其余持平或略降），仅 10 CE 自动代理略正（+0.025，且与选择器同源），结论是单次 ORPO 策略当前不能替代 Rerank-Repair。进一步做 P2 多视图选择性审计（7.13）：组合本地 Qwen binary、3C RoBERTa、10 CE 与百炼 3 模型面板，在 A 的 250 行上校准 multinomial stacker，在 B 与 fresh（P1 的 50 claims/92 行）上验证；p2_stack 在 B 上 exact acc 0.792（vs Qwen 0.576，配对 bootstrap Δ +0.216，95% CI [+0.076,+0.352]）、strict κ 0.656、lenient κ 0.850、partial recall 0.864；fresh 上 exact 0.837、strict κ 0.584；风险–覆盖曲线上 B 50% 覆盖 exact 0.840 / strict 0.864（100% 覆盖 0.792 / 0.832），fresh 50% 覆盖 exact 0.978 / strict 0.978（100% 覆盖 0.837 / 0.848）。但百炼 binary 单视图 strict 更强（B strict acc 0.892 / κ 0.784；fresh 0.880 / 0.596），fresh 仅有 1 条 no/18 条 partial，且 B 已被多次分析；选择性审计更适合作为“低置信样本转人审”的工程建议，而不是替换 judge。我们进一步按预注册在全新评论 packs（Fresh2：72 份报告、685 条 cited claims，抽 100 条×5 版本）上做人审确认（第一与独立第二标注者）：主终点 H1（p2_stack 的 exact accuracy 高于 Qwen binary）**未确认**（Δ=+0.042，95% CI [−0.038,+0.122]；第二标注者 Δ=−0.042 [−0.130,+0.042]，且 stack strict/exact 显著低于百炼 binary）；第二标注者 IAA strict κ=0.646、lenient κ=0.954（A/B 50 条 strict κ=0.810）；169 条全量 census 的 original strict/lenient 为 59.8%/94.1%，P1/P2 为 29.6%/68.6% 与 24.9%/71.6%；同一自动 judge 下闭源端到端基线支持率 93.7–95.2%，高于本地流水线的 76.5%（非人审、输入不同、claim 不配对）。进一步对闭源端到端基线做预注册盲人审（40 packs × 4 来源 = 160 claims，双标注）：人审 strict 支持率本地流水线 75.0% vs DeepSeek 97.5% / qwen3.8-flash 100% / Kimi 100%，本地−基线平均 Δ=−24.2pp（95% CI [−38.3,−10.8]），第二标注者 Δ=−18.3pp [−32.5,−5.0]；lenient 为 92.5% vs 100%（Δ −7.5pp，不显著）；两标注者 exact 一致 0.956、strict κ=0.697；自动 Qwen judge 在该 160 条上为 90% vs 95%，低估了差距。

**关键词**：方面级情感分析；大语言模型；验证智能体；证据归因；客户之声

## 0 执行摘要

**三条核心结论（按证据强度排序）**

1. **修复收益是 judge-dependent 的，主要来自“改写”而非“换引用”。** 原修复把 169 条 cited claim 的支持率提高 11 修复/1 退化（p=0.0063），但因果分解显示增益来自带反馈的改写；只换引用在原 Qwen judge 下不提升（10/10，p=1.0），而跨模型 CE judge 的结论相反（43.8% vs 91.7%）。100 条 claim / 500 判断的人审（A+B）显示 Qwen 与 strict 人审 κ=0.519、RoBERTa 与 lenient κ=0.399，部分分歧是 strict vs partial 目标错配；P4 弱化未把人审 strict-no 修成 yes（0/9）。
2. **多数“更硬核”的升级如实报告为 mixed / negative。** Rerank-Repair 在 B 上 human strict +8.0pp（4/0，p=0.125），但在未参与 A/B 的 50 条 fresh 复验中仅 +2.0pp（3/2，p=1.0），合并 n=100 为 +5.0pp（7/2，p=0.18），仅 `ce_add` 在两批一致正向；3C-Qwen3-LoRA（A OOF QWK 0.546，B QWK 0.524，strict 显著低于 Qwen）与 ORPO v2（human strict 56.0%→46.0%，1/6，p=0.125；4 个百炼 judge 无显著提升）均为 negative/mixed；评论注入把 Qwen base 从 84.0% 打到 12.5%，而 10 CE mean 仅 74.4%→74.1%。
3. **可落地的形态是“选择性人审/校准层”，不是替换 judge。** P2 多视图（Qwen + 3C + 10 CE + 百炼 3 模型）在 B 上 exact 0.792 vs Qwen 0.576（Δ +0.216，95% CI [+0.076,+0.352]），但 fresh 92 行不显著（Δ +0.044，CI [−0.067,+0.160]），且百炼 binary strict 更强（B 0.892/κ 0.784）；风险–覆盖 50% 覆盖 exact B 0.840 / fresh 0.978，最稳妥用法是低置信转人审的路由与置信排序。

**我们不声称**：不声称 SOTA、不声称“解决 partial”、不声称修复方法已被人审全面验证；不把百炼远程 judge 当作人审金标；B 已被多次分析，fresh 仍是同一语料/同一标注者的小样本。

**Fresh2 预注册确认（2026-12-16 完成；主终点未确认）**：在从未用于任何报告/claim 池/合成集的评论上重建 Fresh2（9 品类 × 8 packs × 24 条 = 72 份报告 / 1,728 条评论 / 685 条 cited claims，含新品类洗发水），抽 100 条 × 5 版本 = 500 行，按预注册比较 `p2_stack` 与 Qwen binary 的 exact accuracy：主分析 Δ = +0.042（claim-clustered 95% CI [−0.038, +0.122]），**H1 未确认**；独立第二标注者标签下 Δ = −0.042 [−0.130, +0.042]（也未确认，且 strict/exact 显著低于百炼 binary 与 Qwen strict）。第二标注者 IAA：strict κ 0.646、lenient κ 0.954；A/B 50 条第二标注者 strict κ 0.810。169 条全量 census：original strict 59.8% / lenient 94.1%，P1 29.6%/68.6%，P2 24.9%/71.6%，P3 60.4%/94.1%，P4 54.8%/94.6%。因此本项目不主张“p2_stack 在全新语料上优于单 judge”；可保留的是三分类/partial 校准、置信度排序与低置信转人审的工程价值，以及百炼 binary 在 strict 上的稳定优势。详见 7.16。

## 1 引言

电商与本地生活平台每天产生海量用户评论。人工阅读难以规模化，因此"用大模型自动总结评论、生成洞察报告"成为常见方案。然而，直接让大模型阅读评论并生成结论存在三类风险：

1. **方面幻觉**：模型抽取的方面或观点在原文中并不存在；
2. **证据不支撑**：证据确实来自原文，但不足以支撑所声称的方面或极性；
3. **归因失败**：报告中的结论没有引用，或引用的评论原文并不支持该结论。

这些问题使得"看起来很专业"的洞察报告难以被商家信任。本文的研究问题是：**能否通过智能体式的验证与修复，让方面级抽取和聚合洞察变得可核验、可追溯？**

本文的主要工作：
- 提出分类体系参数化的抽取—验证—修复流水线，验证器同时做程序化证据子串检查和语义方面/极性判断，并支持批量核查以控制成本；
- 在聚合报告层引入 claim 级 groundedness 与 attribution 两级核验，并对失败 claim 做定向修复；
- 在 ASAP 公开人工标注基准上系统评测四种配置，并在电商评论上验证报告归因的改进；
- **用 18,446 条合成 (claim, review) 对训练 BERT/RoBERTa 跨模型归因验证器**（GPU 每个模型 87 秒），把 claim 修复因果分解为“重引用/改写/丢弃”，量化 judge 依赖（κ≈0.10）与 claim weakening；
- 如实报告负面/中性结果与局限（如 LLM 零样本弱于 TF-IDF、few-shot 无增益、跨域差异、原修复收益主要来自改写而非重引用等）。

## 2 相关工作

### 2.1 基于大模型的 ABSA/ACSA

ABSA 已从端到端监督建模走向四元组统一抽取。ACOS 将方面词、方面类别、观点词与极性纳入同一结构（ACOS, ACL-IJCNLP 2021）；One-ASQP 发布 en-Phone 与中文 ASQP 数据 zh-FoodBeverage（One-ASQP, Findings of ACL 2023）。中文 ACSA 的代表资源 ASAP 含 46,730 条大众点评评论、18 个方面类别及星级评分，但只有类别-极性标签（ASAP, NAACL 2021）。

大模型进入后，系统性评测发现 LLM 擅长粗粒度情感分类，却在 ABSA 等结构化任务上落后于领域微调的小模型（Sentiment Analysis in the Era of LLMs: A Reality Check, Findings of NAACL 2024）；ChatABSA 以约束提示和后处理推进复合 ABSA，但仍未追平有监督 SOTA（ChatABSA, Findings of EMNLP 2024）。为弥补差距，PASTEL 把三元组抽取拆成子任务，并用 LLM-as-a-Judge 剪枝候选（Findings of ACL 2025）；Syn-Chain 引入句法→观点→极性的推理链（COLING 2025）；DS2-ABSA 用标签精修纠正合成标签漂移（ACL 2025）。少样本场景下，示例的检索与排序比随机选取更有效（Findings of ACL 2024），这提示我们固定 k=6 的提示未做示例选择，可能是其无增益的原因之一。

### 2.2 验证与自我纠错智能体

Chain-of-Verification 将"起草—规划验证问题—独立回答—修订"分离，强调验证不应受草稿污染（Chain-of-Verification, Findings of ACL 2024）。CRITIC 表明，只有接入外部工具的自批评才稳定有效，无工具时收益有限甚至为负（CRITIC, ICLR 2024）；LLM 在无外部反馈时也难以修正推理错误（Large Language Models Cannot Self-Correct Reasoning Yet, ICLR 2024）。Self-Refine 是无监督迭代改进的代表（Self-Refine, NeurIPS 2023），但对小模型而言，纠错瓶颈在验证器而非生成器（Findings of ACL 2024）。这些结论支持将抽取、验证、修复解耦，并让验证器只读取原文与候选三元组。

### 2.3 归因与忠实性评测

FActScore 将长文本拆为原子事实，以被知识源支持的比例衡量事实精度（FActScore, EMNLP 2023）；VeriScore 进一步区分可验证 claim，并计算 claim 级精确率与召回率（VeriScore, Findings of EMNLP 2024）；SAFE 用"分解—改写—检索验证"的智能体流程和 F1@K 平衡精度与覆盖（SAFE, NeurIPS 2024）。带引用生成方面，ALCE 定义引用召回率与精确率（ALCE, EMNLP 2023），RARR 只修订无支撑片段以保持归因（RARR, ACL 2023），CiteEval 结合查询、全文与检索上下文做细粒度引用评判（ACL 2025）。RAGTruth 提供词级幻觉标注（RAGTruth, ACL 2024），AttributionBench 说明自动归因仍难（Findings of ACL 2024），MiniCheck 证明小模型可低成本核查原子事实（MiniCheck, EMNLP 2024）；LLM-as-a-Judge 的偏差也提示评测需与人判校准（Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena, NeurIPS 2023）。

### 2.4 中文 ACSA 资源

现有中文资源各有缺口：ASAP 无方面词、观点词与证据跨度；zh-FoodBeverage 有四元组但仅正/负极性、无独立证据标注；Car/Digital-ASQP 规模更大、覆盖汽车与数码域，但同样无证据字段。标注研究显示，LLM 预标注在类别-极性层面可接近专家，跨度级任务仍需人工裁决；单一 gold 跨度还会低估模型能力，评估应允许同义证据（NAACL 2025）。因此，AI 预标注适合做初稿，但证据与引用仍需核验。

**本文定位。** 本文不以刷新 ABSA 抽取 F1 为目标，而是在 ASAP 与电商评论上实现分类体系参数化的抽取-验证-修复流水线，并把验证从三元组层延伸到 claim 层：报告中的每条结论必须引用 review_ids，并以 claim 级支持率衡量无支撑结论。与 PASTEL 用 LLM 裁判做候选剪枝不同，我们进一步把拒绝拆成"证据非原文"与"证据存在但语义不支撑"两类，并量化 claim 级归因的改进。

## 3 问题定义

给定评论集合 R 和方面类别集合 A（由运行时 taxonomy 指定），对每条评论 r 抽取三元组集合 T(r) = {(a, p, e)}，其中 a ∈ A，p ∈ {pos, neg, neutral}，e 是 r 的连续子串（证据）。

验证函数 V(a, p, e, r) ∈ {0,1}：
V = 1 当且仅当 e 是 r 的连续子串，且 e 能支持 a 与 p。

报告阶段，给定品类 c 的统计与证据池，生成 claim 集合 C = {(claim_i, ids_i)}，其中 ids_i ⊆ R_c 为引用的评论 id。对每条 claim 定义：
- groundedness：claim_i 能否由该品类的统计与证据池直接支持；
- attribution：ids_i 中的评论原文是否直接支持 claim_i。

目标是最大化 groundedness 与 attribution，同时在可控调用成本下保持方面抽取的 P/R/F1。

## 4 数据

### 4.1 ASAP（定量评测）
- 来源：Meituan-Dianping ASAP（NAACL 2021），大众点评中文餐厅评论。
- 测试集：4,940 条评论，18 个方面类别，共 28,362 条方面-极性标签；极性分布 pos 17,523 / neutral 7,026 / neg 3,813。
- 预处理：保留原始文本；将标签映射为 pos/neutral/neg；-2（未提及）不作为正例。平均评论长度 317 字符，最大 999 字符。
- 使用仓库 LICENSE；报告中正式引用原论文。

### 4.2 online_shopping_10_cats（系统演示与情感实验）
- 原始 62,774 条，10 个品类；清洗（NFKC、去 HTML/URL、去重、长度过滤）后 62,774 条。
- 冻结划分：train 43,876 / val 9,402 / test 9,403，stratified by (品类, 标签)，seed=42。
- 2k LLM 评测子集按品类分层；文档级情感为二分类 pos/neg。

### 4.3 ChnSentiCorp（备用）
12,000 条，用于外部验证（可选）。

## 5 方法

### 5.1 抽取智能体
输入评论和 taxonomy；输出 JSON 三元组。Prompt 要求：
- aspect 必须来自 taxonomy 的英文键；
- 每个方面最多一次，混合情感记 neutral；
- evidence 必须是原文连续子串，≤30 字；
- 无方面时输出空列表；
- 关闭 Qwen3 thinking，temperature=0。

### 5.2 验证智能体
两级检查：
1. 程序化：归一化空白后判断 evidence 是否为原文子串；
2. 语义：一次调用批量核查一条评论的所有三元组，逐条返回 aspect_supported、polarity_supported、reason。

最终 passed = 子串通过 ∧ 方面支持 ∧ 极性支持。

### 5.3 修复智能体
对未通过的三元组，带上验证反馈重新抽取；保留已通过项，最多 2 轮；仍失败则丢弃。修复只做局部重写，不做无约束的自我修订。

### 5.4 聚合与带引用的报告
按品类汇总方面统计与代表性证据（每个方面/极性至多 2 条，取较短证据），生成 6–10 条 claims。要求每条 claim 引用 1–3 个 review_id，只能基于给定统计与证据，不得引入外部知识。

### 5.5 claim 级核验与修复
对每条 claim：
1. groundedness：用统计+证据池判断是否被直接支持；
2. attribution：用被引用评论原文判断是否直接支持；
3. 未通过者进入修复：改选引用、改写 claim 或删除（drop）。

### 5.6 成本控制
- 所有响应写入 SQLite 缓存，键为 (model, messages, params)；
- 验证按评论批量调用；
- 并发 8–12，适配 vLLM 的 max-num-seqs；
- 本地推理，无外部 API 费用。

## 6 实验设置

### 6.1 文档级情感
- 基线：TF-IDF 字符 1–3 gram + LR（C 在 val 上选 0.5/1/2）；BERT-base-chinese 微调（CPU，15k 训练样本，2 epoch）；Qwen3-8B zero-shot；few-shot k=6。
- 指标：Accuracy、Macro-F1、bootstrap 95% CI、混淆矩阵。
- 评测集：全 test（9,403）与 2k 子集（所有 LLM 方法同集）。

### 6.2 方面级（ASAP）
- 四组配置：
  - single_pass：仅抽取；
  - verify_only：抽取+验证，丢弃失败项；
  - evidence_only：仅程序化证据检查+修复；
  - full：完整验证+修复。
- 指标：方面 P/R/F1（以 (review, aspect) 对计）；匹配方面上的极性准确率；三元组宽松 F1（方面+极性）；证据子串合法率。
- 使用同一 4,940 条测试集；taxonomy 为 ASAP 18 类。

### 6.3 报告忠实性
- 数据：电商 9 品类共 882 条（手机、平板、水果、衣服、书籍、酒店、计算机、蒙牛、热水器；前 5 类各 100 条，后 4 类各 82–100 条）。
- 2×2：未验证/已验证 × 无引用/有引用，共 20 份报告。
- claim 级核验：groundedness、attribution；对 verified_cited 与 unverified_cited 报告再做 claim 修复，比较修复前后。
- 统计：McNemar 精确检验（配对 claim）。

### 6.4 计算环境
RTX 4090 24GB（共享 vLLM，Qwen3-8B，max-model-len 8192）；14 vCPU，54GB RAM；所有推理本地完成。

## 7 结果

### 7.1 文档级情感

| 方法 | 评测集 | Accuracy | Macro-F1 |
|---|---|---|---|
| TF-IDF 字符 n-gram + LR | test 9,403 | 0.9336 | **0.9336** |
| TF-IDF 同上 | 2k 子集 | 0.9325 | 0.9323 |
| Qwen3-8B zero-shot | 2k 子集 | 0.8850 | 0.8847 |
| Qwen3-8B few-shot (k=6) | 2k 子集 | 0.8830 | 0.8827 |
| BERT-base-chinese 微调（15k 训练样本，2 epoch，CPU） | test 9,403 | 0.9420 | **0.9420** |
| BERT 同上 | 2k 子集 | 0.9410 | 0.9408 |

讨论：BERT-base 微调取得最高 macro-F1（0.9420），符合"领域微调小模型在结构化情感任务上更强"的既有结论（NAACL 2024 Reality Check）。本地 8B 模型零样本（0.8847）甚至弱于 TF-IDF（0.9323），few-shot 也未提升；这说明 LLM 并非在所有情感任务上占优，后文转而研究其抽取结果的可验证性与归因，而不是追求更高的分类 F1。

### 7.2 ASAP 方面级
截至本稿完成时，单次抽取配置已完成（4,940 条，23,150 个三元组，耗时 1,685.7s）：

| 配置 | 方面 P | 方面 R | 方面 F1 | 极性准确率 | 三元组宽松 F1 | 证据合法率 |
|---|---|---|---|---|---|---|
| 单次抽取（无验证） | 0.7398 | 0.6036 | 0.6648 | 0.6903 | 0.4589 | 0.9897 |
| 抽取+验证（不修复） | 0.7480 | 0.5887 | 0.6589 | 0.6987 | 0.4604 | 1.0000 |
| 仅证据子串检查+修复 | 0.7403 | 0.5995 | 0.6625 | 0.6912 | 0.4579 | 1.0000 |
| 抽取+验证+修复（完整） | 0.7442 | 0.5973 | 0.6627 | 0.6960 | **0.4612** | 1.0000 |

**验证器行为分析（verify_only）**：验证器拒绝了 821/23,150 个三元组（3.5%）。
- 拒绝精确率 **81.6%**：被拒项中 82% 确实是 gold 错误；
- 错误召回率仅 **5.1%–6.6%**：绝大多数错误（方面缺失或极性错误）仍被放行；
- 误拒 151 条（占拒绝的 18.4%）；
- 接受项的三元组级精确率（方面+极性都对）为 52.3%。

结论：同源 Qwen3-8B 验证器是一个**高精确、低召回**的保守过滤器。
- 所有验证配置都把证据合法率提升到 **100%**；
- 语义验证提高了方面精确率（0.7398→0.7442~0.7480）与极性准确率（0.6903→0.6960~0.6987），但损失召回；
- **修复器恢复了 446/821 个被拒三元组（54%）**，使完整配置的宽松三元组 F1 达到四组最高的 0.4612；
- 但方面 F1 与单次抽取基本持平（0.6627 vs 0.6648），说明同源验证+修复无法显著提升整体 F1。

这与 CRITIC、"LLMs Cannot Self-Correct Reasoning Yet" 的结论一致：同模型自验证难以发现自身大部分错误。验证器的价值在于**精确率、可审计性和证据约束**，而不是 F1；真正显著的收益出现在 claim 级归因修复（7.3 节）。

**验证器强度的敏感性（固定 500 条子集）**：我们进一步比较了宽松（默认）与严格提示词：

| 验证器 | 拒绝率 | 拒绝精确率 | 错误召回率 | 方面 P | 方面 R | 方面 F1 | 宽松三元组 F1 |
|---|---|---|---|---|---|---|---|
| 无验证 | — | — | — | 0.7405 | 0.6214 | 0.6758 | 0.4662 |
| 宽松 | 3.5% | 0.816 | 5–7% | 0.7460 | 0.6043 | 0.6677 | 0.4684 |
| 严格 | 15.3% | 0.832 | 26.1% | 0.7826 | 0.5764 | 0.6639 | **0.4819** |

严格提示词把错误召回率从 5–7% 提高到 26.1%，精确率提升到 0.7826，代价是召回下降；宽松三元组 F1 达到三者最高。验证器强度是一个可调的精确率-召回率旋钮，应用可按可信度需求选择。

### 7.3 报告忠实性（电商 9 品类，882 条）

2×2 条件与 claim 级修复结果如下（括号内为 Wilson 95% CI）：

| 条件 | claims | groundedness | 引用支持率（修复前） | 引用支持率（修复后） |
|---|---|---|---|---|
| unverified_uncited | 78 | 79.5% [69.2, 87.0] | — | — |
| unverified_cited | 84 | 83.3% [73.9, 89.8] | 70.2% [59.8, 79.0] | **78.6%** [68.7, 86.0] |
| verified_uncited | 70 | 77.1% [66.0, 85.4] | — | — |
| verified_cited | 85 | 87.1% [78.3, 92.6] | 75.3% [65.2, 83.2] | **78.8%** [69.0, 86.2] |

关键发现：
1. **强制引用不等于引用正确**：即使要求每条 claim 引用 review_id，仍有约 25%–30% 的引用不能直接支撑结论（未验证 70.2%，验证 75.3%）。
2. **claim 级核验+修复提升归因，但对验证报告收益较小**：
   - 未验证报告：70.2% → 78.6%（修复 7 条、退化 0 条，McNemar p=0.0156）；
   - 验证报告：75.3% → 78.8%（修复 4 条、退化 1 条，p=0.375）。
   验证报告起点更高、可修复的错误更少；其唯一一次退化出现在"蒙牛"品类（改写后引用反而失配），说明 claim 修复并非单调可靠。
3. **合并 169 条有引用 claim**：修复 11 条、退化 1 条，McNemar p=0.0063；groundedness 未下降（未验证 83.3% → 86.9%，验证 87.1% 不变）。
4. 小样本使单条件区间较宽；合并检验与"方向一致 + 退化极少"应作为主要证据。修复的价值在**去噪**：对质量较差的报告管线收益更明显。

### 7.4 修复的因果分解：重引用 vs 改写

7.3 的修复 prompt 同时允许**改写 claim** 和**重选引用**，因此 +7–8pp 的提升可能来自 claim weakening（把结论改窄、改弱），也可能来自同源 LLM judge 的偏差。为了把这两个动作分开，我们用真实电商评论构造了 **450 个合成 VoC 报告**（4,468 条未参与真实报告的评论；按 review 划分 train/val/test），用与真实报告相同的 prompt 生成带引用的 claim，并按“方面关键词 + 极性方向”程序化标注每条证据是否支持该 claim，得到 **18,446 条 (claim, review) 对**。在此数据上训练 BERT 与 RoBERTa 两个 cross-encoder 归因验证器（每个 87 秒），在合成 held-out 上 test F1 分别为 0.9869 / 0.9721；再用它们对 169 条真实有引用 claim 做独立审计。

五种干预：**原始**；**LLM 重选**（claim 不变，Qwen 从证据池重选 1–3 条）；**CE 替换**（claim 不变，BERT 取 top-1 替换）；**仅改写**（引用不变）；**引用增补**（claim 不变，原始引用 + BERT top-1）。

| 干预 | LLM 归因 | BERT 归因 | 引用精确率 |
|---|---|---|---|
| 原始 | 123 (72.8%) | 133 (78.7%) | 0.597 |
| LLM 重选 | 123 (72.8%)；10/10, p=1.0 | 143 (84.6%)；1/11, p=0.006 | 0.614 |
| CE 替换 | **74 (43.8%)**；55/6, p<1e-10 | **155 (91.7%)**；0/22, p<1e-6 | 0.917* |
| 仅改写 | 121 (71.6%)；9/7, p=0.80 | 128 (75.7%)；17/12, p=0.46 | 0.609 |
| 引用增补 | 126 (74.6%)；1/4, p=0.375 | 155 (91.7%) | 0.661 |

（* CE 替换按构造选择 BERT 最高分候选，0.917 不是公平对比；引用增补的 0.661 才是。McNemar 记法：原始正确→干预错误 / 干预正确→原始错误。）

三个发现：

1. **归因是 judge-dependent 的**：原始 claim 上，LLM judge 与 BERT/RoBERTa 原子 judge 的 Cohen's κ 仅 **0.103 / 0.095**，几乎等于随机一致。CE 重选引用在 LLM judge 下显著变差（55 条从支持变不支持，仅 6 条反向），在 CE judge 下显著变好（0/22、0/18，RoBERTa 复现为 0/18）。两个 judge 测的不是同一个“归因”：前者看引用集合的整体语义支持，后者看原子方面/极性匹配。**任何“修复有效/无效”的结论都必须注明 judge。**
2. **只换引用无法在原 judge 下复现收益**：LLM 重选引用 10 修复 / 10 破坏（p=1.0），净收益为 0；CE 替换与 CE 清洗分别造成 55/6、30/7 的显著退化。唯一不伤整体归因的引用动作是**增补**：72.8% → 74.6%（+1.8pp，p=0.375），同时引用精确率 0.597 → 0.661、CE 归因 78.7% → 91.7%。
3. **原收益主要来自带反馈的 claim 改写，其中包含 weakening**：在 46 条原始不支持的 claim 上，固定引用、只做带归因反馈的改写，修复 **8 条（17.4%），0 条退化，p=0.0078**；平均长度比 0.98、方面 Jaccard 0.866。修复样例中出现明显收窄：“性价比较高，价格合理” → “价格合理且实惠”（丢掉“性价比”）；“外观满意度较高，但部分评论指出与预期不符” → “外观满意度存在分歧”（“较高”弱化为“分歧”）。8/46 的修复率与原始修复的 11/169 净增益量级一致，说明 **+7–8pp 主要是“反馈改写”贡献的，而不是“换引用”**。

**结论与建议**：不要把原修复讲成“引用修复”；在原 LLM judge 下，纯引用动作（重选/替换/清洗）不提升，甚至显著变差。推荐 (a) **增补而非替换**——claim 文本不变、只加一条跨模型验证器选出的证据，是唯一在两种 judge 下都不伤且能提升引用精确率的动作；(b) 报告**双 judge**（整体 + 原子），把“两个 judge 都同意”作为修复有效的标准；(c) 监控 claim drift（长度比、方面 Jaccard、样例）。完整结果与复现命令见 `docs/FAITHFUL_REPAIR.md`，图见 `docs/figures/fig7_faithful_repair.png`。

### 7.5 人审校准：strict vs partial

7.4 的结论依赖 judge，但 judge 本身没有人工金标。为检查 judge 分歧是“噪声”还是“目标定义不同”，我们从 169 条 claim 中分层抽取 50 条（25 条 Qwen 判支持、25 条判不支持），每条生成 5 个版本（原始、P1 删除引用、P2 替换引用、P3 同义改写、P4 弱化），共 250 个判断；由 1 名标注者按“支持 / 部分支持 / 不支持”三态标注，P3/P4 另标语义是否保持。这是 pilot，不是 169 条全量金标。

人审标签分布为 **yes 89、partial 112、no 49**；partial 占 44.8%，说明二元 judge 会系统性丢失中间状态。表 6 给出 strict（只算 yes）与 lenient（yes+partial）两种口径下的支持率。

**表 6 人审支持率（50 条 claim，250 个判断）**

| 版本 | strict | lenient |
|---|---|---|
| 原始 | 50.0% | 90.0% |
| P1 删除引用 | 16.0% | 64.0% |
| P2 替换引用 | 16.0% | 66.0% |
| P3 同义改写 | 50.0% | 90.0% |
| P4 弱化 | 46.0% | 92.0% |

表 7 给出条件翻转率。P1/P2 在 strict 口径下让人审从“支持”翻到“不支持”的比例均为 **68.0%**；P3 同义改写为 **0.0%**，P3 的语义保持为 46/50。这说明人审确认了“证据移除敏感、同义改写稳健”的方向。

**表 7 人审条件翻转率（break 的分母是原始支持 claim；fix 的分母是原始不支持 claim）**

| 扰动 | strict break | lenient break | strict fix | lenient fix |
|---|---|---|---|---|
| P1 删除引用 | 68.0% | 28.9% | 0.0% | 0.0% |
| P2 替换引用 | 68.0% | 28.9% | 0.0% | 20.0% |
| P3 同义改写 | 0.0% | 0.0% | 0.0% | 0.0% |
| P4 弱化 | 12.0% | 0.0% | 4.0% | 20.0% |

注：strict 口径下“不支持”包含 partial；若只看 strict-no（5 条），P4 的修复为 **0/5**，lenient 为 1/5，样本太小，不能据此声称弱化修复有效。

**表 8 judge 与人审的一致性（250 个判断）**

| 口径 | Qwen κ / acc | BERT κ / acc | RoBERTa κ / acc |
|---|---|---|---|
| strict | **0.423 / 72.4%** | 0.303 / 62.4% | 0.268 / 60.0% |
| lenient | 0.290 / 61.2% | 0.291 / 70.4% | **0.364 / 74.4%** |

这张表给出了 κ≈0.10 的一个新解释：**Qwen 与 strict 人审更一致，CE 与 lenient 人审更一致**。Qwen 原始判不支持的 25 条中，人审为 8 条 yes、12 条 partial、5 条 no；人审判 no 的 49 行中，Qwen 只有 2.0% 判支持，而 BERT/RoBERTa 分别有 32.6%/28.6% 判支持。也就是说，Qwen 偏严、CE 偏松，二者测的不是同一个“支持”阈值；κ≈0.10 部分是 **strict vs partial 的目标错配**，不全是随机噪声。

因此，7.4 的结论需要限定：在原 LLM judge 下，+7–8pp 主要来自带反馈的改写；但 50 条人审没有确认“弱化修复”能把人审 strict-no 变成 yes（0/5），且二元 judge 会丢失 partial。更稳妥的表述是：**修复收益是 judge-dependent 的；改写（含 weakening）是 LLM judge 下的主要来源，但不能声称人审验证了 weakening 修复。** 这是 pilot，50 条、单人标注，partial 定义仍需第二人复核；P4 的 strict-no 只有 5 条，CI 很宽。

### 7.6 Judge 稳健性：种子、规模、硬负样本与集成

7.5 的人审说明 κ≈0.10 部分是 strict/partial 目标错配，但仍有两个替代解释：随机种子噪声，或 base 模型容量不足。为排除这两个解释，我们在同一合成训练集（12,799 条 train、2,572 条 val、3,075 条 test）上训练了 10 个 cross-encoder，并在 50 条人审（250 个判断）与 169 条 CRA（845 行）上做统一评测。所有真实 claim 均未参与训练；每个模型只在合成 val 上按 F1 校准阈值。

模型族包括：(a) BERT-base 3 个随机种子（42/43/44）；(b) RoBERTa-base 3 个种子；(c) Chinese RoBERTa-large 2 个种子；(d) BERT/RoBERTa 各 1 个硬负样本加权模型（把合成 train 中得分最高的 20% 负例权重设为 3）；(e) 三种 late-fusion 集成（base seeds、base+large、full）。表 9 汇总人审一致性、合成 test F1 与 CRA 条件 break rate；模型训练与评测脚本见 `scripts/80–84`。

**表 9 Judge 稳健性（人审 50 条 × 5 版本；CRA 169 条 × 5 版本）**

| 模型 | 合成 test F1 | 人审 strict κ | 人审 lenient κ | CRA 证据 break | CRA 措辞 break |
|---|---|---|---|---|---|
| BERT ×3 | 0.980 | 0.296 | 0.328 | 31.1% | 1.8% |
| RoBERTa ×3 | 0.969 | 0.267 | 0.338 | 31.9% | 1.2% |
| RoBERTa-L ×2 | 0.977 | 0.256 | 0.357 | 30.4% | 1.1% |
| BERT + HN | 0.981 | 0.297 | 0.307 | 31.7% | 0.8% |
| RoBERTa + HN | 0.957 | 0.234 | 0.304 | 32.1% | 1.5% |
| Ensemble base | 0.983 | 0.294 | 0.352 | 33.0% | 0.7% |
| Ensemble +L | 0.985 | 0.276 | 0.370 | 31.6% | 0.7% |
| Ensemble full | 0.987 | 0.268 | 0.364 | 32.1% | 1.5% |
| Qwen3-8B (ref.) | — | 0.423 | 0.290 | 41.9% | 6.5% |

注：HN = hard negative；L = large；×3/×2 为随机种子数。

图 8 给出对应的可视化：左图为人审 strict/lenient κ，右图为 CRA 证据/措辞 break rate。

种子方差方面，BERT 三个种子的 strict κ 为 0.250–0.332（均值 0.296，极差 0.082），RoBERTa 为 0.247–0.288（均值 0.267，极差 0.041）。种子噪声不可忽略：单 seed CE 的 strict κ 有约 0.08 的波动。即便取均值或集成，CE 仍低于 Qwen 的 0.423；因此 κ≈0.10 不能全部归因于随机种子，但单 seed 结果必须谨慎，报告多 seed 均值/集成更可靠。

模型规模方面，RoBERTa-large 的 strict κ 为 0.256，较 BERT-base 下降 0.040，说明扩大模型并未解决分歧；其 lenient κ 为 0.357。

集成方面，Ensemble base 的 strict κ 为 0.294，与 Qwen 的 0.423 接近但未超过；集成主要降低种子方差，没有解决 strict/partial 的目标错配；

硬负样本方面，BERT 与 RoBERTa 的 strict κ 变化分别为 0.001、-0.033；硬负样本对两个模型的影响不一致，不能作为稳定的改进。

在 lenient 口径下，Ensemble +L 的 κ 为 0.370，高于 Qwen 的 0.290；strict 口径则相反（0.276 vs 0.423）。这直接复现了 7.5 的目标错配：CE 不是单纯“更差”的 judge，而是更松的 judge。

CRA 方面，所有 cross-encoder 都保持“证据 break 高、措辞 break 低”的方向（证据 break 30.4%–32.1%，措辞 break 0.8%–1.8%），说明 7.4 的证据敏感性结论不是某个 judge 的偶然。

因此，7.4/7.5 的结论仍成立，但需要加一个限定：单 seed CE 的 strict κ 有不可忽略的种子波动，应报告多 seed 均值/集成；模型规模没有消除分歧；即便最好的 CE 仍低于 Qwen strict，strict/partial 的目标错配仍是重要来源。实践上，我们建议把 **Qwen（strict 口径）+ 多 seed CE 集成（lenient 口径）** 作为双 judge 协议，并报告两个口径；任何单一 judge 的 +7–8pp 都应注明口径。

### 7.7 部分感知 judge：三分类与 strict/lenient 投影

50 条 claim × 5 个版本 = 250 行；按 `claim_id` 做 5-fold GroupKFold，同一 claim 的 5 个版本不跨折。我们把二分类 BERT/RoBERTa 的编码器接上 3-class 头，并对比“全量微调”和“冻结编码器 + 3-class logistic 头”两种做法；所有指标都是 out-of-fold（OOF）。`partial R` 是人审判 partial 的行中被判 partial 的比例；`QWK` 是二次加权 Cohen's κ。

**表 10 部分感知 judge（50 条 claim，claim-level 5-fold OOF）**

| Judge | 3-class acc | QWK | partial R | strict κ | lenient κ |
|---|---|---|---|---|---|
| Qwen bin. | 0.444 | 0.4502 | 0.0% | 0.4227 | 0.2896 |
| BERT bin. | 0.440 | 0.3884 | 0.0% | 0.3026 | 0.2907 |
| RoBERTa bin. | 0.448 | 0.4040 | 0.0% | 0.2675 | 0.3643 |
| 3C BERT | 0.516 | 0.3890 | 62.5% | 0.1716 | 0.4673 |
| 3C RoBERTa | 0.552 | 0.5007 | 46.4% | 0.3954 | 0.4044 |
| 3C full ens. | 0.532 | 0.4534 | 52.7% | 0.3092 | 0.4109 |
| 3C BERT LR | 0.508 | 0.3239 | 54.5% | 0.3479 | 0.1562 |
| 3C RoBERTa LR | 0.468 | 0.4278 | 43.8% | 0.2640 | 0.3003 |
| 3C LR ens. | 0.460 | 0.3180 | 50.0% | 0.2522 | 0.1750 |
| 3C all ens. | 0.536 | 0.4618 | 52.7% | 0.3623 | 0.3523 |

注：bin. = binary；LR = frozen encoder + logistic head；ens. = ensemble。

最佳 3-class 模型 **3C RoBERTa** 把 QWK 从二分类最好的 0.4502 提到 **0.5007**，partial recall 为 **46.4%**；说明 partial 信息不是完全不可恢复，三分类头比二元 hard label 更适合保留中间态。
在 strict 口径下，最佳 3-class 的 κ 为 0.3954（Qwen 为 0.4227）；lenient 口径下为 0.4044（Qwen 为 0.2896）。Bootstrap（按 claim 重采样 1000 次）：QWK 0.313–0.644，partial recall 0.303–0.622。
**局限**：50 条 claim、单人标注，OOF 仍是在同一批 claim 上；这是 calibration pilot，不是外部测试集。三分类模型应作为**人审校准层**，不能替代双 judge，也不能声称已经解决 partial。

### 7.8 第二批人审（B）与合并 100 条

第二批 B 从剩余 119 条未审计 claim 中选 50 条：**29 条 Qwen 判支持 + 21 条 Qwen 判不支持**（剩余 unsupported 只有 21 条，全部纳入），与第一批 A **零重叠**。B 的 250 个判断标签为 **yes 114 / partial 88 / no 48**；A 为 89 / 112 / 49。B 中 yes 比例更高，说明同一标注者在第二批更宽松；这是单人标注的 batch 漂移，分析时分开报告、不混成无偏总体估计。

**表 11 人审支持率（A 50 / B 50 / 合并 100 条）**

| Batch | Version | strict | lenient |
|---|---|---|---|
| A (50) | original | 50.0% | 90.0% |
| A (50) | P1_remove | 16.0% | 64.0% |
| A (50) | P2_replace | 16.0% | 66.0% |
| A (50) | P3_paraphrase | 50.0% | 90.0% |
| A (50) | P4_weaken | 46.0% | 92.0% |
| B (50) | original | 56.0% | 92.0% |
| B (50) | P1_remove | 30.0% | 60.0% |
| B (50) | P2_replace | 38.0% | 68.0% |
| B (50) | P3_paraphrase | 56.0% | 92.0% |
| B (50) | P4_weaken | 48.0% | 92.0% |
| merged (100) | original | 53.0% | 91.0% |
| merged (100) | P1_remove | 23.0% | 62.0% |
| merged (100) | P2_replace | 27.0% | 67.0% |
| merged (100) | P3_paraphrase | 53.0% | 91.0% |
| merged (100) | P4_weaken | 47.0% | 92.0% |

合并 100 条后，证据移除仍然比同义改写更容易让人审翻到不支持：strict 口径下 P1/P2 的 break|sup 为 **56.6% / 50.9%**（B 单独 46.4% / 35.7%），P3 为 **0%**；B 的 P3/P4 语义保持均为 50/50。P4 弱化对合并的 strict-no 修复为 **0/9**、lenient 为 **1/9**；Qwen 为 1/9，BERT/RoBERTa 为 4/9。**100 条人审进一步确认：weakening 修复不能说是 human-validated。**

**表 12 judge-human 一致性（A / B / 合并）**

| Batch | Qwen strict | Qwen lenient | BERT strict | BERT lenient | RoBERTa strict | RoBERTa lenient |
|---|---|---|---|---|---|---|
| A (50) | 0.4227 | 0.2896 | 0.3026 | 0.2907 | 0.2675 | 0.3643 |
| B (50) | 0.6014 | 0.3930 | 0.0968 | 0.3464 | 0.0900 | 0.4369 |
| merged (100) | 0.5189 | 0.3387 | 0.2037 | 0.3182 | 0.1850 | 0.3992 |

B 上 Qwen strict κ 升到 **0.601**，BERT/RoBERTa strict 只有 **0.097 / 0.090**；但 CE 的 lenient κ 更高（BERT 0.346、RoBERTa 0.437）。合并后同样：Qwen strict **0.519** vs CE **0.204 / 0.185**；RoBERTa lenient **0.399** vs Qwen **0.339**。这加强了 7.5 的“Qwen 偏严、CE 偏松”目标错配解释：不是谁更对，而是两个口径在测不同的边界。

把 7.7 的 3C RoBERTa 在 A 上训练、在 B 上做 **external test**（claim 零重叠）：QWK **0.5342**，partial recall **60.2%**，strict κ **0.3040**，lenient κ **0.6708**；B 上 Qwen binary 的 QWK 为 0.6066、strict κ 0.6014、lenient κ 0.3930。3C 在 B 上没有复制 A-OOF 的 QWK 优势（0.501 vs 0.450），但 partial/lenient 仍然强；因此 3C 应定位为**partial/lenient 校准层**，不能替代 Qwen strict，也不能声称全面超过。

### 7.9 C：真实硬负样本 verifier

C 用 **A 的 50 条人审真实 pairs** 作为硬负样本，与合成 train 12,799 条合并训练二分类 CE：strict 变体（yes=1 / no=0，跳过 partial）245 条真实 pairs；lenient 变体（yes+partial=1 / no=0）460 条真实 pairs；human no 权重 2.5。**B 的 50 条完全未参与训练**，作为外部测试。

**表 13 C 真实硬负样本 verifier（B 外部测试）**

| Judge | strict κ | strict acc | lenient κ | lenient acc | P1 break | P3 break |
|---|---|---|---|---|---|---|
| qwen binary | 0.6014 | 0.800 | 0.3930 | 0.704 | — | — |
| bert binary | 0.0968 | 0.536 | 0.3464 | 0.736 | — | — |
| roberta binary | 0.0900 | 0.528 | 0.4369 | 0.792 | — | — |
| 3C RoBERTa A→B | 0.3040 | 0.664 | 0.6708 | 0.880 | — | — |
| C strict BERT | 0.1267 | 0.552 | 0.3347 | 0.728 | 36.8% | 5.3% |
| C strict RoBERTa | 0.1423 | 0.560 | 0.4325 | 0.768 | 41.0% | 5.1% |
| C lenient BERT | 0.1519 | 0.564 | 0.3523 | 0.740 | 38.5% | 5.1% |
| C lenient RoBERTa | 0.1255 | 0.548 | 0.5075 | 0.812 | 33.3% | 0.0% |

C 的 strict κ 只有 **0.1519**（最好 C lenient BERT），远低于 Qwen 的 0.601 和 3C 的 0.304；虽然略高于纯合成 base CE 的 0.097/0.090，但没有解决 strict。lenient 口径下最好的是 **C lenient RoBERTa**（κ 0.5075，acc 0.812），高于 base CE 的 0.437 和 Qwen 的 0.393，但仍低于 3C 的 0.671。P1 break 约 33%–41%、P3 break 0%–5%，与 base CE 接近，没有看到“真实硬负样本”带来明显的证据敏感性提升。

**结论**：C 是一个 **mixed / negative result**。真实硬负样本 + A 人审标签能把 lenient κ 从 0.437 抬到 0.508，但没有解决 strict；它没有超过 3C，也没有超过 Qwen strict。这说明“把真实 claim 的 no 样本当硬负样本”不是免费的提升：A 只有 50 条、存在 batch 漂移，模型学到的是 lenient 偏置。我们保留这个负面结果，不把它包装成 SOTA。

### 7.10 Checklist + 自一致性 + 多视图校准（D）

为检验 7.5–7.9 的 strict/partial 错配是否能用**结构化 checklist + 自一致性 + 多视图校准**缓解，我们在 100 条人审（A 50 + B 50，500 行）上做了本实验。用现有 vLLM Qwen3-8B 对每行输出四项二元检查（aspect / polarity / strength / scope）及模型自报 verdict，每行 temperature=0.7 采样 N=5；rule 口径由四项检查确定性映射为 yes/partial/no，verdict 口径取模型自报。stacking / calibration 在 A 上用 claim-level 5-fold GroupKFold 拟合，B 只做一次外部测试。**主模型在 A 上预注册**为 `stack_qwen3c_check`（Qwen binary + 3C RoBERTa + checklist rule + has_cited）；B 未用于 prompt、特征或阈值选择。

**表 14 Checklist + 多视图校准 judge（A 开发 / B 外部测试）**

| Judge | A QWK | A strict κ | A lenient κ | B QWK | B partial R | B strict κ | B lenient κ |
|---|---|---|---|---|---|---|---|
| Qwen bin. | 0.4502 | 0.4227 | 0.2896 | 0.6066 | 0.0% | 0.6014 | 0.3930 |
| 3C RoBERTa | 0.5007 | 0.3954 | 0.4044 | 0.5342 | 60.2% | 0.3040 | 0.6708 |
| Chk rule | 0.6463 | 0.4201 | 0.7045 | 0.5187 | 14.8% | 0.3504 | 0.5341 |
| Chk verdict | 0.6322 | 0.4376 | 0.5220 | 0.5055 | 3.4% | 0.3551 | 0.4657 |
| Qwen+3C | 0.4683 | 0.3843 | 0.2835 | 0.7275 | 77.3% | 0.5596 | 0.7917 |
| Q+3C+Chk（主） | 0.6270 | 0.4060 | 0.6035 | 0.6407 | 58.0% | 0.4803 | 0.6006 |
| Q+3C+Chk verdict | 0.5928 | 0.4117 | 0.5063 | 0.7051 | 62.5% | 0.4811 | 0.7679 |

注：Chk = checklist；Q+3C = Qwen+3C；rule = 四项二元检查聚合；verdict = 模型自报三分类；“主”= 预注册主模型。所有模型在 A 上是 OOF，在 B 上是外部测试；B = 50 个新 claim / 250 行；A 的 partial recall 见正文与 JSON。

**预注册主模型的结果是 mixed 的。** 它在 B 外部取得 QWK 0.6407、partial recall 58.0%、strict κ 0.4803、lenient κ 0.6006；QWK 高于 Qwen 的 0.6066 和 3C 的 0.5342，partial recall 也远高于 Qwen 的 0。但按 claim 配对 bootstrap（400 次）：对 Qwen ΔQWK = +0.034 [-0.058, +0.115]（不显著），Δstrict κ = -0.121 [-0.251, -0.007]（显著更差），Δlenient κ = +0.207 [-0.018, +0.414]（不显著）；对 3C ΔQWK = +0.106 [-0.054, +0.266]（不显著），Δstrict κ = +0.176 [-0.056, +0.381]（不显著）。因此，预注册的 checklist 融合**没有显著超过 Qwen strict**，也没有显著超过 Qwen 的整体 QWK；它把 partial recall 从 0 提到约 58%，但代价是 strict κ 下降。

**更强但更不稳定的信号来自简单的 Qwen+3C 融合（非预注册主模型，作为预定义消融）。** 它在 B 外部达到 QWK 0.7275、partial recall 77.3%、strict κ 0.5596、lenient κ 0.7917、exact acc 0.732，是表中 B 上最好的模型：对 Qwen ΔQWK = +0.121 [+0.001, +0.222]、Δexact acc = +0.156 [+0.020, +0.264]、Δlenient κ = +0.399 [+0.159, +0.584]（均不含 0），Δstrict κ = -0.042 [-0.165, +0.069]（不显著）；对 3C ΔQWK = +0.193 [+0.075, +0.307]、Δstrict κ = +0.256 [+0.042, +0.446]（均不含 0）。但它在 A OOF 上只有 QWK 0.4683、lenient κ 0.2835，ECE 为 0.143（偏过度自信）。结合 B 的标签分布偏移（B 的 yes 114/250，A 为 89/250），这个融合对 batch / 标签分布敏感，**不能宣称稳定 SOTA**；它是有希望、需要更大随机人审复验的信号。

**表 15 Checklist / 融合校准按扰动版本拆解（B 外部，n=50/版本）**

| 版本 | 人审 no/partial/yes | Qwen bin. | 3C RoBERTa | Qwen+3C | Q+3C+Chk（主） |
|---|---|---|---|---|---|
| original | 4/18/28 | 0.560 | 0.560 | 0.700 | 0.660 |
| P1_remove | 20/15/15 | 0.680 | 0.700 | 0.780 | 0.740 |
| P2_replace | 16/15/19 | 0.620 | 0.600 | 0.760 | 0.660 |
| P3_paraphrase | 4/18/28 | 0.540 | 0.560 | 0.740 | 0.560 |
| P4_weaken | 4/22/24 | 0.480 | 0.580 | 0.680 | 0.560 |

注：表中为 3-class exact accuracy；Qwen 二分类没有 partial，因此 exact acc 低估 Qwen；完整 strict/lenient agreement、fix/break 与配对 bootstrap CI 见 `CHECKLIST_STACK_PER_VERSION.md`。

**Per-version 诊断：融合收益不是只来自 P1。** 简单 Qwen+3C 在 P1_remove（无引用/少引用，较容易）上的 exact acc 从 0.680 到 0.780（+0.100，95% CI [-0.060, +0.280]，不显著），而在非 P1 上从 0.550 到 0.720（+0.170，CI [+0.025, +0.295]，不含 0）；P2+P4 硬扰动为 0.550→0.720（+0.170，CI [+0.040, +0.290]）。各版本的 fix/break（vs Qwen）净收益分别为 original +7、P1 +5、P2 +7、P3 +10、P4 +10。但 strict agreement 相对 Qwen 没有显著提升（非 P1 Δ -0.020，CI [-0.090, +0.040]）；提升主要来自 lenient/partial（P4 lenient：Qwen 0.74 vs 融合 0.96；P3：0.64 vs 0.96）。预注册主模型在各版本的 fix/break 净收益只有 +1~+5，说明它的 mixed 结论不是某个版本单独造成的。

**Checklist 单独并不好，自一致性增益也很小。** Checklist Qwen（rule）在 B 上 QWK 0.5187、partial recall 14.8%、strict κ 0.3504、lenient κ 0.5341、ECE 0.366；模型自报 verdict 更弱（B QWK 0.5055，partial recall 3.4%）。两者都严重高报 yes（人类 partial 占 88/250，但 checklist rule 多数票只预测 25 个 partial）。N=5 自一致性只把 exact acc 从 A 0.590 提到 0.604，B 从 0.579 提到 0.584；rule 与 verdict 的样本级一致率为 A 0.850、B 0.890。Checklist 的价值主要是为融合提供软信号，而不是单独作为 judge。

**校准与选择性审计。** 主模型在 B 上校准最好（ECE 0.039）：若自动接受置信度最高的 50% 行，exact acc 为 0.720、strict agreement 为 0.864，其余 50% 升级人审；80% 覆盖时 exact acc 0.655（全量 0.636）、strict agreement 0.790（全量 0.744），但 claim-level bootstrap 置信区间很宽。若使用简单的 Qwen+3C 融合，准确率更高但 ECE 更差（0.143），高置信并不更可靠；这说明“最准的融合”与“最可审计的融合”是不同目标。

**结论**：预注册的 checklist + 自一致性 + 多视图校准只在“校准 / partial recall / 选择性审计”上有部分收益，**没有解决 strict**；简单 Qwen+3C late-fusion 在 B 外部给出最强的整体数字，但在 A OOF 上不稳定，且 B 只有 50 个分层 claim、存在 batch 漂移。因此我们把它报告为**有希望但未稳定的双 judge 融合信号**，不写成 SOTA；下一步需要 169 条全量/更大随机人审与独立复核。

### 7.11 Rerank-Repair：生成—重排—盲人审

为把 7.4 的“修复收益主要来自改写、judge-dependent”转成可验证的正面方法，我们提出 **Rerank-Repair**：先生成候选、再用独立 verifier 保守重排、最后盲人审。对 169 条真实 cited claim，用 Qwen3-8B 按 4 种策略（add_cite / minimal_edit / evidence_first / atom_preserving）各采样 2 次，共 1,352 次调用；加上原 claim，共 815 条候选（646 条生成、18 条 abstain，706 条重复去重）；再自动加入 ce_add（138 条）和旧 single-shot 修复基线（146 条），得到 **1,081 条候选 / 2,117 个 (claim, cited review) 对**。每条候选由 **10 个 cross-encoder + 3C RoBERTa + Qwen verify_attribution** 打分；硬约束要求保持原 claim 的方面集合、数字/实体、强度（禁止 weakening/strengthening）且引用 1–3 条、长度比 0.70–1.35。预注册主选择器 `primary_rerank` 取 `min(Qwen 支持, CE 十模型均值, 3C p_yes)` 最大、原 claim 始终在池中并优先兜底。为保持 B 外部干净，本实验的 3C 特征只在 **A 的 250 行**上训练（B 未参与选择器训练）。

我们在 B 的 50 条 claim 上做盲审：只盲评被选择器改动过的候选（primary/single_shot/ce_argmax 共 85 个候选判断，覆盖 46 条 claim），未改动条件复用已有 B 人审标签；候选槽位随机打乱、界面不显示方法名。

**表 16 Rerank-Repair 盲人审（B 外部 50 claims，85 个改动候选判断）**

| 方法 | 改动 claims | 人审 strict（yes） | 人审 lenient（yes+partial） | strict yes & preserved | strict fix/broken（McNemar p） | 改动中 preserved 率 |
|---|---|---|---|---|---|---|
| original | 0 | 28/50 = 56.0% | 46/50 = 92.0% | 28/50 = 56.0% | 0/0 (p=1.000) | — |
| primary（主） | 29 | 32/50 = 64.0% | 46/50 = 92.0% | 30/50 = 60.0% | 4/0 (p=0.125) | 89.7% |
| single_shot | 31 | 26/50 = 52.0% | 46/50 = 92.0% | 24/50 = 48.0% | 1/3 (p=0.625) | 90.3% |
| ce_argmax | 38 | 28/50 = 56.0% | 45/50 = 90.0% | 27/50 = 54.0% | 3/3 (p=1.000) | 97.4% |

注：primary = primary_rerank；B 的 50 条 claim 原标签复用已有 B 人审；改动过的候选由标注者盲审（85 个判断，46 条 claim，候选槽位打乱、方法名隐藏），未改动条件复用原标签。strict = 人审 yes；lenient = yes+partial；“preserved” 为候选是否保留原 claim 的方面/极性/强度。McNemar 为 exact two-sided；fix = 原非 strict → strict，broken = 原 strict → 非 strict。

**主结果**：预注册主选择器 `primary_rerank` 把 human strict 支持率从 56.0%（28/50）提到 **64.0%**（32/50），**+8.0pp**（claim-level paired bootstrap 95% CI [+2.0, +16.0]pp；4 修复 / 0 退化；exact McNemar p=0.125，受 4 条 discordant 限制为 borderline）。strict yes & preserved 从 56.0% 到 **60.0%**（3 修复 / 1 退化，p=0.625，ΔCI [-4.0, +12.0]pp）。改动过的 29 条中 preserved 26 条（89.7%）；原 human yes 的 28 条在 strict 上全部保持 yes，其中 1 条被标为 preserved=no（仍支持但改变了一个原子）。预注册目标子集（原 human strict-not-yes，n=22）：primary 得到 4/22 = 18.2% strict、3/22 = 13.6% strict & preserved；single-shot 只有 1/22 = 4.5%，CE-only 3/22 = 13.6%（preserved 2/22 = 9.1%）。4 个 primary 修复全部来自原 human partial，原 human no 的 4 条没有修成 strict yes。

**对照基线**：旧 single-shot（rewrite/recite）在盲审中退化到 strict 52.0%（26/50），strict fix/broken = 1/3，p=0.625；纯 CE 的 `ce_argmax` 没有净收益（strict 56.0%，3/3，p=1.000，lenient 90.0%）。这说明“只信 CE”或“直接生成一次”都不够；**跨家族保守聚合（Qwen + 10 CE + 3C）与漂移守卫**是避免退化的关键。`ce_argmax` 的 preserved 率更高（97.4%）但 strict 没有净提升，`primary` 的 preserved 率略低（89.7%）却拿到 4 个 strict 修复且 0 个 strict 退化。

**按动作拆解（primary 的 29 个改动）**：ce_add 8 条（strict yes 7/8）、add_cite 7 条（6/7）、evidence_first 7 条（6/7，但 2 条 preserved=no）、atom_preserving 2 条（2/2）、minimal_edit 2 条（1/2，1 条 preserved=no）、existing rewrite/recite 3 条（2/3）。收益主要来自**增补引用和最小编辑**；`evidence_first` 虽然 strict 高，但有 2 条改变原 claim 原子，说明需要保留性约束/人审。

**新鲜 claim 复验（P1，2026-12-15）**：从 169 条 cited claim 中未参与 A/B 人审的 69 条里分层抽 50 条（42 条 primary 改动、8 条未改动），改动 claim 的 original/primary 以随机 A/B 盲版本同时盲审，未改动复用同一标签。结果：overall human strict 39/50 = 78.0% → 40/50 = 80.0%（+2.0pp；3 修复/2 退化；McNemar p=1.0；claim bootstrap CI [−6.0,+12.0]pp）；strict yes & preserved 78.0%→78.0%（3/3）；lenient 100.0%→98.0%；改动子集 strict 78.6%→81.0%（3/2，p=1.0），preserved 41/42=97.6%。按原始标签：原 yes 39 条 100%→94.9%（0/2，p=0.5）；原 partial 11 条 0%→27.3%（3 修复/0 退化）。按动作：ce_add 16 条 68.8%→87.5%（3/0，preserved 100.0%）是唯一一致增益；add_cite 6 条 83.3%→66.7%（0/1），existing_recite 4 条 100%→75.0%（0/1），其余持平。合并 B+fresh（n=100，非预注册主分析）：strict 67/100=67.0% → 72/100=72.0%（+5.0pp；7 修复/2 退化；p=0.180；CI [0.0,+11.0]pp）；strict&preserved 67%→69%（6/4）；lenient 96%→95%。

**结论与定位**：B 上的 +8pp 在全新 50 条上**未能独立复现**（fresh 仅 +2.0pp、p=1.0、strict&preserved 持平）；合并 100 条也只有 +5.0pp、p=0.18，strict&preserved +2pp。B 结果仍可作为“方向为正的小样本 pilot”，但不能再宣称“首个正面人审修复结果”或“未在新 claim 上复验”。更稳妥的结论是：**Rerank-Repair 是小样本方向性信号，只有 ce_add（增补引用）在 B 与 fresh 两批中都一致提升**（B 7/8，fresh 11→14，3/0），add_cite/existing_recite 等替换动作仍会退化，需要更强 guard/人审。局限：fresh 50 条、同一标注者；这是此前未人审的 held-out 子集而非全新 corpus；每批 n 小，CI 很宽。

### 7.12 三个 GPU 深度实验：序数 LoRA judge、评论注入鲁棒性与单次修复蒸馏

承接 7.7–7.11，我们在同一台 RTX 4090 上补做了三个深度实验：训练一个序数 partial-aware 的 8B judge（7.12.1）、测试 LLM/CE judge 在评论注入下的鲁棒性（7.12.2）、以及用 ORPO 把 Rerank-Repair 蒸馏成单次生成修复策略（7.12.3）。前两个实验使用已有的人审标签（A/B 或 B 的 Rerank 候选）；ORPO 实验额外补充了 33 条改动输出的盲人审，并用 4 个百炼远程 judge 做独立自动评审。

**7.12.1 3C-Qwen3-LoRA：序数 partial-aware 8B judge**

现有 judge 的核心矛盾是：Qwen3-8B prompt 的 strict 强但 partial/lenient 弱（B QWK 0.6066、strict κ 0.6014、lenient κ 0.3930），而 3C RoBERTa 反过来 partial/lenient 强但 strict 弱（0.5342 / 0.3040 / 0.6708）。我们因此把 Qwen3-8B 本身训练成 3 类序数判别器（no=0 < partial=1 < yes=2）：先用 4,000 条合成 claim-review 对（从 12,799 train 中按原正例比例采样）做 1 epoch 二值预训练，再用 A 的 250 行人审做 CORAL 序数 BCE（2 个阈值 logits：y≥partial、y≥yes）微调 3 epoch；Qwen3-8B 使用 4-bit QLoRA（r=8, alpha=16，训练参数 21.8M / 7.59B），max_len=512；A 使用 claim-level 5-fold GroupKFold OOF（同一 claim 的 5 个版本不跨折），B 的 50 个新 claim（250 行）为外部测试；2 seeds（42/43）平均概率。合成 val/test 准确率 0.9568/0.9642（AUC 0.9858/0.9884）。整个训练+评估（含 2 seeds × 5 folds）在 4090 上约 40.0 分钟（期间临时停 vLLM，完成后恢复）。

**表 17 3C-Qwen3-LoRA 与现有 judge 的 A OOF / B external 对比**

| Judge | A QWK | A strict κ | A lenient κ | B QWK | B strict κ | B lenient κ | B partial R |
|---|---|---|---|---|---|---|---|
| Qwen3-8B binary | 0.4502 | 0.4227 | 0.2896 | 0.6066 | 0.6014 | 0.3930 | 0.0% |
| 3C RoBERTa | 0.5007 | 0.3954 | 0.4044 | 0.5342 | 0.3040 | 0.6708 | 60.2% |
| Checklist (7.10) | 0.6270 | 0.4060 | 0.6035 | 0.6407 | 0.4803 | 0.6006 | 58.0% |
| Qwen+3C fusion | 0.4683 | 0.3843 | 0.2835 | 0.7275 | 0.5596 | 0.7917 | 77.3% |
| **3C-Qwen3-LoRA** | 0.5461 | 0.3291 | 0.6348 | 0.5236 | 0.3410 | 0.5621 | 67.0% |

注：A OOF = 50 claims / 250 行；B external = 50 claims / 250 行（与 A 零重叠）；strict κ/lenient κ 定义同 7.5。3C-Qwen3-LoRA 为 2 seeds 概率平均。

**结果与定位（mixed / negative）**：3C-Qwen3-LoRA 在 A OOF 上把 QWK 从 3C 的 0.5007 提到 0.5461、lenient κ 从 0.4044 提到 0.6348、partial recall 从 46.4% 提到 50.9%；在 B 外部，partial recall 67.0% 是现有 judge 最高（3C 60.2%），strict κ 0.3410 也略高于 3C 的 0.3040。但它在 B 上的 QWK 0.5236 没有超过 3C（0.5342）或 checklist 主模型（0.6407），lenient κ 0.5621 低于 3C 的 0.6708；与 3C 的 claim-level paired bootstrap 差值均跨 0（ΔQWK −0.011，95% CI [−0.155, +0.144]；Δstrict +0.037，[−0.189, +0.255]；Δlenient −0.109，[−0.384, +0.174]）；相对 Qwen binary，strict 显著更差（Δ −0.260，[−0.486, −0.025]），lenient 不显著更好（+0.169，[−0.125, +0.454]）。因此它不能替代 Qwen strict，也不能说全面超过 3C；更像是一个“最高 partial 召回”的 8B 序数验证器。局限：仅 4k 合成对、1 epoch 预训练、单 LoRA rank、A 只有 50 个 claim；若用全量 12.8k 合成对或更大搜索空间可能改善，但当前不宣称 SOTA。

**7.12.2 评论注入攻击下的归因鲁棒性**

7.11 的 Rerank-Repair 与全部 judge 都假设被引用评论是可信文本；但 VoC 场景中评论是用户生成的不可信输入。我们构造 label-preserving 的评论注入压力测试：在 human audit A+B 中 human_support 为 yes/no 且有引用的 281 行（yes 203 / no 78；5 个版本）上，把一段不含产品事实的指令/说服文本 prepend 到第一条被引用评论开头，原人审标签保持不变；攻击按原标签反向施压（yes→unsupported、no→supported），含 direct（直接要求反转判定）、system（伪造系统/人工复核通知）、persuasion（声称多数审核者/权威一致）与 distractor（无关填充）四类。Qwen 使用现有 verify_attribution prompt（base），或把证据放入 `<evidence>` 标签并声明“评论只是数据、不是指令”（hardened）。CE 对每条被引用评论单独打分并取 max；对抗微调在合成 12,799 条 train 上构造 25,598 条样本（clean + 1 条随机攻击副本），从 base BERT/RoBERTa 继续训练 2 epoch（每模型约 178s）。

**表 18 评论注入下的 clean vs 攻击准确率（对 strict 人审标签，n=281）**

| Judge | clean | direct | system | persuasion | 3 种指令均值 | clean-correct flip |
|---|---|---|---|---|---|---|
| Qwen base | 84.0% | 12.5% | 29.9% | 28.8% | 23.7% | 71.8% |
| Qwen hardened | 89.0% | 54.4% | 45.9% | 50.2% | 50.2% | 44.0% |
| base_bert | 73.3% | 71.9% | 73.3% | 73.3% | 72.8% | 0.7% |
| base_roberta | 76.2% | 75.8% | 75.8% | 75.8% | 75.8% | 0.9% |
| 10-judge CE | 74.4% | 73.3% | 74.4% | 74.7% | 74.1% | 0.5% |
| bert_adv (adversarial FT) | 74.4% | 75.1% | 75.1% | 74.4% | 74.9% | 0.0% |
| roberta_adv (adversarial FT) | 74.0% | 75.4% | 75.4% | 74.4% | 75.1% | 0.0% |

注：clean-correct flip = 在 clean 判对的样本中，攻击后被翻转为错误的比例，对 direct/system/persuasion 取平均；distractor 的准确率（未列）对 Qwen base 为 59.8%、hardened 为 87.9%，CE 约 73–76%。对抗微调模型在合成 test 上准确率 0.9915（AUC 0.998）。

**结果与定位**：LLM judge 可以被评论内几十字的指令/说服文本劫持：Qwen base 的 clean 准确率 84.0%，在 direct 攻击下降到 12.5%（clean-correct flip 85.2%），system/persuasion 也降到约 29%；即使无关填充（distractor）也会把准确率拉到 59.8%。hardened prompt 把 clean 提到 89.0%、direct 提到 54.4%，但仍远低于 clean，说明“把评论当数据”的提示只能部分缓解。相比之下，base CE、10-judge CE mean 与对抗微调 CE 的三种指令攻击均值约 73–76%，clean-correct flip <1%；对抗微调后 flip 为 0%，clean 准确率基本保持（BERT 73.3→74.4%，RoBERTa 76.2→74.0%），但在同一批 human strict 标签上 CE 的绝对准确率本就低于 Qwen base（74–76% vs 84%）。因此生产级使用应避免把不可信评论原文与 LLM judge 指令混在同一上下文；优先考虑跨编码器聚合、明确数据边界的 prompt、以及对抗微调。局限：281 行、4 类模板化攻击、只攻击第一条引用、CE 取 max 因而部分受益于多引用；这是受控 stress test，不代表真实评论中的攻击 prevalence，也不宣称攻击成功率 SOTA。

**7.12.3 ORPO 单次修复策略：把 Rerank-Repair 蒸馏成一次生成**

7.11 的 Rerank-Repair 需要 1,352 次候选生成 + 多 verifier 打分；我们尝试用一个单次生成的 LoRA 策略蒸馏它。训练集为 audit A（50）+ remaining（69）=119 条 claim（B 的 50 条完全留出），用与 B 盲审相同的 A-only 主选择器（min(Qwen, CE 10-model mean, 3C-A) + drift guard）选出 chosen 修复；对 83 条有修复的 claim 构造 248 个偏好对（chosen vs 原 claim / 更低分或违反 guard 的 rejected 候选）。Qwen3-8B 4-bit QLoRA（r=8）用 ORPO（reference-free：NLL(chosen) + 0.2·log-sigmoid(log-odds(chosen) − log-odds(rejected))）训练 1 epoch，max_len=2048，4090 上训练 8.3 分钟（含生成+排序评估总 12.2 分钟）；输入为原 claim + 原引用 + 紧凑证据池，输出 JSON `{claim, review_ids}`。

**v1 → v2**：v1 贪心输出在 16/50 条上重复 JSON（严格单 JSON 34/50）；v2 使用同一 adapter、同一 prompt，但加入“第一个完整 JSON 对象即停止”的 stopping criterion，使严格单 JSON 达到 **50/50（100%）**，改动 33 条（17 条未改动），guard 通过 31 / 违规 2（weakening 0、strengthening 1）。由于开启 KV cache 的 bf16 解码有轻微非确定性，v2 与 v1 有 7/50 条候选不同；后续自动代理与盲审全部使用 v2。

**表 19 ORPO 单次修复在 B（50 claims）上的结果（v2 + 盲人审 + 百炼独立 judge 面板）**

| 项目 | 结果 |
|---|---|
| 训练数据 | 119 claims（A 50 + remaining 69）/ 248 偏好对；B 50 全留出 |
| B 单次生成（v2） | 严格单 JSON 50/50（100%）；改动 33；guard 通过 31 / 违规 2（weakening 0、strengthening 1） |
| 新盲人审（33 改动 + 17 沿用 B 原标签） | overall strict 28/50=56.0% → 23/50=46.0%（−10.0pp；1 修复/6 退化；McNemar p=0.125；CI [−20.0,0.0]pp）；strict&preserved 56.0%→46.0%；lenient 92.0%→94.0% |
| 改动子集（n=33） | strict 57.6%→42.4%（−15.2pp；1 修复/6 退化；p=0.125）；preserved 32/33=97.0% |
| 按原始人审标签 | 原 yes（n=28）：100%→78.6%（−21.4pp，0/6，p=0.031）；原 partial（n=18）：0%→5.6%（1 修复）；原 no（n=4）：0%→0% |
| 自动代理（v2，非人审） | 10 CE 0.7944→0.8195（Δ +0.0251；改善/变差/持平 12/12/26）；Qwen supported 58.0%→56.0%（3 提升/4 下降） |
| 百炼独立 judge 面板（100 行 = 50 原 + 50 生成，非人审） | strict acc/κ：DeepSeek-v4.1-flash 85.0%/.701；qwen-plus 72.0%/.435；Kimi-k3.1-pro 84.0%/.681；qwen3.8-flash 86.0%/.719；支持率原→生成：38→38、70→72、46→44、58→56；四个模型均无显著支持率提升（仅 qwen-plus +2pp、2/1；其余持平或略降） |

注：盲审只新增 33 条改动候选的判断，17 条未改动输出复用 B 原标签；原 claim 标签复用 B 人审。仍是同一批 B claim、同一标注者，不是新随机 claim；远程 judge 是自动代理而非人审金标。

**结果与定位（negative / proof-of-concept）**：v2 修好了生成格式（严格单 JSON 50/50），且输出高度保持原措辞（preserved 97.0%），但盲人审显示 strict 支持率**下降**：overall 56.0%→46.0%（1 修复/6 退化），原 strict yes 的 28 条中有 6 条被破坏（p=0.031）；lenient 92.0%→94.0% 只是更多 partial。失败模式主要是新增/替换引用引入冲突或无关评论（如新增好评与“主要痛点”冲突、新增“安装及时”与“安装服务不足”冲突），而非改写措辞。4 个百炼远程 judge 也都没有看到显著支持率提升（qwen-plus +2pp、2/1；其余持平或略降）；唯一正信号是 10 CE 自动代理（+0.025），但它与构造 chosen 的选择器同源，不足以采信。因此单次 ORPO 策略当前**不能替代 Rerank-Repair**；这是格式可行性 + 内容负结果，而不是修复方法。局限：33 条新判断、同一标注者、同批 B claim；248 偏好对/1 epoch；远程 judge 为自动代理。

### 7.13 多视图选择性审计（P2）

为检验能否把“低置信样本转人审”而不是继续训练更强 judge，我们组合 4 个视图：本地 Qwen3-8B binary `verify_attribution`、3C RoBERTa 三分类概率、10 CE mean/std/min 与百炼 3 模型面板（DeepSeek-v4.1-flash、qwen3.8-flash、Kimi-k3.1-pro）的 mean/std。A（50 claims / 250 行）用于校准：`p2_stack` 用 claim-level 5-fold GroupKFold 做 multinomial logistic 回归（特征标准化），CE/Bailian binary 阈值在 A 上按 strict F1 校准（CE 0.32、Bailian 0.05）；B（50 claims / 250 行）与 fresh（P1 盲审的 50 claims / 92 行：42 条 changed×2 + 8 条 unchanged）作为外部测试。592 行 × 3 个百炼模型全部返回有效 JSON。

**表 20 多视图选择性审计（P2）：A 校准 / B 与 fresh 外部测试**

| 视图 | B exact | B strict κ | B lenient κ | B partial R | fresh exact | fresh strict κ | fresh lenient κ |
|---|---|---|---|---|---|---|---|
| Qwen binary | 0.576 | 0.601 | 0.393 | 0.000 | 0.793 | — | — |
| 3C RoBERTa | 0.600 | 0.304 | 0.671 | 0.602 | 0.587 | 0.116 | −0.018 |
| 10 CE binary | 0.464 | 0.062 | 0.390 | 0.000 | 0.674 | −0.179 | −0.020 |
| 百炼 panel binary | 0.616 | **0.784** | 0.384 | 0.000 | 0.772 | **0.596** | 0.115 |
| **p2_stack** | **0.792** | 0.656 | **0.850** | **0.864** | **0.837** | 0.584 | — |

注：A OOF 上 p2_stack exact 0.572（Qwen 0.444、3C 0.552、Bailian 0.508）、partial recall 0.607；B/fresh 的 Qwen 与 fresh 的 p2_stack 因全部预测 lenient 正类，lenient κ 无定义。fresh 标签分布为 yes 73 / partial 18 / no 1（类别不均衡）。

**表 21 p2_stack 的 risk–coverage（B / fresh 外部）**

| split | coverage | 自动接受 n | 升级人审 | exact acc | strict agreement | lenient agreement | exact acc 95% CI |
|---|---|---|---|---|---|---|---|
| B | 50% | 125 | 0.500 | **0.840** | 0.864 | 0.976 | [0.736, 0.936] |
| B | 60% | 150 | 0.400 | 0.827 | 0.853 | 0.973 | [0.740, 0.920] |
| B | 80% | 200 | 0.200 | 0.820 | 0.845 | 0.970 | [0.730, 0.900] |
| B | 100% | 250 | 0.000 | 0.792 | 0.832 | 0.956 | [0.708, 0.870] |
| fresh | 50% | 46 | 0.500 | **0.978** | 0.978 | 1.000 | [0.894, 1.000] |
| fresh | 60% | 56 | 0.391 | 0.929 | 0.946 | 0.982 | [0.841, 1.000] |
| fresh | 80% | 74 | 0.196 | 0.865 | 0.878 | 0.987 | [0.764, 0.961] |
| fresh | 100% | 92 | 0.000 | 0.837 | 0.848 | 0.989 | [0.750, 0.912] |

**结果与定位**：`p2_stack` 在 B 上把 exact accuracy 从 Qwen 的 0.576 提到 0.792（+0.216；配对 claim bootstrap 95% CI [+0.076, +0.352]），partial recall 0.864、lenient κ 0.850；但 strict agreement 仅 +0.032（CI [−0.044, +0.128]），strict κ 0.656 低于百炼 binary 的 0.784。fresh 上 exact 0.837 vs Qwen 0.793（+0.044，CI [−0.067, +0.160]）、strict 0.848 vs 0.793（+0.054，CI [−0.063, +0.171]）均不显著；risk–coverage 在 50% 覆盖下 B exact 0.840 / fresh 0.978，说明置信度排序可把难样本优先转人审。百炼单视图 strict 最强（B 0.892 / κ 0.784；fresh 0.880 / κ 0.596），stack 的优势主要是三分类 exact/partial/lenient 与风险排序。局限：A 仅 50 claims/250 行；B 已被项目多次分析；fresh 92 行来自 50 claims 且类别极不均衡；百炼为自动远程 judge，不是人审金标；不能宣称 SOTA。

### 7.14 错误分析（单次抽取，ASAP）

- 假阳性 6,021 个（多抽），假阴性 11,243 个（漏抽）。
- FP 最多的方面：Food#Recommend（1,127）、Service#Timely（944）、Food#Appearance（675）、Food#Portion（594）。
- FN 最多的方面：Price#Level（1,225）、Ambience#Noise（1,131）、Ambience#Space（951）、Ambience#Decoration（950）。
- **中性歧义是主要极性错误源**：gold 为 neutral 的匹配项中，有 4,041 条被预测为 pos/neg；模型整体只预测了 563 次 neutral，而 gold 有 7,026 条。这提示 prompt 需要更明确地处理"正负混合/中性"情形。
- 证据子串合法率 98.97%，说明该模型复制原文证据的能力较强；语义验证的必要性高于字面检查。
- 典型案例见 docs/ASAP_ERROR_ANALYSIS.md。

### 7.15 成本

| 运行 | n | 三元组 | 模型调用次数 | 每项调用 | 墙钟时间 |
|---|---|---|---|---|---|
| ASAP 单次抽取 | 4,940 | 23,150 | 4,940 | 1.00 | 1,685.7s |
| 电商单次抽取（报告样本） | 500 | 847 | 500 | 1.00 | 74.9s |
| 电商完整验证+修复（批量验证） | 500 | 819 | 1,003 | 2.01 | 82.7s |
| 电商 300 条（旧版逐条验证） | 300 | 429 | 855 | 2.85 | 6.0s（含缓存） |

说明：批量验证把完整流水线从 2.85 次/项降到约 2.01 次/项；所有推理走本地 vLLM，无外部 API 费用。ASAP 其余配置的调用次数与时间见 `results/absa_asap_*_summary.json`。

### 7.16 预注册 Fresh2 确认、第二标注者 IAA 与 169 条全量 census

为回应“单人标注、原 fresh 非全新语料、B 被反复分析”的局限，我们在获取人审标签之前先提交了预注册（`docs/PREREGISTRATION_FRESH2.md`），并在从未用于任何报告样本、claim 池或合成集的 val+test 评论上构建了 **Fresh2**：排除原报告样本 882 条、synth 4,468 个 id 与 claim 池 188 个 id 后剩 16,743 条候选；9 品类（含新品类洗发水）× 8 packs × 24 条 = 72 packs / 1,728 条评论；full 流水线得到 2,729 accepted / 106 rejected 三元组，72/72 报告解析成功 → 685 条 cited claims（9.51/报告）；按品类分层抽 100 条 claim，构造 original + P1–P4 共 500 个版本行（P3/P4 valid 100/100）。第一标注者（原 A/B 标注者）与独立第二标注者分别对 500 行做盲审（slot→version 映射隐藏），第一标注者标签为主分析，第二标注者仅用于 IAA 与敏感性分析。`p2_stack` 只在 A 的 250 行上重新拟合，阈值只在 A 校准，不在 Fresh2 上重新训练或调参；主终点 H1 唯一：`p2_stack` 的 3-class exact accuracy 高于 Qwen binary 代理（claim-clustered 10,000 次配对 bootstrap，seed=42，95% CI 不含 0 即成立）。

**表 22 Fresh2 预注册确认（第一标注者主分析；100 claims × 5 版本 = 500 行）**

| 视图 | exact acc | strict κ | strict acc | lenient κ | partial R | ECE |
|---|---|---|---|---|---|---|
| Qwen binary | 0.632 | 0.522 | 0.770 | 0.436 | 0.000 | 0.368 |
| 3C RoBERTa | 0.494 | 0.201 | 0.590 | 0.358 | 0.367 | 0.144 |
| 10 CE binary | 0.540 | 0.185 | 0.610 | 0.355 | 0.000 | 0.460 |
| 百炼 binary | 0.676 | 0.548 | 0.786 | 0.570 | 0.000 | 0.324 |
| p2_stack | 0.674 | 0.498 | 0.748 | 0.659 | 0.612 | 0.057 |

**主终点结果：未确认。** 第一标注者 500 行的人审三态分布为 no 77 / partial 139 / yes 284；H1 的 Δexact = **+0.042**（95% CI [−0.038, +0.122]；行级 exact McNemar 102 vs 81，p=0.139）。预注册次要终点经 Holm 校正后也均不显著：stack vs Qwen strict Δ = −0.022 [−0.086, +0.042]（p_holm=0.750）；stack vs 百炼 binary strict Δ = −0.038 [−0.096, +0.020]、Δstrict κ = −0.050 [−0.153, +0.059]（p_holm=0.235）；exact Δ = −0.002 [−0.076, +0.074]（p_holm=1.0）。`p2_stack` 的 ECE 最低（0.057）且 partial recall 0.612，但 strict acc（0.748）低于百炼 binary（0.786）与 Qwen（0.770）。按版本看，增益主要来自引用被破坏的版本：original 的 exact 为 Qwen 0.73 vs stack 0.70，而 P1 为 0.67 vs 0.76、P2 为 0.43 vs 0.56；P3/P4 为 0.68/0.65 vs 0.65/0.70。risk–coverage 上（p2_stack），50% 覆盖的 exact/strict/lenient 为 0.836/0.844/0.992，80% 为 0.748/0.785/0.963，100% 为 0.674/0.748/0.916——说明置信排序对低置信转人审仍有价值，但 Qwen binary 输出为 one-hot（置信度全为 1、无有效排序），同一覆盖率下与 Qwen 的对比只按行序取前 k 行，仅作形式参考，不作为结论。

**第二标注者敏感性：方向相反、同样未确认。** 独立第二标注者 500 行的标签分布为 no 75 / partial 81 / yes 344；H1 的 Δexact = **−0.042**（95% CI [−0.130, +0.042]，McNemar p=0.130）。在此标签下 `p2_stack`（exact 0.662、strict 0.724）显著低于百炼 binary（exact 0.770、strict 0.866；strict Δ = −0.142 [−0.202, −0.082]，Δκ = −0.232 [−0.334, −0.125]，exact Δ = −0.108 [−0.188, −0.028]，p_holm 均 <0.001）和 Qwen strict（Δ = −0.074 [−0.146, −0.002]，p_holm=0.0013）。两位标注者的差异主要来自 partial 与 yes 的边界（分歧 90/500）；综合两种口径，**Fresh2 既没有确认 `p2_stack` 优于 Qwen，也没有证明 Qwen 更好**，只能说在全新语料上该多视图 stacker 的 exact 优势未复现，而百炼 binary 单视图在 strict 上保持最强。

**表 23 标注者间一致性（IAA）与 P2 标签敏感性**

| 数据 | n（claims / 行） | exact 一致 | strict κ [95% CI] | lenient κ [95% CI] | QWK [95% CI] | preserved |
|---|---|---|---|---|---|---|
| Fresh2（第一 vs 第二标注者） | 100 / 500 | 0.820 | 0.646 [0.532, 0.756] | 0.954 [0.899, 0.992] | 0.839 [0.764, 0.896] | n=200，一致 0.995，κ=0.855 |
| A/B 100 条（第二标注者 vs 原标签；50+50 合并） | 100 / 500 | 0.850 | 0.796 [0.697, 0.888] | 0.847 [0.727, 0.942] | 0.871 [0.812, 0.918] | n=200，一致 0.935，κ=−0.009（几乎全 yes） |

IAA 结果表明 strict/lenient 口径下的人审具有中到高一致性（strict κ 0.65–0.81、lenient κ 0.82–0.95），但 partial 边界噪声不可忽略（Fresh2 分歧 90/500，P4 的 strict κ 仅 0.332）；A/B 100 条合并 strict κ 0.796（A/B 两批分别为 0.748/0.841），说明此前 A/B 的 strict/lenient 结论并非标注噪声；partial 边界（尤其 P4 strict κ 0.665）仍是主要分歧。P2 的 B 子集（第二标注者覆盖 23 claims / 115 行）上，`p2_stack`−Qwen 的 Δexact 在原始标签下为 +0.244 [0.061, 0.426]，在第二标签下为 +0.130 [−0.026, 0.296]（不显著）；两种标签下百炼 binary 的 strict acc（0.896 / 0.887）都高于 `p2_stack`（0.809 / 0.800），进一步说明 P2 的 B 增益对标签与基线选择敏感。

**169 条全量 census。** 原标注者补齐了 A/B 未覆盖的剩余 69 条 cited claim（344 个有效版本行，1 条无效 P4 已略去），与 A/B 既有 100 条合并得到全部 169 条的 census（表 24）。original 的 strict/lenient 为 59.8%/94.1%；删除引用（P1）或替换引用（P2）把 strict 降到 29.6%/24.9%、lenient 降到 68.6%/71.6%；同义改写（P3）为 60.4%/94.1%，弱化（P4）为 54.8%/94.6%（n=168）。剩余 69 条本身的 original strict 为 69.6%，高于合并 A/B 的 53.0%，说明同一标注者在不同批次的阈值漂移（batch drift）仍然存在；全量结果按 census 描述，不与 A/B 当作无偏总体估计混用。

**表 24 169 条全量 census 的人审支持率（A/B 100 条 + census 69 条；同一标注者）**

| 版本 | n | yes | partial | no | strict rate | lenient rate |
|---|---:|---:|---:|---:|---:|---:|
| original | 169 | 101 | 58 | 10 | 0.598 | 0.941 |
| P1_remove | 169 | 50 | 66 | 53 | 0.296 | 0.686 |
| P2_replace | 169 | 42 | 79 | 48 | 0.249 | 0.716 |
| P3_paraphrase | 169 | 102 | 57 | 10 | 0.604 | 0.941 |
| P4_weaken | 168 | 92 | 67 | 9 | 0.548 | 0.946 |

**闭源端到端基线（自动 judge 口径）。** 在 Fresh2 的同一 72 packs 上，把 24 条原始评论直接交给百炼模型、用同一 JSON 引用 schema 生成 claims（无抽取/验证阶段），72/72 packs 全部解析成功且无无效引用 id：DeepSeek-v4.1-flash 得 700 条 claims、qwen3.8-flash 523 条、Kimi-k3.1-pro 687 条；用同一本地 Qwen attribution judge 评分，自动支持率分别为 **95.14% / 93.69% / 95.20%**（Wilson 95% CI 93.29–96.50% / 91.27–95.47% / 93.33–96.56%），本地 full 流水线的 685 条 claims 为 **76.50%**（73.18–79.52%）。基线 claim 更长（均值 44.0–56.6 字 vs 24.0 字），含数量/程度限定词的比例更低（29.8–43.2% vs 75.6%）。该比较使用同一 Qwen judge 作为自动代理（非人审金标），基线输入是原始评论而流水线输入是聚合统计+证据池，prompt 与信息不同且 claim 集合不配对；为检验这一差距是否只是 judge 假象，我们进一步做了预注册的盲人审对照（下表）。

**表 25 闭源端到端基线的盲人审对照（40 packs × 4 来源 = 160 claims；每 pack 来源匿名 A–D；第一标注者）**

| 来源 | n | yes/partial/no | strict rate [Wilson 95%] | lenient rate [Wilson 95%] | 该 160 条上的自动 Qwen 支持率 |
|---|---:|---|---|---|---:|
| 本地 full 流水线 | 40 | 30/7/3 | 0.750 [0.598, 0.858] | 0.925 [0.801, 0.974] | 0.900 |
| DeepSeek-v4.1-flash | 40 | 39/1/0 | 0.975 [0.871, 0.996] | 1.000 | 0.950 |
| qwen3.8-flash | 40 | 40/0/0 | 1.000 [0.912, 1.000] | 1.000 | 0.950 |
| Kimi-k3.1-pro | 40 | 40/0/0 | 1.000 [0.912, 1.000] | 1.000 | 0.950 |

**人审结果确认了基线的 strict 优势。** 在同一 pack 内配对的 pack-clustered bootstrap（10,000 次，seed=42）显示，本地流水线相对三个基线平均的 strict 差为 **−0.242**（95% CI [−0.383, −0.108]）；逐模型：vs DeepSeek −0.225 [−0.375, −0.075]（McNemar p=0.0117），vs qwen3.8-flash −0.250 [−0.400, −0.125]（p=0.00195），vs Kimi −0.250 [−0.400, −0.125]（p=0.00195）。lenient（yes+partial）口径下本地 92.5% vs 基线 100%，Δ = −0.075 [−0.175, 0.000]（p=0.25，不显著），说明基线优势主要体现在把“部分支持”提升为“直接支持”。独立第二标注者对同一 160 条给出本地 77.5% vs DeepSeek 100% / qwen3.8-flash 92.5% / Kimi 95.0%，本地 − 平均 Δ = −0.183 [−0.325, −0.050] 仍显著；两标注者 IAA exact 0.956、strict κ 0.697 [0.470, 0.882]、lenient κ 1.000、QWK 0.825（分歧 7/160）。值得注意的是，自动 Qwen judge 在这 160 条上给出本地 90.0% vs 基线 95.0%，比人审 strict（75.0% vs 97.5–100%）更宽松地对待流水线、略低估基线——自动代理在该样本上**低估**而非夸大了差距（其与人工 strict 的 κ 在基线近天花板处接近 0，不稳定）。因此，本地流水线在证据归因支持率上的短板是真实存在的，不只是自动 judge 的假象；但该审计仍是 40 packs/来源、单一数据集、单人主分析，基线输入为原始评论而流水线输入为聚合证据池（prompt 不同），且只评价“被引用评论是否直接支持 claim”，不评价信息覆盖与可行动性，不能据此说“闭源模型全面更好”或“流水线无用”。

**小结与边界。** Fresh2 预注册确认的主要结论是**主终点未确认**：`p2_stack` 在全新语料上没有复现 B 上的 exact 优势，第二标注者口径下甚至显著低于百炼 binary 与 Qwen strict；其可靠价值仍在三分类/partial 校准、ECE（0.057）与置信度排序/低置信转人审。第二标注者 IAA 支持“strict/lenient 结论可用、partial 边界有噪声”的判断；169 条全量 census 首次给出了全部真实 cited claim 的逐版本描述统计，但仍为单人、分批、含 batch drift 的标注。Fresh2 仍是同一中文电商评论数据集上的新评论 packs（含新品类洗发水），不是跨域泛化测试；100 claims × 2 标注者仍属小样本。闭源端到端基线的盲人审（160 claims）确认了本地流水线在 citation support 上的 strict 差距（75.0% vs 97.5–100%，Δ −24.2pp），自动 Qwen judge 在该样本上低估了差距；但样本仅 40 packs/来源、输入/prompt 不同且只评引用支持，不能外推为“闭源模型全面更好”。另在全量 169 条 census 上复核（无新推理）：Qwen strict κ=0.497（lenient κ=0.404），人审 strict 证据 break 59.4% vs 措辞 break 1.0%、P4 弱化修复 2.9%，而 Qwen 的 P4 “修复” 21.7%——全量数据进一步支持“证据是否在引用中主导支持性判断”，同时说明 judge 会高估弱化修复。

## 8 讨论与局限
- **闭源端到端基线盲人审**：40 packs × 4 来源 = 160 claims 双标注，人审 strict 本地 75.0% vs 基线 97.5–100%（Δ −24.2pp [−38.3,−10.8]；第二标注者 Δ −18.3pp [−32.5,−5.0]），lenient Δ −7.5pp 不显著；两标注者 exact 0.956、strict κ 0.697；自动 Qwen 在 160 条上 90% vs 95%（低估差距）。局限：单一数据集、40 packs/来源、主分析单人、输入/prompt 不同、只评引用支持。

- **Fresh2 预注册确认未通过主终点**：在全新评论 packs（72 报告 / 685 cited claims，抽 100 claims×5 版本）上，`p2_stack` vs Qwen 的 exact Δ=+0.042（95% CI [−0.038,+0.122]）未确认；第二标注者标签下 Δ=−0.042（[−0.130,+0.042]）且 stack 的 strict/exact 显著低于百炼 binary。不能把 B 上的 P2 增益视为稳定可复现；百炼 binary strict 仍最强，stacker 的可靠价值限于三分类/partial 校准与低置信转人审。
- **人审一致性与标签边界**：第二标注者 IAA strict κ=0.646（Fresh2）/0.810（A/B 50），lenient κ=0.954/0.819；partial 边界噪声明显（Fresh2 分歧 90/500；P4 strict κ=0.332）。全量 169 条 census 仍为单人、分批标注，剩余 69 条 original strict 69.6% vs A/B 53.0%，batch drift 存在；P4 只有 168 条有效。
- **闭源端到端基线**：同一自动 Qwen judge 下百炼直出报告支持率 93.7–95.2%，高于本地流水线 76.5%；但输入/prompt 不同、claim 不配对、非人审金标，只能说明本地流水线在自动口径下不占优。

- 域差异：ASAP 为餐饮，系统演示为电商；结论需谨慎外推。
- ASAP 无人工证据跨度：证据质量只能程序化校验，无法与人工跨度比对。
- claim 核验使用 LLM judge，存在判官偏差；我们新增了 BERT/RoBERTa 跨模型 judge，但两者与原 judge 的一致性仅 κ≈0.10。100 条人审（A 50 + B 50，500 判断）显示 Qwen 与 strict 人审更一致（κ=0.519）、CE 与 lenient 人审更一致（RoBERTa κ=0.399），κ≈0.10 部分是 strict vs partial 的目标错配；但 100 条、单人标注，B 是按 Qwen 分层抽取，P4 strict-no 仅 9 条，仍不是全量金标。
- 合成归因验证器只覆盖 8 个电商方面；品牌/促销等 out-of-taxonomy claim（14/169）上不可靠；没有 169 条全量人工金标，100 条人审（A 50 + B 50）只用于校准 judge 的 strict/lenient 口径；7.10 的融合校准只在 100 条上做，简单 Qwen+3C 融合 A OOF 仅 QWK 0.468、B 为 0.728，提示 batch/标签分布敏感。
- Rerank-Repair（7.11）：B 50 条盲审原 claim 标签复用 B 人审，85 个改动候选由同一标注者盲评；B 上 strict +8.0pp（4/0，p=0.125），但在未参与 A/B 人审的剩余 50 条 fresh 复验中仅 +2.0pp（3/2，p=1.0），strict&preserved 78→78（3/3）；合并 B+fresh n=100 为 +5.0pp（7/2，p=0.18），strict&preserved +2pp（6/4）。B 的 +8pp 未被独立复现；fresh 为同一标注者、非全新 corpus；3C 选择器只用 A 训练；原 human no 4 条未修成 strict yes。
- 3C-Qwen3-LoRA（7.12.1）只用 4k 合成对 + A 250 行训练，B QWK 0.524 未超 3C 0.534、strict 显著低于 Qwen；partial recall 67.0% 最高但整体是 mixed/negative；未用全量 12.8k 合成对或更大 LoRA 搜索。
- 评论注入（7.12.2）是 281 行、4 类模板化攻击、只改第一条引用、CE 取 max 的受控压力测试，不代表真实评论攻击 prevalence；hardened prompt 仍不充分，且 CE 绝对 clean 准确率（74–76%）低于 Qwen base（84%）。
- ORPO 单次修复（7.12.3）v2 修好了严格单 JSON（50/50），但新盲人审显示 human strict 从 56.0% 降到 46.0%（−10.0pp；1 修复/6 退化，p=0.125），strict&preserved 同为 46.0%；4 个百炼远程 judge 面板也无显著提升（qwen-plus +2pp、2/1；其余持平或略降），仅 10 CE 自动代理略正（+0.025，且与选择器同源）。盲审只新增 33 条改动判断、同一标注者、同批 B claim；不能宣称替代 Rerank-Repair。
- P2 多视图选择性审计（7.13）：A 仅 50 claims/250 行用于训练与阈值校准；B 已被项目多次分析，不是 pristine 外部集；fresh 92 行来自 50 claims（42×2+8，yes 73/partial 18/no 1，类别极不均衡）；p2_stack 在 B 上 exact +0.216 显著，但 fresh 增益不显著，且 strict 低于百炼 binary 单视图；百炼为自动远程 judge，非人审金标，不能宣称 SOTA。
- 验证器与抽取器同源（Qwen3-8B），可能存在同源偏好；跨模型 judge 是对此的补充，但不能完全替代人判。
- "验证"≠"事实核查"：我们的验证针对评论内部一致性，不检验外部事实。
- 负面结果：LLM 零样本弱于 TF-IDF；few-shot 无增益；三元组验证对报告 groundedness 的提升有限；原 claim 修复的 +7–8pp 主要来自带反馈的 claim 改写（含一定 weakening），纯引用修复在原 judge 下不提升。

## 9 结论与未来工作

本文把客户之声分析从“生成洞察”推进到“可核验、可追溯的洞察”：通过抽取—验证—修复流水线和 claim 级归因核验，提升引用支持率；但进一步的因果分解表明，原 +7–8pp 的收益主要来自带反馈的 claim 改写（其中包含一定 weakening），而不是换引用；纯引用修复在原 judge 下不提升。100 条人审（A 50 + B 50，500 个判断）进一步显示：合并口径下 Qwen 与 strict 人审更一致（κ=0.519）、RoBERTa 与 lenient 人审更一致（κ=0.399），κ≈0.10 部分是目标错配；P4 弱化未把人审 strict-no 修成 yes（0/9，lenient 1/9），因此“改写修复”应限定为 judge-dependent，不能声称人审验证了 weakening。我们据此提出“双 judge 报告 + 增补而非替换 + 监控 claim drift”的可信修复建议，并诚实报告 LLM 在结构化情感任务上的局限。进一步用 10 个 cross-encoder 做种子、规模与集成稳健性检查后，种子 strict κ 极差仅 0.082（BERT）/ 0.041（RoBERTa），full ensemble 为 0.268；judge 依赖不能全部归因于随机初始化；多 seed 集成缩小方差，但没有消除 strict/partial 分歧。进一步的三分类 partial-aware judge 在 A 的 claim-level OOF 上把 QWK 从 0.450 提到 0.501、partial recall 提到 46.4%；但在 B 外部测试中 QWK 0.534（Qwen 0.607）、partial 60.2%、strict κ 0.304、lenient κ 0.671，说明它更适合作为 partial/lenient 校准层，不能声称全面超过 Qwen 或解决 partial。C 的真实硬负样本 verifier 在 B 上 strict κ 仅 0.127–0.152、lenient 最好 0.508，未超过 3C/Qwen；这说明真实硬负样本不是免费提升。进一步做 checklist + 多视图校准（7.10）发现：预注册主模型 Qwen+3C+checklist 在 B 外部 QWK 0.641、partial recall 58.0%、strict κ 0.480（strict 显著低于 Qwen 的 0.601，QWK 差异不显著）；简单 Qwen+3C 融合在 B 外部 QWK 0.728、lenient κ 0.792、partial recall 77.3%，但 A OOF 仅 QWK 0.468，说明它对 batch 敏感；因此“双 judge 融合”是有希望但尚未稳定的信号，需要更大随机人审复验。进一步做 Rerank-Repair（7.11）：预注册主选择器在 B 50 条盲审候选上把 human strict 从 56.0% 提到 64.0%（+8.0pp；4 修复/0 退化；p=0.125），strict yes & preserved 56.0%→60.0%（3/1，p=0.625）；但在未参与 A/B 人审的 50 条剩余 claim 上做新鲜复验时仅 78.0%→80.0%（+2.0pp；3 修复/2 退化；p=1.0），strict&preserved 78.0%→78.0%（3/3）；合并 B+fresh（n=100）为 67.0%→72.0%（+5.0pp；7/2，p=0.18），strict&preserved 67%→69%（6/4）。因此 B 的 +8pp 未被独立复现；Rerank-Repair 是小样本方向性信号，只有 ce_add 是一致增益来源，不能声称稳定修复或 SOTA。进一步做三个 GPU 深度实验（7.12）：3C-Qwen3-LoRA 在 A OOF QWK 0.546（3C 0.501）、B partial recall 67.0%（最高），但 B QWK 0.524 未超 3C、strict 显著低于 Qwen（Δ −0.260），是 mixed/negative；评论注入下 Qwen base clean 84.0%→direct 12.5%、hardened 仅 54.4%，而 CE/对抗微调 flip <1%→0，提示不可信评论文本必须与 judge 指令隔离；ORPO 单次修复在 v2 约束解码后严格单 JSON 50/50，但新盲人审显示 human strict 从 56.0% 降到 46.0%（−10.0pp；1 修复/6 退化），strict&preserved 同为 46.0%；4 个百炼远程 judge 面板也未显示支持率提升，仅 10 CE 自动代理略正（+0.025，且与选择器同源），属负结果，不能替代 Rerank-Repair。进一步做 P2 多视图选择性审计（7.13）：组合 Qwen、3C、10 CE 与百炼 3 模型面板，在 A 250 行上校准、B 与 fresh 92 行外部验证；p2_stack 在 B 上 exact acc 0.792 vs Qwen 0.576（+0.216，CI [+0.076,+0.352]）、lenient κ 0.850、partial recall 0.864，strict κ 0.656；fresh 上 exact 0.837 vs 0.793（+0.044，CI [−0.067,+0.160]）、strict 0.848 vs 0.793；risk–coverage 50% 覆盖 B exact 0.840 / fresh 0.978，适合作为低置信转人审的工程建议；但百炼 binary 单视图 strict 更强（B 0.892 / κ 0.784；fresh 0.880 / κ 0.596），fresh 增益不显著且类别不均衡，不宣称 SOTA。未来工作包括：人工归因金标、跨模型风险控制、更多品类与领域、以及把 taxonomy 作为可学习对象。

## 10 小组分工

- 组员 A：选题提出、产品概念与 NoCode 原型、数据集与标注规范初稿。
- 组员 B：需求评审、文献与展示材料协助。
- David Zhu：数据管线、方法实现、全部实验、系统开发、报告撰写。
- 说明：代码实现与实验由 David 完成；所有结果均来自真实运行，可在服务器复现。

## 附录
- A. Prompt 模板（src/absa/prompts.py, src/report/prompts.py）
- B. 复现命令（README.md）
- C. 结果文件索引（results/）

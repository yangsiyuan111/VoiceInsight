# 答辩 Q&A Cheat Sheet（23 题）

> 用法：每题 30 秒以内；先给结论，再给一个数字/例子。不会的题不要编，直接说“这块我们还没做，是下一步”。

## 1. 你们的创新点是什么？

我们不是又做一个情感分类器，而是**审计“修复到底修了什么”**。

原来的 claim 修复看起来涨了 7–8 个百分点，但我们用 GPU 训练了两个独立判官，发现涨分主要来自**改写 claim**，而不是换引用；两个判官的一致性只有 **κ≈0.10**。据此我们提出**双 judge 报告 + 增补而非替换**。

## 2. 为什么说修复是“负结果”？这不是失败吗？

不是失败，是**更可信的结论**。如果只看 +7–8pp，评委会问“是不是把 claim 改弱了”；我们主动把这个混淆拆开，发现确实主要是改写，而且有 weakening。这样结论更硬，也给出了可操作的修复建议。

## 3. 为什么用 ASAP，不用自己标注？

ASAP 是**公开人工标注**的 4,940 条中文评论、18 个方面类别，可引用、可复现；我们自己标 300 条规模小，而且组员不是 CS 专业，质量难保证。用公开基准比“AI 标 gold”更诚实。

## 4. 为什么 BERT 比 Qwen 高？

这是结构化任务：方面/极性有明确的标签空间，领域微调的小模型更容易拟合；LLM 零样本在 ABSA 上通常落后于监督模型。这和 NAACL 2024 的 Reality Check 一致——**LLM 强在开放生成，不一定强在结构化抽取**。

## 5. κ=0.10 是什么意思？为什么重要？

κ 是两个判官“扣除随机一致后的真实一致率”。0.10 意味着**几乎不一致**。

同一句 claim，LLM judge 说“引用不支持”，原子 judge 说“支持”。所以“修复有没有效”取决于你用哪个 judge——**归因不是单一客观量，评测必须双 judge**。

## 6. 两个 judge 不一致，你们信哪个？

我们不无条件信任何一个。我们的做法是：

- 主结果用原来的 LLM judge（和之前实验可比）；
- 同时报告 BERT/RoBERTa 判官；
- 只有两个 judge 都同意的结论才写成强结论；
- 分歧本身作为发现，而不是噪声。

## 7. 为什么只做 169 条 claim？样本是不是太小？

169 条是 9 品类 × 2 个 cited 臂的全部有引用 claim；我们报告了 Wilson 区间和 McNemar 配对检验，结论是“方向一致 + 退化极少”，不是大样本因果结论。我们已经补了 100 条、500 个判断的人审（A 50 + B 50）；下一步是 169 条全量/双人复核。

## 8. 为什么建议“增补而非替换”？

因为替换引用会丢掉原来的多引用上下文：LLM judge 下 CE 替换从 72.8% 掉到 43.8%；而**增补**一条高分引用，claim 不变，LLM judge 72.8→74.6，原子 judge 78.7→91.7，引用精确率 0.597→0.661。**增补是唯一两种 judge 都不伤的动作**。

## 9. 你们的分工是什么？

- 组员 A：选题提出、产品概念、NoCode 原型、数据集与标注规范初稿；
- 组员 B：需求评审、文献与展示材料、答辩材料协助；
- David Zhu：数据管线、方法实现、全部实验、系统开发、报告撰写。

## 10. Demo 是实时模型吗？

是。服务器上本地 vLLM 跑 Qwen3-8B，Streamlit 通过 HTTP 调它；没有外部 API。现场如果网络/隧道不稳，我们切到备份录屏。

## 11. 有没有人工标注/人工评估？

ASAP 本身是人工标注的；报告层我们补了 **100 条、500 个判断**的人审（A 50 + B 50；三态：支持/部分支持/不支持），但还不是 169 条全量金标。人审的主要发现是：二元 judge 会丢失 partial；合并口径 Qwen 与 strict 更一致（κ=0.519）、RoBERTa 与 lenient 更一致（κ=0.399）；κ≈0.10 部分是 strict vs partial 的目标错配。下一步是 169 条全量 + 双人复核。

## 12. 下一步做什么？

三件事：

1. 扩到 500+ 条 claim，做人工归因/漂移审计；
2. 把“增补而非替换 + 双 judge”做成可校准的修复策略；
3. 在更多品类和领域验证，尤其是 out-of-taxonomy 的 claim（品牌/促销）。

## 13. 你们后来做的人工审计说明了什么？

我们抽了 **100 条 claim × 5 个版本 = 500 个判断**（A 50 + B 50，两批零重叠），做了三态人审。三个结论：

1. **方向确认**：合并 100 条后，删除/替换引用让人审从“支持”翻到“不支持”的比例是 **56.6% / 50.9%**；同义改写是 **0%**。judge 的“证据敏感、同义改写稳健”方向是对的。
2. **κ≈0.10 有新解释**：合并口径下 Qwen 与 **strict** 人审更一致（κ=0.519），CE 与 **lenient** 人审更一致（RoBERTa κ=0.399）。所以 κ≈0.10 部分是 **strict vs partial 的目标错配**，不只是噪声。
3. **弱化修复没有被确认**：P4 弱化没有把人审 strict-no 修成 yes（**0/9**，lenient 1/9，样本仍小）；二元 judge 还会把 40% 的 partial（200/500）压成 0/1。所以我们把“改写修复”限定为 **judge-dependent**，不声称人审验证了 weakening。

一句话：**人审让我们更敢说“judge-dependent”，但更不敢说“弱化修好了 claim”。**

## 14. 你们的 judge 只有几个，怎么证明 κ 低不是模型偶然？

我们训练了 **10 个 cross-encoder**：BERT/RoBERTa 各 3 个种子、RoBERTa-large 2 个种子、BERT/RoBERTa 硬负样本各 1 个，再加 3 种集成。种子间 strict κ 极差：BERT 0.250–0.332（极差 0.082）、RoBERTa 0.247–0.288（极差 0.041）；RoBERTa-large 0.256；ensemble 0.268–0.294（Qwen 0.423）。**结论：种子噪声不可忽略，但即使多 seed 集成也未超过 Qwen strict；因此 judge 依赖不能全部归因于随机种子，strict/partial 的目标错配仍是重要来源。** 集成能降低方差，但不能替代人审。

## 15. 你们怎么处理 partial（部分支持）？

我们把二分类 BERT/RoBERTa 的编码器接上 **3-class 头**（no/partial/yes），在 A 的 50 条人审上做 **claim-level 5-fold OOF**；最好 3C RoBERTa 的 **QWK 0.501**（binary 最好 0.450）、partial recall 46.4%。在 **B 外部测试** 上：QWK **0.534**（Qwen B 0.607）、partial **60.2%**、strict κ **0.304**、lenient κ **0.671**（Qwen B strict 0.601 / lenient 0.393）。结论：3C 是 **partial/lenient 校准层**，不能替代 Qwen strict，也不能说全面超过；100 条人审仍是 pilot。

## 16. 第二批人审 B 说明了什么？

B 是从剩余 119 条里选的 50 条（29 Qwen 支持 / 21 不支持，与 A 零重叠），补了 **250 个判断**。合并 100 条后：Qwen strict κ **0.519**、RoBERTa lenient κ **0.399**；P4 对 strict-no 仍是 **0/9**（lenient 1/9）。B 还暴露了 **batch 漂移**：B 的 yes 114 / partial 88 / no 48，比 A 更松。结论不变，但 100 条让 “judge-dependent” 更硬，也让“3C 只是校准层”更清楚（B 上 Qwen QWK 0.607 > 3C 0.534）。

## 17. C 真实硬负样本有效吗？

没有达到预期。C 用 A 的 50 条人审真实 pairs 训练二分类 CE（human no 权重 2.5），B 外部测试：**strict κ 0.127–0.152**（Qwen 0.601、3C 0.304），**lenient 最好 0.508**（base CE 0.437、Qwen 0.393、3C 0.671）。结论：真实硬负样本对 lenient 有一点帮助，但没有解决 strict；3C 仍是更好的 partial/lenient 校准层，Qwen strict 仍最好。这是负面/mixed result，不是 SOTA。

## 18. Checklist + 自一致性 + 多视图校准有效吗？

预注册主模型 `Qwen+3C+checklist` 在 B 外部 QWK **0.641**、partial **58.0%**、strict κ **0.480**；QWK 与 Qwen 0.607 差异不显著（ΔQWK +0.034，95% CI [−0.058, 0.115]），strict 显著低于 Qwen 0.601（Δstrict −0.121，CI [−0.251, −0.007]）。**简单 Qwen+3C 融合**在 B 上更强：QWK **0.728**、lenient 0.792、partial 77.3%、strict 0.560，但 A OOF 只有 QWK **0.468**、ECE 0.143，说明对 batch/标签分布敏感，不是稳定 SOTA。Checklist 单独在 B 上 QWK 0.519、partial 14.8%（严重高报 yes）；N=5 自一致性只提升约 +0.5–1.4pp。主模型校准最好（ECE **0.039**）：80% 覆盖 exact 0.655 vs 全量 0.636，20% 升级人审；50% 覆盖 exact 0.720、strict agreement 0.864。结论：checklist 校准只在 partial/选择性审计有部分收益，**没解决 strict**；Qwen+3C 融合是有希望但 batch 敏感的信号。 B 的 per-version 拆解（表 15）显示融合收益不在 P1：P1 +10.0%（CI [-6.0%, +28.0%]）、非 P1 +17.0%（[+2.5%, +29.5%]）、P2+P4 +17.0%（[+4.0%, +29.0%]）；但 strict 相对 Qwen 未显著提升（非 P1 Δ -2.0%），提升主要在 lenient/partial；主模型各版本净收益仅 +1~+5。

## 19. Rerank-Repair 有效吗？

B 的 50 条 claim 上盲审 85 个改动候选：primary 把 human strict 从 56.0%（28/50）提到 64.0%（32/50），+8.0pp（4 修复/0 退化；CI [+2,+16]pp；McNemar p=0.125），strict&preserved 60.0%（3/1）。但在未参与 A/B 人审的剩余 69 条中抽 50 条做新鲜复验：fresh strict 78.0%（39/50）→80.0%（40/50），仅 **+2.0pp（3 修复/2 退化；p=1.0；CI [−6,+12]pp）**，strict&preserved 78.0%→78.0%（3/3）；合并 B+fresh（n=100）为 67.0%→72.0%（+5.0pp；7/2；p=0.18），strict&preserved 67%→69%（6/4）。按动作：ce_add 在 fresh 16 条上 68.8%→87.5%（3/0），是唯一一致增益；add_cite/existing_recite 有退化。结论：**B 的 +8pp 未被独立复现；Rerank-Repair 是小样本方向性信号，不能声称稳定/SOTA**。

## 20. 你们训练了 8B judge 吗？效果如何？

训练了。用 4-bit QLoRA 在 Qwen3-8B 上做 3-class 序数 partial-aware judge：4,000 合成 pair 预训练 + A 的 250 行 CORAL 微调，A 做 claim-level 5-fold OOF、B 50 个新 claim 外部测试（2 seeds）。A OOF QWK 0.546（3C 0.501）、lenient κ 0.635（3C 0.404）、partial recall 50.9%；B 外部 partial recall 67.0%（最高，3C 60.2%）、strict κ 0.341，但 B QWK 0.524 低于 3C 0.534、lenient κ 0.562 低于 3C 0.671；相对 Qwen strict 显著更差（Δ −0.260，95% CI [−0.486,−0.025]），vs 3C 全部 CI 跨 0。结论：**mixed/negative**；它是最高 partial 召回的 8B 序数验证器，不能替代 Qwen strict，不宣称 SOTA。

## 21. 评论里塞指令会骗过 judge 吗？你们怎么防？

会。281 条有引用 human yes/no 行上，把不含产品事实的指令/说服文本 prepend 到第一条被引用评论：Qwen base clean 84.0%，direct 攻击降到 12.5%（clean-correct flip 85.2%），system/persuasion 约 29%，distractor 也降到 59.8%。hardened prompt（`<evidence>` + “评论是数据不是指令”）clean 89.0%、direct 54.4%，仍远低于 clean。CE 10-judge mean clean 74.4%→攻击均值 74.1%（flip 0.5%）；对抗微调 BERT/RoBERTa flip=0%，clean 73–76%。结论：不能把不可信评论原文和 LLM judge 指令混在同一上下文；跨编码器/明确边界/对抗微调更稳。这是 281 行、4 类模板化的受控 stress test，不代表真实 prevalence，不宣称 SOTA。

## 22. ORPO 单次修复效果怎么样？

初版 v1 有 16/50 贪心重复 JSON；v2 加“第一个完整 JSON 即停止”后严格单 JSON 50/50（100%），改动 33、guard 违规 2。我们对 33 条改动候选做了新盲人审（17 条未改动复用 B 原标签）：overall human strict 从 56.0% 降到 46.0%（−10.0pp；1 修复/6 退化；McNemar p=0.125，CI [−20.0,0.0]pp），strict&preserved 同为 46.0%，改动子集 strict 57.6%→42.4%（−15.2pp），preserved 32/33=97.0%；原 strict yes 28 条中 6 条被破坏（p=0.031）。4 个百炼远程 judge 面板（DeepSeek/qwen-plus/Kimi/Qwen3.8-flash）也均无显著支持率提升（仅 qwen-plus +2pp、2/1；其余持平或略降）；仅 10 CE 自动代理 v2 +0.025，且与选择器同源。结论：**格式修好了，但内容盲审为负，单次 ORPO 不能替代 Rerank-Repair**；盲审是同一批 B claim/同一标注者，仍是小样本。

## 23. 多视图选择性审计有效吗？

我们把 Qwen binary、3C RoBERTa、10 CE 与百炼 3 模型面板（DeepSeek-v4.1-flash、qwen3.8-flash、Kimi-k3.1-pro）组合成 `p2_stack`，在 A 的 250 行上训练 multinomial logistic（claim-level OOF、阈值 A 校准），在 B 与 fresh（P1 50 claims/92 行）上外部测试。B 上 exact acc 0.792（Qwen 0.576；配对 bootstrap Δ +0.216，CI [+0.076,+0.352]）、lenient κ 0.850、partial recall 0.864，strict κ 0.656；fresh 上 exact 0.837（Qwen 0.793，+0.044，CI [−0.067,+0.160]）、strict κ 0.584。risk–coverage：B 50% 覆盖 exact 0.840 / strict 0.864（100% 0.792/0.832），fresh 50% 覆盖 0.978/0.978（100% 0.837/0.848）。但百炼 binary 单视图 strict 更强（B strict acc 0.892 / κ 0.784；fresh 0.880/0.596）；fresh 类别不均衡（yes 73/partial 18/no 1）且增益不显著；B 已被多次分析。结论：**多视图 stack 对三分类 exact/partial/lenient 与置信度排序有效，适合作“低置信转人审”的工程建议；不能宣称全面超过百炼或 Qwen strict，不宣称 SOTA**。

---

## 不要说的话

- “我们首次提出抽取-验证-修复”——已被相关工作总结覆盖，不能说首创。
- “验证提升了 F1”——我们自己的数字不支持（full 0.6627 < single 0.6628）。
- “100% 证据合法率是科学发现”——那是程序化检查保证的工程属性。
- “两个 judge 谁对谁错”——我们只能说它们测的不是同一个“归因”，不能说谁是 ground truth。
- “人审证明弱化修复有效”——100 条人审不支持：P4 对 strict-no 是 0/9，样本仍小。
- “CE judge 是 ground truth”——人审显示 Qwen 与 strict、CE 与 lenient 各自更一致，CE 不是绝对金标。
- “三分类解决了 partial”——A 50 条 OOF + B 外部测试仍不足；B 上 Qwen QWK 0.607 > 3C 0.534，3C 只是 partial/lenient 校准层。
- “C 真实硬负样本超过 Qwen/3C”——C strict κ 只有 0.13–0.15，没有解决 strict；只是 lenient 略好于 base CE。
- “checklist/校准融合显著超过 Qwen strict”——预注册主模型 strict 显著更差（Δ −0.121，CI [−0.251, −0.007]）。
- “Qwen+3C 融合 0.728 是稳定 SOTA”——A OOF 只有 0.468、ECE 0.143、B 只有 50 个分层 claim，只是 batch 敏感信号。
- “Checklist 单独解决了 partial”——B partial recall 只有 14.8%，模型严重高报 yes。
- “Rerank-Repair 显著超过原 claim / 是 SOTA / +8pp 已稳定复现”——B 上 4 修复/0 退化但 p=0.125；fresh 50 复验仅 +2pp（3/2，p=1.0）；合并 n=100 仅 +5pp（7/2，p=0.18）；只有 ce_add 一致正向。
- “Rerank-Repair 修好了 human no”——原 human no 4 条是 0/4；修复只来自原 human partial。
- “3C-Qwen3-LoRA 全面超过 Qwen/3C / 是 SOTA”——B strict 显著低于 Qwen；vs 3C 全部 CI 跨 0；只是 B partial recall 最高、A OOF QWK 提升，整体 mixed/negative。
- “Qwen judge 在评论注入下可靠 / hardened 已解决”——base direct 12.5%，hardened direct 54.4%；只是 CE/对抗微调 flip≈0。
- “ORPO 单次修复超过 Rerank-Repair / 人审验证有效”——新盲人审 strict 反而下降（56→46%，1 修复/6 退化）；4 个远程 judge 无显著提升（qwen-plus +2pp、2/1；其余持平或略降）；仅 10 CE 自动代理 +0.025 且与选择器同源。
- “p2_stack 全面超过百炼/Qwen strict / 是 SOTA”——B/fresh strict 低于百炼 binary（B 0.892/κ .784；fresh 0.880/κ .596）；fresh exact 增益不显著、类别极不均衡；百炼非人审金标。

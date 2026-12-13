# 相关工作（整理版）

## 1. 基于大模型的 ABSA/ACSA

ABSA 已从端到端监督建模走向统一结构抽取。ACOS 把方面词、方面类别、观点词与极性纳入同一四元组（ACOS, ACL-IJCNLP 2021）；One-ASQP 发布 en-Phone 与中文 ASQP 数据 zh-FoodBeverage（One-ASQP, Findings of ACL 2023）。中文 ACSA 的代表资源 ASAP 含 46,730 条大众点评评论、18 个方面类别及星级评分，但只提供类别-极性标签（ASAP, NAACL 2021）。

LLM 进入后，系统性评测发现模型擅长粗粒度情感分类，却在 ABSA 等结构化任务上落后于领域微调的小模型（Sentiment Analysis in the Era of LLMs: A Reality Check, Findings of NAACL 2024）；ChatABSA 用约束提示与后处理推进复合 ABSA，但仍未追平有监督 SOTA（ChatABSA, Findings of EMNLP 2024）。为弥补差距，PASTEL 将三元组抽取拆为子任务并用 LLM-as-a-Judge 剪枝候选（Findings of ACL 2025）；Syn-Chain 引入"句法→观点→极性"推理链（COLING 2025）；DS2-ABSA 用标签精修纠正合成标签漂移（ACL 2025）。少样本场景下，示例的检索与排序比随机选取更有效（Findings of ACL 2024），这解释了固定 k=6 few-shot 难以带来增益的现象。

## 2. 验证与自我纠错智能体

Chain-of-Verification 将"起草—规划验证问题—独立回答—修订"分离，强调验证不应受草稿污染（Chain-of-Verification, Findings of ACL 2024）。CRITIC 表明，只有接入外部工具的自批评才稳定有效，无工具时收益有限甚至为负（CRITIC, ICLR 2024）；LLM 在无外部反馈时也难以修正推理错误（Large Language Models Cannot Self-Correct Reasoning Yet, ICLR 2024）。Self-Refine 是无监督迭代改进的代表（Self-Refine, NeurIPS 2023），但小模型的纠错瓶颈往往在验证器而非生成器（Findings of ACL 2024）。这些工作支持把抽取、验证、修复解耦，并让验证器独立于抽取器的推理过程。

## 3. 归因与忠实性评测

FActScore 将长文本拆为原子事实，用被知识源支持的比例衡量事实精度（FActScore, EMNLP 2023）；VeriScore 区分可验证 claim 并计算 claim 级精确率与召回率（VeriScore, Findings of EMNLP 2024）；SAFE 用"分解—改写—检索验证"的智能体流程与 F1@K 平衡精度和覆盖（SAFE, NeurIPS 2024）。带引用生成方面，ALCE 定义引用召回率与精确率（ALCE, EMNLP 2023），RARR 只修订无支撑片段以保持归因（RARR, ACL 2023），CiteEval 结合查询、全文与检索上下文做细粒度引用评判（ACL 2025）。RAGTruth 提供词级幻觉标注（RAGTruth, ACL 2024），AttributionBench 说明自动归因仍难（Findings of ACL 2024），MiniCheck 证明小模型可低成本核查原子事实（MiniCheck, EMNLP 2024）；LLM-as-a-Judge 的偏差也提示评测需与人判校准（Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena, NeurIPS 2023）。

## 4. 中文 ACSA 资源

现有中文资源各有缺口：ASAP 无方面词、观点词与证据跨度；zh-FoodBeverage 有四元组但仅正/负极性、无独立证据标注；Car/Digital-ASQP 覆盖汽车与数码域，但同样无证据字段。标注研究显示，LLM 预标注在类别-极性层面可接近专家，跨度级任务仍需人工裁决；单一 gold 跨度会低估模型能力，评估应允许同义证据（NAACL 2025）。因此，AI 预标注适合做初稿，但证据与引用仍需核验。

## 5. 本文定位

本文不以刷新 ABSA 抽取 F1 为目标，而是在 ASAP 与电商评论上实现分类体系参数化的抽取—验证—修复流水线，并把验证从三元组层延伸到 claim 层：
- 抽取器的方面类别集合由运行时 taxonomy 指定；
- 验证器同时检查"证据是否为原文连续子串"与"证据是否支持方面/极性"，并把拒绝拆成两类；
- 聚合报告中的每条结论必须引用 review_ids，并用 claim 级 groundedness 与 attribution 两级指标衡量无支撑结论；
- 对未通过核验的 claim 做定向修复，量化修复前后的归因支持率变化。

与 PASTEL 用 LLM 裁判做候选剪枝不同，我们关注的是中文评论场景下的证据约束与报告级归因，并公开报告负面结果（如 LLM 零样本弱于 TF-IDF、few-shot 无增益）。

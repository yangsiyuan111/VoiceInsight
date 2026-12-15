# VoiceInsight：基于多智能体验证与证据归因的可信客户之声分析
## 项目设计（研究/工程项目）

> 说明：本文是最初的研究设计稿（2026-12-13）。后续扩展（CRA、100 条人审、judge 稳健性、3C、Rerank-Repair、三个 GPU 深度实验）见 [`PROJECT_WORKLOG.md`](PROJECT_WORKLOG.md)；最终数字以 [`NUMBERS.md`](NUMBERS.md) 为准。

### 1. 问题与动机
大语言模型可以快速从海量用户评论中生成"洞察"，但生成结果常常缺乏可核验的依据：
- 抽取的方面/观点可能并不在原文中（幻觉）；
- 即使证据来自原文，也可能不足以支撑所声称的方面或极性；
- 聚合报告中的结论可能没有引用，或引用的评论并不支持该结论。

本项目把问题从"能不能分析评论"推进到"分析结果可不可信、能不能追溯到原文"。

### 2. 研究问题
- RQ1：单次 LLM 抽取的方面级观点中，有多大比例无法通过"原文证据 + 方面/极性一致性"核查？
- RQ2：抽取 → 验证 → 修复的智能体流水线，能否在可控成本下提升方面级质量与证据合法性？
- RQ3：在聚合洞察报告中，强制引用 review_id 能否提升结论的可归因性？被引用评论真的支持结论吗？

### 3. 数据
- 定量评测：**ASAP**（Meituan-Dianping, NAACL 2021），4,940 条人工标注的中文餐厅评论测试集，18 个方面类别，极性 pos/neutral/neg，共 28,362 条方面-极性标签。
  - 论文：Bu et al., "ASAP: A Chinese Review Dataset Towards Aspect Category Sentiment Analysis and Rating Prediction", NAACL 2021.
  - 仓库：https://github.com/Meituan-Dianping/asap （遵循仓库 LICENSE）
- 系统演示与文档级情感实验：online_shopping_10_cats（清洗后 62,774 条），冻结 70/15/15 划分（43,876 / 9,402 / 9,403），随机种子 42。
- 外部验证（可选）：ChnSentiCorp 12,000 条。

### 4. 方法
1. **抽取智能体**：输入评论 + 运行时分类体系（taxonomy），输出 JSON 三元组 `(aspect, polarity, evidence)`；要求 evidence 为原文连续子串、每个方面最多一次。
2. **验证智能体**：
   - 程序化检查：evidence 是否为原文连续子串；
   - 语义检查：证据是否支持该方面、是否支持该极性（一次调用批量核查一条评论的全部三元组）。
3. **修复智能体**：对未通过的三元组，带上验证反馈重新抽取，最多 2 轮；仍不通过则丢弃。
4. **聚合与报告**：按品类汇总方面统计与代表性证据，生成 6-10 条 claims，每条 claim 必须引用 1-3 个 review_id。
5. **claim 级核验**：
   - groundedness：claim 是否能由给定统计与证据池直接支持；
   - attribution：被引用的评论原文是否直接支持该 claim。

### 5. 实验设计
| 实验 | 配置 | 说明 |
|---|---|---|
| 文档级情感 | TF-IDF+LR / BERT 微调 / Qwen3-8B zero-shot / few-shot | 同一 2k 冻结子集与全测试集 |
| 方面级（ASAP） | single_pass / verify_only / evidence_only / full | 同一 4,940 条测试集，18 类 taxonomy |
| 报告 2×2 | 未验证/已验证 × 无引用/有引用 | 电商 9 品类共 882 条评论、36 份报告、317 条 claim |
| 消融 | 去掉验证、去掉修复、仅证据检查、修复轮数 | 量化各组件贡献 |
| 成本 | LLM 调用次数、token、延迟 | 本地 vLLM，无外部 API 费用 |

### 6. 指标
- 方面识别：Precision / Recall / F1（以 (review, aspect) 对为单位）
- 极性：匹配方面上的 accuracy
- 三元组：宽松 F1（方面+极性）/ 严格 F1（含证据匹配）
- 证据合法性：预测 evidence 为原文连续子串的比例
- 报告：grounded rate、citation rate、citation id valid rate、attribution support rate
- 统计：bootstrap 95% CI；McNemar 检验（分类）

### 7. 威胁与局限（诚实声明）
- ASAP 为餐厅域，系统演示为电商域；跨域迁移需谨慎解读。
- ASAP 不含 evidence 跨度，证据质量只能做程序化子串校验，无法与人工证据标注比对。
- claim 核验使用 LLM judge，可能存在判官偏差；样本量有限。
- 验证器与抽取器同属 Qwen3-8B，存在同源偏好；未做跨模型验证。
- 报告生成实验按品类聚合，结论不代表所有品类。
- BERT 在 CPU 上训练，训练子集与轮次受算力限制，报告中如实标注。

### 8. 分工（答辩用，需与实际贡献一致）
- 组员 A：选题提出、产品概念与 NoCode 原型、数据集与标注规范初稿。
- 组员 B：需求评审、文献与展示材料协助。
- 本人（David）：数据管线、方法实现、全部实验、系统开发、报告撰写。
- 说明：本项目的代码实现与实验由本人完成；AI 编程助手用于辅助实现与代码审查，所有实验均真实运行、结果可在服务器复现。

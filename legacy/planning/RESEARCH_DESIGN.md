# VoiceInsight 研究设计（RESEARCH_DESIGN）

## 1. 研究问题回顾

**RQ**：在电商用户评论分析场景中，不同 NLP 方法在情感分类任务上的表现有何差异？大语言模型能否在减少人工标注成本的同时，提高细粒度用户观点识别能力？

本文档将 RQ 拆解为可执行的实验设计。**所有结论以实际运行结果为准。**

## 2. 实验组设计

| 组别 | 方法 | 输入 | 是否需要训练 | 标注需求 |
|------|------|------|--------------|----------|
| A | TF-IDF + Logistic Regression | 文本 | 是（很快） | 有监督标签（训练/验证/测试） |
| B | BERT 微调（bert-base-chinese 或 chinese-roberta-wwm-ext） | 文本 | 是（CPU 慢/GPU 快） | 同 A，完全相同划分 |
| C | LLM Prompt 分类（zero-shot 与 few-shot 两个子组 C0/C1） | 文本 + Prompt | 否 | 仅需测试集标签（评测用） |
| D | ABSA 方面级分析（词典/规则 + LLM 抽取） | 文本 | 否 | 小规模人工标注基准 |

### 公平性约束
- A、B、C 在**同一测试集**上评测，测试集在所有实验开始前固定并冻结
- 统一三分类：pos / neg / neutral（若数据集只有二分类，则统一二分类并在报告中说明）
- LLM 不得接触测试集之外的任何 gold 标签（避免标签泄漏）
- 每个实验记录：随机种子、超参、数据版本、代码 commit、运行时间、（LLM）成本

## 3. 评价指标

### 3.1 文档级情感分类（A/B/C）
主指标：
- **Accuracy**
- **Macro-F1**（主指标，应对类别不平衡）
- 各类别 Precision / Recall / F1
- **混淆矩阵**（必附图）

辅助指标：
- A/B：训练与推理耗时（CPU/GPU 分开记录）
- C：平均单条调用成本与 Token 用量、**从零到可用所需人工标注条数**（A/B 为全部训练集，C 为 0 或 few-shot 样例数）
- C0 vs C1：few-shot 带来的增量（如有）

### 3.2 ABSA（D 组）
对人工标注基准评测：
- **方面识别**：Precision / Recall / F1（以 (review, aspect) 对为单位）
- **方面级情感**：对识别正确的 (review, aspect) 对计算情感 Macro-F1
- **完整三元组 F1**：(aspect, polarity, evidence) 全对才算正确（严格模式），另附宽松模式（忽略 evidence）
- 覆盖率：多少比例的评论成功抽取出至少一个方面

### 3.3 统计显著性
- A/B/C 主对比使用 **McNemar 检验**（同一测试集上的预测差异）
- 报告 p 值与 95% 置信区间（Accuracy 的 bootstrap 置信区间，1000 次重采样）

## 4. 实验协议（可复现性）

### 4.1 数据划分
- 固定划分：train 70% / val 15% / test 15%，按 `train_test_split(random_state=42, stratify=label)` 生成
- 划分结果保存为 `data/interim/split_seed42.csv`，之后**任何实验不得重新划分**
- LLM few-shot 样例只从 train 中选取，人工挑选后在报告中列出全部样例原文

### 4.2 超参设置（初始值，可在 val 上调整，禁止在 test 上调参）

| 组 | 超参 |
|----|------|
| A | TF-IDF: max_features=20000, ngram=(1,2), min_df=2；LR: C=1.0, class_weight=balanced |
| B | lr=2e-5, batch=16( CPU 可降为 8), epoch≤3 + 早停(patience=1), max_len=128, seed=42 |
| C0/C1 | temperature=0, max_tokens=128, prompt 版本固定（见 prompts/），few-shot k=5 |
| D | 维度词表见 5.2 节；LLM 抽取 temperature=0 |

### 4.3 复现要求
每个实验脚本满足：一条命令即可复跑
```bash
python scripts/train_tfidf_lr.py --seed 42 --out results/exp_a.json
```
- 结果写入 `results/`（指标 json + 预测明细 csv）
- `results/exp_*.json` 中必须包含完整 config，保证"数据+代码+种子"三位一体可复现
- LLM 实验同时输出缓存命中说明：若 API 停服，凭缓存文件仍可复算指标

## 5. ABSA 小规模人工标注方案

### 5.1 标注目标
构建一个**仅用于评测**的方面级基准（不用于训练），规模控制在课程项目可承受范围：
- 从 test 集抽样 **300 条**评论（按情感分层：pos/neg/neutral 各约 100 条，比例随测试集实际分布调整并记录）
- 每条由 2 名标注者独立标注，分歧仲裁后形成 gold

### 5.2 维度体系（初版 7 类 + OTHER，标注中可修订但需记录版本）

| 维度 | 定义 | 例 |
|------|------|----|
| quality 质量 | 商品本身品质、做工、耐用性 | "用了两周就坏了" |
| price 价格 | 价格、性价比 | "这个价很值" |
| logistics 物流 | 快慢、包装运输 | "三天就到了" |
| service 服务 | 客服态度、售后 | "客服很耐心" |
| appearance 外观 | 颜值、设计 | "颜值超高" |
| authenticity 真伪/正品 | 正品疑虑、假货 | "怀疑是假货" |
| experience 使用体验 | 使用感受、易用性 | "上手很方便" |
| OTHER | 以上都不是时标注并给出建议命名 | — |

### 5.3 标注规范要点（写入 annotations/guidelines.md）
1. 一个方面在一条评论中最多记一次，取多数极性；同一方面两种极性并存时标为 mixed→ 记为 neutral 并在备注注明
2. 情感三分类：pos / neg / neutral（无明确倾向算 neutral）
3. evidence 必须是原文连续子串，不超过 30 字
4. 隐式方面（如"挺好的"未指明对象）：若指代商品整体记 quality，无法判断记 OTHER+备注
5. 反讽：按真实倾向标注，标注规范中给出示例（如"真是'太好了'，三天就坏"→ quality/neg）

### 5.4 标注质量检验
- 双人独立标注 → 计算 **Cohen's Kappa**（方面识别）与情感标签一致率
- Kappa ≥ 0.6 才作为 gold；否则修订规范后重新标注分歧子集
- 仲裁：两人分歧由第三人对（或讨论一致）后定稿，仲裁记录留档

### 5.5 标注成本记录
记录每人每小时标注条数与总工时——这是回答 RQ 中"标注成本"问题的一手数据。

## 6. 预期交付的实验产物清单

| 产物 | 位置 |
|------|------|
| 实验 A 报告 | results/exp_a.json + 报告章节 |
| 实验 B 报告 | results/exp_b.json |
| 实验 C0/C1 报告 | results/exp_c0.json, exp_c1.json |
| ABSA 评测报告 | results/exp_d.json |
| 标注基准 | data/annotations/absa_gold_v1.csv |
| 汇总对比表 + McNemar 结果 | results/comparison_summary.json |
| 全部 Prompt 与版本 | prompts/ |

## 7. 反编造条款

1. 本文档不含任何"预期结论"；实验结果只在真实运行后写入 `results/` 与最终报告
2. LLM 组若表现优于 A/B，需额外报告：few-shot 样例选择过程的偏差、缓存与成本；若表现更差，如实记录并分析失败样例
3. 所有对比表中空缺的实验必须显示"未运行"，不得留白或推测填充

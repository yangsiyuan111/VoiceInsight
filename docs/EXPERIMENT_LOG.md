# 实验日志（持续更新）

> 历史日志：按时间记录，部分早期数字（5 品类、77.8%、p=0.0039 等）已被最终 9 品类结果取代。**最终数字以 `docs/NUMBERS.md` 为准。**

## 2026-12-13

### 环境与数据
- 服务器 venv：`/home/jsjb/data/nlp_final/venv`（复用 proj-env torch 2.9 + transformers 4.57）
- online_shopping_10_cats：清洗后 62,774 条；划分 43,876 / 9,402 / 9,403（seed=42，stratified）
- 2k LLM 评测子集：按品类分层
- ASAP：4,940 条 test，28,362 条方面-极性标签，18 类
- ChnSentiCorp：12,000 条备用

### 已完成实验
1. TF-IDF (char 1-3 gram, C=2.0) + LR：test Macro-F1 0.9336，2k 子集 0.9323
2. Qwen3-8B zero-shot：2k 子集 Macro-F1 0.8847；few-shot (k=6)：0.8827
3. 电商 ABSA 300 条样本：single_pass 489 tripled；verify_only 451/38 rejected；full 429/59 rejected；evidence_only 482/6 rejected
4. 电商 500 条报告样本：single_pass 847 triples；full 819 accepted / 19 rejected
5. 报告 2×2（5 品类）：20 份报告；faithfulness 评测完成（见 results/faithfulness_eval.json）
6. claim 级核验 + 修复实验：运行中
7. BERT-base CPU 微调：训练中（15k 样本 × 2 epoch）
8. ASAP 单次抽取：运行中（4,940 条），之后自动排队 verify_only / full / evidence_only

### 运行中的后台任务（nohup）
- ASAP 配置队列
- BERT 训练
- claim repair

### 复现命令
见 README.md。

## 2026-12-13 17:22 更新

### ASAP 单次抽取（4,940 条）完成
- 耗时 1,685.7s（12 并发，本地 vLLM Qwen3-8B）
- 抽取三元组 23,150；证据子串合法率 98.97%
- 方面 P=0.7398 / R=0.6036 / F1=0.6648
- 匹配方面上的极性准确率 0.6903
- 三元组宽松 F1 = 0.4589
- 误差观察：模型极少预测 neutral（仅 563 次，而 gold neutral 有 7,026 条）；
  gold neutral 被大量预测为 neg(2,431) 或 pos(1,610)，是主要的极性错误来源。

### claim 级核验+修复（修正后）
- verified_cited：attribution 77.8% → 86.7%（45 claims，修复 4、退化 0，McNemar p=0.125）
- unverified_cited：attribution 74.5% → 85.1%（47 claims，修复 5、退化 0，p=0.0625）
- 合并 92 条：修复 9、退化 0（p=0.0039）
- groundedness：verified_cited 91.1% 不变；unverified_cited 87.2% → 93.6%

### 文献调研完成
- 32 篇论文，四主题；整理为 docs/RELATED_WORK.md + references.bib

### 仍在运行
- ASAP verify_only（排队中自动启动）→ full → evidence_only
- BERT CPU 微调

## 2026-12-13 17:58 修正与补充

### 修复流水线 bug
- 问题：验证循环每轮覆盖 `accepted`，导致进入修复的评论丢失第一轮已通过三元组。
- 修复：改为累积 `accepted_all`；已重跑 ASAP full/evidence/strict、电商 full、报告 2x2 与 claim 修复。
- 影响：ASAP full accepted 19,795 → 22,775；相关指标已更新。

### 修正后 ASAP 四组（4,940）
| 配置 | P | R | F1 | 极性 | 宽松三元组 F1 | 证据合法率 |
|---|---|---|---|---|---|---|
| 单次抽取 | 0.7398 | 0.6036 | 0.6648 | 0.6903 | 0.4589 | 98.97% |
| 抽取+验证 | 0.7480 | 0.5887 | 0.6589 | 0.6987 | 0.4604 | 100% |
| 仅证据检查+修复 | 0.7403 | 0.5995 | 0.6625 | 0.6912 | 0.4579 | 100% |
| 完整验证+修复 | 0.7442 | 0.5973 | 0.6627 | 0.6960 | 0.4612 | 100% |

### Strict 验证器（500 子集）
- 拒绝率 15.3%，拒绝精确率 83.2%，错误召回率 26.1%
- P=0.7826 / R=0.5764 / F1=0.6639 / 宽松三元组 F1=0.4819

### 正在补充
- 4 个额外品类（酒店/计算机/蒙牛/热水器）的电商报告样本，用于扩大 claim 级实验样本

## 2026-12-13 18:04 最终报告实验（9 品类，882 条）

- 报告：36 份（9 品类 × 4 条件），共 317 条 claims；有引用条件共 169 条。
- groundedness：未验证无引用 79.5%（62/78）；未验证有引用 83.3%（70/84）；
  验证无引用 77.1%（54/70）；验证有引用 87.1%（74/85）。
- 引用支持率（修复前）：未验证 70.2%（59/84）；验证 75.3%（64/85）。
- claim 修复：
  - 未验证：70.2% → 78.6%（修复 7、退化 0，p=0.0156）
  - 验证：75.3% → 78.8%（修复 4、退化 1，p=0.375）
  - 合并 169 条：修复 11、退化 1，p=0.0063
- 逐品类配对统计见 docs/CLAIM_REPAIR_STATS.md。

## 2026-12-13 19:45 BERT 完成

- 模型：bert-base-chinese，CPU（14 核），15,000 条训练样本，2 epoch，训练 10,754.6s
- 验证集 macro-F1：epoch 1 = 0.9322，epoch 2 = 0.9377（取最优）
- 测试集（9,403）：Accuracy 0.9420，Macro-F1 **0.9420**
- 2k 子集：Accuracy 0.9410，Macro-F1 0.9408
- 结论：BERT 微调 > TF-IDF（0.9336）> Qwen3-8B zero-shot（0.8847）

## 2026-12-13 21:00 GPU：faithful claim repair

- 合成数据：4,468 条未参与真实报告的电商评论（9 品类 × 500，热水器 468）；450 个 100 条评论 pack；450 个合成报告；18,446 条 (claim, review) 对（train/val/test = 12,799/2,572/3,075；正/负 = 7,874/10,572）。
- GPU 窗口：停 `vllm-jiesujiban.service`，训练 BERT + RoBERTa cross-encoder（每个 87.1s，batch 32，max_len 384，bf16），随后 `systemctl start`；vLLM `/v1/models` 200，显存回到 22.5GB，jiesuban 端口 302/200。停机约 4 分钟。
- 合成 held-out：BERT acc 0.9889 / F1 0.9869 / AUC 0.9978；RoBERTa acc 0.9763 / F1 0.9721 / AUC 0.9946。
- 真实 169 条有引用 claim：
  - LLM 整体归因：原始 72.8%（123/169）；LLM 重选 72.8%（10/10，p=1.0）；CE 替换 43.8%（55/6，p<1e-10）；仅改写 71.6%（9/7，p=0.80）；引用增补 74.6%（1/4，p=0.375）。
  - BERT 原子归因：原始 78.7%；LLM 重选 84.6%（1/11，p=0.006）；CE 替换 91.7%（0/22，p<1e-6）；仅改写 75.7%；引用增补 91.7%。
  - RoBERTa 原子归因复现：原始 82.2%；LLM 重选 87.0%；CE 替换 92.9%；仅改写 80.5%。
  - Judge 一致性：LLM vs BERT κ=0.103，vs RoBERTa κ=0.095。
  - 引用精确率（BERT）：原始 0.597；LLM 重选 0.614；仅改写 0.609；引用增补 0.661；CE 替换 0.917（按构造，非公平对比）。
  - 反馈改写（46 条原始不支持）：修复 8 条（17.4%，0/8，p=0.0078），无 drop；长度比 0.98，方面 Jaccard 0.866，43.5% 文本不变；样例存在收窄/弱化。
- 结论：原 +7–8pp 主要来自带反馈的 claim 改写，而非换引用；纯引用动作在原 judge 下不提升；推荐“增补而非替换”+ 双 judge 协议。详见 docs/FAITHFUL_REPAIR.md。
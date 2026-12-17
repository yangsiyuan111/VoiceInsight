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

## 2026-12-14：CRA、人审与 GPU judge/修复升级

> 本阶段开始项目进入持续迭代（**未冻结**）；完整台账与文件索引见 `docs/PROJECT_WORKLOG.md`。以下为时间线摘要，规范数字见 `docs/NUMBERS.md`。

### CRA pilot + 第一批人审 A
- 169 条 cited claim × 4 扰动（P1 remove / P2 replace / P3 paraphrase / P4 weaken），Qwen / BERT CE / RoBERTa CE 打分；`judge_scores.jsonl` 845 行（844 有效）。
- 自动结果：Qwen evidence break 41.9% vs wording break 6.5%；BERT 31.6% vs 2.3%；RoBERTa 32.4% vs 1.4%；P4 弱化 fix 在 Qwen 21.7%、CE 5.6%/6.7%。
- 人审 A：50 claims / 250 判断；strict/lenient original 50.0/90.0；Qwen strict κ 0.423、lenient 0.290；P4 strict-no 人审 0/5（lenient 1/5）。
- 结论：不是简单“证据 vs 措辞”；证据移除可检出，同义改写稳定，P4 修复是 judge-dependent。详见 `research/cra_pilot/CRA_PILOT.md`、`docs/HUMAN_AUDIT.md`。

### GPU judge 稳健性
- 训练 10 个 cross-encoder（BERT×3 seeds、RoBERTa×3 seeds、RoBERTa-large×2、hard-neg×2）+ 3 种集成；模型存服务器 `results/models/gpu_upgrade/`。
- 种子 strict κ：BERT 0.250–0.332、RoBERTa 0.247–0.288、large 0.256、full ensemble 0.268、Qwen 0.423。
- 结论：种子噪声不可忽略；集成降方差但未解决 strict/partial 错配。详见 `research/gpu_upgrade/docs/GPU_JUDGE_ROBUSTNESS.md`。

### 3-class partial-aware judge
- 3C RoBERTa：A claim-level 5-fold OOF QWK 0.501、partial 46.4%、strict κ 0.395、lenient κ 0.404；B 外部 QWK 0.534、partial 60.2%、strict 0.304、lenient 0.671（Qwen B QWK 0.607 / strict 0.601 / lenient 0.393）。
- 结论：3C 是 partial/lenient 校准层，不替代 Qwen strict。详见 `PARTIAL_JUDGE.md`、`PARTIAL_JUDGE_B.md`。

### 第二批人审 B 与合并 100 条
- B 50 新 claims / 250 判断（按 Qwen 分层 29 支持 / 21 不支持）；合并 100/500。
- 合并 strict/lenient：original 53.0/91.0；P1 23.0/62.0；P2 27.0/67.0；P3 53.0/91.0；P4 47.0/92.0。合并 κ：Qwen strict 0.519 / lenient 0.339；RoBERTa 0.185 / 0.399；P4 strict-no 0/9。
- 结论：Qwen 更贴 strict、CE 更贴 lenient；P4 弱化未获人审确认。详见 `research/cra_pilot/docs/AUDIT_B.md`。

### C 真实硬负样本 verifier
- 合成 train 12,799 + A 50 条人审 pairs（strict 245 / lenient 460，human no 权重 2.5）；B 外部 50 条。
- 结果：strict κ 最高 0.1519、lenient κ 最高 0.5075；未超过 Qwen strict/3C lenient，mixed/negative。详见 `C_HARDNEG.md`。

### Checklist + 自一致性 + 多视图校准（D）与 per-version
- 100 条人审（500 行）、4 项 checklist × N=5、A OOF stacking、B 外部。
- 预注册主模型 `stack_qwen3c_check`：B QWK 0.641、partial 58.0%、strict 0.480、lenient 0.601、ECE 0.039；simple `Qwen+3C` 融合 B QWK 0.728 但 A OOF 0.468 / ECE 0.143（batch-sensitive）。
- Per-version：融合收益不在 P1（非 P1 exact +17pp），strict 未胜 Qwen。详见 `CHECKLIST_STACK.md`、`CHECKLIST_STACK_PER_VERSION.md`。

### Rerank-Repair 与 B 盲审
- 169 claims → 4 策略 ×2 采样（1,352 次 Qwen 调用）→ 1,081 候选 / 2,117 pair；10 CE + 3C(A-only) + Qwen 多视图 + drift guard 选择。
- B 50 claims / 85 改动候选盲审：original strict 56.0% → primary 64.0%（+8.0pp，4 修复/0 退化，McNemar p=0.125；bootstrap CI [+2,+16]pp）；strict & preserved 60.0%（3/1）；single_shot 52.0%（1/3）；CE-only 56.0%（3/3）。
- 结论：方向为正但样本小、同批 claim/同一标注者，不宣称 SOTA。详见 `RERANK_REPAIR_AUDIT.md`。

## 2026-12-15：三个 GPU 深度实验与集成

### 实验 1：3C-Qwen3-LoRA 序数 partial-aware 8B judge
- Qwen3-8B 4-bit QLoRA + CORAL 2-logit；4,000 合成 pair 预训练 1 epoch + A 250 行 3 epoch；2 seeds；A 5-fold OOF、B 外部；总耗时约 40.0 min。
- A OOF：QWK 0.5461、strict 0.3291、lenient 0.6348、partial 50.9%；B：QWK 0.5236、strict 0.3410、lenient 0.5621、partial 67.0%（59/88，最高）。
- vs Qwen B：strict Δ −0.2604 [−0.4858,−0.0254]；vs 3C 全部 CI 跨 0。结论：mixed/negative，不替代 Qwen strict。详见 `LORA_JUDGE.md`。

### 实验 2：评论注入鲁棒性 + 对抗验证器
- 281 行（yes 203 / no 78）×4 类攻击 + clean；Qwen base/hardened、base CE、10-judge mean、对抗微调 BERT/RoBERTa。
- Qwen base clean 84.0% → direct 12.5%（flip 85.2%）；hardened clean 89.0% / direct 54.4%；10 CE mean 74.4%→74.1%（flip 0.5%）；adv BERT/RoBERTa flip 0.0%；合成 test acc 0.9915。
- 结论：LLM judge 可被评论内指令劫持；hardened 不充分；CE/对抗微调更稳（多引用 max 也会稀释攻击）。详见 `INJECTION_ROBUST.md`。

### 实验 3：ORPO 单次修复策略蒸馏
- 119 claims / 248 对（chosen = A-only 主选择器修复，rejected = 原 claim/低分/guard fail）；B 50 留出；Qwen3-8B 4-bit QLoRA + ORPO（λ=0.2, lr=1e-4, 1 epoch, max_len=2048）；训练 498.7s，总 731.5s。
- B 生成：relaxed JSON 50/50（100%）；严格单 JSON 34/50（68.0%）；改动 34；guard 通过 32 / 违规 2。
- 已有 B 人审 135 候选偏好排序 21/31=67.7%（strict yes & preserved vs 其他）、16/27=59.3%（strict yes vs 其他）。
- 自动代理：10 CE 0.7944→0.8123（Δ +0.018，11/12/27）；Qwen supported 58.0%→56.0%（3/4）。
- **后续 v2 + 盲审更新（2026-12-15）**：v2 加 stop@first JSON 后严格单 JSON 50/50，改动 33、guard 违规 2；新增 33 条改动候选盲审：overall strict 56.0%→46.0%（−10.0pp；1 修复/6 退化；McNemar p=0.125），strict&preserved 同为 46.0%，preserved 97.0%；4 个百炼远程 judge 面板（DeepSeek/qwen-plus/Kimi/Qwen3.8-flash）均无显著支持率提升（qwen-plus +2pp、2/1；其余持平或略降）；仅 10 CE v2 +0.025 且与选择器同源。结论：格式成功但内容为负，不能替代 Rerank-Repair。详见 `ORPO_REPAIR.md`。

### Rerank-Repair 新鲜 claim 复验（P1）
- 从剩余 69 条未人审 cited claim 分层抽 50 条（42 改动、8 未改动）；original/primary 随机 A/B 同时盲审。
- fresh 50：strict 39/50=78.0% → 40/50=80.0%（+2.0pp；3 修复/2 退化；McNemar p=1.0；CI [−6,+12]pp）；strict&preserved 78.0→78.0%（3/3）；preserved 41/42=97.6%。
- 合并 B+fresh（n=100）：strict 67.0→72.0%（+5.0pp；7/2；p=0.18；CI [0,+11]pp）；strict&preserved 67→69%（6/4）。B 的 +8pp 未被独立复现；只有 ce_add 在 fresh 16 条一致正向（68.8→87.5%，3/0）。详见 `RERANK_REPAIR_FRESH_AUDIT.md`。

### P2 多视图选择性审计（Selective Audit）
- 视图：Qwen binary + 3C RoBERTa + 10 CE + 百炼 3 模型 panel；A 250 行校准（claim-level OOF），B 250 行与 fresh 92 行外部测试。
- B：p2_stack exact 0.792（vs Qwen 0.576；Δ+0.216，CI [+0.076,+0.352]）、strict κ 0.656、lenient κ 0.850、partial R 0.864；fresh：exact 0.837（vs 0.793）、strict κ 0.584。
- risk–coverage 50% 覆盖：B exact 0.840 / strict 0.864；fresh exact 0.978 / strict 0.978；100% 覆盖分别 0.792/0.832、0.837/0.848。
- 百炼 binary strict 更强（B 0.892/κ .784；fresh 0.880/κ .596）；fresh 增益不显著/类别不均衡；不宣称 SOTA。详见 `SELECTIVE_AUDIT.md`。

### 集成与交付
- 报告新增 7.12（7.12.1–7.12.3）与表 17–19，原 7.12/7.13 顺延为 7.13/7.14；中英文摘要、结论、局限更新。
- PPT 新增 backup 21–24（总 24 页）；QA 增至 23 题；NUMBERS 新增 4i–4m；README/讲稿/排练清单同步。
- 最终报告 39 页（含第 0 节执行摘要与 7.16；`docs/report_ccf.pdf`）；`slides.pptx` 25 页；`scripts/87_check_project.py` 检查通过。
- 所有 GPU 任务结束后已恢复并验证 vLLM（active / HTTP 200 / 显存约 22.5GB / jiesujiban 端口 302）。
## 2026-12-16：短板修复（预注册、盲审包 V2、Fresh2、外部基线、公开复算）

### 预注册与盲审包 V2
- 先写预注册 `docs/PREREGISTRATION_FRESH2.md` 并提交；主终点 H1 = Fresh2 100 claims × 5 版本 `p2_stack` 3-class exact accuracy > Qwen binary 代理，claim-clustered 10,000 次配对 bootstrap（seed=42，95% CI 不含 0）；次要终点 3 个 McNemar（Holm）、risk–coverage、preserved、per-version；thresholds 仅在 A 校准。
- `scripts/136_make_blind_audit.py` 生成匿名 5 版本盲审包（slot `original`/`v1..v4` 随机；`audit_key.json` 仅服务器；不含 P1–P4 名称/judge/旧标签）：
  - `second_ab` 100 claims（A50+B50）/500 行/700 判断；`second_ab_50` 50 claims（A27+B23）/350 判断；
  - `census_remaining` 69 claims/344 行（1 条无效 P4 略去）/481 判断；合并 A/B 可覆盖 169 条全量 census；
  - `fresh2_primary` 与 `fresh2_second` 100 claims/500 行/700 判断（同 slot 映射、不同 localStorage 键）。
- `137_analyze_second_annotator.py`（IAA：strict/lenient κ、3-class QWK、聚类 bootstrap、分歧表、census 合并）与 `146_reevaluate_second_labels.py`（第二标签对 B 的 P2 敏感性复评）已写好；146 用“第二标签=原标签”合成测试验证（overlap 115 行/23 claims、agreement 1.0、两套指标完全一致）。
- 本地 HTML 副本：`C:\Users\朱润燊\Desktop\nlp小组期末\audit_packages_v2\`；说明：`docs/AUDIT_PACKAGES_V2.md`。

### Fresh2 语料（预注册确认集）
- 来源 val+test（18,805）排除原报告 882、synth 4,468、claim pool 188 → 16,743 候选；seed 20261217；9 品类 × 8 packs × 24 条 = 72 packs / 1,728 评论（含新品类洗发水；热水器候选 <24 跳过）。
- full 流水线：2,729 accepted / 106 rejected，517.9s；72/72 报告解析成功 → 685 cited claims（9.51/报告；过滤 8 个无效引用 id）；seed 20261218 分层抽 100 claims；P3/P4 valid 100/100；500 版本行；盲审包 `fresh2_primary`/`fresh2_second`。

### Fresh2 自动评分与闭源端到端基线
- Qwen binary：500 行 319 supported（0 unparseable）；original 82/100、P1 42/100、P2 41/100、P3 75/100、P4 79/100。
- 百炼 3 模型面板：500 行×3 全部有效；支持率 DeepSeek-v4.1-flash 0.630、qwen3.8-flash 0.660、Kimi-k3.1-pro 0.574（含扰动行，非人审）。
- 闭源端到端基线（同 72 packs ×24 原始评论 → 同 JSON schema；72/72 解析成功，0 无效引用 id）：DeepSeek 700 claims / qwen3.8-flash 523 / Kimi 687；同一 Qwen attribution judge 自动支持率 95.14% / 93.69% / 95.20%；token 132,649 / 146,164 / 128,604。本地 full 流水线 685 claims 同 judge 76.50%（Wilson 73.18–79.52%）；claim 均长 24.0 vs 44.0–56.6 字；限定词比例 75.6% vs 29.8–43.2%。**注意**：自动代理、非人审；输入与 prompt 不同、claim 不配对，不能直接推出“闭源模型更好”。
- 3C RoBERTa（A-only，seeds 42/43）+ 10 CE 特征：CPU 完成（避免停止共享 vLLM；CE 1822.2s、3C 2117.4s）；500 行全部有效，ce_mean_avg 0.6411、three_p_yes_avg 0.3556；31 行无有效引用 → CE=0；结果写入 `results/fresh2/raw/p2_fresh2_rows.jsonl` 与 `results/fresh2/fresh2_feature_stats.json`；与 500 个百炼三模型预测对齐（missing=0）。

### 报告与公开复算
- 报告新增第 0 节执行摘要并重建 → 36 页（后续新增 7.16 后最终 39 页、表 25、参考文献 30）；`docs/EXECUTIVE_SUMMARY.md` 一页版。
- `scripts/145_verify_headline_numbers.py`：134 项 headline 数字断言全部通过；`tests/test_metrics.py` 10 个单测通过；`.github/workflows/smoke.yml` 跑单测 + 数字复算。
- 待办：收齐 Fresh2 / 第二标注者 / census 人审标签后运行 137、143、146，并更新报告/PPT/NUMBERS。

### 2026-12-16 晚：盲审回收 → Fresh2 预注册确认 / 第二标注者 IAA / 169 census（全部更新）

- 回收 4 份盲审 CSV 并校验覆盖（missing=0 / extra=0 / 重复 key=0 / support 空白=0）：Fresh2 第一标注者（支持 284/部分 139/不支持 77）与第二标注者（yes 344/partial 81/no 75）各 100 claims×5=500 行；A/B 50 条第二标注者 250 行（yes 136/partial 78/no 36）；census 剩余 69 条 344 行（支持 184/部分 127/不支持 33，1 条无效 P4 略去）。中文标签增加映射（支持/部分支持/不支持；保持/改变了）。
- 修复 143 的 McNemar/κ 传参 bug（此前把 correctness bool 当 label 传给 mcnemar/kappa；已改为预测类/严格预测 bool）并重跑。
- **Fresh2 主分析（第一标注者，预注册）**：H1 Δexact = +0.0420，claim-clustered 95% CI [−0.0380, +0.1220]（10,000 bootstrap，seed=42）→ **未确认**；行级 McNemar 102 vs 81，p=0.139。视图 exact / strict κ / strict acc / lenient κ / partial R / ECE：Qwen 0.632/0.522/0.770/0.436/0/0.368；3C 0.494/0.201/0.590/0.358/0.367/0.144；CE10 0.540/0.185/0.610/0.355/0/0.460；百炼 binary 0.676/0.548/0.786/0.570/0/0.324；p2_stack 0.674/0.498/0.748/0.659/0.612/0.057。secondary Holm 后均不显著；risk–coverage 50% 覆盖 exact 0.836 / strict 0.844 / lenient 0.992（Qwen one-hot 无排序，同覆盖率对比仅形式参考）。
- **第二标注者敏感性**：H1 Δexact = −0.0420 [−0.1300, +0.0420] 也未确认；p2_stack 显著低于百炼 binary（strict Δ −0.142 [−0.202,−0.082]、Δκ −0.232 [−0.334,−0.125]、exact Δ −0.108 [−0.188,−0.028]）与 Qwen strict（Δ −0.074 [−0.146,−0.002]）。
- **IAA**：Fresh2 exact 0.820 / strict κ 0.6459 [0.5323,0.7564] / lenient κ 0.9535 / QWK 0.8385 / preserved κ 0.8547；A/B 50 条 exact 0.860 / strict κ 0.8097 [0.6560,0.9361] / lenient κ 0.8194 / QWK 0.8640（A/B strict κ 均 0.8019）；preserved κ −0.0178（几乎全 yes，不稳定）。
- **P2 标签敏感性（B 子集 23 claims/115 行）**：stack−Qwen Δexact 原标签 +0.2435 [0.0609,0.4261] → 第二标签 +0.1304 [−0.0261,0.2957]（不显著）；百炼 binary strict 两标签均高于 stack（0.896/0.887 vs 0.809/0.800）。
- **169 条全量 census**：original strict 59.76% / lenient 94.08%；P1 29.59%/68.64%；P2 24.85%/71.60%；P3 60.36%/94.08%；P4 54.76%/94.64%（n=168）；剩余 69 条 original strict 69.6% vs 合并 A/B 53.0%（batch drift）。
- 文档更新：`docs/NUMBERS.md` 4o–4q、`research/fresh2/docs/FRESH2_CORPUS.md` §6、`FRESH2_CONFIRMATION*.md`、`research/second_annotator/docs/SECOND_ANNOTATOR_AND_CENSUS.md`、`docs/EXECUTIVE_SUMMARY.md`、`README.md`、`docs/PROJECT_WORKLOG.md`、报告 7.16（待重建）。

## 2026-12-17：为剩余两个短板准备盲审包（标签待回收，尚未运行分析）

- **A/B 剩余 50 条第二标注者包 `second_ab_rest50`**：`136_make_blind_audit.py` 新增 `--exclude-key`（排除 `second_ab_50` 已覆盖的 50 条），生成 A/B 剩余 50 条（A 23 + B 27）/ 250 行 / 350 判断（支持 250 + preserved 100）；本地 HTML 副本在 `audit_packages_v2/second_ab_rest50_audit_tool.html`，summary 录于 `results/second_annotator/second_ab_rest50_summary.json`。回收后与 `second_ab_50` 合并即可覆盖 A/B 100 条的第二标注者 IAA。
- **闭源端到端基线盲人审包 `baseline_primary` / `baseline_second`**：预注册 `docs/PREREGISTRATION_BASELINE_AUDIT.md`；按品类分层抽 40 packs（seed 20261219），每 pack 内从 4 来源（local_pipeline、DeepSeek-v4.1-flash、qwen3.8-flash、Kimi-k3.1-pro，seed 20261220）各抽 1 条 cited claim → 160 claims，匿名 A–D 打乱；每条只做三态支持判断（160 判断，~1–1.5h）。脚本 `scripts/148_make_baseline_audit.py`（生成，已验证 same mapping）与 `scripts/149_analyze_baseline_audit.py`（分析：各来源 strict/lenient 支持率 + Wilson CI、pack-clustered 配对 bootstrap 10,000 次、McNemar、自动 Qwen vs 人审一致率/κ；用合成标签跑通）。本地 HTML：`audit_packages_v2/baseline_primary_audit_tool.html`、`baseline_second_audit_tool.html`；summary：`results/fresh2/e2e_baseline/baseline_audit_package_summary.json`。
- 说明：此步不改变任何已有结论；用于检验“自动 Qwen judge 下闭源基线 93.7–95.2% vs 本地 76.5%”的差距在**人审**下是否仍存在，并补齐 A/B 100 条双标注。

### 2026-12-17 补：全量 census 上的 judge 评估与 CRA 敏感性（脚本 150，无新推理）
- 合并 A/B 100 + census 69 → 169 条全量标签（844 行 matched）：Qwen strict acc 0.744 / κ 0.4973 [0.4127,0.5799]、lenient κ 0.4044；BERT strict κ 0.170 / lenient 0.344；RoBERTa strict κ 0.167 / lenient 0.408。
- CRA 全量 census：人审 strict evidence break 0.594（n=202）vs wording break 0.010（n=101），P4 fix 0.029（n=68）；Qwen evidence break 0.419 vs wording break 0.065、P4 fix 0.217；BERT/RoBERTa 类似（证据断链远高于措辞变化，且 judge 对 P4 弱化的修复率远高于人审）。输出 `results/second_annotator/full_census_judge_eval.json` 与 `research/second_annotator/docs/FULL_CENSUS_JUDGE_EVAL.md`。

### 2026-12-17 续：second_ab_rest50 回收 → A/B 100 条双标注补齐；基线盲审 CSV 为空
- `second_ab_rest50_human_audit.csv` 回收：50 claims（A 23 + B 27）/ 250 行；yes 116 / partial 73 / no 61；preserved yes 100 / no 0；覆盖校验通过。
- rest50 单独 IAA：exact 0.840 [0.760,0.912]、strict κ 0.7797 [0.6501,0.8954]、lenient κ 0.8598 [0.7076,0.9706]、QWK 0.8739；分歧 40/250。
- **A/B 100 条合并（500 行，`scripts/151_combine_second_ab_iaa.py`）**：exact 0.850 [0.788,0.902]；strict κ **0.7963** [0.6968,0.8880]；lenient κ **0.8465** [0.7269,0.9418]；QWK **0.8714** [0.8115,0.9184]；分歧 75/500；A batch strict κ 0.7479 / lenient 0.8227；B batch strict κ 0.8410 / lenient 0.8676；per-version strict κ original 0.8174、P1 0.8448、P2 0.7728、P3 0.8174、P4 0.6648；preserved n=200 一致 0.935、κ −0.0093（几乎全 yes）。来源：`results/second_annotator/ab_rest50_iaa/agreement_report.json`、`ab100_iaa_combined.json`。
- `baseline_primary_human_audit.csv` 与 `baseline_second_human_audit.csv` 已上传到本地桌面目录，但两份均 **0/160 行有 human_support 标签**（空模板）；未做分析、未写入服务器/仓库；待第一/第二标注者实际标注后导出再运行 149。

### 2026-12-17 晚：闭源端到端基线盲人审完成（160 claims 双标注）
- 预注册 `docs/PREREGISTRATION_BASELINE_AUDIT.md`；两份标签 CSV 已回收：primary 160/160（yes 149/partial 8/no 3）、second 160/160（yes 146/partial 11/no 3）；覆盖校验 160/160 无缺失。
- **主分析（第一标注者）**：local_pipeline 30/7/3 → strict 0.750 [0.598,0.858]、lenient 0.925；DeepSeek 39/1/0 → 0.975 [0.871,0.996]；qwen3.8-flash 40/0/0 → 1.000；Kimi 40/0/0 → 1.000。配对 pack bootstrap：本地−基线平均 strict Δ **−0.2417** [−0.3833,−0.1083]，显著；vs DeepSeek Δ −0.225 [−0.375,−0.075]，McNemar p=0.0117；vs qwen3.8-flash/Kimi Δ −0.250 [−0.400,−0.125]，p=0.00195；lenient Δ −0.075 [−0.175,0.000]（p=0.25，不显著）。
- **第二标注者敏感性**：local 31/6/3=0.775；DeepSeek 1.000；qwen3.8-flash 0.925；Kimi 0.950；本地−基线平均 strict Δ −0.1833 [−0.325,−0.050] 显著；vs DeepSeek p=0.0039、qwen p=0.109、Kimi p=0.065。
- **IAA（160 claims）**：exact 0.9563 [0.925,0.988]、strict κ 0.6966 [0.4698,0.8823]、lenient κ 1.0、QWK 0.8251 [0.5814,0.9432]；分歧 7/160；local_pipeline 子集 exact 0.975/strict κ 0.931。
- 自动 Qwen 在同一 160 条：local 0.900 vs human strict 0.750（高估 +0.15）；DeepSeek 0.950 vs 0.975；qwen3.8/Kimi 0.950 vs 1.000；auto-human strict 一致率/κ：pipeline 0.85/0.50，基线 0.925–0.95/≈0（接近天花板）。自动 judge 在该样本上低估差距（5pp vs 人审 strict 24pp）；与全量自动 76.5% vs 95.1/93.7/95.2% 样本不同，不直接混比。
- 结论：人审确认基线在 citation support 上的 strict 优势真实存在，不是自动 judge 假象；边界：40 packs/来源、主分析单人、单一数据集、基线原始评论 vs 流水线聚合证据、prompt 不同、只评引用支持。
- 来源：`results/fresh2/e2e_baseline/baseline_audit_results.json`、`baseline_audit_results_second.json`、`baseline_iaa.json`，`research/fresh2/docs/BASELINE_AUDIT.md`、`BASELINE_AUDIT_SECOND.md`；脚本 `148`、`149`、`152`。

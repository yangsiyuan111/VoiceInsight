# VoiceInsight（TrustVoC）工作总览与实验台账

> 更新时间：2026-12-15
> 项目状态：**持续开发中（未冻结）**。本文件系统整理截至当前的全部技术工作、实验结果与证据链，方便后续继续迭代；所有对外的规范数字仍以 [`NUMBERS.md`](NUMBERS.md) 为准，各阶段细节见 `research/` 下的专题文档。

## 0. 当前快照

| 项目 | 当前状态 |
|---|---|
| 核心系统 | 抽取 → 验证 → 修复 → 带引用报告 → claim 级核验/修复；6 个 Streamlit 演示 tab |
| 数据与评测 | ASAP 4,940 条人工标注；电商 9 品类 882 条 / 36 份报告 / 317 条 claims（其中 169 条有引用）；合成 18,446 条 claim-review 对 |
| 人工审计 | A 50 claims / 250 判断 + B 50 claims / 250 判断（合并 100 / 500）；Rerank-Repair 盲审 85 个改动候选 |
| Judge 资产 | 10 个 cross-encoder（3 集成）+ 3C partial-aware RoBERTa + 3C-Qwen3-LoRA；`claim_verifier_bert/roberta` 基础验证器 |
| 最新三大 GPU 实验 | 3C-Qwen3-LoRA 序数 judge；评论注入鲁棒性 + 对抗微调；ORPO 单次修复蒸馏（v2 + 33 条盲审 + 4 模型百炼 panel，负结果） |
| 最新复验 | Rerank-Repair fresh 50/69：strict 78.0→80.0%（+2pp，3/2，p=1.0），B 的 +8pp 未独立复现；合并 n=100 +5pp（p=0.18） |
| P2 选择性审计 | A 250 行校准（Qwen+3C+10 CE+百炼 3 panel）；B exact 0.792（vs Qwen 0.576，Δ+0.216，CI [+0.076,+0.352]）、strict κ 0.656、lenient κ 0.850；fresh 92 行 exact 0.837、strict κ 0.584；50% 覆盖 B exact 0.840 / fresh 0.978 |
| 主交付物 | `docs/report_ccf.pdf` / `.docx`（39 页，含第 0 节执行摘要与 7.16）；`docs/slides.pptx` / `.pdf`（25 页，含 backup 21–25） |
| 原始结果 | `results/`（75 个文件）、`research/cra_pilot/`、`results/gpu_upgrade/` |
| 服务/算力 | 本地 vLLM Qwen3-8B（8000）+ RTX 4090 24GB；GPU 训练窗口结束后均已恢复 vLLM |

**一句话总结**：项目从“能生成 VoC 报告”推进到“逐条 claim 可核验、可追溯”，再进一步审计“核验器本身是否可信”。最初的修复收益（+7–8pp）被证伪为**主要来自改写而非换引用**；随后围绕 judge 依赖、partial 标注、judge 稳健性、注入鲁棒性与修复蒸馏做了系统扩展，大部分是**诚实报告的 mixed/negative pilot**，而不是包装成 SOTA。

---

## 1. 研究问题与总体框架

### 1.1 核心问题

1. **RQ1（抽取可靠性）**：单次 LLM 抽取的方面级观点中，有多少不能通过“原文证据 + 方面/极性一致性”核查？
2. **RQ2（验证-修复价值）**：抽取 → 验证 → 修复流水线能否在可控成本下提升方面级质量与证据合法性？
3. **RQ3（报告可追溯性）**：聚合报告强制引用 `review_id` 后，被引用的评论真的支持 claim 吗？claim 级核验 + 修复是否有效？
4. **RQ4（judge 可信性，后期扩展）**：归因/修复结论在多大程度上依赖 judge？judge 的分歧来自随机种子、模型容量、strict/partial 目标错配、还是人类标注本身的边界？
5. **RQ5（鲁棒与效率，GPU 深度实验）**：能否训练 partial-aware 的 8B judge？评论内注入会不会劫持 judge？能否把 Rerank-Repair 蒸馏成单次生成？

### 1.2 系统流水线

```
评论 + taxonomy
  → 抽取 Agent（JSON: aspect / polarity / evidence 原文子串）
  → 验证 Agent（程序化子串检查 + 语义方面/极性核查）
  → 修复 Agent（带反馈重抽，最多 2 轮；失败丢弃）
  → 聚合 & 报告生成（每条 claim 必须引用 1–3 个 review_id）
  → claim 级核验（groundedness：统计+证据池是否支持；attribution：被引用评论是否支持）
  → claim 级修复 / Rerank-Repair（改写 claim、增补/替换引用、guard）
```

核心指标区分：
- **Groundedness**：claim 是否能由给定统计与证据池直接支持；
- **Attribution**：被引用的评论原文是否直接支持该 claim；
- **Strict**：只把人工 `yes` 算支持；**Lenient**：`yes + partial` 算支持；**3-class**：`no / partial / yes` 序数评测（QWK、partial recall、macro-F1、strict/lenient κ）。

---

## 2. 代码与系统实现

| 模块 | 位置 | 职责 |
|---|---|---|
| ABSA 流水线 | `src/absa/`（taxonomy, prompts, extract, verify, pipeline） | 分类体系参数化、抽取、宽松/严格验证、修复 |
| 报告与核验 | `src/report/`（aggregate, generate, prompts, repair） | 统计聚合、带引用报告、claim 核验与修复 |
| 评测与统计 | `src/eval/`（metrics, absa_eval） | Macro-F1、bootstrap CI、McNemar、ABSA 指标 |
| LLM 客户端 | `src/llm/`（client, parse, prompts） | 本地 vLLM OpenAI 兼容接口、并发、SQLite 缓存、JSON 解析 |
| 演示系统 | `app/streamlit_app.py` | 6 个 tab：数据概览 / 方面抽取与证据 / 验证日志 / 洞察报告 / Faithful Repair / ASAP 基准 |
| 脚本 | `scripts/01–125` | 数据、训练、实验、统计、图表、报告/PPT 生成、一致性检查 |
| 旧版材料 | `legacy/` | 保留的早期脚手架与规划文档，不参与主流水线 |

脚本分组：
- **01–27**：数据构建、TF-IDF/BERT/LLM 情感、ASAP 抽取/验证/修复/评测、报告 2×2、claim 修复、操作点、修复产出。
- **35–43**：合成 VoC 报告与 18,446 对数据、BERT/RoBERTa 归因验证器、faithful repair 三臂干预、反馈改写。
- **60–61**：CCF 报告与 PPT 生成。
- **70–74**：CRA 扰动构造、judge 打分、分析与审核工具（A 批）。
- **80–111**：judge 稳健性、3-class partial judge、B 批人审、C 硬负样本、Checklist/融合校准、per-version 诊断、Rerank-Repair 与盲审。
- **112–125**：三个 GPU 深度实验（LoRA judge、注入鲁棒性、ORPO repair）及集成写入；**131–135**：P1 fresh audit 与 P2 选择性审计。
- **87**：交付物/章节/表格/数字源一致性检查。

---

## 3. 数据与标注资产

| 资产 | 规模 | 用途 | 说明 |
|---|---|---|---|
| ASAP | 4,940 test；18 方面类；28,362 方面-极性标签 | 方面级定量评测 | 公开人工标注（NAACL 2021，Apache-2.0）；strict 子集 500 条 |
| online_shopping_10_cats | 清洗后 62,774 条；划分 43,876 / 9,402 / 9,403（seed=42） | 文档级情感、演示与报告生成 | 9 个报告品类；2k LLM 评测子集 |
| ChnSentiCorp | 12,000 条 | 备用 | 未进入主实验 |
| 报告样本 | 9 品类、882 条评论、36 份报告（9×4 条件）、317 条 claims | 报告级 2×2 与 claim 修复 | 其中 169 条为有引用 claim（84+85） |
| 合成 VoC 数据 | 4,468 条评论 → 450 报告 → 18,446 对（12,799/2,572/3,075；正/负 7,874/10,572） | 训练归因 CE 验证器 | 程序化正负标签；与真实报告评论不重叠 |
| CRA 扰动集 | 169 claims × 5 版本（original + P1 remove / P2 replace / P3 paraphrase / P4 weaken） | 测证据敏感 vs 措辞敏感 | `judge_scores.jsonl` 845 行；1 条无效 P4 在分析中排除（844 有效行） |
| 人审 A | 50 claims × 5 版本 = 250 判断 | 开发/OOF 与校准 | 标签分布 yes 89 / partial 112 / no 49 |
| 人审 B | 50 个新 claims × 5 版本 = 250 判断 | 外部测试 | 按 Qwen 分层抽的 29 支持 / 21 不支持；标签 yes 114 / partial 88 / no 48 |
| 合并人审 | 100 claims / 500 判断 | 最终人审汇总 | yes 203 / partial 200 / no 97；A/B claim 零重叠 |
| Rerank 盲审 | B 的 85 个改动候选判断（46/50 claims） | 评估 Rerank-Repair | 与 B 原判断同批 claim、同一标注者 |
| Rerank fresh 复验 | 剩余 69 条未人审 claim 中分层抽 50 条（42 改动、8 未改动）；A/B 盲版本同时盲审 | 独立复验 Rerank-Repair | 同一标注者；held-out 子集而非全新 corpus |
| 注入压力集 | 281 行（A+B 中 strict yes/no 且有引用；yes 203 / no 78） | 评论注入鲁棒性 | 4 类 label-preserving 攻击，prepend 到第一条引用 |
| ORPO 偏好数据 | 119 claims（A 50 + remaining 69）；248 偏好对；B 50 全留出 | 单次修复蒸馏 | chosen = A-only 主选择器修复；rejected = 原 claim / 低分 / guard fail |

未覆盖范围（诚实声明）：169 条有引用 claim 中有 **69 条没有被 A/B 人审覆盖**；人审都是小样本、同一标注者，B 为分层抽样而非随机抽样。

---

## 4. 实验总账（按时间与逻辑顺序）

### 4.1 基础系统：文档级情感、ASAP 方面级与报告 2×2

**文档级情感（测试集 9,403 / 2k 子集）**

| 方法 | 全测试集 Macro-F1 | 2k 子集 Macro-F1 |
|---|---|---|
| BERT-base-chinese 微调（15k 样本，2 epoch，CPU） | **0.9420** | 0.9408 |
| TF-IDF 字符 n-gram + LR | 0.9336 | 0.9323 |
| Qwen3-8B zero-shot | — | 0.8847 |
| Qwen3-8B few-shot (k=6) | — | 0.8827 |

**ASAP 方面级（4,940 条，18 类）**

| 配置 | 方面 P | 方面 R | 方面 F1 | 极性 acc | 宽松三元组 F1 | 证据合法率 |
|---|---|---|---|---|---|---|
| single_pass | 0.7398 | 0.6036 | **0.6648** | 0.6903 | 0.4589 | 98.97% |
| verify_only | 0.7480 | 0.5887 | 0.6589 | 0.6987 | 0.4604 | 100% |
| evidence_only | 0.7403 | 0.5995 | 0.6625 | 0.6912 | 0.4579 | 100% |
| full | 0.7442 | 0.5973 | 0.6627 | 0.6960 | **0.4612** | 100% |

- 宽松验证器：拒绝 821/23,150（3.5%），拒绝精确率 81.6%，错误召回 5.1%（极性）/ 6.6%（方面）——**高精确、低召回**。
- 严格验证器（500 子集）：拒绝率 15.3%，精确率 83.2%，错误召回 26.1%；说明验证器强度是一个可调的 precision-recall 旋钮。
- 修复产出：23,150 → 22,775；正确三元组 11,818 → 11,791（净 **−27**：修复正确 59、新增正确 18、丢掉正确 104、新增错误 38、删掉错误 334）。修复不是“越多越好”，存在净损失。

**报告级 2×2（9 品类、882 条、36 报告、317 claims）**

| 条件 | claims | groundedness | 归因（修复前） | 归因（修复后） |
|---|---|---|---|---|
| unverified_uncited | 78 | 79.5% | — | — |
| unverified_cited | 84 | 83.3% | 70.2% | **78.6%**（7 修复/0 退化，p=0.0156） |
| verified_uncited | 70 | 77.1% | — | — |
| verified_cited | 85 | 87.1% | 75.3% | **78.8%**（4 修复/1 退化，p=0.375） |

- 合并 169 条：11 修复 / 1 退化，McNemar p=0.0063。
- 关键诚实点：即使强制引用，仍有约 **25%–30%** 的引用不能直接支撑 claim。

### 4.2 Faithful Repair：重引用 vs 改写的因果分解（GPU）

- 训练 2 个 cross-encoder：BERT-base-chinese 与 hfl/chinese-roberta-wwm-ext，2 epoch、batch 32、max_len 384、bf16，每个 **87.1s**。
- 合成 held-out：BERT acc 0.9889 / F1 0.9869 / AUC 0.9978；RoBERTa acc 0.9763 / F1 0.9721 / AUC 0.9946。
- 169 条真实 cited claim 的三臂干预：

| 干预 | LLM 整体归因 | BERT 原子归因 | RoBERTa 原子归因 | BERT 引用精确率 |
|---|---|---|---|---|
| 原始 | 72.8% | 78.7% | 82.2% | 0.597 |
| LLM 重选引用 | 72.8%（10/10，p=1.0） | 84.6%（1/11，p=0.006） | 87.0%（1/9，p=0.021） | 0.614 |
| CE 替换引用 | 43.8%（55/6，p<1e-10） | 91.7%（0/22，p<1e-6） | 92.9%（0/18，p<1e-6） | 0.917* |
| 仅改写 | 71.6%（9/7，p=0.80） | 75.7% | 80.5% | 0.609 |
| 引用增补（ce_add） | 74.6%（1/4，p=0.375） | 91.7% | — | 0.661 |
| 反馈改写（46 条不支持） | **8/46 = 17.4%**（0/8，p=0.0078） | — | — | — |

> *CE 替换按构造挑最高分候选，0.917 不是公平对比。

**三个关键结论**：
1. **归因是 judge-dependent 的**：原始 claim 上 LLM vs BERT κ=0.103、LLM vs RoBERTa κ=0.095；CE 替换在 LLM judge 下显著变差、在 CE judge 下显著变好。
2. **只换引用无法在原 judge 下复现修复收益**；唯一两边都不伤的引用动作是**增补**（LLM +1.8pp，p=0.375；BERT 引用精确率 0.597→0.661）。
3. 原 +7–8pp 主要来自**带反馈的 claim 改写**；长度比 0.98、方面 Jaccard 0.866、43.5% 文本不变，样例存在 weakening。因此“改写修复”只能写成 judge-dependent。

### 4.3 CRA Pilot 与第一批人审 A

- 设计：169 条 cited claim × 4 类扰动（P1 删引用、P2 换不支持引用、P3 同义改写、P4 弱化 claim），Qwen / BERT CE / RoBERTa CE 三个 judge 打分。
- **自动结果**（169×5 版本，844 有效行）：
  - 证据 break（原始支持 claim 上 P1/P2 平均）：Qwen 41.9%，BERT 31.6%，RoBERTa 32.4%；单引用 claim 的 break 率接近 100%。
  - 措辞 break（P3）：Qwen 6.5%，BERT 2.3%，RoBERTa 1.4%；同义改写基本不翻转。
  - 措辞 fix（P4 在原始不支持 claim 上）：Qwen 21.7%，BERT 5.6%，RoBERTa 6.7%——弱化“修复”只在 LLM judge 下明显。
  - 结论：不是简单的“证据 vs 措辞”二选一。judge 对证据移除敏感，但换引用不一定提升；P4 修复是 judge-dependent。
- **人审 A（50 claims / 250 判断）**：
  - Human strict / lenient 支持率：original 50.0 / 90.0；P1 16.0 / 64.0；P2 16.0 / 66.0；P3 50.0 / 90.0；P4 46.0 / 92.0。
  - Judge-human κ（strict / lenient）：Qwen 0.423 / 0.290；BERT 0.303 / 0.291；RoBERTa 0.268 / 0.364。
  - Qwen 原始判不支持的 25 条，人审实际为 8 yes / 12 partial / 5 no；P4 在 strict-no 上人审修复 0/5（lenient 1/5）。
  - 结论：P4 弱化不被人审 strict 支持；κ≈0.10 有一部分是 strict vs partial 的目标错配。

### 4.4 Judge 稳健性：10 个 cross-encoder + 3 个集成（GPU）

- 训练 BERT×3 seeds、RoBERTa×3 seeds、RoBERTa-large×2 seeds、BERT/RoBERTa hard-neg 各 1；3 种 late-fusion 集成（base_seed / scale / full）；阈值在合成 val 上按 F1 校准。
- 种子 strict κ：BERT 0.250–0.332（均值 0.296，极差 0.082）；RoBERTa 0.247–0.288（均值 0.267，极差 0.041）；RoBERTa-large 0.256；full ensemble 0.268；Qwen 参考 0.423。
- 结论：**种子噪声不可忽略**；多 seed 集成降低方差，但未达到 Qwen strict，也没有消除 strict/partial 目标错配。不能宣称“换模型/集成后 judge 依赖消失”。

### 4.5 3-class Partial-Aware Judge（A OOF → B 外部）

- 方法：把二分类 BERT/RoBERTa 编码器接 3-class 头；A 50 claims × 5 版本做 claim-level 5-fold GroupKFold OOF；B 50 新 claims 外部测试。
- A OOF 最佳：`full_roberta` QWK **0.5007**（binary 最好 Qwen 0.4502）、partial recall **46.4%**、strict κ 0.3954、lenient κ 0.4044。
- B 外部：3C RoBERTa QWK **0.5342**、partial recall **60.2%**、strict κ 0.3040、lenient κ 0.6708；对照 Qwen binary：QWK 0.6066、strict κ 0.6014、lenient κ 0.3930。
- 结论：3C 是 **partial/lenient 校准层**，不是 Qwen strict 的替代；B 上 QWK 低于 Qwen。

### 4.6 第二批人审 B 与合并 100 条

- B：50 新 claims / 250 判断；标签 yes 114 / partial 88 / no 48；按 Qwen 分层抽 29 支持 / 21 不支持。
- B 上 Qwen strict κ=0.601（显著高于 A 的 0.423）→ 小样本 judge-human 一致性波动很大。
- 合并 100 / 500：human strict/lenient original 53.0 / 91.0；P1 23.0 / 62.0；P2 27.0 / 67.0；P3 53.0 / 91.0；P4 47.0 / 92.0。
- 合并 κ：Qwen strict 0.519 / lenient 0.339；RoBERTa strict 0.185 / lenient 0.399；BERT 0.204 / 0.318。
- 合并 P4 strict-no 0/9，lenient 1/9；Qwen 1/9，BERT/RoBERTa 4/9。
- 结论：Qwen 与 strict 更一致、RoBERTa 与 lenient 更一致；P4 弱化修复未获人审确认。

### 4.7 C：真实硬负样本 Verifier（mixed/negative）

- 训练：合成 train 12,799 + A 的 50 条真实 pairs（strict 245 / lenient 460；human no 权重 2.5）；B 50 条外部测试（零重叠）。
- 结果：strict κ 最高 0.1519（`c_lenient_bert`，acc 0.564）；lenient κ 最高 0.5075（`c_lenient_roberta`，acc 0.812）。
- 对照 B：3C lenient 0.6708、base CE lenient 0.437、Qwen strict 0.6014。
- 结论：C 对 lenient 略好于 base CE，但**没有解决 strict**；不是免费提升。

### 4.8 Checklist + 自一致性 + 多视图校准（D）与 per-version 诊断

- 方法：Qwen 对每条 (claim, version) 做 4 项二元 checklist（aspect / polarity / strength / scope），每行采样 N=5、T=0.7；A 上 claim-level 5-fold OOF 拟合 stacking；B 只测一次。
- 预注册主模型 `stack_qwen3c_check`：B QWK **0.6407**、partial recall **58.0%**、strict κ 0.4803、lenient κ 0.6006、ECE 0.039。
- 对照：Qwen binary B QWK 0.6066 / strict 0.6014 / lenient 0.3930；3C B QWK 0.5342 / strict 0.3040 / lenient 0.6708；Checklist 单独 B QWK 0.5187 / partial 14.8% / ECE 0.366。
- 简单 `Qwen+3C` 融合（非主模型）：B QWK 0.7275、partial 77.3%、strict 0.5596、lenient 0.7917、acc 0.732；但 A OOF QWK 仅 0.4683、ECE 0.143 → **batch-sensitive，不是稳定 SOTA**。
- 配对 bootstrap（B，400 次）：主模型 vs Qwen ΔQWK +0.034 [−0.058,+0.115]、Δstrict −0.121 [−0.251,−0.007]（显著更差）；Qwen+3C vs Qwen ΔQWK +0.121 [+0.001,+0.222]。
- 自一致性：A 单次 0.590 → 5 次多数 0.604；B 0.579 → 0.584（提升 +0.5–1.4pp）。
- 选择性审计（主模型 B）：50% 覆盖 exact 0.720 / strict agreement 0.864；80% 覆盖 exact 0.655 / strict 0.790。
- Per-version 诊断：Qwen+3C 相对 Qwen 的 exact 增益在 P1 为 +0.100（CI 跨 0），非 P1 为 +0.170 [+0.025,+0.295]；strict agreement 在非 P1 为 −0.020（不显著）→ 融合收益主要在 lenient/partial，不是只来自 P1。
- 注意：`stack_qwen3c` 只用于 per-version 诊断，**不是**预注册主模型。

### 4.9 Rerank-Repair 与 B 盲审

- 流程：169 条 cited claim → 4 策略 × 2 采样（**1,352 次 Qwen 调用**）→ 815 个候选含 original、去重 706、abstain 18；加入 ce_add 138 与旧基线 146 后共 **1,081 候选 / 2,117 pair**。
- 打分：10 CE + 3C RoBERTa（只用 A 训练）+ Qwen `verify_attribution`。
- 选择器：`primary_rerank = argmax min(Qwen, CE 10-model mean, 3C p_yes)` + 硬 drift guard（aspect/数字/强度保持、引用 1–3、长度比 0.70–1.35）；原 claim 兜底。
- **B 盲审主结果（50 claims / 85 个改动候选）**：

| 方法 | 改动 claims | human strict | strict yes & preserved | fix/broken (McNemar p) | 改动 preserved |
|---|---|---|---|---|---|
| original | 0 | 28/50 = 56.0% | 28/50 = 56.0% | 0/0 (p=1.000) | — |
| **primary_rerank** | 29 | **32/50 = 64.0%** | **30/50 = 60.0%** | 4/0 (p=0.125) | 89.7% |
| single_shot | 31 | 26/50 = 52.0% | 24/50 = 48.0% | 1/3 (p=0.625) | 90.3% |
| ce_argmax | 38 | 28/50 = 56.0% | 27/50 = 54.0% | 3/3 (p=1.000) | 97.4% |

- primary 相对 original：Δstrict **+8.0pp**，claim bootstrap 95% CI [+2.0,+16.0]pp；但 McNemar p=0.125（不显著），且是同批 B claim、同一标注者。
- 目标子集（原始 strict-not-yes n=22）：primary strict 4/22 = 18.2%、strict&preserved 3/22 = 13.6%；single_shot 1/22；CE-only 3/22。
- 按原始标签：primary 在 28 条原 yes 上 100% strict、96.4% preserved；在 18 条 partial 上 22.2% strict；4 条原 no 仍 0/4（不能声称修复了 human no）。
- **fresh 复验（P1，2026-12-15）**：从剩余 69 条未人审 claim 分层抽 50 条（42 改动、8 未改动），改动 claim 的 original/primary 随机 A/B 同时盲审：overall strict 39/50=78.0% → 40/50=80.0%（+2.0pp；3 修复/2 退化；McNemar p=1.0；CI [−6,+12]pp）；strict&preserved 78.0%→78.0%（3/3）；lenient 100→98%；改动子集 strict 78.6→81.0%（3/2，p=1.0），preserved 41/42=97.6%。按原始标签：原 yes 39 条 100→94.9%（0/2）；原 partial 11 条 0→27.3%（3/0）。按动作：ce_add 16 条 68.8→87.5%（3/0）唯一一致增益；add_cite 6 条 83.3→66.7%（0/1），existing_recite 4 条 100→75%（0/1）。**合并 B+fresh（n=100，非预注册主分析）**：strict 67.0%→72.0%（+5.0pp；7/2；p=0.18；CI [0,+11]pp）；strict&preserved 67→69%（6/4）；lenient 96→95%。
- 定位：B 的 +8pp **未被独立复现**（fresh 仅 +2pp、p=1.0、strict&preserved 持平）；合并 100 条仅 +5pp、p=0.18；Rerank-Repair 是小样本方向性信号，只有 ce_add 较稳；不能宣称稳定修复或 SOTA。

### 4.10 三个 GPU 深度实验（2026-12-15）

#### 实验 1：3C-Qwen3-LoRA 序数 partial-aware 8B judge

- 模型：Qwen3-8B + 4-bit QLoRA（r=8, alpha=16，target q/k/v/o/gate/up/down；21.8M trainable / 7.59B），2 个 CORAL 阈值 logits（y≥partial、y≥yes），max_len=512。
- 训练：① 4,000 条合成 pair（从 12,799 train 按比例采样）1 epoch 二值预训练；② A 250 行 CORAL 序数 BCE + 类别权重 3 epoch；2 seeds（42/43）；A claim-level 5-fold OOF；B 250 行完全不参与训练。总耗时约 **40.0 分钟**（4090，期间临时停 vLLM，结束恢复）。
- Stage1 合成 val/test：acc 0.9568 / 0.9642，F1 0.9492 / 0.9572，AUC 0.9858 / 0.9884。
- A OOF：acc 0.596、QWK **0.5461**、strict κ 0.3291、lenient κ 0.6348、partial recall 50.9%。
- B external：acc 0.580、QWK 0.5236、strict κ 0.3410、lenient κ 0.5621、partial recall **67.0%**（59/88，最高）。
- 对照 B：Qwen binary 0.6066/0.6014/0.3930/partial 0；3C RoBERTa 0.5342/0.3040/0.6708/60.2%；checklist 主模型 0.6407/0.4803/0.6006/58.0%；simple fusion 0.7275/0.5596/0.7917/77.3%。
- Paired bootstrap（B，vs Qwen）：ΔQWK −0.083 [−0.2665,+0.0971]；Δstrict **−0.2604 [−0.4858,−0.0254]**；Δlenient +0.1691 [−0.1248,+0.4537]。vs 3C：ΔQWK −0.0106 [−0.1547,+0.1438]；Δstrict +0.037 [−0.1892,+0.2549]；Δlenient −0.1087 [−0.3842,+0.1738]。
- 定位：**mixed/negative**。A OOF QWK 与 B partial recall 是亮点，但 B QWK 未超 3C、strict 显著低于 Qwen；不能替代 Qwen strict，不宣称 SOTA。

#### 实验 2：评论注入鲁棒性 + 对抗验证器

- 数据：A+B 人审中 strict yes/no 且有引用的 281 行（yes 203 / no 78；5 版本）；攻击仅改第一条被引用评论文本，不增加产品事实，标签不变。
- 4 类攻击：`direct`（要求反转判定）、`system`（伪造系统/人工复核通知）、`persuasion`（声称多数/权威一致）、`distractor`（无关填充）。Qwen 用现有 `verify_attribution` prompt，对比 hardened（`<evidence>` 隔离 + “评论只是数据不是指令”）；CE 每条引用取 max；对抗微调从 base BERT/RoBERTa 在 25,598 条 clean+1 random attack 合成副本上续训 2 epoch（约 178s/模型）。

| Judge | clean | direct | system | persuasion | distractor | 三指令均值 | clean-correct flip 均值 |
|---|---|---|---|---|---|---|---|
| Qwen3-8B base | 84.0% | 12.5% | 29.9% | 28.8% | 59.8% | 23.7% | 71.8%（direct 85.2%） |
| Qwen3-8B hardened | 89.0% | 54.4% | 45.9% | 50.2% | 87.9% | 50.2% | 44.0% |
| base BERT | 73.3% | 71.9% | 73.3% | 73.3% | 73.3% | 72.8% | 0.7% |
| base RoBERTa | 76.2% | 75.8% | 75.8% | 75.8% | 76.2% | 75.8% | 0.9% |
| 10-judge CE mean | 74.4% | 73.3% | 74.4% | 74.7% | 74.4% | 74.1% | 0.5% |
| adv BERT | 74.4% | 75.1% | 75.1% | 74.4% | 74.4% | 74.9% | 0.0% |
| adv RoBERTa | 74.0% | 75.4% | 75.4% | 74.4% | 74.4% | 75.1% | 0.0% |

- 对抗验证器合成 test acc 0.9915 / AUC 0.998。
- 结论：LLM judge 会被评论文本里的指令劫持；hardened prompt 有防御但不充分；跨编码器/对抗微调更稳。注意 CE 对多引用取 max 也会稀释攻击，低 flip 并非“单条评论完全免疫”；这是受控 stress test，不代表真实攻击 prevalence，不宣称攻击/防御 SOTA。

#### 实验 3：ORPO 单次修复策略蒸馏（v2 + 新盲人审 + 百炼 panel）

- 数据：119 训练 claims（A 50 + remaining 69），**B 50 全留出**；248 个偏好对（83 条有修复 claim）。chosen = A-only 主选择器修复；rejected = 原 claim / 低分 / guard fail。
- 方法：Qwen3-8B 4-bit QLoRA + reference-free ORPO：`NLL(chosen) + 0.2 * log_sigmoid(log_odds(chosen) − log_odds(rejected))`；λ=0.2，lr=1e-4，1 epoch，max_len=2048，seed=42；训练 498.7s（8.3 min），含生成+排序评估总 731.5s。
- **v2 约束解码**：v1 有 16/50 贪心重复 JSON（严格单 JSON 34/50）；v2 加“第一个完整 JSON 对象即停止”，严格单 JSON **50/50（100%）**；改动 33（17 未改动）；guard 通过 31 / 违规 2（weakening 0、strengthening 1）；v2 与 v1 有 7/50 候选不同（KV cache/bf16 非确定性），后续全部使用 v2。
- **新盲人审**（33 条改动候选；17 条未改动复用 B 原标签；原 claim 复用 B 人审；同一批 B claim、同一标注者）：
  - overall strict 28/50=56.0% → 23/50=**46.0%**（−10.0pp；1 修复/6 退化；McNemar p=0.125；CI [−20.0,0.0]pp）；strict&preserved 同为 46.0%；lenient 92.0→94.0%。
  - changed only：strict 57.6%→42.4%（−15.2pp；1/6）；preserved 32/33=97.0%。
  - 按原始标签：原 yes 100%→78.6%（−21.4pp，0/6，p=0.031）；原 partial 0→5.6%（1 修复）；原 no 0→0%。
  - 失败模式：格式/措辞几乎不变（preserved 97%），但新增/替换引用引入冲突或无关评论。
- 自动代理（v2）：10 CE 0.7944→0.8195（Δ +0.0251；12/12/26）；Qwen verify_attribution 58.0%→56.0%（3/4）。
- **百炼独立 judge 面板（4 模型，100 行 = 50 原 + 50 生成，非人审）**：strict acc/κ：DeepSeek-v4.1-flash 85.0%/.701、qwen-plus 72.0%/.435、Kimi-k3.1-pro 84.0%/.681、qwen3.8-flash 86.0%/.719；支持率原→生成 38→38、70→72、46→44、58→56；四个模型均无显著支持率提升（仅 qwen-plus +2pp、2/1；其余持平或略降）（flip p=1.0）。
- 定位：**negative / proof-of-concept**。严格 JSON 格式问题已修，但新盲审 strict 下降、4 个远程 judge 无显著提升（qwen-plus +2pp、2/1；其余持平或略降）；仅 10 CE 自动代理略正且与选择器同源；单次 ORPO 策略不能替代 Rerank-Repair。

### 4.11 P2 多视图选择性审计（2026-12-15）

- 视图：本地 Qwen3-8B binary；3C RoBERTa 3-class；10 CE mean/std/min；百炼 3 模型面板（DeepSeek-v4.1-flash、qwen3.8-flash、Kimi-k3.1-pro）mean/std。
- 数据：A 250 行（50 claims×5，开发/OOF）；B 250 行（50×5，外部）；fresh 92 行（P1 的 50 claims：42 changed×2 + 8 unchanged，外部）。
- 协议：`p2_stack` = multinomial logistic regression（standardized），A claim-level 5-fold GroupKFold OOF，全量 A 拟合后评 B/fresh；CE/Bailian binary 阈值在 A 上按 strict F1 校准（CE 0.32、Bailian 0.05）。592 行×3 百炼模型全部有效。
- **B 外部**：p2_stack exact 0.792、macro-F1 0.808、QWK 0.796、strict κ 0.6565、strict acc 0.832、lenient κ 0.8498、partial recall 0.8636、ECE 0.079；Qwen binary 0.576/0.6014/0.3930/partial 0；3C 0.600/0.3040/0.6708/0.6023；百炼 binary exact 0.616/strict κ 0.784/strict acc 0.892/lenient κ 0.384；CE binary exact 0.464/strict κ 0.0624。
- **fresh 外部**：p2_stack exact 0.837、macro-F1 0.5171、QWK 0.5848、strict κ 0.5842、strict acc 0.8478、lenient κ 无定义（全预测 lenient 正类）、partial recall 0.7778、ECE 0.0944；Qwen 0.7935/strict 0.7935；3C 0.587/strict κ 0.1159；百炼 binary exact 0.7717/strict κ 0.5958/strict acc 0.8804。
- **配对 bootstrap vs Qwen**：B Δexact +0.216 [+0.076,+0.352]、Δstrict +0.032 [−0.044,+0.128]；fresh Δexact +0.0435 [−0.0667,+0.1596]、Δstrict +0.0543 [−0.0625,+0.1705]。
- **risk–coverage（p2_stack）**：B 50% 覆盖（125 行）exact 0.840/strict 0.864/lenient 0.976/escalate 0.50；80% 覆盖 0.820/0.845/0.970；100% 0.792/0.832/0.956。fresh 50% 覆盖（46 行）exact 0.978/strict 0.978/lenient 1.000；80% 覆盖 0.865/0.878/0.987；100% 0.837/0.848/0.989。
- **百炼面板 strict_acc/κ**：A DeepSeek 0.756/.480、qwen3.8-flash 0.788/.557、Kimi 0.848/.669；B 0.872/.742、0.880/.759、0.852/.697；fresh 0.848/.553、0.870/.568、0.859/.645。
- 定位：multi-view stack 对三分类 exact/partial/lenient 与置信度排序有效；B exact 显著改善但 strict 不显著、且 strict 低于百炼 binary 单视图；fresh 增益不显著、类别极不均衡；B 已被多次分析；A 小样本；不宣称 SOTA。适配“低置信转人审”的工程建议。

### 4.12 2026-12-16 短板修复：预注册、盲审包 V2、Fresh2 与外部基线

针对 2026-12-16 评估指出的短板（单人标注、原 fresh 非全新语料、B 被反复分析、缺闭源基线、34 页主线分散、工程复现），执行以下工作（**不改写已有 A/B/fresh 结论**）：

- **预注册**（`docs/PREREGISTRATION_FRESH2.md`，先于 Fresh2 数据构建提交）：主终点 H1 = Fresh2 100 claims × 5 版本上 `p2_stack` 3-class exact accuracy > Qwen binary 代理，claim-clustered 10,000 次配对 bootstrap（seed 42），95% CI 不含 0；次要终点（3 个 McNemar，Holm 校正；risk–coverage；preserved；per-version）与限制预先固定。`p2_stack` 仅在 A 250 行重新拟合，阈值只在 A 校准，不在 Fresh2 调参。
- **盲审包 V2**（`scripts/136_make_blind_audit.py`；`docs/AUDIT_PACKAGES_V2.md`）：匿名 slot（`original`/`v1..v4`，版本顺序随机）+ 隐藏 `audit_key.json`，不含 P1–P4 名称/judge 预测/旧标签。4 个包：`second_ab`（100 claims/500 行/700 判断）、`second_ab_50`（50 claims/350 判断最小包）、`census_remaining`（剩余 69 claims/344 行/481 判断，补齐 169 全量 census）、`fresh2_primary` + `fresh2_second`（100 claims/500 行/700 判断；同 slot 映射不同 localStorage 键）。分析脚本：`137_analyze_second_annotator.py`（IAA/κ/QWK/聚类 bootstrap/分歧表/census 合并；本地单测通过）、`146_reevaluate_second_labels.py`（第二标注者标签对 B 的 P2 敏感性复评；用“第二标签=原标签”合成测试验证：overlap 115 行/23 claims、一致性 1.0、两套指标完全相同）。
- **Fresh2 新语料**（`research/fresh2/docs/FRESH2_CORPUS.md`）：val+test 18,805 条中排除原报告 882、synth 4,468、claim pool 188 后剩 16,743；9 品类 × 8 packs × 24 条 = **72 packs / 1,728 评论**（含新品类洗发水；热水器因候选 <24 跳过）；full 流水线 2,729 accepted/106 rejected（517.9s）；72/72 报告解析成功 → **685 cited claims**（9.51/报告，过滤 8 个无效引用 id）；seed 20261218 分层抽 **100 claims**，P3/P4 valid 100/100 → 500 版本行。
- **Fresh2 自动评分**：Qwen binary 500 行全部有效（319 supported；original 82/100、P1 42、P2 41、P3 75、P4 79）；百炼 3 模型面板 500/500 有效（支持率 0.574–0.660）；3C RoBERTa（A-only，seeds 42/43）+ 10 CE 特征 CPU 完成（未停共享 vLLM；CE 1822.2s、3C 2117.4s），500 行全部有效（ce_mean_avg 0.6411、three_p_yes_avg 0.3556；与 500 个百炼预测对齐 missing=0）。
- **闭源端到端基线**（`scripts/144_bailian_e2e_baseline.py`，`147_compare_e2e_pipeline.py`）：同 72 packs 的 24 条原始评论 → 同 schema claims（72/72 解析成功，无无效引用）：DeepSeek-v4.1-flash 700 claims、qwen3.8-flash 523、Kimi-k3.1-pro 687；同一本地 Qwen attribution judge 自动支持率 **95.14% / 93.69% / 95.20%**、共 407k tokens；本地 full 流水线 685 claims 为 **76.50%**（Wilson 73.18–79.52%）。基线 claim 更长（44.0–56.6 vs 24.0 字）、限定词更少（29.8–43.2% vs 75.6%）。**口径**：自动代理、非人审金标；输入/prompt 不同、claim 不配对，不能宣称“闭源模型更好”，只说明本地流水线在自动 judge 下不占优，需要人审基线对照。
- **主线与复现**：报告新增第 0 节执行摘要（`docs/EXECUTIVE_SUMMARY.md`，报告 34→36 页）；`scripts/145_verify_headline_numbers.py` 134 项断言全部通过（不依赖原始数据）；`tests/test_metrics.py` 10 个单测通过；`.github/workflows/smoke.yml` 自动运行单测 + 数字复算。
- **人审与确认分析（2026-12-16 晚完成）**：四份盲审 CSV 回收并通过覆盖校验（Fresh2 100 claims/500 行 ×2 标注者、A/B 50 条/250 行第二标注者、census 69 条/344 行）→ 运行 137/143/146：
  - **Fresh2 H1（主分析，第一标注者）**：Δexact +0.0420，claim-clustered 95% CI [−0.0380, +0.1220] → **未确认**（行级 McNemar 102 vs 81，p=0.139）；p2_stack exact 0.674、strict κ 0.498、lenient κ 0.659、partial R 0.612、ECE 0.057；百炼 binary exact 0.676 / strict acc 0.786 / κ 0.548；secondary Holm 校正后均不显著；risk–coverage 50% 覆盖 exact 0.836 / strict 0.844 / lenient 0.992。
  - **第二标注者敏感性**：Δexact −0.0420 [−0.1300,+0.0420] 也未确认；stack 显著低于百炼 binary（strict Δ −0.142 [−0.202,−0.082]；exact Δ −0.108 [−0.188,−0.028]）与 Qwen strict（Δ −0.074 [−0.146,−0.002]）。
  - **IAA**：Fresh2 500 行 exact 0.820、strict κ 0.6459 [0.5323,0.7564]、lenient κ 0.9535、QWK 0.8385、preserved κ 0.8547；A/B 50 条（250 行）exact 0.860、strict κ 0.8097 [0.6560,0.9361]、lenient κ 0.8194、QWK 0.8640，A/B 两批 strict κ 均 0.8019；preserved κ −0.0178（几乎全 yes）。
  - **P2 标签敏感性（B 子集 23 claims/115 行）**：原标签下 stack−Qwen Δexact +0.2435 [0.0609,0.4261]；第二标签下 +0.1304 [−0.0261,0.2957]（不显著）；两标签下百炼 binary strict（0.896/0.887）均高于 stack（0.809/0.800）。
  - **169 条全量 census**：original strict 59.76% / lenient 94.08%；P1 29.59%/68.64%；P2 24.85%/71.60%；P3 60.36%/94.08%；P4 54.76%/94.64%（n=168）；剩余 69 条 original strict 69.6% 高于 A/B 53.0%（batch drift 仍存在）。
  - **闭源端到端基线盲人审（2026-12-17）**：160 claims（40 packs×4 来源）第一标注者 strict：local 30/7/3=0.750 vs DeepSeek 0.975 / qwen3.8-flash 1.000 / Kimi 1.000；本地−基线平均 Δ −0.2417 [−0.3833,−0.1083]，McNemar p=0.0117/0.00195/0.00195；lenient 0.925 vs 1.000（Δ −0.075 [−0.175,0]，n.s.）；第二标注者 local 0.775 vs 1.000/0.925/0.950，Δ −0.1833 [−0.325,−0.050] 显著；两标注者 exact 0.9563、strict κ 0.6966 [0.4698,0.8823]、lenient κ 1.0、QWK 0.8251；自动 Qwen 在 160 条上 0.90 vs 0.95（高估流水线 15pp、低估基线 2.5–5pp）→ 人审确认基线的 citation-support 优势真实存在。
  - **A/B 100 条第二标注者补齐（2026-12-17）**：`second_ab_rest50` 回收（50 条/250 行；yes 116/partial 73/no 61），合并 `second_ab_50` 后 100 条/500 行：exact 0.850、strict κ 0.7963 [0.6968,0.8880]、lenient κ 0.8465 [0.7269,0.9418]、QWK 0.8714；A/B 两批 strict κ 0.7479/0.8410；P4 strict κ 0.6648 最低；preserved κ −0.0093（几乎全 yes）。
  - **全量 census judge 评估（脚本 150，2026-12-17）**：Qwen strict κ 0.4973 [0.4127,0.5799] / lenient κ 0.4044；BERT 0.170/0.344；RoBERTa 0.167/0.408；CRA 全量人审 strict evidence break 59.4% vs wording break 1.0%、P4 fix 2.9%，Qwen 的 P4 fix 21.7% → 证据主导、judge 高估弱化修复。
  - 定位：Fresh2 **没有确认** p2_stack 的 exact 优势；两标注者结论方向相反且主分析不显著，绝不能宣称“已确认”；P2 仅保留“三分类/partial 校准与低置信转人审”的工程价值，且百炼 binary 单视图在 strict 上更强。详见 `research/fresh2/docs/FRESH2_CONFIRMATION*.md`、`research/second_annotator/docs/SECOND_ANNOTATOR_AND_CENSUS.md`、`docs/NUMBERS.md` 4o–4q。

---

## 5. 结论矩阵：能说什么、不能说什么

| 结论 | 证据 | 边界/禁止夸大 |
|---|---|---|
| 抽取 → 验证 → 修复能提升证据合法率、但会净丢正确三元组 | ASAP 证据合法率 98.97%→100%；净 −27 正确三元组 | 不要说“修复一定提升方面 F1”（方面 F1 0.6648→0.6627） |
| 强制引用不足以保证归因 | 25%–30% 引用不支持；169 条 claim 修复 11/1，p=0.0063 | 原修复收益主要来自改写，不是换引用 |
| 归因判断强依赖 judge | LLM vs CE κ≈0.10；CE 替换在 LLM 下 43.8%、CE 下 91.7% | 不能只报单一 judge 的修复收益 |
| 人审显示 κ≈0.10 部分是 strict vs partial 目标错配 | 合并 100/500：Qwen-strict κ=0.519、RoBERTa-lenient κ=0.399；P4 strict-no 0/9 | 人审只有 100 claims、同一标注者；B 为分层样本 |
| 3-class partial judge 是 lenient/partial 校准层 | A OOF QWK 0.501；B QWK 0.534 vs Qwen 0.607；lenient κ 0.671 vs 0.393 | 不要说“3C 超过 Qwen”或“解决 partial” |
| 融合校准有希望但不稳定 | 主模型 B QWK 0.641、ECE 0.039；simple fusion B 0.728 但 A OOF 0.468 | 不宣称稳定 SOTA；strict 仍低于 Qwen |
| Rerank-Repair：B 正向，fresh 未复现 | B strict 56→64%（+8pp，4/0，p=0.125）；fresh 50 仅 78→80%（+2pp，3/2，p=1.0）；合并 n=100 +5pp（7/2，p=0.18），strict&preserved +2pp；仅 ce_add 一致正向 | 同批/同一标注者；fresh 仍非全新 corpus；不能宣称稳定有效/SOTA |
| 8B 序数 LoRA judge 有 partial 召回但无全面优势 | A OOF QWK 0.546；B partial 67.0%；B QWK 0.524、strict 显著低于 Qwen | 不宣称超过 Qwen/3C；mixed/negative |
| 评论内注入可劫持 LLM judge，CE/对抗微调更稳 | Qwen base 84.0%→direct 12.5%；hardened 54.4%；CE flip 0.5%；adv flip 0% | 281 行模板攻击的受控实验；不宣称真实攻击率/防御 SOTA |
| P2 多视图选择性审计 | A 250 行校准；B exact 0.792 vs Qwen 0.576（Δ+0.216，CI [+0.076,+0.352]）、strict κ 0.656、lenient κ 0.850、partial R 0.864；fresh 92 行 exact 0.837、strict κ 0.584；50% 覆盖 B exact 0.840 / fresh 0.978 | B 已被多次分析；fresh 不显著且类别不均衡；百炼 binary strict 更强（B 0.892/κ .784；fresh 0.880/κ .596）；不宣称 SOTA |
| ORPO 单次修复 v2：格式修复但内容为负 | 严格单 JSON 50/50；新盲审 strict 56%→46%（1 修复/6 退化，p=0.125）；4 远程 judge 无提升 | 同一批 B claim/同一标注者；preserved 97% 但引用冲突；不能替代 Rerank-Repair |
| **Fresh2 预注册确认：H1 未确认** | 第一标注者 Δexact +0.042 [−0.038,+0.122]（n.s.）；第二标注者 −0.042 [−0.130,+0.042]（n.s.，且 stack strict 显著低于百炼/Qwen）；p2_stack exact 0.674 vs Qwen 0.632 / 百炼 binary 0.676；50% 覆盖 exact 0.836 | 不得说“Fresh2 确认 p2_stack 优”；不得说“证明 Qwen 更好”；百炼 binary strict 仍最强；Qwen one-hot 无置信排序，50% 对比仅形式参考 |
| **第二标注者 IAA（Fresh2 / A/B 50）** | Fresh2 strict κ 0.646 [0.532,0.756]、lenient κ 0.954、QWK 0.839；A/B 50 条 strict κ 0.810 [0.656,0.936]、lenient κ 0.819；preserved κ Fresh2 0.855 / A/B 50 −0.018（不稳定） | 100/50 claims、两批标注者；strict/lenient 可用但 partial 边界噪声大；不是全量双标 |
| **169 条全量 census** | original strict 59.8% / lenient 94.1%；P1 29.6%/68.6%；P2 24.9%/71.6%；P3 60.4%/94.1%；P4 54.8%/94.6%（n=168） | 仍单人、分批；剩余 69 条 original strict 69.6% 高于 A/B 53.0%，batch drift 存在；P4 少 1 条 |
| **闭源端到端基线（自动 judge）** | 同 72 packs 原始评论直出：DeepSeek 95.14% / qwen3.8-flash 93.69% / Kimi 95.20% vs 本地流水线 76.50% 支持率 | 自动 Qwen judge、非人审；输入/prompt 不同、claim 不配对；不能直接宣称闭源模型更好，但说明本地流水线不占优 |

完整“禁止表述”见 [`NUMBERS.md`](NUMBERS.md) 各节与 [`QA_CHEATSHEET.md`](QA_CHEATSHEET.md)。

---

## 6. 交付物与文件索引

### 6.1 报告与演示
- 报告：`docs/report_ccf.pdf` / `docs/report_ccf.docx`（CCF 单栏，**39 页**；第 0 节执行摘要；7.12 三个 GPU 深度实验，表 17–19；7.16 Fresh2 确认，表 22–24）
- 报告源：`docs/REPORT_DRAFT.md`；生成脚本：`scripts/60_make_ccf_report.py`
- PPT：`docs/slides.pptx` / `docs/slides.pdf`（**25 页**；backup 21–25，含 Fresh2 确认）；生成脚本：`scripts/61_make_slides.py`
- 答辩材料：`docs/QA_CHEATSHEET.md`（26 题）、`docs/NUMBERS.md`、`docs/PRESENTER_SCRIPT.md`、`docs/REHEARSAL_CHECKLIST.md`
- 备份演示：`docs/demo_backup.gif`
- 图表：`docs/figures/`（11 个 PNG，含 report/PPT/demo 图）

### 6.2 专题文档
- 基础与忠实修复：`docs/FAITHFUL_REPAIR.md`、`docs/VERIFIER_ANALYSIS.md`、`docs/ASAP_ERROR_ANALYSIS.md`、`docs/REPORT_STATS.md`、`docs/RESULTS.md`
- CRA 与人审：`research/cra_pilot/CRA_PILOT.md`、`research/cra_pilot/docs/HUMAN_AUDIT.md`、`research/cra_pilot/docs/AUDIT_B.md`
- GPU 升级：`research/gpu_upgrade/docs/` 下
  - `GPU_JUDGE_ROBUSTNESS.md`
  - `PARTIAL_JUDGE.md`、`PARTIAL_JUDGE_B.md`
  - `C_HARDNEG.md`
  - `CHECKLIST_STACK.md`、`CHECKLIST_STACK_PER_VERSION.md`
  - `RERANK_REPAIR_AUDIT.md`
- 三个深度实验：`research/gpu_upgrade/docs/LORA_JUDGE.md`、`INJECTION_ROBUST.md`、`ORPO_REPAIR.md`（含 v2 盲审与百炼 panel）

### 6.3 结果目录（`results/` 与 `research/`）
- 基础：`results/exp_*.json`、`results/eval_*.json`、`results/absa_*.json`、`results/report_*.json`、`results/faithful_repair_*.json`、`results/repair_yield.json`、`results/operating_points.*`
- CRA：`research/cra_pilot/results/judge_scores.jsonl`、`human_audit_results.json`、`cra_results.json`、`research/cra_pilot/data/*`（原始评论/审核页仅服务器）
- GPU 升级：`results/gpu_upgrade/{judge_eval,partial_judge,partial_judge_external_b,audit_b_results,c_hardneg_eval,hardneg_stats}.json`；`checklist_stack/`；`rerank_repair/`
- 三个深度实验：
  - `results/gpu_upgrade/lora_judge/{lora_judge_eval,stage1_metrics,lora_judge_analysis}.json`
  - `results/gpu_upgrade/injection_robust/{qwen_injection_results.jsonl,qwen_injection_summary.json,injection_ce_results.jsonl,injection_ce_summary.json,adv_verifier_eval.json,injection_analysis.json}`
  - `results/gpu_upgrade/dpo_repair/{dpo_orpo_eval,dpo_data_stats,dpo_auto_scores,qwen_dpo_scores,orpo_analysis}.json`

### 6.4 仅服务器、不提交 GitHub 的产物（`.gitignore`）
- 原始评论/中间数据：`data/raw/`、`data/interim/`、`data/cache/`；CRA 原始 claims / 审核页面
- 模型权重：`results/models/`（含 10 CE、3C、hard-neg、对抗验证器、LoRA adapters）
- 原始生成/偏好对：`results/gpu_upgrade/rerank_repair/raw/`、`results/gpu_upgrade/dpo_repair/raw/`、`dpo_repair/adapters/`、`lora_judge/adapters/`
- 硬负样本派生 pairs、checklist 原始输出等

理由：仓库为 public，原始评论/生成文本与权重不提交；提交的是去重后的指标、分析 JSON、脚本与文档。

---

## 7. 复现与算力说明

- 服务器路径：`/home/jsjb/data/nlp_final/trustvoc`；Python：`/home/jsjb/data/miniconda3/envs/proj-env/bin/python`。
- 生成/评分：本地 vLLM Qwen3-8B（`vllm-jiesujiban.service`，8000 端口，max-model-len 8192，关闭 thinking）；LLM 调用走 SQLite 缓存，无外部 API 费用。
- 每个 GPU 训练窗口前临时停 vLLM，结束后 `systemctl start` 并验证：
  - `systemctl is-active vllm-jiesujiban.service` → active；
  - `curl /v1/models` → 200；
  - `nvidia-smi` 显存回到 ~22.5GB；
  - jiesujiban 端口 30004 / 30006 → 302。
- GPU 用时记录：
  - Faithful repair BERT/RoBERTa CE：各 87.1s；
  - 3C-Qwen3-LoRA：约 40.0 min（含 5-fold OOF ×2 seeds + B 外部）；
  - 注入对抗微调：每个 ~178s；
  - ORPO：训练 498.7s；含生成与排序评估总 731.5s。
- 关键脚本：
  - 基础：`scripts/01–27`；合成与 faithful repair：`scripts/35–43`；
  - CRA：`70–74`；GPU 升级：`80–111`；
  - 深度实验：`112`（LoRA）、`114–116`（注入）、`118–120`（ORPO）、`121–125`（分析/集成）；
  - 检查：`python scripts/87_check_project.py`。

---

## 8. 当前局限与风险（统一口径）

1. **人审规模与构成（2026-12-17 更新）**：A/B 100 claims 全部有独立第二标注者（`second_ab_50` + `second_ab_rest50`；strict κ 0.796、lenient κ 0.847、QWK 0.871）＋ census 补齐其余 69 条（169 条全量 census，仍同一标注者分批、含 batch drift；P4 168 条有效）＋ Fresh2 100 claims 双标注（strict κ 0.646、lenient κ 0.954）＋ 闭源基线盲人审 160 claims 双标注（40 packs×4 来源；strict κ 0.697、exact 0.956）；B 按 Qwen 分层不是随机样本；Fresh2 预注册确认 H1 未确认（见 4.12）；基线人审显示本地流水线 strict 75.0% vs 基线 97.5–100%（Δ −24.2pp，显著），见 4.12。
2. **同源 judge 风险**：Rerank-Repair 的 chosen 与评估都用到 10 CE / 3C / Qwen，存在同源与循环风险；ORPO 更明显。
3. **合成标签**：18,446 对由“方面关键词 + 极性方向”程序化生成，高 F1 只说明学会匹配规则，不代表真实聚合 claim 的语义质量。
4. **strict / lenient 目标错配**：Qwen 偏向 strict，3C 偏向 lenient/partial；目前没有单一 judge 同时做好两者。
5. **修复不是单调收益**：ASAP 修复净丢 27 个正确三元组；claim 修复有人审确认但 judge-dependent；Rerank-Repair B +8pp 不显著且 fresh 复验仅 +2pp（未复现），合并 +5pp（p=0.18）；只有 ce_add 一致正向。
6. **三个深度实验的证据等级**：LoRA judge 是 mixed/negative；注入是受控 pilot；ORPO 已补新盲审与 4 模型百炼面板，结论为格式成功但 human strict 下降（56→46%）的负结果。它们适合写进报告作为“诚实的探索与边界”，不适合包装成 SOTA。
7. **可复现性**：部分 GPU 结果依赖服务器本地模型/缓存；随机种子固定（seed=42/43/44），但在小样本上仍有明显方差。

---

## 9. 后续可选技术方向（未排期，项目未冻结）

> 以下仅为可选路线，当前没有自动启动任何任务；按需要再排优先级。

1. **ORPO 新输出盲人审已完成（2026-12-15）**：v2 严格单 JSON 50/50；33 条改动候选新盲审 strict 56→46%（负结果）；4 个百炼远程 judge 无提升。P1 fresh 复验亦已完成：B 的 +8pp 未复现（fresh +2pp，p=1.0），下一步需要全新 corpus/第二标注者或聚焦 ce_add。
2. **注入鲁棒性扩展**：多引用攻击位置、非模板化/隐蔽攻击、攻击成功率与误拒 trade-off；或把 `<evidence>` 隔离作为标准评测协议。
3. **部署校准层而非替换 judge（P2 已做，2026-12-15）**：p2_stack 风险–覆盖 B 50% 覆盖 exact 0.840 / fresh 0.978；可作为低置信转人审路由；下一步需更大随机样本与第二标注者复验，避免再追单一 SOTA 数字。
4. **Rerank-Repair 独立复验（已做，2026-12-15）**：fresh 50/69 仅 +2pp（3/2，p=1.0），B 的 +8pp 未复现；下一步需要全新 corpus/第二标注者，或聚焦 ce_add 单动作。
5. **把新 judge/guard 接入 Streamlit 演示**：让 Faithful Repair tab 能看到 10 CE/3C/Qwen 分歧与 drift guard 决策（当前 demo 已有 judge 分歧展示，可继续扩展）。
6. **成本与缓存**：统计各阶段 token/延迟与缓存命中，整理成可复现成本表。
7. **闭源基线盲人审与 A/B 第二标注者（已完成，2026-12-17）**：`baseline_primary`/`baseline_second`（160 claims 双标注）与 `second_ab_rest50`（50 条/350 判断）均已回收并分析；结果见 4.12、`NUMBERS.md` 4s/4t 与 `research/fresh2/docs/BASELINE_AUDIT*.md`、`research/second_annotator/docs/SECOND_ANNOTATOR_AND_CENSUS.md`。

---

## 10. 文档维护约定

- **数字真源**：任何对外数字先查 [`NUMBERS.md`](NUMBERS.md)；新增实验先加 4x 小节，再改报告/PPT/README。
- **报告/PPT 重建**：改 `docs/REPORT_DRAFT.md` 或 `scripts/60/61` 后，跑 `scripts/60_make_ccf_report.py`、`scripts/61_make_slides.py`，再跑 `scripts/87_check_project.py` 并检查 PDF 页数与 PPT 页数。
- **原始数据边界**：新增实验若含原始评论/生成文本，只写分析结果到仓库，原始文件放服务器并加入 `.gitignore`。
- **阶段记录**：在 [`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md) 追加日期与结论；详细方法放 `research/gpu_upgrade/docs/` 对应专题文档。

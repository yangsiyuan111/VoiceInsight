# VoiceInsight · 可信客户之声分析（TrustVoC）

面向《自然语言处理》课程期末工程项目。

本项目的核心问题不是"能不能用大模型分析用户评论"，而是**分析结果是否可信、能否追溯到原文**。
我们实现了一个分类体系参数化的**抽取 → 验证 → 修复**多智能体流水线，并在聚合洞察报告上引入
**claim 级证据归因核验与修复**。

> 完整工作台账（含全部实验、数字、文件索引与局限）：[`docs/PROJECT_WORKLOG.md`](docs/PROJECT_WORKLOG.md)
> 开源范围与复现说明：[`docs/OPEN_SOURCE_MANIFEST.md`](docs/OPEN_SOURCE_MANIFEST.md)；许可证：[`LICENSE`](LICENSE)
> 短板修复与预注册：[`docs/PREREGISTRATION_FRESH2.md`](docs/PREREGISTRATION_FRESH2.md)、[`docs/PREREGISTRATION_BASELINE_AUDIT.md`](docs/PREREGISTRATION_BASELINE_AUDIT.md)、[`docs/AUDIT_PACKAGES_V2.md`](docs/AUDIT_PACKAGES_V2.md)
> 文档总索引：[`docs/README.md`](docs/README.md)；服务器运维说明：[`docs/SERVER_OPERATIONS.md`](docs/SERVER_OPERATIONS.md)
> 项目持续开发中，未冻结；规范数字以 [`docs/NUMBERS.md`](docs/NUMBERS.md) 为准。

## 核心结果（真实运行）

### 1. 文档级情感（固定 2k 子集 / 全测试集）
| 方法 | Macro-F1 |
|---|---|
| BERT-base-chinese 微调（CPU，15k 样本） | **0.9420**（全测试集） |
| TF-IDF 字符 n-gram + LR | 0.9336（全测试集）/ 0.9323（2k 子集） |
| Qwen3-8B zero-shot | 0.8847 |
| Qwen3-8B few-shot (k=6) | 0.8827 |

### 2. 方面级抽取（ASAP 人工标注测试集，n=4,940，18 类）
| 配置 | 方面 P | 方面 R | 方面 F1 | 极性准确率 | 宽松三元组 F1 | 证据合法率 |
|---|---|---|---|---|---|---|
| 单次抽取 | 0.7398 | 0.6036 | 0.6648 | 0.6903 | 0.4589 | 98.97% |
| 抽取+验证（不修复） | 0.7480 | 0.5887 | 0.6589 | 0.6987 | 0.4604 | 100% |
| 仅证据子串检查+修复 | 0.7403 | 0.5995 | 0.6625 | 0.6912 | 0.4579 | 100% |
| 完整验证+修复 | 0.7442 | 0.5973 | 0.6627 | 0.6960 | **0.4612** | 100% |

验证器决策分析：拒绝率 3.5%，拒绝精确率 81.6%，错误召回率仅 5–7%（高精确、低召回）。
严格提示词将错误召回率提升到 26.1%（500 条子集），说明验证器强度是可调的精确率-召回率旋钮。

### 3. 报告级归因（电商 9 品类，882 条评论）
- 强制引用后仍有约 25%–30% 的引用不能直接支撑结论（未验证 70.2%、验证 75.3%）；
- claim 级核验+修复：未验证 70.2%→78.6%（7 修复/0 退化，p=0.0156），验证 75.3%→78.8%（4/1，p=0.375）；合并 169 条 11 修复/1 退化，p=0.0063。

### 4. Faithful repair：重引用 vs 改写（GPU，169 条 claim）
- 用 450 个合成 VoC 报告、18,446 条 claim-review 对训练 BERT/RoBERTa 归因验证器（每个 87 秒；合成 held-out F1 0.9869/0.9721）；
- 原修复的 +7–8pp **主要来自带反馈的 claim 改写**：46 条原始不支持 claim 修复 8 条（17.4%，p=0.0078），而非换引用；
- 只换引用在 LLM judge 下不提升（10/10，p=1.0）；CE 替换在 LLM judge 下 43.8%、在 CE judge 下 91.7%——**judge 结论相反**；
- 唯一两种 judge 都不伤的引用动作是**增补**：LLM 74.6%（+1.8pp，p=0.375），引用精确率 0.597→0.661；
- 两个 judge 一致性仅 κ≈0.10；100 条人审（A 50 + B 50，500 判断）显示合并口径 Qwen 与 strict 更一致（κ=0.519）、RoBERTa 与 lenient 更一致（κ=0.399），κ≈0.10 部分是 strict vs partial 的目标错配；P4 弱化未在人审 strict-no 上确认（0/9，lenient 1/9），详见 `docs/FAITHFUL_REPAIR.md`、`research/cra_pilot/docs/HUMAN_AUDIT.md` 与 `AUDIT_B.md`。
- **GPU judge 稳健性**：训练 10 个 cross-encoder（BERT/RoBERTa 各 3 seeds、RoBERTa-large 2 seeds、hard-neg 2）+ 3 种集成；种子 strict κ 极差 BERT 0.250–0.332（极差 0.082）、RoBERTa 0.247–0.288，large 0.256，ensemble 0.268–0.294（Qwen 0.423）。结论：种子噪声不可忽略；多 seed 集成降低方差但未超过 Qwen strict；strict/partial 仍是重要来源。详见 `research/gpu_upgrade/docs/GPU_JUDGE_ROBUSTNESS.md`。
- **3-class partial-aware judge**：把二分类 BERT/RoBERTa 编码器接上 no/partial/yes 三分类头，在 A 的 50 条人审上做 claim-level 5-fold OOF；最佳 3C RoBERTa 的 **QWK 0.501**（binary 最好 0.450）、**partial recall 46.4%**。B 外部测试：QWK 0.534（Qwen B 0.607）、partial 60.2%、strict κ 0.304、lenient κ 0.671（Qwen B strict 0.601 / lenient 0.393）。3C 是 partial/lenient 校准层，不是 Qwen strict 的替代；详见 `research/gpu_upgrade/docs/PARTIAL_JUDGE.md` 与 `PARTIAL_JUDGE_B.md`。
- **C 真实硬负样本 verifier**：用 A 的 50 条人审真实 pairs 训练二分类 CE（human no 权重 2.5），B 外部测试 strict κ 0.127–0.152、lenient 最好 0.508（base CE 0.437、Qwen 0.393、3C 0.671）；C 对 lenient 有一点帮助，但没有解决 strict，是 mixed/negative result，详见 `research/gpu_upgrade/docs/C_HARDNEG.md`。
- **Checklist + 自一致性 + 多视图校准（D）**：在 100 条人审上做 A 开发 / B 外部测试（Qwen 4 项 checklist × N=5，stacking 在 A 上 claim-level OOF）。预注册主模型 `Qwen+3C+checklist` 在 B 外部 QWK 0.641、partial 58.0%、strict κ 0.480（QWK 与 Qwen 0.607 差异不显著，strict 显著低于 Qwen 0.601）；简单 Qwen+3C 融合在 B 外部 QWK 0.7275、lenient 0.7917、partial 77.3%，但 A OOF 仅 QWK 0.468、ECE 0.143，对 batch 敏感、不是稳定 SOTA；checklist 单独 B QWK 0.519、partial 14.8%，N=5 自一致性只提升 0.5–1.4pp。主模型校准最好（ECE 0.039）；per-version 诊断显示融合收益不在 P1（非 P1 / P2+P4 exact +17pp），但 strict 仍未胜 Qwen；详见 `research/gpu_upgrade/docs/CHECKLIST_STACK.md` 与 `CHECKLIST_STACK_PER_VERSION.md`。
- **Rerank-Repair（E，盲人审 + 新鲜复验）**：169 条 cited claim 生成 4 策略 ×2 候选 → 10 CE + 3C（A-only）+ Qwen 多视图 → 硬 drift guard → 预注册主选择器；B 50 条盲审 human strict 56.0%→64.0%（+8.0pp；4 修复/0 退化；p=0.125），strict&preserved 60.0%（3/1）；但未人审的剩余 69 条中抽 50 条 fresh 复验仅 78.0%→80.0%（+2.0pp；3/2；p=1.0），strict&preserved 78→78（3/3）；合并 B+fresh（n=100）67.0%→72.0%（+5.0pp；7/2；p=0.18），strict&preserved 67%→69%。B 的 +8pp 未被独立复现；ce_add 是唯一一致增益（fresh 16 条 68.8%→87.5%，3/0）；详见 `research/gpu_upgrade/docs/RERANK_REPAIR_AUDIT.md` 与 `RERANK_REPAIR_FRESH_AUDIT.md`。

- **3C-Qwen3-LoRA（序数 partial-aware 8B judge）**：4-bit QLoRA 在 4k 合成对 + A 250 行训练，A OOF QWK 0.546（3C 0.501）、B partial recall 67.0%（最高）但 B QWK 0.524 未超 3C、strict 显著低于 Qwen；mixed/negative，不能替代 Qwen strict；详见 `research/gpu_upgrade/docs/LORA_JUDGE.md`。
- **评论注入鲁棒性**：281 行 label-preserving 注入攻击下，Qwen base clean 84.0%→direct 12.5%（flip 85.2%）；hardened direct 54.4%；CE 10-judge mean 74.4%→74.1%（flip 0.5%）；对抗微调 BERT/RoBERTa flip=0%；详见 `research/gpu_upgrade/docs/INJECTION_ROBUST.md`。
- **ORPO 单次修复蒸馏（v2 + 新盲人审）**：119 claims / 248 对，B 50 留出；v2 约束单 JSON 后严格单 JSON 50/50，改动 33、guard 违规 2；新盲审 33 条改动候选显示 human strict 56.0%→46.0%（−10.0pp；1 修复/6 退化），strict&preserved 同为 46.0%，preserved 97.0%；4 个百炼远程 judge 面板也无显著提升（qwen-plus +2pp、2/1；其余持平或略降），仅 10 CE 自动代理 +0.025（与选择器同源）；属负结果，不能替代 Rerank-Repair；详见 `research/gpu_upgrade/docs/ORPO_REPAIR.md`。

- **P2 多视图选择性审计**：A 250 行校准（Qwen + 3C + 10 CE + 百炼 3 模型 panel）；B 外部 p2_stack exact 0.792（vs Qwen 0.576，Δ +0.216，CI [+0.076,+0.352]）、strict κ 0.656、lenient κ 0.850、partial R 0.864；fresh 92 行 exact 0.837、strict κ 0.584；risk–coverage 50% 覆盖 B exact 0.840/fresh 0.978；百炼 binary strict 更强（B 0.892/κ .784；fresh 0.880/κ .596）；fresh 增益不显著、类别不均衡，不宣称 SOTA；详见 `research/gpu_upgrade/docs/SELECTIVE_AUDIT.md`。

- **Fresh2 预注册独立确认（2026-12-16 完成，负面/未确认）**：全新评论 packs（9 品类 × 8 × 24 条 = 72 报告 / 1,728 评论 / 685 cited claims，含新品类洗发水）抽 100 claims × 5 版本 = 500 行；第一标注者下主终点 H1（`p2_stack` vs Qwen binary exact）Δ = **+0.042，95% CI [−0.038, +0.122]（未确认）**；第二标注者下 Δ = −0.042 [−0.130, +0.042]（也未确认），且 strict/exact 显著低于百炼 binary；IAA strict κ 0.646 / lenient κ 0.954（A/B 100 条第二标注者 strict κ 0.796 / lenient κ 0.847 / QWK 0.871）；169 条全量 census：original strict 59.8% / lenient 94.1%，P1 29.6%/68.6%，P2 24.9%/71.6%，P3 60.4%/94.1%，P4 54.8%/94.6%。详见 `research/fresh2/docs/FRESH2_CONFIRMATION.md`、`research/second_annotator/docs/SECOND_ANNOTATOR_AND_CENSUS.md`、`docs/NUMBERS.md` 4n–4q。
- **闭源端到端基线盲人审（2026-12-17）**：40 packs × 4 来源 = 160 claims 双标注；human strict 支持率本地流水线 **75.0%** vs DeepSeek **97.5%** / qwen3.8-flash **100%** / Kimi **100%**，本地−基线平均 **−24.2pp**（95% CI [−38.3,−10.8]）；lenient 92.5% vs 100%（Δ −7.5pp，n.s.）；第二标注者 Δ −18.3pp [−32.5,−5.0]；IAA exact 0.956、strict κ 0.697；自动 Qwen 在该 160 条上（90% vs 95%）低估差距。人审确认 citation-support 差距真实存在；边界见 `research/fresh2/docs/BASELINE_AUDIT.md`、`docs/NUMBERS.md` 4t。

## 课程报告与演示材料（当前版）
- 完整工作总览：`docs/PROJECT_WORKLOG.md`；技术交付清单：`docs/FINAL_DELIVERABLES.md`
- 报告：`docs/report_ccf.pdf` / `docs/report_ccf.docx`（CCF 单栏格式，39 页，含第 0 节执行摘要与 7.16 Fresh2 确认）
- PPT：`docs/slides.pptx` / `docs/slides.pdf`（25 页，含 backup 21–25）
- 讲稿：`docs/PRESENTER_SCRIPT.md`；Q&A：`docs/QA_CHEATSHEET.md`（26 题）
- 数字真源：`docs/NUMBERS.md`；排练清单：`docs/REHEARSAL_CHECKLIST.md`
- 备份演示：`docs/demo_backup.gif`
- 说明：旧版报告已归档到 `docs/archive/report.pdf`；当前以 `report_ccf.pdf`（39 页）为准；docs 全部文件见 `docs/README.md`。

## 目录
```
src/absa/       taxonomy、抽取、验证（宽松/严格）、修复流水线
src/report/     聚合、报告生成、claim 核验与修复
src/eval/       分类/BASA 指标、bootstrap、McNemar
src/llm/        本地 vLLM 客户端（SQLite 缓存、并发）
scripts/        数据构建、ASAP 准备、训练、实验、评测、统计、图表（01–152）
app/            Streamlit 演示系统
docs/           报告/PPT、工作台账、数字真源、Q&A、专题文档、图表
research/       CRA 人审与 GPU 升级专题结果/文档（原始评论除外）
results/        实验输出（json/jsonl 汇总与人审标签；权重/原始文本仅服务器）
data/           可公开的派生小文件（原始/中间数据已 gitignore）
legacy/         早期规划与前端脚手架（不参与主流水线）
```

## 快速开始
```bash
python scripts/01_build_dataset.py
python scripts/09_prepare_asap.py
python scripts/02_train_tfidf.py
python scripts/03_train_bert.py            # CPU，较慢
python scripts/04_eval_llm_sentiment.py --mode zero_shot
python scripts/05_run_absa.py --input data/interim/asap_test.csv --taxonomy asap --config full --workers 12
python scripts/06_eval_absa.py --gold data/gold/asap_gold.csv --preds results/absa_asap_full.jsonl --texts_csv data/interim/asap_test.csv
python scripts/10_make_report_sample.py
python scripts/10b_make_report_sample_extra.py
python scripts/05_run_absa.py --input data/interim/report_sample_500.csv --taxonomy ecommerce --config full --workers 10
python scripts/11_generate_reports.py
python scripts/12_eval_faithfulness.py
python scripts/13_repair_reports.py --condition verified_cited --out results/report_repair_eval.json
python scripts/14_compile_results.py
python scripts/18_make_figures.py
python scripts/87_check_project.py          # 交付物/数字/页面一致性检查
python scripts/145_verify_headline_numbers.py  # 无需原始数据的公开数字复算（134 项断言）
pytest -q tests                             # 指标 / 审计辅助函数单元测试
python -m streamlit run app/streamlit_app.py --server.port 8501 --server.address 127.0.0.1
```

## 数据与引用
- **ASAP**：Bu et al., *ASAP: A Chinese Review Dataset Towards Aspect Category Sentiment Analysis and Rating Prediction*, NAACL 2021. 仓库：https://github.com/Meituan-Dianping/asap （Apache-2.0）。本项目使用其 4,940 条测试集。
- **online_shopping_10_cats**：谭松波中文情感挖掘语料库的社区镜像，仅用于课程内部实验与演示。
- **ChnSentiCorp**：备用数据，未用于主实验。

## 计算环境与复现
- 本地 vLLM 服务：Qwen3-8B，OpenAI 兼容接口，关闭 thinking；所有调用走 SQLite 缓存，无外部 API 费用。
- 所有随机过程 seed=42；数据划分固定于 `data/interim/splits_seed42.csv`。
- 详细实验记录见 `docs/EXPERIMENT_LOG.md`；完整台账见 `docs/PROJECT_WORKLOG.md`；规范数字见 `docs/NUMBERS.md`。

## 开源与许可
- 代码、文档与自产结果采用 **MIT License**（见 [`LICENSE`](LICENSE)）；第三方数据集（ASAP 等）与预训练模型遵循各自原始许可/条款，见 [`docs/DATA_PROVENANCE.md`](docs/DATA_PROVENANCE.md)。
- **完整开源范围、服务器端权重/原始评论排除清单与复现路径**见 [`docs/OPEN_SOURCE_MANIFEST.md`](docs/OPEN_SOURCE_MANIFEST.md)。
- 外部服务凭据只通过环境变量提供（模板见 [`.env.example`](.env.example)），仓库不包含任何 API key、登录信息或私有服务地址。
- 仓库 URL：https://github.com/yangsiyuan111/VoiceInsight

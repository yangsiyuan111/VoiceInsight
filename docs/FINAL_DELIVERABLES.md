# 技术交付清单（持续更新）

> 更新时间：2026-12-15。完整工作台账见 [`PROJECT_WORKLOG.md`](PROJECT_WORKLOG.md)；数字真源见 [`NUMBERS.md`](NUMBERS.md)。

## 1. 代码与系统
- `src/absa/`：taxonomy、抽取、验证（宽松/严格）、修复流水线
- `src/report/`：聚合、报告生成、claim 核验、claim 修复
- `src/eval/`：分类指标、bootstrap、McNemar、ABSA 指标
- `src/llm/`：本地 vLLM 客户端（SQLite 缓存、并发、JSON 解析）
- `scripts/01–152`：数据构建、训练、ASAP 抽取/验证/修复/评测、报告生成、CRA 扰动、judge 稳健性、3C/融合校准、Rerank-Repair、三个 GPU 深度实验、报告/PPT 构建与一致性检查；**2026-12-16/17 新增 136–152**：盲审包 V2、第二标注者/census/Fresh2 语料与预注册分析、百炼端到端基线、公开数字复算、第二标注者敏感性复评、管线-基线自动对比、全量 census judge 评估（150）、A/B 100 条 IAA 合并（151）、基线人审 IAA（152）
- `app/streamlit_app.py`：6 个 tab 的演示系统（数据概览 / 方面抽取与证据 / 验证日志 / 洞察报告 / Faithful Repair / ASAP 基准）
- `README.md`、`requirements.txt`、`.gitignore`

## 2. 数据
- ASAP：4,940 条人工标注测试集（Apache 2.0，已引用），18 类、28,362 条方面-极性标签
- online_shopping_10_cats：清洗后 62,774 条，划分 43,876 / 9,402 / 9,403（seed=42）
- ChnSentiCorp：12,000 条（备用，未进入主实验）
- 报告样本：9 品类、882 条评论、36 份报告、317 条 claims（169 条有引用）
- 合成 VoC：4,468 条评论 → 450 报告 → 18,446 条 claim-review 对
- 人审：A 50 claims/250 判断、B 50 claims/250 判断、合并 100/500；Rerank 盲审 85 个改动候选
- **Fresh2（预注册全新确认语料）**：val+test 未使用评论 16,743 条候选 → 9 品类 × 8 packs × 24 条 = 72 packs/1,728 评论 → 72 报告/685 cited claims → 分层抽 100 claims（500 版本行、700 判断盲审包）；统计见 `results/fresh2/`、`research/fresh2/docs/FRESH2_CORPUS.md`
- **盲审包 V2**：`second_ab`（100 claims/700 判断）、`second_ab_50`（50 claims/350 判断）、`census_remaining`（69 claims/481 判断）、`fresh2_primary` + `fresh2_second`（100 claims/700 判断）；说明见 `docs/AUDIT_PACKAGES_V2.md`；**2026-12-17 新增**：`second_ab_rest50`（剩余 50 条 A/B，350 判断）与 `baseline_primary`/`baseline_second`（40 packs × 4 来源 = 160 claims，160 判断；闭源端到端基线盲人审）
- 来源、MD5、许可：`docs/DATA_PROVENANCE.md`

## 3. 实验（全部已完成）
- 文档级情感：BERT 0.9420 / TF-IDF 0.9336 / Qwen3-8B zero-shot 0.8847 / few-shot 0.8827
- ASAP 方面级：single_pass / verify_only / evidence_only / full（4,940 条）；strict 子集 500 条
- 报告忠实性 2×2：9 品类 882 条；claim 修复合并 169 条 11 修复 / 1 退化（p=0.0063）
- Faithful Repair 因果分解：18,446 对训练 BERT/RoBERTa CE；169 条 claim 的三臂干预；+7–8pp 主要来自改写
- CRA pilot：169 × 5 版本，3 judge；人审 A；证据 break vs 措辞 break
- Judge 稳健性：10 个 cross-encoder + 3 集成
- 3C partial-aware judge：A OOF QWK 0.501；B 外部 QWK 0.534
- 人审 B + 合并 100 条：Qwen-strict κ=0.519、RoBERTa-lenient κ=0.399
- C 真实硬负样本 verifier：strict κ 0.127–0.152，lenient 最好 0.508（mixed）
- Checklist + 自一致性 + 多视图校准：主模型 B QWK 0.641；simple fusion B 0.728 但 A OOF 0.468
- Rerank-Repair 盲审 + 新鲜复验：B strict 56.0%→64.0%（+8.0pp，4/0，p=0.125）；fresh 50/69 仅 78.0%→80.0%（+2.0pp，3/2，p=1.0），strict&preserved 78→78（3/3）；合并 n=100 67→72%（+5pp，7/2，p=0.18）；B 的 +8pp 未独立复现
- 3C-Qwen3-LoRA：A OOF QWK 0.546；B partial recall 67.0%、B QWK 0.524（mixed/negative）
- 评论注入鲁棒性：281 行、4 类攻击；Qwen base direct 84.0%→12.5%；CE flip 0.5%；对抗微调 flip 0%
- P2 多视图选择性审计：A 250 行校准（Qwen+3C+10 CE+百炼 3 panel）；B exact 0.792（vs Qwen 0.576，Δ+0.216，CI [+0.076,+0.352]）、strict κ 0.656、lenient κ 0.850；fresh 92 行 exact 0.837、strict κ 0.584；50% 覆盖 B exact 0.840/fresh 0.978
- ORPO 修复蒸馏 v2：119 claims / 248 对；严格单 JSON 50/50；新盲审 33 改动 candidate strict 56.0%→46.0%（1 修复/6 退化）；4 个百炼远程 judge 无提升；负结果
- **Fresh2 预注册确认（2026-12-16 晚）**：H1 未确认（第一标注者 Δexact +0.042 [−0.038,+0.122]；第二标注者 −0.042 [−0.130,+0.042]）；IAA strict κ 0.646 / lenient κ 0.954（Fresh2）、A/B 50 条 strict κ 0.810；169 条全量 census；P2 标签敏感性；闭源端到端基线自动对比（95.1/93.7/95.2 vs 76.5）
- 结果文件：`results/`、`research/cra_pilot/results/`、`results/gpu_upgrade/`（含 `selective_audit/`）、`results/fresh2/`、`results/second_annotator/`；汇总：`docs/NUMBERS.md` 4n–4q

## 4. 文档
- 完整工作总览：`docs/PROJECT_WORKLOG.md`；开源清单：`docs/OPEN_SOURCE_MANIFEST.md`；许可证：`LICENSE`
- 一页执行摘要：`docs/EXECUTIVE_SUMMARY.md`；预注册：`docs/PREREGISTRATION_FRESH2.md`、`docs/PREREGISTRATION_BASELINE_AUDIT.md`；盲审包说明：`docs/AUDIT_PACKAGES_V2.md`
- 测试与公开复算：`pytest -q tests`（10 个单测）、`python scripts/145_verify_headline_numbers.py`（134 项 headline 断言）、`.github/workflows/smoke.yml`
- 报告草稿：`docs/REPORT_DRAFT.md`；最终报告：`docs/report_ccf.pdf` / `docs/report_ccf.docx`（**39 页**，CCF 单栏；含第 0 节执行摘要与 7.16 Fresh2/IAA/census）
- 答辩 PPT：`docs/slides.pptx` / `docs/slides.pdf`（**25 页**，含 backup 21–25）
- 数字真源：`docs/NUMBERS.md`；Q&A：`docs/QA_CHEATSHEET.md`（26 题）；讲稿：`docs/PRESENTER_SCRIPT.md`
- 研究设计：`docs/PROJECT_DESIGN.md`；相关工作：`docs/RELATED_WORK.md` + `docs/references.bib`
- 基础分析：`docs/VERIFIER_ANALYSIS.md`、`docs/ASAP_ERROR_ANALYSIS.md`、`docs/REPORT_STATS.md`、`docs/RESULTS.md`、`docs/FAITHFUL_REPAIR.md`
- GPU 专题：`research/gpu_upgrade/docs/`（11 个主题文档，含 `SELECTIVE_AUDIT.md`）
- CRA 专题：`research/cra_pilot/CRA_PILOT.md`、`research/cra_pilot/docs/`
- 实验日志：`docs/EXPERIMENT_LOG.md`
- 图表：`docs/figures/`（11 个 PNG）

## 5. 演示
- 服务器 Streamlit：`127.0.0.1:8501`（本地可用 SSH 隧道访问）
- 页面：数据概览 / 方面抽取与证据 / 验证日志 / 洞察报告 / Faithful Repair / ASAP 基准
- 备份演示：`docs/demo_backup.gif`

## 6. 复现
- 见 `README.md` 与 `docs/PROJECT_WORKLOG.md` 第 7 节；
- 所有 LLM 调用走本地 vLLM Qwen3-8B，无外部 API 费用；缓存位于 `data/cache/llm_cache.sqlite3`；
- 一致性检查：`python scripts/87_check_project.py`。

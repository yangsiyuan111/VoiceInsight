# 开源清单与复现边界（Open Source Manifest）

- 仓库：https://github.com/yangsiyuan111/VoiceInsight
- 整理日期：2026-12-15
- 当前交付：报告 **39 页**（`docs/report_ccf.pdf` / `.docx`）；PPT **25 页**（`docs/slides.pptx` / `.pdf`）；Q&A **26 题**；`scripts/87_check_project.py` 检查通过。
- 许可证：代码、文档与自产结果采用 **MIT**（见 `LICENSE`）；第三方数据集与预训练模型遵循各自原始许可/条款（见 `docs/DATA_PROVENANCE.md`）。

## 1. 仓库包含什么

| 目录 | 内容 |
|---|---|
| `src/` | 可复用实现：`absa/`（taxonomy、抽取、宽松/严格验证、修复流水线）、`report/`（聚合、带引用报告、claim 核验与修复）、`eval/`（指标、bootstrap、McNemar）、`llm/`（本地 vLLM 客户端、SQLite 缓存、JSON 解析） |
| `app/` | `streamlit_app.py`：6 个 tab 的演示系统（数据概览 / 方面抽取与证据 / 验证日志 / 洞察报告 / Faithful Repair / ASAP 基准） |
| `scripts/` | 01–152 全部研究/工程脚本：基础流水线、ASAP 评测、报告 2×2、Faithful Repair、CRA + 人审、10 CE/3C/融合校准、Rerank-Repair、三个 GPU 深度实验、P1 fresh 复验、P2 选择性审计、**预注册 Fresh2 语料/盲审包/分析（136–152）**、报告/PPT 构建与一致性检查、**公开数字复算 145** |
| `docs/` | 报告（PDF/DOCX + 草稿）、PPT（PPTX/PDF）、完整工作台账 `PROJECT_WORKLOG.md`、数字真源 `NUMBERS.md`、Q&A、讲稿、实验日志、设计文档、图表、数据来源与许可证记录、**预注册 `PREREGISTRATION_FRESH2.md` / `PREREGISTRATION_BASELINE_AUDIT.md`、盲审包说明 `AUDIT_PACKAGES_V2.md`、一页执行摘要 `EXECUTIVE_SUMMARY.md`、文档总索引 `README.md`（docs 内）、服务器说明 `SERVER_OPERATIONS.md`、旧版报告归档 `archive/`** |
| `research/gpu_upgrade/docs/` | 11 个专题技术文档：judge 稳健性、3C partial judge、C 硬负样本、checklist/融合校准、Rerank B 盲审、Rerank fresh 复验、3C-Qwen3-LoRA、评论注入鲁棒性、ORPO 修复蒸馏 v2、P2 选择性审计 |
| `research/cra_pilot/` | CRA 扰动结果、人审 A/B 标签、盲审标签与汇总结果（原始评论/审核页面/盲审 HTML 除外） |
| `research/fresh2/` | Fresh2 语料与确认文档 `docs/FRESH2_CORPUS.md`、`FRESH2_CONFIRMATION*.md`、人审标签 CSV（原始评论/claims/盲审 HTML 仅服务器） |
| `research/second_annotator/` | 第二标注者 IAA、P2 标签敏感性与 169 条全量 census 文档 `docs/SECOND_ANNOTATOR_AND_CENSUS.md` |
| `results/` | 自产实验汇总 JSON/JSONL：基础实验、judge 评估、Rerank 候选评分/选择/盲审、ORPO v2 + 百炼 panel、P2 特征/评估/百炼分数、**Fresh2 计数/清单（`results/fresh2/`）**、以及全部人工审计标签 CSV |
| `data/` | 仅保留可公开的派生小文件（如 `data/gold/` 的方面标注表）；原始评论与中间缓存不入库 |
| `legacy/` | 组员早期规划与前端脚手架，保留作来源记录，不参与主流水线 |
| `README.md` / `LICENSE` / `.env.example` | 入口说明、开源许可、外部 API 环境变量示例 |

**所有关键结论与数字均在仓库内可核对**：`docs/NUMBERS.md` 是规范数字源；每个实验的聚合结果 JSON 与专题文档均在 `results/`、`research/` 下。

## 2. 明确不随公开仓库分发的文件（仅服务器）

| 排除项 | 原因 | 位置 / 规模（服务器） |
|---|---|---|
| 原始评论与中间数据：`online_shopping_10_cats`、ASAP 原始文件、ChnSentiCorp、模型缓存 | 第三方数据许可/仅课程研究使用；不公开再分发原始评论 | `data/raw/`、`data/interim/`、`data/cache/`（约 188MB） |
| 原始 review 文本与审核页面：CRA claims/perturbations 对应原文、`audit_sample*.json`、`audit_tool*.html` | 避免公开逐条评论原文；所有审计标签已以 CSV 形式入库 | `research/cra_pilot/data/claims.jsonl` 等（约 1.1MB） |
| 训练好的模型权重：10 个 CE、3C RoBERTa、hard-neg、对抗验证器、LoRA adapters（3C-Qwen3-LoRA / ORPO）、基础验证器 | 体积过大（约 9.3GB，超出 GitHub 限制）且为可复现产物 | `results/models/`、`results/gpu_upgrade/{lora_judge,dpo_repair}/adapters/` |
| 原始生成/偏好对/候选与远程 judge 原始缓存 | 含完整 prompt 与评论原文；推理结果/汇总已入库 | `results/gpu_upgrade/rerank_repair/raw/`、`dpo_repair/raw/`、`bailian_panel/raw/`、`selective_audit/raw/`（约 2MB+） |
| 审计 HTML 工具与原始样本（`audit_tool_*.html`、`*_audit_sample.*`、`orpo_audit_sample.*`） | 含评论原文与盲审槽位映射；盲审导出标签 CSV 已入库 | `results/gpu_upgrade/...` |
| **盲审包 V2**（`research/*/audit_packages/` 下的 `audit_tool.html`、`audit_sample.csv`、`audit_key.json`） | 含被引用评论原文与 slot→version 映射；公开仓库仅保留 `docs/AUDIT_PACKAGES_V2.md` 与计数/说明 | `research/cra_pilot/data/audit_packages/`、`research/fresh2/audit_packages/` |
| **Fresh2 原始产物**（`data/interim/fresh2_reviews.csv`、`research/fresh2/data/{claims_all,claims,perturbations}.jsonl`、`results/fresh2/{absa_full.jsonl,reports.json,raw/,bailian_raw/}`、`results/fresh2/e2e_baseline/{baseline_raw/,baseline_claims.jsonl,pipeline_claims_scored.jsonl}`） | 含评论原文/完整 prompt/生成原文；公开仓库仅保留计数/清单/聚合汇总 | `data/interim/`、`research/fresh2/data/`、`results/fresh2/` |
| API key、私有服务地址、服务器登录信息 | 安全：只通过环境变量（见 `.env.example`）提供；私有 MAAS endpoint 通过 `DASHSCOPE_BASE_URL` 覆盖 | 未写入仓库（已对历史提交做脱敏） |
| 运行日志、缓存 | 非必需、体积/噪声 | `*.log`、`data/cache/` |

> 说明：原始评论不公开是本仓库的明确边界；要完整重跑，请从数据来源页面获取原始数据并放入 `data/raw/`（步骤见 `README.md` 与 `docs/DATA_PROVENANCE.md`）。`docs/OPEN_SOURCE_MANIFEST.md` 与 `.gitignore` 记录了边界。

## 3. 复现路径（概要）

1. 安装依赖：`pip install -r requirements.txt`（GPU 实验另需 CUDA 版 PyTorch、PEFT、bitsandbytes；vLLM 服务单独部署 Qwen3-8B）。
2. 数据：按 `docs/DATA_PROVENANCE.md` 下载 ASAP 与 `online_shopping_10_cats`，运行 `scripts/01_build_dataset.py` / `09_prepare_asap.py`，得到固定划分 `data/interim/splits_seed42.csv`。
3. 基础流水线：`scripts/02–27`（情感、ASAP 抽取/验证/修复、报告 2×2、claim 修复、操作点）。
4. Judge 与修复审计：`scripts/35–111`（合成 18,446 对、CE 验证器、CRA、人审 A/B、10 judge 稳健性、3C、C、checklist/融合、Rerank-Repair）。
5. GPU 深度实验与复验：`scripts/112–135`（3C-Qwen3-LoRA、评论注入、ORPO、P1 fresh 复验、P2 选择性审计）。
6. 预注册确认与盲审包：`scripts/136–152`（盲审包 V2、Fresh2 语料 packs/ABSA/报告/claims/扰动、Qwen/3C/10CE/百炼评分、预注册分析、百炼端到端基线、公开数字复算、第二标注者敏感性复评）；协议见 `docs/PREREGISTRATION_FRESH2.md` 与 `docs/AUDIT_PACKAGES_V2.md`。
7. 外部百炼 API：设置 `DASHSCOPE_API_KEY`（及可选 `DASHSCOPE_BASE_URL`，默认官方兼容地址 `https://dashscope.aliyuncs.com/compatible-mode/v1`），脚本 `129`、`134`、`142`、`144` 会读取环境变量并在缺失时退出，不会把 key 写入仓库。
8. 文档/PPT 重建与检查：`scripts/60_make_ccf_report.py`、`61_make_slides.py`（PDF 转换用 LibreOffice）、`87_check_project.py`、`pytest -q tests`、`scripts/145_verify_headline_numbers.py`。

## 4. 结果边界（与报告一致）

仓库同时保留 negative / mixed / 未复现结果，不包装为 SOTA：

- 原 claim 修复的 +7–8pp 主要来自改写（judge-dependent）；只换引用在原 judge 下不提升。
- 3C-Qwen3-LoRA：A OOF QWK 0.546，但 B QWK 0.524、strict 显著低于 Qwen（mixed/negative）。
- 评论注入：Qwen base 可被评论内指令劫持（clean 84.0%→direct 12.5%）；CE/对抗微调更稳；281 行模板化 stress test。
- ORPO v2：严格单 JSON 50/50、preserved 97.0%，但新盲审 strict 56.0→46.0%（1 修复/6 退化），4 模型百炼面板无显著提升（负结果）。
- Rerank-Repair：B 盲审 +8.0pp（4/0，p=0.125）未在 fresh 50 条复现（+2.0pp，3/2，p=1.0）；合并 n=100 +5.0pp（p=0.18）；仅 ce_add 一致正向。
- P2 选择性审计：B exact 0.792 vs Qwen 0.576（+0.216，CI [+0.076,+0.352]），但 fresh 增益不显著（+0.044，CI [−0.067,+0.160]）；百炼 binary strict 更强；不宣称 SOTA。

## 5. 联系与引用

- 课程项目：VoiceInsight（TrustVoC）——抽取—验证—修复多智能体流水线、claim 级证据归因与 judge 可信性审计。
- 仓库 URL：https://github.com/yangsiyuan111/VoiceInsight
- 主要文档入口：`README.md` → `docs/PROJECT_WORKLOG.md` → `docs/NUMBERS.md`。

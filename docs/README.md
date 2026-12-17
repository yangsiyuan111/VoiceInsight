# docs 目录索引

> 最后更新：2026-12-17。所有对外数字以 [`NUMBERS.md`](NUMBERS.md) 为准；完整台账见 [`PROJECT_WORKLOG.md`](PROJECT_WORKLOG.md)。

## 1. 主交付（先看这些）

| 文件 | 说明 |
|---|---|
| [`report_ccf.pdf`](report_ccf.pdf) / [`report_ccf.docx`](report_ccf.docx) | 最终课程报告（**39 页**，CCF 单栏；第 0 节执行摘要 + 7.16 Fresh2/IAA/census/基线人审） |
| [`slides.pptx`](slides.pptx) / [`slides.pdf`](slides.pdf) | 答辩 PPT（**25 页**，含 backup 21–25） |
| [`EXECUTIVE_SUMMARY.md`](EXECUTIVE_SUMMARY.md) | 一页执行摘要（三条核心结论 + 不声称什么 + 全部短板修复结果） |
| [`QA_CHEATSHEET.md`](QA_CHEATSHEET.md) | 答辩 Q&A（**26 题**，含 Fresh2 / 第二标注者 / census / 闭源基线人审） |
| [`NUMBERS.md`](NUMBERS.md) | 规范数字真源（含 4n–4t 预注册确认与基线人审结果、禁止表述） |
| [`PROJECT_WORKLOG.md`](PROJECT_WORKLOG.md) | 完整工作总览与实验台账（含当前局限与后续方向） |
| [`FINAL_DELIVERABLES.md`](FINAL_DELIVERABLES.md) | 最终技术交付清单 |
| [`OPEN_SOURCE_MANIFEST.md`](OPEN_SOURCE_MANIFEST.md) | 开源范围、服务器专属排除清单与复现路径 |
| [`SERVER_OPERATIONS.md`](SERVER_OPERATIONS.md) | 服务器运行与目录维护说明（无敏感信息） |
| [`LICENSE`](../LICENSE) | MIT（第三方数据/模型遵循各自许可） |

## 2. 预注册与盲审协议

- [`PREREGISTRATION_FRESH2.md`](PREREGISTRATION_FRESH2.md)：Fresh2 独立确认（H1 主终点、10,000 bootstrap、Holm 次要终点）
- [`PREREGISTRATION_BASELINE_AUDIT.md`](PREREGISTRATION_BASELINE_AUDIT.md)：闭源端到端基线盲人审（40 packs × 4 来源 = 160 claims）
- [`AUDIT_PACKAGES_V2.md`](AUDIT_PACKAGES_V2.md)：盲审包 V2 全部包状态与使用说明（本地 HTML 在上级 `audit_packages_v2/`，含评论原文、仅 server/本地）

## 3. 专题与过程文档

- 专题研究文档：`research/gpu_upgrade/docs/`（11 篇）、`research/cra_pilot/docs/`、`research/fresh2/docs/`（`FRESH2_CORPUS.md`、`FRESH2_CONFIRMATION*.md`、`BASELINE_AUDIT*.md`）、`research/second_annotator/docs/`（`SECOND_ANNOTATOR_AND_CENSUS.md`、`FULL_CENSUS_JUDGE_EVAL.md`）
- 数据与复现：[`DATA_PROVENANCE.md`](DATA_PROVENANCE.md)
- 设计与相关工作：[`PROJECT_DESIGN.md`](PROJECT_DESIGN.md)、[`RELATED_WORK.md`](RELATED_WORK.md)、[`references.bib`](references.bib)、[`RELATED_WORK_RAW.md`](RELATED_WORK_RAW.md)、[`RELATED_WORK_GAPS_RAW.md`](RELATED_WORK_GAPS_RAW.md)、[`related_work_papers.json`](related_work_papers.json)
- 基础分析结果：[`RESULTS.md`](RESULTS.md)、[`REPORT_STATS.md`](REPORT_STATS.md)、[`CLAIM_REPAIR_STATS.md`](CLAIM_REPAIR_STATS.md)、[`FAITHFUL_REPAIR.md`](FAITHFUL_REPAIR.md)、[`VERIFIER_ANALYSIS.md`](VERIFIER_ANALYSIS.md)、[`ASAP_ERROR_ANALYSIS.md`](ASAP_ERROR_ANALYSIS.md)、[`GPU_UPGRADE_TABLE.md`](GPU_UPGRADE_TABLE.md)、[`PRESENTATION_DATA_PACK.md`](PRESENTATION_DATA_PACK.md)
- 过程记录：[`EXPERIMENT_LOG.md`](EXPERIMENT_LOG.md)、[`REPORT_DRAFT.md`](REPORT_DRAFT.md)（报告 Markdown 源）、[`REPORT_OUTLINE.md`](REPORT_OUTLINE.md)
- 图表：`docs/figures/`（11 个 PNG）；演示备份：[`demo_backup.gif`](demo_backup.gif)
- 答辩辅助：[`PRESENTER_SCRIPT.md`](PRESENTER_SCRIPT.md)、[`REHEARSAL_CHECKLIST.md`](REHEARSAL_CHECKLIST.md)
- 其他：`EMAIL_DRAFT.md`、`FINAL_TODO.md` 为早期草稿，按原样保留。

## 4. 旧版归档

早期工作稿（17 页版 `report.pdf` / `report.docx` / `report.html`）已移到 [`archive/`](archive/README.md)，不是当前交付。

## 5. 复现与检查

```bash
python scripts/87_check_project.py            # 文档/数字/页数一致性
python scripts/145_verify_headline_numbers.py # 134 项 headline 断言（不依赖原始评论）
pytest -q tests                               # 10 个单元测试
```

报告/PPT 重建：`python scripts/60_make_ccf_report.py`、`python scripts/61_make_slides.py`（再用 LibreOffice 转 PDF）。

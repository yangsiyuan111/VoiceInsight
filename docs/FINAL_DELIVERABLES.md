# 最终交付清单（持续更新）

## 1. 代码与系统
- `src/absa/`：taxonomy、抽取、验证（宽松/严格）、修复流水线
- `src/report/`：聚合、报告生成、claim 核验、claim 修复
- `src/eval/`：分类指标、bootstrap、McNemar、ABSA 指标
- `src/llm/`：本地 vLLM 客户端（SQLite 缓存、并发）
- `scripts/01–20`：数据构建、ASAP 准备、训练、抽取、评测、报告、统计、图表
- `app/streamlit_app.py`：演示系统（已通过无头渲染测试）
- `README.md`、`requirements.txt`、`.gitignore`

## 2. 数据
- ASAP 4,940 条人工标注测试集（Apache 2.0，已引用）
- online_shopping_10_cats 62,774 条（冻结划分）
- ChnSentiCorp 12,000 条（备用）
- 来源、MD5、许可：`docs/DATA_PROVENANCE.md`

## 3. 实验
- 文档级情感：BERT 0.9420 / TF-IDF 0.9336 / Qwen3-8B zero-shot 0.8847 / few-shot 0.8827
- ASAP 方面级：single_pass / verify_only / evidence_only / full（4,940 条）
- 验证器敏感性：lenient vs strict（500 条）
- 报告忠实性：2×2（未验证/已验证 × 无引用/有引用），9 品类 882 条，36 份报告、317 条 claims
- claim 级核验+修复：未验证 70.2%→78.6%（p=0.0156）；验证 75.3%→78.8%（p=0.375）；合并 169 条 11 修复/1 退化（p=0.0063）
- 验证器决策分析（拒绝精确率、错误召回率）
- 结果文件：`results/*.json`、`*.jsonl`；汇总：`docs/RESULTS.md`

## 4. 文档
- `docs/REPORT_DRAFT.md`：期末报告初稿（含完整结果表，待最终数字）
- `docs/RELATED_WORK.md` + `docs/references.bib`：相关工作
- `docs/PROJECT_DESIGN.md`：研究设计
- `docs/VERIFIER_ANALYSIS.md`：验证器行为与强度分析
- `docs/REPORT_STATS.md`：Wilson 置信区间
- `docs/ASAP_ERROR_ANALYSIS.md`：错误分析
- `docs/PRESENTATION_DATA_PACK.md`：答辩数据包与话术
- `docs/EXPERIMENT_LOG.md`：实验日志（含 bug 修复记录）
- `docs/figures/`：4 张图

## 5. 演示
- 服务器 Streamlit：`127.0.0.1:8501`
- 本地隧道：`ssh -L 8501:127.0.0.1:8501 jsjb@<server-host>`
- 页面：数据概览 / 方面抽取与证据 / 验证日志 / 洞察报告 / ASAP 结果

## 6. 待完成
- BERT CPU 微调已完成：test Macro-F1 0.9420（2k 子集 0.9408）
- Git 提交已完成；GitHub 推送需用户确认仓库名与可见性
- docx/pdf 已导出到本地：docs/report.docx、docs/report.pdf（基于报告草稿，课程模板到手后可重排）
- 课程报告模板（如有）到手后按模板重排

## 7. 复现
见 `README.md`；所有 LLM 调用走本地 vLLM，无外部 API 费用；缓存位于 `data/cache/llm_cache.sqlite3`。

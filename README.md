# VoiceInsight · 可信客户之声分析（TrustVoC）

面向《自然语言处理》课程期末工程项目。

本项目的核心问题不是"能不能用大模型分析用户评论"，而是**分析结果是否可信、能否追溯到原文**。
我们实现了一个分类体系参数化的**抽取 → 验证 → 修复**多智能体流水线，并在聚合洞察报告上引入
**claim 级证据归因核验与修复**。

## 核心结果（真实运行）

### 1. 文档级情感（冻结 2k 子集 / 全测试集）
| 方法 | Macro-F1 |
|---|---|
| TF-IDF 字符 n-gram + LR | **0.9323**（全测试集 0.9336） |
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
- 强制引用后仍有约 22–25% 的引用不能直接支撑结论；
- claim 级核验+修复：分条件提升 8–11 个百分点、零退化；合并配对检验 p=0.0039（以最终结果为准）。

## 目录

> 团队早期的规划文档与 NoCode/Vite 脚手架保留在 `legacy/`，最终实现为本仓库根目录的 Python/Streamlit 项目。

```
src/absa/       taxonomy、抽取、验证（宽松/严格）、修复流水线
src/report/     聚合、报告生成、claim 核验与修复
src/eval/       分类/BASA 指标、bootstrap、McNemar
src/llm/        本地 vLLM 客户端（SQLite 缓存、并发）
scripts/        数据构建、ASAP 准备、训练、实验、评测、统计、图表
app/            Streamlit 演示系统
docs/           研究设计、报告草稿、相关工作、验证器分析、答辩数据包、图表
results/        实验输出（json/jsonl）
data/           原始/中间数据（大文件已 gitignore；ASAP 派生 gold 保留）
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
python -m streamlit run app/streamlit_app.py --server.port 8501 --server.address 127.0.0.1
```

## 数据与引用
- **ASAP**：Bu et al., *ASAP: A Chinese Review Dataset Towards Aspect Category Sentiment Analysis and Rating Prediction*, NAACL 2021. 仓库：https://github.com/Meituan-Dianping/asap （Apache-2.0）。本项目使用其 4,940 条测试集。
- **online_shopping_10_cats**：谭松波中文情感挖掘语料库的社区镜像，仅用于课程内部实验与演示。
- **ChnSentiCorp**：备用数据，未用于主实验。

## 计算环境与复现
- 本地 vLLM 服务：Qwen3-8B，OpenAI 兼容接口，关闭 thinking；所有调用走 SQLite 缓存，无外部 API 费用。
- 所有随机过程 seed=42；数据划分冻结于 `data/interim/splits_seed42.csv`。
- 详细实验记录见 `docs/EXPERIMENT_LOG.md`；结果汇总见 `docs/RESULTS.md`。

# VoiceInsight 分阶段开发路线（DEVELOPMENT_ROADMAP）

> 原则：每个阶段结束时系统都处于**可运行、可验收**状态；先小闭环，后扩展。
> 总周期按 5 阶段规划，可视课程时间压缩（合并 M2/M3）。

## M1 数据基础（第 1 周）

**目标**：数据就绪 + 数据管理模块可用。

任务：
1. 按 DATASET_PLAN 核查并下载数据集，填写 PROVENANCE.md
2. 实现 `src/data/`：loader / cleaner / stats
3. Streamlit 数据管理 Tab：上传 → 清洗 → 去重 → 缺失处理 → 统计展示
4. SQLite 建表（reviews 等基础表）

交付物：
- 清洗后的数据文件 + 数据统计报告
- 数据管理 Tab 演示截图/录屏
- PROVENANCE.md

验收标准：
- [ ] 上传一个真实 CSV 全流程无报错
- [ ] 清洗脚本幂等（重复运行结果一致）
- [ ] 统计表含：总条数、去重数、缺失率、长度分布、标签分布
- [ ] 数据来源与许可已在 PROVENANCE.md 留档

## M2 基线实验（第 2 周）

**目标**：实验组 A（TF-IDF+LR）完整跑通，建立可复现流程。

任务：
1. 冻结数据划分 `split_seed42.csv`
2. 实现 `models/tfidf_lr.py` 与 `scripts/train_tfidf_lr.py`
3. 输出指标 json、混淆矩阵、预测明细
4. 在报告中如实记录首次结果（好或差都记录）

交付物：
- results/exp_a.json + 预测明细 csv
- 一条命令复现的说明（README 片段）

验收标准：
- [ ] 换一台机器用相同命令可得到一致指标（浮点级微小差异可接受，需注明）
- [ ] 指标含 Accuracy、Macro-F1、各类别 F1、混淆矩阵
- [ ] config 中记录了 seed 与全部超参

## M3 深度模型对比（第 3 周）

**目标**：实验组 B（BERT 微调）完成并与 A 对比。

任务：
1. 实现 `models/bert_cls.py`、`scripts/train_bert.py`（含 CPU 兜底参数）
2. 同一测试集评测，McNemar 检验 A vs B
3. 记录训练耗时与硬件环境（CPU/GPU）

交付物：
- results/exp_b.json
- A vs B 对比表 + 显著性检验结果

验收标准：
- [ ] 与 A 使用完全相同的测试集与指标口径
- [ ] 报告注明所用模型版本、epoch、batch、耗时
- [ ] 若 CPU 训练过慢启用兜底方案，报告中如实说明并给出影响评估

## M4 LLM 与 ABSA（第 4 周）

**目标**：实验组 C（LLM Prompt 分类）与 D（方面级分析）完成。

任务：
1. `llm_client.py`（API 调用 + SQLite 缓存）与密钥环境变量管理
2. prompts/sentiment_v1.txt：C0（zero-shot）、C1（few-shot，样例取自 train）
3. `scripts/eval_llm.py`：在测试集上评测，记录成本与 Token 用量
4. ABSA：维度词表 + LLM 抽取 + 证据片段输出
5. 人工标注：按标注规范完成 300 条 gold（双人 + 仲裁 + Kappa）
6. `scripts/eval_absa.py`：ABSA 指标计算

交付物：
- results/exp_c0.json / exp_c1.json / exp_d.json
- data/annotations/absa_gold_v1.csv + Kappa 报告
- 标注工时记录

验收标准：
- [ ] LLM 实验固定 temperature=0 且 prompt 版本留档
- [ ] 缓存生效：重跑评测时零 API 调用仍可复算指标
- [ ] .gitignore 包含 .env，代码中无任何硬编码密钥
- [ ] ABSA 三类指标（方面识别 / 方面情感 / 三元组 F1）均有数值或明确标注"未运行"
- [ ] Kappa ≥ 0.6

## M5 洞察、报告与系统联调（第 5 周）

**目标**：四模块整合，产出最终洞察与报告功能，完成课程交付。

任务：
1. 洞察 Tab：情感分布、维度正负面比例、高频问题 Top-K、痛点分析（Plotly）
2. AI 报告 Tab：基于结构化结果生成报告，**每条结论附 review_id 证据引用**
3. 汇总 A/B/C/D 对比大表（含 McNemar、成本、标注工时）
4. 撰写期末报告：研究问题 → 方法 → 实际结果 → 讨论（不预设结论）
5. 全系统端到端演示脚本

交付物：
- 可运行的完整 Streamlit 系统
- results/comparison_summary.json
- 期末报告（含全部实验的真实结果与失败案例分析）
- 5 分钟演示视频/现场演示

验收标准：
- [ ] 从上传 CSV 到生成报告全链路无人工干预可跑通
- [ ] 报告中每条结论可点击/可查到对应原始评论
- [ ] 对比表覆盖所有已运行实验；未运行的实验明确标注"未运行"
- [ ] README 含完整复现步骤（数据→实验→系统）

## 里程碑时间总览

| 周次 | 里程碑 | 硬性产出 |
|------|--------|----------|
| 1 | M1 | 数据 + 数据管理模块 |
| 2 | M2 | 实验 A 结果 |
| 3 | M3 | 实验 B 结果 + A/B 对比 |
| 4 | M4 | 实验 C/D 结果 + ABSA gold |
| 5 | M5 | 完整系统 + 期末报告 |

## 延期与降级预案

- BERT CPU 训练超 8 小时 → 改用小模型或减半训练集（记录在案）
- LLM API 不可用 → 使用缓存结果完成评测分析；无法获取则实验 C 标注"未运行"，报告中说明
- 标注人手不足 → 标注量降至 150 条（下限），Kappa 门槛不变
- 时间严重不足 → 优先保 M1/M2/M4（LLM）核心对比，M3 标注"未运行"

## 明确不做的事项（重申）

- 不构建 Agent / 多轮自主系统
- 不做实时流式处理
- 不使用未核查许可的数据集发布公开成果
- 不在任何文档中写入未经实际运行的结果

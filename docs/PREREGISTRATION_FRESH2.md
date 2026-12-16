# Pre-registration：Fresh2 独立确认与第二标注者一致性审计

- 预注册日期：2026-12-16
- 基线提交：`549dacc`（写下本文件时 `main` 的最新提交）；本文件与后续 Fresh2 数据/结果分开提交，git 历史可作为“先注册、后看数据”的时间凭证。
- 目的：解决项目评估中指出的四个短板——单人标注、原 fresh 不是全新语料、B 被反复分析、缺少预注册确认实验。
- 本预注册**不改变**已有 A/B/fresh 的结论口径；已有结果继续按 `docs/NUMBERS.md` 报告。Fresh2 是独立确认集，**只评估一次**。

## 1. 背景与待确认的问题

已有主要结果（见 `docs/NUMBERS.md` 4m）：

- P2 多视图选择性审计的 `p2_stack` 在 B（n=50 claims / 250 rows）上 exact accuracy 0.792，高于 Qwen 二分类代理的 0.576（配对 bootstrap Δ +0.216，95% CI [+0.076, +0.352]）；但在 fresh（n=50 claims / 92 rows）上 exact accuracy 0.837 vs 0.793（Δ +0.044，CI [−0.067, +0.160]），不显著。
- 百炼 binary 单视图在 B/fresh 的 strict accuracy/κ 高于 `p2_stack`（B strict acc 0.892 / κ 0.784；fresh 0.880 / 0.596）。
- B 已被多次分析；fresh 只覆盖 69 条剩余 claim 的 50 条，且同一标注者、非全新 corpus。

Fresh2 的问题：**在一个从未参与任何开发/分析的新语料上，`p2_stack` 相对单 judge 的优势能否复现？风险–覆盖（选择性转人审）是否仍有工程价值？**

## 2. Fresh2 语料的构造（数据收集前冻结）

### 2.1 数据来源与排除

- 来源：`data/interim/splits_seed42.csv`（online_shopping_10_cats 清洗后 62,681 条）的 **val + test** 划分（sentiment 训练只用 train）。
- 排除：
  1. 原报告样本 `report_sample_500.csv` 与 `report_sample_extra.csv` 中的 882 个 review_id；
  2. `data/interim/synth_reviews.csv` 中的 review_id（若与候选池重叠）；
  3. `research/cra_pilot/data/claims.jsonl` 中出现过的所有 review_id（已包含在 1 中，仍显式排除）。
- 品类：全部 10 个品类，包括原报告未使用过的 **洗发水**；其余 9 个品类只使用未被原实验使用的评论。
- 抽样种子：`20261217`。

### 2.2 报告 pack 与生成

- 每个 pack 从对应品类候选池无放回随机抽 **24 条评论**；每品类 `min(8, floor(pool_size / 24))` 个 pack（容量不足的品类自然减少，预计约 70–78 个 pack → 同样数量的报告）。
- 每个 pack 只用 **verified (full) 流水线** 结果聚合（`aggregate_category`，`max_evidence=24`），并用现有 `build_report_messages(..., require_citation=True)`、`generate_report` 生成 1 份带引用报告（Qwen3-8B，vLLM，`enable_thinking=false`，max_tokens=900，与原报告一致）。
- 若报告 JSON 解析失败或 0 条 claim：重试一次；仍失败则该 pack 记为失败并在结果中报告，不静默丢弃。
- 报告中的 claims 按 `review_ids` 是否非空分为 cited / uncited；**确认样本只从 cited claims 中抽取**（与原 CRA/P2 的 169 条 cited claims 对齐）。

### 2.3 确认样本

- 从 Fresh2 全部 cited claims 中，按品类分层（round-robin），用种子 `20261218` 抽 **100 条 claim** 作为 Fresh2 确认集。
- 每条 claim 构造与原 CRA 相同的 5 个版本：`original`、`P1_remove`、`P2_replace`、`P3_paraphrase`、`P4_weaken`（同一套规则与 Qwen 改写 prompt；`valid=false` 的版本保留但在主分析中剔除并报告数量）。
- 确认集共 100 claims × ≤5 versions = ≤500 rows；主分析只使用 `valid=true` 的版本（与原 P2 一致）。

## 3. 人审方案（预注册）

- 标注者：由原 A/B 标注者（同一人）完成 100 claims × 5 versions；同时邀请**第二位独立标注者**在不知晓第一标注者标签、方法名与 judge 预测的情况下盲标同一批 100 claims × 5 versions。若第二标注者只能完成部分，则对重叠部分计算一致性，其余按单人报告并明确限制。
- 盲法：HTML 工具中只显示 `原始版本` 与匿名的 `版本 1–4`（顺序随机化），不显示 P1–P4 名称、judge 预测或历史标签；slot→version 映射只存在服务器端 key 文件中。
- 标注字段：`human_support ∈ {yes, partial, no}`（被引用评论是否直接支持该 claim）；对文本相对原 claim 发生改写的版本（即 P3/P4 或任何 claim 文本变化的版本）另标 `human_preserved ∈ {yes, no}`（是否保持原意/方向）。定义与原 A/B 审计一致。
- 第一标注者（同一人）标签用于**主分析**，以保持与 A/B 口径一致；第二标注者标签用于：(a) 报告 IAA（strict: yes vs 非 yes；lenient: yes+partial vs no 的 Cohen's κ；3-class 二次加权 κ；逐判断一致率）；(b) 作为敏感性分析重复主终点；(c) 分歧列表交仲裁，仲裁结果作为探索性结果。**不使用 LLM 作为第二标注者或金标。**
- 另外，第二标注者对 A/B 的 100 条 claim（500 判断）做同样的盲标，用于原始 A/B 标注的信度检查；两个标注包使用同一工具、不同随机种子。若时间只允许一个，优先级：Fresh2 第二标注者 > A/B 第二标注者。

## 4. 特征与模型（冻结，不从 Fresh2 重新训练/调参）

- 特征构造与 `scripts/133_build_selective_audit_rows.py` 一致：本地 Qwen binary（`verify_attribution`）、3C RoBERTa（在 A 的 250 行上训练/校准，seed 42/43 平均，与 `scripts/108_score_3c_a_only.py` 相同）、10 个 cross-encoder 的 `ce_mean/ce_std/ce_min`、百炼 3 模型面板（`deepseek-v4.1-flash-1214`、`qwen3.8-flash`、`kimi-k3.1-pro`，同一 `verify_attribution` prompt）的均值/标准差；以及 `n_cited`、`has_cited` 辅助特征。
- `p2_stack`：与 `scripts/135_analyze_selective_audit.py` 完全相同的 `StandardScaler + multinomial LogisticRegression(C=1.0, max_iter=5000)`，只用 **A 的 250 行**训练（label = 3-class human_support）。不在 B、fresh 或 Fresh2 上重新训练或调超参。
- 二分类阈值：Qwen 直接使用其 `supported` 输出；百炼 binary 使用原阈值/多数面板规则（`scripts/135` 的 `calibrate_binary` 逻辑，阈值只在 A 上校准）。不对 Fresh2 调阈值。
- 不重新运行 Rerank-Repair / ORPO / 评论注入；不改变 10 CE、3C、百炼 panel 的模型或 prompt。

## 5. 假设与主/次要终点

### H1（唯一主终点）

**在 Fresh2 确认集（100 claims，全部有效版本）上，`p2_stack` 的 3-class exact accuracy 高于 Qwen binary 代理（`supported=true→yes`，`false→no`）。**

- 统计量：Δ = acc_exact(`p2_stack`) − acc_exact(Qwen proxy)。
- 检验：按 claim 聚类的配对 bootstrap（10,000 次重采样 claims；每次保留该 claim 的全部版本），报告 95% percentile CI；CI 不包含 0 即视为 H1 成立。
- 辅助：行级 exact McNemar（exact two-sided）仅作描述；不用于主判定。
- 缺失/无效行：无效 perturbation 版本、无引用行（Qwen 代理记为不支持）与原 P2 口径一致；人审缺失行不进入主终点，缺失比例必须报告。

### 次要终点（family，Holm 校正）

1. `p2_stack` 与最强单 judge（百炼 binary；若面板不可用则 Qwen）在 **strict**（yes vs 非 yes）上的 accuracy 与 Cohen's κ 比较（按 claim 聚类配对 bootstrap，10,000 次）。
2. 风险–覆盖：在 50%、60%、80% 覆盖率下 `p2_stack` 的 exact / strict 准确率；报告 bootstrap CI，并与 Qwen 在同一覆盖率下比较。
3. 3-class 指标：macro-F1、QWK、partial recall、ECE/Brier；`p2_stack` 的 label 分布。
4. 仅对有改写版本的 preserved 率（人审 `human_preserved`），以及 strict & preserved 联合指标。
5. 若资源允许：在 Fresh2 上对 `ce_add`（增补引用动作）做单项测试，终点为 human strict 支持率变化（配对 McNemar + claim bootstrap CI）。**该分析若未在查看 Fresh2 人审结果之前运行，则标为探索性；若作为确认性，必须先提交分析脚本再跑。**
6. 校准/阈值之外的分层：按版本（original/P1/P2/P3/P4）与品类报告描述性结果，不作确认性推断。

### 多重比较与报告

- 主终点只有 1 个（H1）；次要终点 family 用 Holm–Bonferroni 校正（报告校正前后 p/CI，并明确说明）。
- 报告**所有**终点和所有 Fresh2 结果（含阴性/反向），不得只报显著项；不得把子组或事后阈值包装成确认性结论。
- 不声称 SOTA；不将 Fresh2 结果与旧 B/fresh 数字合并后选择性报告；如合并，仅作描述性附录并标明 post-hoc。

## 6. 第二标注者 IAA 分析的终点

- 对 Fresh2 100 claims × 500 判断：strict κ、lenient κ、3-class 二次加权 κ、逐行一致率、各版本一致率；bootstrap 95% CI（按 claim 聚类）。
- 对 A/B 100 claims × 500 判断（若完成）：同上；并报告 A 与 B 分批的 κ（避免 batch drift 掩盖不一致）。
- IAA 只作为信度证据，不替代主分析；若第二标注者与第一标注者 strict κ < 0.40，则在报告中明确“人审标签本身不稳定，所有以人审为金标的结论需降级解读”。

## 7. 执行顺序与冻结清单

1. 提交本文件（git commit）。
2. 生成 Fresh2 packs / ABSA / 报告 / cited claims：`scripts/138_build_fresh2_packs.py` → `scripts/05_run_absa.py --input data/interim/fresh2_reviews.csv --config full --taxonomy ecommerce` → `scripts/139_make_fresh2_reports.py` → `scripts/140_build_fresh2_claims.py`（140 按种子 20261218 抽 100 条并构造扰动）。
3. 抽 100 条确认集，构造 5 版本（由 `scripts/140_build_fresh2_claims.py` 完成）。
4. 跑自动评分：Qwen/3C/10 CE（`scripts/141_score_fresh2_judges.py`）与百炼 3 panel（`scripts/142_bailian_fresh2_judge.py`）。
5. 生成盲审包（`scripts/136_make_blind_audit.py --source fresh2 --mode all`，抽样已在 140 完成），交第一/第二标注者；不用 LLM 代替。
6. 在查看人审标签前提交分析脚本 `scripts/143_analyze_fresh2.py`（固定 H1 主终点、bootstrap 种子 42、Holm family）。
7. 拿到标签后只运行一次主分析；输出 `results/fresh2/fresh2_eval.json` 与 `research/fresh2/docs/FRESH2_CONFIRMATION.md`，并把所有结果写入 `docs/NUMBERS.md`。
8. 更新报告/PPT/开源清单；所有与旧口径冲突处按“确认/未确认”分开写。

## 9. 执行修订记录（不涉及结果，仅记录流程偏差）

- 2026-12-16（在生成 Fresh2 reports 之前）：`138_build_fresh2_packs.py` 在排除 prior-used ids 后，热水器在 val+test 中剩余候选不足 24 条（1 个 pack 的最小容量），因此按“容量不足的品类自然减少”规则跳过；最终 9 个品类 × 8 packs = **72 packs / 1728 reviews**（含新品类洗发水）。预期报告数与确认集规模（100 cited claims）不变。
- 2026-12-16：确认集抽样在 `140_build_fresh2_claims.py` 内完成（种子 20261218），盲审包由 `136_make_blind_audit.py --mode all` 读取这 100 条生成；等价于原计划的 sample 步骤，只是抽样位置从 136 移到 140。

## 8. 预先声明的限制

- 即使有第二标注者，仍是 100 claims 的小样本；H1 若不显著，只能得出“未确认”，不能证明无差异。
- Fresh2 增加了一个品类（洗发水）和新评论 pack，但仍是同一中文电商评论数据集、同一 Qwen3-8B 流水线与同一 judge 家族；不是跨域泛化测试。
- 百炼 API 可能不可用或限流；若某个模型失败，记录失败率，主分析使用实际可用模型，并在结果中报告缺失。
- 本预注册不追溯修改已有结果；如执行中发现预注册不可行（如数据缺失），在结果文档中记录偏差（deviation）及原因。

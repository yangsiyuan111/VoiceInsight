# Fresh2：全新评论 pack 确认语料（构建记录）

日期：2026-12-16。预注册：`docs/PREREGISTRATION_FRESH2.md`。
脚本：`scripts/138_build_fresh2_packs.py` → `scripts/05_run_absa.py --config full` → `scripts/139_make_fresh2_reports.py` → `scripts/140_build_fresh2_claims.py` → `scripts/136_make_blind_audit.py`。

## 1. 为什么需要 Fresh2

- 原 fresh 复验只覆盖 169 条 cited claim 中剩余 69 条的 50 条（42 改动 ×2 + 8 未改动 = 92 行），仍是同一批 claim、同一标注者，不是全新语料。
- B 已被多次分析；P2 的 B 上 exact 提升（+0.216）从未在全新语料上确认。
- Fresh2 在**从未出现在任何报告/claim 池/合成集的评论**上重新抽样、重新跑全流水线、重新生成报告与 claims，并按预注册做一次性确认。

## 2. 数据来源与排除

- 源数据：`data/interim/splits_seed42.csv`（online_shopping_10_cats 清洗后 62,681 条）的 **val + test** 划分（18,805 条）；sentiment BERT 只在 train 上训练。
- 排除（任何 ID 命中即移除；`fresh2_exclusion_stats.json`）：
  - `report_sample_500.csv`（500）与 `report_sample_extra.csv`（382）——原报告样本 882 条；
  - `synth_reviews.csv`（4,468 条合成/派生评论 ID）；
  - CRA `claims.jsonl` 的 cited + pool review IDs（188 条，已被原样本覆盖但显式排除）。
- val+test 中排除 prior-used 后剩余 **16,743 条**候选评论。
- 品类：10 个品类中 9 个可组成 ≥1 个 24 条 pack；**热水器**排除后剩余候选 <24 条，按预注册规则跳过；包含原 9 品类未使用的 **洗发水**（2,996 条候选，取 8 packs）。

## 3. Packs 与报告

- 抽样 seed：20261217；每品类 `min(8, floor(pool/24))` 个 pack；每 pack 24 条评论（无放回）。
- 结果：**9 品类 × 8 = 72 packs / 1,728 reviews**（`fresh2_pack_manifest.json`，review split：test 778 / val 950）。
- ABSA（`05_run_absa.py --config full --taxonomy ecommerce --workers 8`）：1,728 条 → accepted 2,729 triples / rejected 106；耗时 517.9s（`absa_full_summary.json`）。
- 报告生成（`139_make_fresh2_reports.py`，同一 `build_report_messages(..., require_citation=True)`）：
  - 72/72 packs 解析成功（0 失败）；
  - **685 claims**（全部带有效引用；每报告 9.51 条）；
  - 8 个模型引用但不在证据池的 id 被过滤；
  - 每品类 claims：书籍 73、平板 79、手机 69、水果 80、洗发水 77、蒙牛 80、衣服 77、计算机 72、酒店 78。

## 4. 确认集与扰动

- 抽样（`140_build_fresh2_claims.py`，seed 20261218，按品类 round-robin）：**100 claims**（书籍 12、其余各 11）。
- 每 claim 构造 original + P1_remove / P2_replace / P3_paraphrase / P4_weaken（与 CRA 完全相同的 prompt/规则）：
  - 400 条扰动行；**P3 valid 100/100，P4 valid 100/100**；
  - pool size：min 9 / max 24 / mean 19.18；
  - 版本行合计 500（100 × 5）。
- 盲审包：`research/fresh2/audit_packages/fresh2_primary/` 与 `fresh2_second/`（slot 映射相同、localStorage 键不同）；每个 100 claims / 500 版本行 / 700 判断（支持 500 + preserved 200）。

## 5. 自动评分与确认分析（状态）

- Qwen binary（`scripts/141_score_fresh2_judges.py --phase qwen`）：500 行，319 行 supported（63.8%），0 unparseable；分版本 support：original 82/100、P1 42/100、P2 41/100、P3 75/100、P4 79/100。
- 3C RoBERTa（A-only，seeds 42/43）+ 10 CE 特征：`scripts/141_score_fresh2_judges.py --phase features` 已完成（CPU，未停共享 vLLM）：CE 1822.2s、3C 2117.4s；**500 行全部有效**（`ce_mean_avg` 0.6411、`three_p_yes_avg` 0.3556；31 行无有效引用 → CE=0 符合预期）；结果在 `results/fresh2/raw/p2_fresh2_rows.jsonl`（server-only）与 `results/fresh2/fresh2_feature_stats.json`。
- 百炼 3 模型面板（`scripts/142_bailian_fresh2_judge.py`）：500 行 × 3 模型全部有效（valid_rate 1.0）；自动支持率 DeepSeek-v4.1-flash 0.630、qwen3.8-flash 0.660、Kimi-k3.1-pro 0.574（含扰动版本；非人审金标；完整分数在 `results/fresh2/fresh2_bailian_scores.jsonl`）。
- 端到端闭源基线（`scripts/144_bailian_e2e_baseline.py` + `147_compare_e2e_pipeline.py`）：同一 72 packs 的 24 条原始评论直接生成同 schema claims，72/72 packs 全部解析成功，无无效引用 id（0 个被过滤）：
  - DeepSeek-v4.1-flash：700 claims（9.72/报告），Qwen attribution 自动支持率 **95.14%**（Wilson 93.29–96.50%），132,649 tokens；
  - qwen3.8-flash：523 claims（7.26/报告），**93.69%**（91.27–95.47%），146,164 tokens；
  - Kimi-k3.1-pro：687 claims（9.54/报告），**95.20%**（93.33–96.56%），128,604 tokens；
  - 本地 full 流水线同报告集：685 claims（9.51/报告），同一 Qwen judge **76.50%**（73.18–79.52%）；per-pack 均值 0.767 vs 基线 0.934–0.952。
  - 描述性差异：基线 claim 更长（均值 44.0–56.6 字 vs 流水线 24.0 字），含数量/程度限定词比例更低（29.8–43.2% vs 75.6%）。**解释需谨慎**：同一 Qwen judge 只是自动代理、非人审金标；基线输入是 24 条原始评论而流水线输入是聚合统计+证据池，prompt/信息不同，claim 集合也不配对；因此不能直接推出“闭源模型更好”，只能说明**在自动 judge 口径下本地流水线并不占优，需要人审基线与更公平的输入/提示对照**。
- 人审：第一标注者（`fresh2_primary`）与第二标注者（`fresh2_second`）完成后，按 `docs/PREREGISTRATION_FRESH2.md` 运行 `scripts/143_analyze_fresh2.py` 一次性分析；IAA 用 `scripts/137_analyze_second_annotator.py --ref-labels`。

## 6. 预注册确认结果（2026-12-16 晚，人审完成）

- 第一标注者（`fresh2_primary`）：500/500 行完成（no 77 / partial 139 / yes 284）；**H1 Δexact = +0.0420，claim-clustered 95% CI [−0.0380, +0.1220] → 未确认**（行级 McNemar 102 vs 81，p=0.139）。各视图 exact：Qwen 0.632、3C 0.494、CE10 0.540、百炼 binary 0.676、p2_stack 0.674；p2_stack strict κ 0.498、lenient κ 0.659、partial recall 0.612、ECE 0.057；百炼 binary strict acc 0.786 / κ 0.548 略高于 p2_stack 0.748 / 0.498。secondary Holm 校正后均不显著。risk–coverage 50% 覆盖 exact 0.836 / strict 0.844 / lenient 0.992。
- 第二标注者（`fresh2_second`）：500/500 行（no 75 / partial 81 / yes 344）；**H1 Δexact = −0.0420 [−0.1300, +0.0420] 也未确认**；该口径下 p2_stack 显著低于百炼 binary（strict Δ −0.142 [−0.202, −0.082]，exact Δ −0.108 [−0.188, −0.028]）与 Qwen strict（Δ −0.074 [−0.146, −0.002]）。
- IAA（500 行）：exact 0.820、strict κ 0.6459 [0.5323, 0.7564]、lenient κ 0.9535、QWK 0.8385；preserved κ 0.8547；分歧 90/500（多为 partial vs yes）。
- 结论：**Fresh2 没有确认 `p2_stack` 在全新语料上的 exact 优势**；两标注者方向相反且均不显著；百炼 binary 单视图在 strict 上仍最强；p2_stack 的相对价值仅在 partial/lenient 三分类与置信度排序/选择性转人审（需谨慎，Qwen 无置信度排序）。详见 `research/fresh2/docs/FRESH2_CONFIRMATION.md` 与 `FRESH2_CONFIRMATION_SECOND.md`。

**当前状态（更新于 2026-12-16 晚）**：语料、自动评分、闭源端到端基线、盲审包、第一/第二标注者人审、预注册主分析、IAA/敏感性分析、169 条全量 census 均已完成。

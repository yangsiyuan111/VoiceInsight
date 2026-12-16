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

- Qwen binary（`scripts/141_score_fresh2_judges.py --phase qwen`）：500 行，319 行 supported（63.8%），0 unparseable。
- 3C RoBERTa + 10 CE 特征：`scripts/141_score_fresh2_judges.py --phase features`（CPU 后台执行；避免影响共享 vLLM 服务；结果写入 `results/fresh2/raw/p2_fresh2_rows.jsonl`）。
- 百炼 3 模型面板：`scripts/142_bailian_fresh2_judge.py`（待特征行生成后运行；key 仅环境变量）。
- 端到端闭源基线：`scripts/144_bailian_e2e_baseline.py`（同一 72 packs 的 24 条原始评论 → 同 schema claims → 同一 Qwen attribution judge；自动代理，非人审金标）。
- 人审：第一标注者（`fresh2_primary`）与第二标注者（`fresh2_second`）完成后，按 `docs/PREREGISTRATION_FRESH2.md` 运行 `scripts/143_analyze_fresh2.py` 一次性分析；IAA 用 `scripts/137_analyze_second_annotator.py --ref-labels`。

**当前状态（更新于 2026-12-16）**：语料/自动 Qwen 评分/盲审包已就绪；10 CE+3C 与百炼评分运行中；人审标签待标注。

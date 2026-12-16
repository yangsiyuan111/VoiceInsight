# Pre-registration：闭源端到端基线的盲人审对照（Baseline Audit）

- 预注册日期：2026-12-17（在生成盲审包与查看任何基线人审标签之前）
- 背景：`results/fresh2/auto_comparison_summary.json` 显示，在同一自动 Qwen attribution judge 下，百炼三个模型直接用 24 条原始评论生成的 claims 支持率（95.14% / 93.69% / 95.20%）高于本地 full 流水线（76.50%）；但这是**自动代理**，且输入/prompt 不同、claim 不配对，不能直接推出“闭源模型更好”。本审计用人工盲评检验这一差距在人类标注下是否仍存在。
- 目的：给“外部强模型基线”提供与本地流水线相同口径的**人审**对照，而不是仅靠自动 judge。

## 1. 数据与抽样（冻结）

- 来源：Fresh2 的 72 个 packs（每 pack 24 条原始评论）。4 个来源：
  1. `local_pipeline`：本地 full 流水线的带引用报告 claims（`results/fresh2/reports.json`，685 条 cited claims）；
  2. `deepseek-v4.1-flash-1214`：百炼直接报告 claims（`results/fresh2/e2e_baseline/baseline_claims.jsonl`，700 条）；
  3. `qwen3.8-flash`：同上（523 条）；
  4. `kimi-k3.1-pro`：同上（687 条）。
- Pack 抽样：按品类分层，9 个品类各 4 个 packs（round-robin，seed=20261219），再补 4 个 packs（按品类+pack 排序/种子随机）→ **40 packs**。
- 每个 pack × 每个来源：用种子 20261220 从该来源该 pack 的 cited claims 中随机抽 **1 条**（全部来源每 pack 均有 5–10 条 cited claims，抽样无需替换）。
- 最终：**40 packs × 4 来源 = 160 条 claims**，每条只问一个三态支持判断（支持 / 部分支持 / 不支持），无 preserved 问题。
- 盲法：每个 pack 内 4 条 claim 的 slot（A–D）随机打乱，页面不显示来源名；slot→来源映射只存服务器 `audit_key.json`；不显示自动 judge 的预测。
- 标注者：第一标注者（原 A/B/Fresh2 第一标注者）完成全部 160 条；同时生成 `baseline_second` 包（同 slot 映射、不同 localStorage 键）供独立第二标注者选做。若只有第一标注者，按单人结果报告并明确限制。

## 2. 终点与统计（冻结）

- **主终点（唯一）**：人工 **strict 支持率**（yes vs partial/no）——本地流水线 vs 三个闭源基线的**平均**（以及逐模型描述）是否更低/更高。由于来源在同一 pack 内配对，使用按 pack 聚类的 paired bootstrap（10,000 次，seed=42）给出本地 − 基线差的 95% CI；并用精确 McNemar 检验（逐 pack/claim 配对）作为辅助。
- 次要终点：
  1. lenient 支持率（yes+partial vs no）；
  2. 本地 vs 每个闭源模型分别的 strict/lenient 差值（Holm 校正 3 个模型 × 2 口径，或明确标为描述性）；
  3. 自动 Qwen judge 与人工 strict 的一致率 / Cohen's κ（按来源）；人工 strict 支持率与自动支持率的差（说明自动 judge 是否高估/低估）；
  4. claim 字数、限定词占比与人工支持率的关系（描述性）。
- 样本量：160 claims（40 packs），仅能检出较大差异；若 CI 跨 0，只能报“未确认差异”，不能证明“无差异”。
- 分析脚本：`scripts/149_analyze_baseline_audit.py`，在查看标签前提交；一次性运行，不调样本、不改终点、不删异常。

## 3. 输出与边界

- 输出：`results/fresh2/e2e_baseline/baseline_audit_results.json`、`research/fresh2/docs/BASELINE_AUDIT.md`；盲审包在 `research/fresh2/audit_packages/baseline_primary/` 与 `baseline_second/`（HTML 含原始评论，server-only）；本地可直接打开的副本放 `audit_packages_v2/`。
- 边界：单标注者（主分析）、160 条 claims、同一中文电商数据集；基线输入是原始评论而流水线输入是聚合证据池，prompt 不同；人审只判断“被引用评论是否支持 claim”，不评价文采、可行动性或信息覆盖；不能据此声称“闭源模型全面更好”或“流水线无用”。
- 若主终点显示本地流水线人审 strict 支持率并不低于基线（或差距远小于自动 judge 的 18pp），说明自动 Qwen judge 的差距有部分来自 judge/风格偏差；若人审差距仍大，则记录为本地流水线的明确短板。

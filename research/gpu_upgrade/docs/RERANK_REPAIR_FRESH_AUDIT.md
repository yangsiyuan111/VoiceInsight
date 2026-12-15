# Rerank-Repair 新鲜 claim 盲审（P1：50/69 条未人审 claim）

日期：2026-12-15 · 样本：从未参与此前 A/B 人审的 69 条 cited claim 中分层抽 50 条（seed=20261216）；其中 42 条 primary 改动、8 条未改动。改动 claim 的 original 与 primary 以 A/B 盲版本同时盲审；未改动复用同一标签。

## 主结果（fresh 50）

| 方法 | strict（yes） | lenient（yes+partial） | strict yes & preserved | strict fix / broken | McNemar p | strict Δ 95% CI |
|---|---|---|---|---|---|---|
| original | 39/50 = 78.0% | 100.0% | 78.0% | — | — | — |
| primary_rerank | 40/50 = 80.0% | 98.0% | 78.0% | 3 / 2 | 1.0 | +2.0pp [-6.0, +12.0]pp |

- **overall**：strict 78.0% → 80.0%（Δ +2.0pp；3 修复 / 2 退化；McNemar p=1.0；bootstrap CI [-0.0600, 0.1200]）。
- **strict yes & preserved**：78.0% → 78.0%（fix/break 3/3）；lenient 100.0% → 98.0%。
- **改动子集（n=42）**：strict 78.6% → 81.0%（Δ +2.4pp；3 修复 / 2 退化；p=1.0）；preserved 41/42 = 97.6%。
- 标签分布：original {'yes': 39, 'partial': 11}；primary {'partial': 9, 'yes': 40, 'no': 1}；改动子集 original {'yes': 33, 'partial': 9}，primary {'partial': 7, 'yes': 34, 'no': 1}。

## 按原始人审标签

| 原始 | n | original strict | primary strict | fix / broken | p |
|---|---|---|---|---|---|
| yes | 39 | 100.0% | 94.9% | 0 / 2 | 0.5 |
| partial | 11 | 0.0% | 27.3% | 3 / 0 | 0.25 |

## 按动作（changed only）

| 动作 | n | original strict | primary strict | fix / broken | preserved |
|---|---|---|---|---|---|
| add_cite | 6 | 83.3% | 66.7% | 0 / 1 | 100.0% |
| atom_preserving | 3 | 66.7% | 66.7% | 0 / 0 | 66.7% |
| ce_add | 16 | 68.8% | 87.5% | 3 / 0 | 100.0% |
| evidence_first | 9 | 88.9% | 88.9% | 0 / 0 | 100.0% |
| existing_recite | 4 | 100.0% | 75.0% | 0 / 1 | 100.0% |
| existing_rewrite | 2 | 100.0% | 100.0% | 0 / 0 | 100.0% |
| minimal_edit | 2 | 50.0% | 50.0% | 0 / 0 | 100.0% |

## 合并 B + fresh（汇总，n=100；不是新的预注册主分析）

- strict：67/100 = 67.0% → 72/100 = 72.0%（Δ +5.0pp；7 修复 / 2 退化；McNemar p=0.17969；claim bootstrap CI [0.0000, 0.1100]）。
- strict yes & preserved：67.0% → 69.0%（fix/break 6/4）；lenient 96.0% → 95.0%。

## 解读

- 在此前未人审的 50 条剩余 claim 上，预注册 primary selector 的 human strict 为 80.0%，相对 original 78.0% 变化 +2.0pp（3 修复 / 2 退化）；strict & preserved 为 78.0%，与 original 持平。
- 与 B 盲审（56.0%→64.0%，+8pp，4/0，p=0.125）不同，fresh 复验仅 +2.0pp（3/2，p=1.0）；合并 B+fresh 也只有 +5.0pp（7/2，p=0.18），strict&preserved 仅 +2pp（6/4）。因此 **B 的 +8pp 未能独立复现**，只能报告为小样本方向性信号，不应单独引用 +8pp。
- 子集差异：fresh 原 strict 支持率 78.0%（39/50）远高于 B 的 56.0%，原 partial 只有 11 条；primary 在 11 条原 partial 上修好 3 条（27.3%），主要收益仍来自 ce_add（16 条，11→14，+18.8pp，3 修复/0 退化），but add_cite/existing_recite 有退化。
- 局限：50 条样本、同一标注者；这是此前未人审的 held-out 子集而非全新 corpus；每批 n 小，CI 很宽，不能据此宣称 Rerank-Repair 稳定有效或无效。

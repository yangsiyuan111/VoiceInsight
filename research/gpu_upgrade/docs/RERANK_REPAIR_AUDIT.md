# Rerank-Repair 盲审结果（B 外部 50 claims，85 个候选判断）

设置：B 的 50 条 claim；原 claim 标签来自已有的 B 人审；改动的候选（primary/single_shot/ce_argmax）由你**盲审**（slots 打乱）。未改动条件复用原 B 标签。3C 特征只在 A 上训练，B 未参与选择器训练。

## 主结果

| 方法 | 改动 claims | 人审 strict（yes） | 人审 lenient（yes+partial） | strict yes & preserved | strict fix/broken vs 原（McNemar p） | 改动中 preserved 率 |
|---|---|---|---|---|---|---|
| original | 0 | 28/50 = 56.0% | 46/50 = 92.0% | 28/50 = 56.0% | 0/0 (p=1.000) | — |
| primary_rerank | 29 | 32/50 = 64.0% | 46/50 = 92.0% | 30/50 = 60.0% | 4/0 (p=0.125) | 89.7% |
| single_shot | 31 | 26/50 = 52.0% | 46/50 = 92.0% | 24/50 = 48.0% | 1/3 (p=0.625) | 90.3% |
| ce_argmax | 38 | 28/50 = 56.0% | 45/50 = 90.0% | 27/50 = 54.0% | 3/3 (p=1.000) | 97.4% |

**预注册主选择器 primary_rerank**：strict 32/50，strict yes & preserved 30/50；相对原 B：strict fix 4 / broken 0，p=0.125；Δstrict +0.080 (95% claim bootstrap CI [0.02, 0.16])。

## 按原始 human support 拆解：strict 支持率 / strict yes & preserved

| 原始人审 | n | original | primary_rerank | single_shot | ce_argmax |
|---|---|---|---|---|---|
| yes | 28 | 100.00% / 100.00% | 100.00% / 96.43% | 89.29% / 82.14% | 89.29% / 89.29% |
| partial | 18 | 0.00% / 0.00% | 22.22% / 16.67% | 5.56% / 5.56% | 16.67% / 11.11% |
| no | 4 | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% | 0.00% / 0.00% |

## 预注册主端点：原始 strict-not-yes（partial/no）子集

| 方法 | n | strict yes | strict yes & preserved | lenient | changed |
|---|---|---|---|---|---|
| original | 22 | 0/22 = 0.0% | 0/22 = 0.0% | 81.8% | 0 |
| primary_rerank | 22 | 4/22 = 18.2% | 3/22 = 13.6% | 81.8% | 9 |
| single_shot | 22 | 1/22 = 4.5% | 1/22 = 4.5% | 81.8% | 11 |
| ce_argmax | 22 | 3/22 = 13.6% | 2/22 = 9.1% | 86.4% | 16 |

## 按原始标签分层的细节 / 动作拆解

- 原始 B 标签分布：{'yes': 28, 'partial': 18, 'no': 4}；原始 strict-not-yes = 22/50。
- 完整 JSON 含每个 selector 的 fix/broken、bootstrap CI、按动作的 strict/lenient/preserved；见 `rerank_audit_results.json`。

**解释注意**：这是同一名标注者在同一批 B claim 上的新候选标签（不同候选盲评）；原 claim 标签复用 B 人审；所以不是随机新 claim 的独立复现，而是对已有人审 claim 的修复候选盲审。

# Fresh2 独立确认：预注册分析结果（second_annotator）

日期：2026-12-16 · 预注册：`docs/PREREGISTRATION_FRESH2.md` · 数据：Fresh2（全新评论 packs）

**样本**：500 行自动评分中 500 行有人审标签（100 claims；label counts {0: 75, 1: 81, 2: 344}；未标注 0 行）。
**p2_stack**：仅在 A（250 行）上重新拟合（与 P2 完全相同的特征/模型/阈值；CE 阈值 0.32，Bailian 阈值 0.05）。

## 1. 主终点 H1（预注册）

- Δ exact accuracy（p2_stack − Qwen binary 代理）= **-0.0420**，claim-clustered 95% CI **[-0.1300, 0.0420]**，n_boot=10000，seed=42。
- **H1 判定：未确认（CI 含 0）**。
- 辅助 McNemar（行级 exact）：p=0.130335。
- 标注者间一致性（独立第二标注者，n=500）：exact 0.820、strict κ 0.6459、lenient κ 0.9535、QWK 0.8385；preserved κ 0.8547。第二标注者标签的敏感性结果见 `FRESH2_CONFIRMATION_SECOND.md`；**主判定仍使用第一标注者（预注册口径）**。

## 2. 各视图指标（Fresh2，有人审标签的行）

| 视图 | exact acc | macro-F1 | QWK | strict κ | strict acc | lenient κ | partial R | ECE |
|---|---|---|---|---|---|---|---|---|
| qwen_binary | 0.704 | 0.467 | 0.547 | 0.549 | 0.798 | 0.435 | 0.000 | 0.296 |
| three_c_roberta | 0.462 | 0.416 | 0.255 | 0.110 | 0.522 | 0.344 | 0.296 | 0.176 |
| ce10_binary | 0.628 | 0.412 | 0.331 | 0.260 | 0.674 | 0.343 | 0.000 | 0.372 |
| bailian_binary | 0.770 | 0.513 | 0.693 | 0.685 | 0.866 | 0.546 | 0.000 | 0.230 |
| p2_stack | 0.662 | 0.630 | 0.637 | 0.453 | 0.724 | 0.672 | 0.679 | 0.069 |

## 3. 次要终点（预注册 family：3 个 McNemar，Holm 校正）

| 比较 | 要点估计 / CI | McNemar p（raw → Holm） |
|---|---|---|
| stack vs Qwen（strict 正确） | Δstrict acc -0.0740 [-0.1460, -0.0020] | 0.001307 → 0.001307 |
| stack vs Bailian binary（strict 正确） | Δstrict acc -0.1420 [-0.2020, -0.0820]；Δstrict κ -0.232 [-0.334, -0.124] | 0.0 → 0.0 |
| stack vs Bailian binary（exact 正确） | Δexact acc -0.1080 [-0.1880, -0.0280] | 3e-05 → 6e-05 |

## 4. 风险–覆盖（p2_stack；50% / 60% / 80% / 100%）

> 注意：Qwen binary 输出 one-hot（置信度全为 1，无法排序），“与 Qwen 的 Δexact”按行序取前 k 行，仅为形式参考，
> 不是有效的选择性审计对比；有效的排序来自 p2_stack 自身的后验概率。

| coverage | n_auto | exact acc | strict agr | lenient agr | exact acc 95% CI | 与 Qwen 的 Δexact（参考；Qwen 无置信排序）[95% CI] |
|---|---|---|---|---|---|---|
| 50% | 250 | 0.852 | 0.860 | 0.992 | [0.772, 0.916] | +0.1200 [+0.0320, +0.2480] |
| 60% | 300 | 0.793 | 0.813 | 0.980 | [0.713, 0.867] | +0.0767 [-0.0200, +0.1900] |
| 80% | 400 | 0.728 | 0.765 | 0.960 | [0.660, 0.797] | +0.0250 [-0.0750, +0.1200] |
| 100% | 500 | 0.662 | 0.724 | 0.920 | [0.598, 0.726] | -0.0420 [-0.1260, +0.0400] |

## 5. preserved / 按版本拆分（描述性）

- preserved：n=200；human preserved rate=0.980；human strict & preserved=170；stack strict & preserved=114。

| 版本 | n | Qwen exact | p2_stack exact | p2_stack strict acc | Bailian strict acc |
|---|---|---|---|---|---|
| original | 100 | 0.780 | 0.710 | 0.750 | 0.920 |
| P1_remove | 100 | 0.670 | 0.740 | 0.780 | 0.830 |
| P2_replace | 100 | 0.600 | 0.580 | 0.730 | 0.820 |
| P3_paraphrase | 100 | 0.730 | 0.660 | 0.700 | 0.920 |
| P4_weaken | 100 | 0.740 | 0.620 | 0.660 | 0.840 |

## 6. 预注册偏差与限制

- 本分析是一次性确认；H3（`ce_add` 修复）未在此脚本中运行，按预注册标为 future work / 探索性，不进入确认性结论。
- 人审：第一标注者为主分析（预注册口径）；第二独立标注者用于 IAA 与敏感性分析，不替换主分析（Fresh2 strict κ=0.646、lenient κ=0.954；A/B 50 条第二标注者 strict κ=0.810）。
- Fresh2 是同一中文电商评论数据集上的新评论 packs（含新品类洗发水），不是跨域泛化测试；100 claims 仍属小样本。
- 百炼是自动远程 judge 面板，不是人审金标；若某个模型缺失，脚本会直接失败并报告，不做静默丢弃。
- 所有结果（含阴性/不显著）须原样报告；不得只报显著项或事后改主终点。

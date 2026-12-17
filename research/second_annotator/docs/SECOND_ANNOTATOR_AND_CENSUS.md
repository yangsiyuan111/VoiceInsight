# 第二标注者 IAA、P2 标签敏感性与 169 条全量 census

日期：2026-12-16 晚。数据：用户回收的四份盲审导出 CSV（存放在 `research/.../data/human_audit_*.csv`，服务器 `audit_packages/<name>/` 下另有同名导出与 `audit_key.json`）。
脚本：`scripts/136_make_blind_audit.py`（盲审包）、`137_analyze_second_annotator.py`（IAA / census）、`143_analyze_fresh2.py`（Fresh2 确认）、`146_reevaluate_second_labels.py`（P2 敏感性）。

## 1. 四份标签与覆盖

| 文件 | 标注者 | claims | 版本行 | support 分布 | preserved 分布 |
|---|---|---:|---:|---|---|
| `fresh2_primary_human_audit.csv` | 第一标注者（原 A/B 标注者） | 100 | 500 | 支持 284 / 部分支持 139 / 不支持 77 | 保持 197 / 改变 3（其余 300 行为未改写/无需判断） |
| `fresh2_second_human_audit.csv` | 第二标注者（独立盲审） | 100 | 500 | yes 344 / partial 81 / no 75 | yes 196 / no 4 |
| `second_ab_50_human_audit.csv` | 第二标注者（独立盲审） | 50（A 27 + B 23） | 250 | yes 136 / partial 78 / no 36 | yes 99 / no 1 |
| `census_remaining_human_audit.csv` | 原标注者 | 69 | 344（1 条无效 P4 略去） | 支持 184 / 部分支持 127 / 不支持 33 | 保持 130 / 改变 7 |

- 四个包与 `audit_key.json` 的覆盖校验全部通过：missing=0、extra=0、重复 key=0、support 空白=0；`fresh2_primary` 与 `fresh2_second` 的 slot 映射相同（同 seed=20261219）。
- 中文标签（支持/部分支持/不支持；保持/改变了）在 `137`/`143` 中统一映射到 yes/partial/no。

## 2. 标注者间一致性（IAA，claim-clustered bootstrap 1,000 次，seed=42）

### Fresh2（100 claims / 500 行，第一 vs 第二标注者）
- 逐行精确一致 **0.820**（95% CI [0.762, 0.876]）；分歧 90/500（主要是 partial vs yes；见 `research/fresh2/data/fresh2_iaa_disagreements.csv`）。
- **strict κ 0.6459**（95% CI [0.5323, 0.7564]）；**lenient κ 0.9535**（[0.8991, 0.9921]）；3-class QWK **0.8385**（[0.7641, 0.8964]）。
- 按版本（exact / strict κ / lenient κ）：original 0.85 / 0.488 / 1.000；P1 0.93 / 0.917 / 0.935；P2 0.69 / 0.376 / 0.931；P3 0.87 / 0.532 / 1.000；P4 0.76 / 0.332 / 1.000。
- preserved：n=200，逐行一致 0.995，κ 0.8547（第一者 yes 197/no 3；第二者 yes 196/no 4）。

### A/B 50 条第二标注者（50 claims / 250 行，与原 A/B 标签比较）
- 逐行精确一致 **0.860**（[0.772, 0.936]）；分歧 35/250。
- **strict κ 0.8097**（[0.6560, 0.9361]）；**lenient κ 0.8194**（[0.6110, 0.9575]）；3-class QWK **0.8640**（[0.7683, 0.9409]）。
- 按批次：A（27 claims）strict κ 0.8019、lenient κ 0.8135；B（23 claims）strict κ 0.8019、lenient κ 0.8271——两批一致。
- preserved：n=100，一致 0.920，κ −0.0178（几乎全为 yes：原 92 yes/7 no vs 第二 99 yes/1 no；κ 受极端不平衡影响，仅作描述）。

## 2b. A/B 100 条第二标注者 IAA（`second_ab_50` + `second_ab_rest50`，2026-12-17）

- 补齐：`second_ab_rest50`（剩余 50 条 A/B：A 23 + B 27；250 行；支持 250 + preserved 100）已回收；yes 116 / partial 73 / no 61；preserved 100 yes / 0 no。
- rest50 单独：exact 0.840 [0.760,0.912]、strict κ 0.7797 [0.6501,0.8954]、lenient κ 0.8598 [0.7076,0.9706]、QWK 0.8739 [0.8007,0.9327]；分歧 40/250。
- **合并 A/B 100 条（500 行）**：exact 0.850 [0.788,0.902]；**strict κ 0.7963** [0.6968,0.8880]；**lenient κ 0.8465** [0.7269,0.9418]；QWK 0.8714 [0.8115,0.9184]；分歧 75/500；second yes 252/partial 151/no 97 vs 原 yes 203/partial 200/no 97。
- 分批次：A exact 0.824 / strict κ 0.7479 / lenient κ 0.8227 / QWK 0.8377；B exact 0.876 / strict κ 0.8410 / lenient κ 0.8676 / QWK 0.9008。
- 分版本（exact / strict κ / lenient κ）：original 0.87/0.817/0.756；P1 0.90/0.845/0.914；P2 0.85/0.773/0.886；P3 0.87/0.817/0.756；P4 0.76/0.665/0.594。
- preserved（n=200）：一致 0.935，κ −0.0093（几乎全 yes，κ 不稳定）。
- 结论：A/B 全部 100 条双标注完成；strict/lenient 信度较高（κ 0.80/0.85），partial 边界（尤其 P4 strict κ 0.665）仍是主要分歧；不替换原主分析口径。

## 3. P2 多视图审计在 B 子集上的标签敏感性（`146`）

- 重叠：B 的 50 claims 中第二标注者覆盖 **23 claims / 115 行**；两标注者在该子集 exact 一致 0.8696、strict κ 0.8019、QWK 0.7624；label counts：原 {yes 64, partial 40, no 11} vs 第二 {yes 75, partial 25, no 15}。
- 同一在 A（原始标签）上拟合的 `p2_stack`（不重训）在两套标签下的 exact / strict acc / strict κ：
  - 原始标签：p2_stack 0.791 / 0.809 / 0.617；qwen_binary 0.548 / 0.722 / 0.427；bailian_binary 0.635 / 0.896 / 0.785；3C 0.539 / 0.626 / 0.273。
  - 第二标签：p2_stack 0.748 / 0.800 / 0.599；qwen_binary 0.617 / 0.730 / 0.416；bailian_binary 0.713 / 0.887 / 0.755；3C 0.444 / 0.548 / 0.160。
- 配对 stack − Qwen 的 Δexact（claim bootstrap 4,000 次）：原始标签 **+0.2435 [0.0609, 0.4261]**（显著）；第二标签 **+0.1304 [−0.0261, 0.2957]**（不显著）。
- 结论：P2 的 B 子集增益方向一致但幅度对标签敏感，且 Bailian binary 在两种标签下 strict 都高于 stack；不能宣称 stack 稳定优于单 judge。

## 4. 169 条全量 census（原标注者补齐剩余 69 条；合并 A/B 既有标签）

| 版本 | n | yes | partial | no | strict rate | lenient rate |
|---|---:|---:|---:|---:|---:|---:|
| original | 169 | 101 | 58 | 10 | **0.5976** | 0.9408 |
| P1_remove | 169 | 50 | 66 | 53 | 0.2959 | 0.6864 |
| P2_replace | 169 | 42 | 79 | 48 | 0.2485 | 0.7160 |
| P3_paraphrase | 169 | 102 | 57 | 10 | 0.6036 | 0.9408 |
| P4_weaken | 168（1 条无效） | 92 | 67 | 9 | 0.5476 | 0.9464 |

- 剩余 69 条单独：original strict 0.6957 / lenient 0.9855；P1 0.3913 / 0.7826；P2 0.2174 / 0.7826；P3 0.7101 / 0.9855；P4 0.6618 / 0.9853。
- 观察：补齐后的全量 census 显示 original strict 59.8%、lenient 94.1%；去掉引用（P1）或替换引用（P2）使 strict 降到 ~25–30%、lenient 降到 ~69–72%；同义改写（P3）与弱化（P4）的 strict/lenient 接近 original（P4 略低）。剩余 69 条本身比 A/B 更正面（original strict 69.6% vs 合并 A/B 53.0%），说明同一标注者在不同批次的阈值漂移仍存在；全量结果按 census 描述，不与 A/B 当作无偏总体估计混用。
- 输出：`results/second_annotator/census_summary.json`（含 merged_full_census）。

## 5. 来源与复现

```bash
python scripts/137_analyze_second_annotator.py --package-dir research/fresh2/audit_packages/fresh2_primary \
  --labels research/fresh2/data/human_audit_fresh2_second.csv \
  --ref-labels research/fresh2/data/human_audit_fresh2_primary.csv --mode iaa --out-dir results/fresh2/iaa
python scripts/137_analyze_second_annotator.py --package-dir research/cra_pilot/data/audit_packages/second_ab_50 \
  --labels research/cra_pilot/data/human_audit_second_ab_50.csv \
  --orig-csvs research/cra_pilot/data/human_audit.csv,research/cra_pilot/data/human_audit_b.csv \
  --mode iaa --out-dir results/second_annotator/ab50_iaa
python scripts/137_analyze_second_annotator.py --package-dir research/cra_pilot/data/audit_packages/census_remaining \
  --labels research/cra_pilot/data/human_audit_census_remaining.csv \
  --orig-csvs research/cra_pilot/data/human_audit.csv,research/cra_pilot/data/human_audit_b.csv \
  --mode census --out-dir results/second_annotator
python scripts/146_reevaluate_second_labels.py --package-dir research/cra_pilot/data/audit_packages/second_ab_50 \
  --labels research/cra_pilot/data/human_audit_second_ab_50.csv \
  --out results/second_annotator/ab50_p2_reeval.json
```
（服务器上 labels 路径使用 `audit_packages/<name>/<name>_human_audit.csv`；两份路径内容相同。）


## 6. 附：全量 census 上的 judge 评估

见 `FULL_CENSUS_JUDGE_EVAL.md`（脚本 `150_full_census_judge_eval.py`）：Qwen strict κ 0.4973 [0.4127, 0.5799]、lenient κ 0.4044；人审 strict evidence break 0.594 vs wording break 0.010、P4 fix 0.029；Qwen P4 fix 0.217，说明 judge 高估弱化修复。

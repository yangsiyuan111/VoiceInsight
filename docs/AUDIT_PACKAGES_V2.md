# 盲审包 V2：第二标注者、169 条全量 census 与 Fresh2 确认集

生成日期：2026-12-16。目标：解决“单人标注、小样本、B 被反复分析、fresh 不是全新语料”的短板。
所有包均由 `scripts/136_make_blind_audit.py` 生成；工具是**离线单文件 HTML**，不含版本名（P1–P4）、judge 预测或第一标注者标签。
slot → version 的映射只保存在服务器端 `audit_key.json`，导出的 CSV 只含匿名 slot（`original`, `v1..v4`）。

## 0. 回收状态（2026-12-16 晚）

- 四份标注已回收并通过覆盖校验：`fresh2_primary`（500 行）、`fresh2_second`（500 行）、`second_ab_50`（250 行）、`census_remaining`（344 行，1 条无效 P4 略去）；标签 CSV 入库于 `research/fresh2/data/human_audit_fresh2_{primary,second}.csv`、`research/cra_pilot/data/human_audit_{second_ab_50,census_remaining}.csv`。
- 已完成并入库的分析：Fresh2 预注册确认（`results/fresh2/fresh2_eval.json`、`research/fresh2/docs/FRESH2_CONFIRMATION*.md`）、Fresh2 与 A/B 50 条 IAA（`results/fresh2/iaa/agreement_report.json`、`results/second_annotator/ab50_iaa/agreement_report.json`）、169 条全量 census（`results/second_annotator/census_summary.json`）、P2 标签敏感性（`results/second_annotator/ab50_p2_reeval.json`）；汇总见 `research/second_annotator/docs/SECOND_ANNOTATOR_AND_CENSUS.md`。
- 注意：`fresh2_primary` 为中文标签（支持/部分支持/不支持；保持/改变了），脚本已做统一映射。

## 1. 四个包

| 包名 | 服务器位置 | 标注者 | claims | 版本行 | 支持判断 | 语义保持判断 | 总判断 | 预计耗时 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `second_ab_50`（最小可行） | `research/cra_pilot/data/audit_packages/second_ab_50/` | **第二独立标注者** | 50（A 27 + B 23） | 250 | 250 | 100 | 350 | 约 2–3.5 小时 |
| `second_ab`（完整） | `research/cra_pilot/data/audit_packages/second_ab/` | 第二独立标注者 | 100（A 50 + B 50） | 500 | 500 | 200 | 700 | 约 4.5–7 小时 |
| `census_remaining` | `research/cra_pilot/data/audit_packages/census_remaining/` | 原标注者（第一人） | 69（A/B 未覆盖的剩余 cited claims） | 344（1 条无效 P4 已略去） | 344 | 137 | 481 | 约 3–4.5 小时 |
| `fresh2_primary` / `fresh2_second` | `research/fresh2/audit_packages/` | 第一人 / 第二独立标注者 | 100（Fresh2 分层抽样） | 500 | 500 | 200 | 700 | 各约 4.5–7 小时 |
| `second_ab_rest50`（2026-12-17 新增） | `research/cra_pilot/data/audit_packages/second_ab_rest50/` | 第二独立标注者（补齐 A/B 100 条） | 50（A 23 + B 27） | 250 | 250 | 100 | 350 | 约 2–3.5 小时 |
| `baseline_primary` / `baseline_second`（2026-12-17 新增） | `research/fresh2/audit_packages/baseline_primary`、`baseline_second/` | 第一人 / 第二独立标注者（选做） | 40 packs × 4 来源 = 160 claims（匿名 A–D） | 160（单版本） | 160 | 0 | 160 | 约 1–1.5 小时 |

- `fresh2_primary` 与 `fresh2_second` 的 slot 映射**完全相同**（同 seed=20261219），只是 localStorage 键不同，方便两位标注者在同一台电脑/同一浏览器下也不会互相覆盖；如果两位在不同机器上标注，任选一个即可。
- 本地浏览器可直接打开的文件已复制到：`C:\Users\朱润燊\Desktop\nlp小组期末\audit_packages_v2\`（含 12-17 新增 `second_ab_rest50_audit_tool.html`、`baseline_primary_audit_tool.html`、`baseline_second_audit_tool.html`）
  （`<包名>_audit_tool.html`、`<包名>_README.md`、`<包名>_summary.json`）。
- 服务器上的完整目录还包含 `audit_sample.csv`（空白模板）与 `audit_key.json`（勿编辑）。
- 时间估算按每次判断约 20–35 秒；可以先做 `second_ab_50` 看实际速度，再决定是否做完整的 100 条。
- 状态（2026-12-17 更新）：全部包已完成分析——Fresh2、census、`second_ab_rest50`（A/B 100 条双标注合并 strict κ 0.7963 / lenient κ 0.8465 / QWK 0.8714）与 `baseline_primary`/`baseline_second`（160 claims 双标注；人审 strict 本地 75.0% vs 基线 97.5–100%，Δ −24.2pp，见 `research/fresh2/docs/BASELINE_AUDIT.md` 与 `NUMBERS.md` 4t）。

## 2. 标注规则（与原 A/B 审计保持一致）

对每条 claim，页面显示“原始版本”与 4 个匿名版本（`版本 1–4`，顺序随机）：

1. **支持判断**：被引用的评论是否直接支持这句话？
   - `支持`（yes）：被引用评论能直接推出该结论；
   - `部分支持`（partial）：部分被引用评论支持，或只支持结论的一部分/方向一致但强度不足；
   - `不支持`（no）：引用评论不支持或与结论矛盾；无引用通常判不支持（若认为无需引用也可在备注说明）。
2. **意思是否保持**（仅对措辞与原句不同的版本出现）：
   - `保持`（yes）：方面与正负方向不变、没有凭空添加或歪曲信息；把结论说得更保守/更弱仍算“保持”；
   - `改变了`（no）：换了方面、改了方向、明显改变强度/范围或歪曲信息。
3. 进度自动保存在浏览器 `localStorage`；完成后点击 **导出 CSV**，文件名形如 `fresh2_primary_human_audit.csv`。
4. **不要**参考任何旧标签/judge 输出；不要编辑 `audit_key.json`；不要把导出的 CSV 放进公开仓库（含逐条判断，仅服务器/本地保存）。

## 3. 标注完成后如何分析（在服务器仓库根目录运行）

```bash
# (a) A/B 的第二标注者 IAA（以 second_ab 为例；second_ab_50 同理）
python scripts/137_analyze_second_annotator.py \
  --package-dir research/cra_pilot/data/audit_packages/second_ab \
  --labels  /path/to/second_ab_human_audit.csv \
  --orig-csvs research/cra_pilot/data/human_audit.csv,research/cra_pilot/data/human_audit_b.csv \
  --mode iaa
# -> agreement_report.json + disagreements.csv（报告 strict/lenient/3-class κ、bootstrap CI、
#    per-version / per-batch 一致性、disagreements 仲裁表）

# (b) 剩余 69 条 census 标签 → 169 条全量 census（需 A/B 原 CSV）
python scripts/137_analyze_second_annotator.py \
  --package-dir research/cra_pilot/data/audit_packages/census_remaining \
  --labels  /path/to/census_remaining_human_audit.csv \
  --orig-csvs research/cra_pilot/data/human_audit.csv,research/cra_pilot/data/human_audit_b.csv \
  --mode census
# -> census_summary.json（按版本的支持率、preserved、与 A/B 合并的 169 条全量统计）

# (c) Fresh2 两位标注者 IAA（同一 package slot 映射；也可先把第二人 CSV 作为 ref）
python scripts/137_analyze_second_annotator.py \
  --package-dir research/fresh2/audit_packages/fresh2_primary \
  --labels  /path/to/fresh2_second_human_audit.csv \
  --ref-labels /path/to/fresh2_primary_human_audit.csv --mode iaa

# (d) Fresh2 预注册主分析（第一标注者标签；见 docs/PREREGISTRATION_FRESH2.md）
python scripts/143_analyze_fresh2.py \
  --labels /path/to/fresh2_primary_human_audit.csv \
  --key research/fresh2/audit_packages/fresh2_primary/audit_key.json
# -> results/fresh2/fresh2_eval.json + research/fresh2/docs/FRESH2_CONFIRMATION.md
```

- 拿到第二标注者标签后，还应：(1) 用 `disagreements.csv` 做仲裁并记录；(2) 用第二标注者标签对 P2/B 结果做**敏感性复评**（同一 `p2_stack` 训练在 A、评估在 B/second labels；或直接按是否与第一人一致分层）；
(3) 若 Fresh2 第二标注者完成，可把 `137` 输出的 IAA 报告写入 `research/fresh2/docs/` 并在确认报告中注明。

## 4. 生成/重建命令（服务器上）

```bash
python scripts/136_make_blind_audit.py --source cra --mode ab --name second_ab
python scripts/136_make_blind_audit.py --source cra --mode ab --n-claims 50 --seed 20261220 --name second_ab_50
python scripts/136_make_blind_audit.py --source cra --mode remaining --name census_remaining
python scripts/136_make_blind_audit.py --source fresh2 --mode all --name fresh2_primary
python scripts/136_make_blind_audit.py --source fresh2 --mode all --name fresh2_second
```

注意：`audit_tool.html` 内嵌了被引用评论原文，属于 **server-only**；仓库仅保留本说明与 `summary.json` 计数，公开仓库不提交 HTML 与原始 comment 文本。

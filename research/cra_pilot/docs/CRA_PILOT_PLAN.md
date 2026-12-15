# 下一步：CRA 小实验（一步一步来）

> 状态：历史计划（Step 0–5 已完成，并已扩展到 GPU 升级与三个深度实验）。**项目未冻结，持续开发中。** 最新完整台账见 [`docs/PROJECT_WORKLOG.md`](../../../docs/PROJECT_WORKLOG.md)。

## Context

课程项目已经完成并冻结（`report_ccf.pdf` 17 页、`slides.pptx` 14 页、讲稿/Q&A/排练材料；答辩 2026-12-24，报告 2027-01-08）。现在不急着做新 benchmark、不急着投论文、不急着谈 SOTA。

先回答一个具体问题：

> **在现有 169 条真实 cited claim 上，judge 的 verdict 主要取决于“引用了哪条证据”，还是“claim 怎么写”？**

这个问题直接决定课程项目里 +7–8pp 的修复收益到底是不是“引用修复”。如果措辞（含 weakening）占主导，那此前的修复结论需要重新解释；如果证据占主导，那修复是真有效。先做一个小实验，拿到信号，再决定下一步。

**这一步不做**：不新建 benchmark、不做 480 条人审、不训练 LoRA、不做 conformal 保证、不声称 SOTA、不写论文、不改课程交付物。

**执行方式**：一次只做一步。每步完成后我把结果给你看，你确认后再做下一步；不一口气跑完，不先斩后奏。

---

## 1. 实验设计（最小版）

### 1.1 数据

- **169 条真实 cited claim**：来自 `results/faithful_repair_bert.json` 的 `details`。
- **引用评论原文**：来自 `results/claim_pairs.jsonl` / `results/report_repair_eval.json`，按 `review_id` join。
- **证据池**：每条 claim 所在报告 pack 的 20–24 条候选评论；从 `claim_pairs.jsonl` 按 `pack_id` 分组即可。
- 不新增标注，不使用合成 claim 作为主表。

### 1.2 四种扰动（每条 claim 4 个）

| 扰动 | 操作 | 目的 |
|---|---|---|
| P1 remove | 从引用集合中删除一条被引用评论（若只有 1 条，则置空） | 测“证据消失”是否让 verdict 翻转 |
| P2 replace | 用证据池中一条随机**不支持**的评论替换一条被引用评论 | 测“证据错误”是否让 verdict 翻转 |
| P3 paraphrase | 用 Qwen3-8B 同义改写 claim，要求不改方面、极性方向、强度、范围 | 测“措辞变化但意思不变”是否让 verdict 翻转 |
| P4 weaken | 用 Qwen3-8B 在蕴含约束下弱化 claim（“多数”→“部分”，“较高”→“存在”） | 测“claim 变弱”是否让 verdict 翻转 |

- P1/P2 不需要生成，直接改引用集合。
- P3/P4 用 vLLM 生成；prompt 要求输出 JSON；先人工检查 20 条，合法率 <90% 就改 prompt。
- 每条扰动保存：原 claim、扰动后 claim/引用集合、扰动类型、生成参数。

### 1.3 Judge

| Judge | 实现 | 说明 |
|---|---|---|
| Qwen3-8B | 现有 `verify_attribution` prompt，`enable_thinking=false`，temperature=0 | 整体语义支持 |
| BERT CE | `results/models/claim_verifier_bert` | 原子方面/极性支持 |
| RoBERTa CE | `results/models/claim_verifier_roberta` | 异构 judge |

- 不重新训练；CE 用 CPU 打分即可（169 × 5 × 2 ≈ 1,690 次前向，几分钟）。
- Qwen 用本地 vLLM（8000），并发 8；不改 vLLM 服务。
- 每条 claim 的原始 + 4 扰动都打分。

### 1.4 指标

- **Flip rate**：原始 supported → 扰动后 unsupported 的比例（P1/P2）；原始 unsupported → 扰动后 supported 的比例（P4）；P3 的任意翻转比例。
- **Evidence sensitivity** = mean(flip rate P1, P2)。
- **Wording sensitivity** = mean(flip rate P3, P4)。
- **Ratio** = wording / evidence。
- 每个 judge 单独算；报告 95% Wilson CI。
- 另报告 judge 两两一致率 / Cohen's κ。

### 1.5 人审（小）

- 抽 **50 条 claim × 5 个版本（原始 + P1–P4）= 250 个判断**。
- 标注：support（yes / partial / no）；P3/P4 另标“意思是否保持”（yes / no）。
- 预计 1.5–2 小时；用简单 HTML/表格工具，键盘快捷键。
- 计算人审 flip rate 与 judge flip rate 的一致率；报告 κ。
- 如果时间不够，先审 30 条 × 5 = 150 个判断。

---

## 2. 执行步骤（5 天，围绕课程排练）

### Step 0：冻结与建目录（今天，30 分钟）

- `git tag course-final`；记录当前 commit。
- 建 `research/cra_pilot/`（data / scripts / results / docs）。
- 不改 `docs/report_ccf.*`、`docs/slides.*`、`app/streamlit_app.py`。

### Step 1：构造扰动（12/14，半天）

- 写 `scripts/70_build_cra_pilot.py`：
  - 读 169 条 claim + 引用原文 + 证据池；
  - 生成 P1/P2（规则）与 P3/P4（vLLM prompt）；
  - 输出 `research/cra_pilot/data/perturbations.jsonl`（169 × 4）。
- 人工检查 20 条 P3/P4；合法率 <90% 则改 prompt 重跑。
- 验收：169×4 行，字段完整；P3 不改强度，P4 确实更弱。

### Step 2：跑 judge（12/15，半天）

- 写 `scripts/71_score_cra_pilot.py`：
  - Qwen judge（vLLM，并发 8）；
  - BERT/RoBERTa CE（CPU，batch 16）；
  - 输出 `research/cra_pilot/results/judge_scores.jsonl`。
- 验收：169 × 5 × 3 = 2,535 条打分；无空值；缓存命中可复跑。

### Step 3：人审 50 条（12/16，1.5–2 小时）

- 写 `scripts/72_audit_tool.py`（Streamlit 或 HTML）：显示原 claim、引用、扰动版本；键盘 y/p/n。
- 输出 `research/cra_pilot/data/human_audit.csv`。
- 验收：250 个判断；人审与原 judge 的一致率；κ。

### Step 4：分析 + 2 页 memo（12/17，半天）

- 写 `scripts/73_cra_analysis.py`：
  - 每个 judge 的 P1–P4 flip rate + Wilson CI；
  - evidence vs wording sensitivity / ratio；
  - 人审 vs judge 对比；
  - 典型样例 5 条（P4 修复、P1 破坏、P3 不变）。
- 输出 `research/cra_pilot/docs/CRA_PILOT.md`（2 页）+ 1 张图。
- 验收：能回答“+7–8pp 更像证据还是措辞”；有数字、有 CI、有样例。

### Step 5：Review / Go-No-Go（12/18 或 12/19，30 分钟）

- 如果 **wording sensitivity > evidence sensitivity**，且人审方向一致：
  - 结论：原修复收益主要不是引用修复；下一步再决定是否扩展到 300 条 / 写 paper。
- 如果 **evidence sensitivity > wording sensitivity**：
  - 结论：修复有真实证据基础；下一步可以研究“为什么 re-cite 不提升”（可能是 replace 非单调）。
- 如果两者都很小或方差极大：
  - 结论：judge 本身不稳定；先做 judge 校准/人审，不扩展。
- 不论结果，**先写 2 页 memo**，不急着开新坑。

---

## 3. GPU / 服务

- **不需要停 vLLM**：Qwen 生成走现有 8000；CE 打分用 CPU。
- 如果 CE 太慢，可在低峰停 20 分钟用 GPU 打分；停前确认、停后重启并验证：
  - `curl /v1/models` = 200；
  - `nvidia-smi` ~22.5GB；
  - jiesujiban 端口 302/200。
- sudo 密码不写入任何文件。
- 预计 GPU 使用：Qwen 生成 ~20–40 分钟；CE CPU ~10 分钟。**不训练、不 LoRA、不长时间停机。**

---

## 4. 交付物

```
research/cra_pilot/
  data/perturbations.jsonl      # 169 x 4
  data/human_audit.csv          # 50 x 5
  results/judge_scores.jsonl    # 169 x 5 x 3
  results/cra_results.json
  docs/CRA_PILOT.md             # 2 页 memo
  figures/cra_flip_rates.png    # 1 张图
scripts/
  70_build_cra_pilot.py
  71_score_cra_pilot.py
  72_audit_tool.py
  73_cra_analysis.py
```

---

## 5. 课程保护

- `docs/report_ccf.pdf` / `.docx` 保持 17 页；
- `docs/slides.pptx` / `.pdf` 保持 14 页；
- `docs/PRESENTER_SCRIPT.md` 保持 11:40；
- 12/18、12/19、12/23 排练优先；CRA pilot 不占用排练时间；
- 1/8 邮件使用现有报告；CRA 结果不进入课程主报告，最多作为 future work 一句话。

---

## 6. 这一步之后（先不做，等结果）

只有当 pilot 出现清晰信号时，才考虑：

1. 扩展到 300–500 条 claim；
2. 加 add-only reference policy；
3. 写 4–6 页 short paper / workshop；
4. 再谈是否做新 benchmark 或 SOTA。

现在不承诺 paper、不承诺 SOTA、不承诺新 benchmark。先把这 5 天的小实验做完。

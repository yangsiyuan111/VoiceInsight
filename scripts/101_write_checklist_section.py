"""Insert report section 7.10 (checklist + calibration), update abstract/conclusion/limitations, and NUMBERS 4g."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/gpu_upgrade/checklist_stack/checklist_stack_eval.json"
REPORT = ROOT / "docs/REPORT_DRAFT.md"
NUMBERS = ROOT / "docs/NUMBERS.md"


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def pct(x):
    return "—" if x is None else f"{100 * x:.1f}%"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return text.replace(old, new, 1)


def main() -> None:
    d = json.loads(EVAL.read_text(encoding="utf-8"))
    base, stacks = d["baselines"], d["stacks"]
    rc = d["risk_coverage"]
    comp = d["paired_bootstrap_B"]
    sc = d["self_consistency_ablation"]

    rows = [
        ("qwen_binary", "Qwen bin."),
        ("three_c_roberta", "3C RoBERTa"),
        ("checklist_rule", "Chk rule"),
        ("checklist_verdict", "Chk verdict"),
        ("stack_qwen3c", "Qwen+3C"),
        ("stack_qwen3c_check", "Q+3C+Chk（主）"),
        ("stack_qwen3c_check_verdict", "Q+3C+Chk verdict"),
    ]
    table = [
        "| Judge | A QWK | A strict κ | A lenient κ | B QWK | B partial R | B strict κ | B lenient κ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    models = {}
    for key, label in rows:
        m = stacks.get(key) or base.get(key)
        models[key] = m
        table.append(
            f"| {label} | {f4(m['A']['qwk'])} | "
            f"{f4(m['A']['strict']['kappa'])} | {f4(m['A']['lenient']['kappa'])} | "
            f"{f4(m['B']['qwk'])} | {pct(m['B']['partial_recall'])} | "
            f"{f4(m['B']['strict']['kappa'])} | {f4(m['B']['lenient']['kappa'])} |")

    p = models["stack_qwen3c_check"]
    sq = models["stack_qwen3c"]
    cl = models["checklist_rule"]
    cv = models["checklist_verdict"]
    qw = models["qwen_binary"]
    tc = models["three_c_roberta"]

    def ci(key, metric):
        x = comp[key][metric]
        return f"{x['delta_point']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"

    def rc_point(rows_rc, cov):
        for r in rows_rc:
            if abs(r["coverage"] - cov) < 1e-9:
                return r
        raise KeyError(cov)

    rc80 = rc_point(rc["B"], 0.8)
    rc50 = rc_point(rc["B"], 0.5)
    rc100 = rc_point(rc["B"], 1.0)

    section = "\n".join([
        "为检验 7.5–7.9 的 strict/partial 错配是否能用**结构化 checklist + 自一致性 + 多视图校准**缓解，"
        "我们在 100 条人审（A 50 + B 50，500 行）上做了本实验。用现有 vLLM Qwen3-8B 对每行输出四项二元检查"
        "（aspect / polarity / strength / scope）及模型自报 verdict，每行 temperature=0.7 采样 N=5；"
        "rule 口径由四项检查确定性映射为 yes/partial/no，verdict 口径取模型自报。stacking / calibration 在 A 上"
        "用 claim-level 5-fold GroupKFold 拟合，B 只做一次外部测试。**主模型在 A 上预注册**为 `stack_qwen3c_check`"
        "（Qwen binary + 3C RoBERTa + checklist rule + has_cited）；B 未用于 prompt、特征或阈值选择。",
        "",
        "**表 14 Checklist + 多视图校准 judge（A 开发 / B 外部测试）**",
        "",
        *table,
        "",
        "注：Chk = checklist；Q+3C = Qwen+3C；rule = 四项二元检查聚合；verdict = 模型自报三分类；"
        "“主”= 预注册主模型。所有模型在 A 上是 OOF，在 B 上是外部测试；B = 50 个新 claim / 250 行；"
        "A 的 partial recall 见正文与 JSON。",
        "",
        f"**预注册主模型的结果是 mixed 的。** 它在 B 外部取得 QWK {f4(p['B']['qwk'])}、partial recall "
        f"{pct(p['B']['partial_recall'])}、strict κ {f4(p['B']['strict']['kappa'])}、lenient κ "
        f"{f4(p['B']['lenient']['kappa'])}；QWK 高于 Qwen 的 {f4(qw['B']['qwk'])} 和 3C 的 {f4(tc['B']['qwk'])}，"
        f"partial recall 也远高于 Qwen 的 0。但按 claim 配对 bootstrap（400 次）：对 Qwen "
        f"ΔQWK = {ci('stack_qwen3c_check__vs__qwen_binary', 'qwk')}（不显著），"
        f"Δstrict κ = {ci('stack_qwen3c_check__vs__qwen_binary', 'strict')}（显著更差），"
        f"Δlenient κ = {ci('stack_qwen3c_check__vs__qwen_binary', 'lenient')}（不显著）；"
        f"对 3C ΔQWK = {ci('stack_qwen3c_check__vs__three_c_roberta', 'qwk')}（不显著），"
        f"Δstrict κ = {ci('stack_qwen3c_check__vs__three_c_roberta', 'strict')}（不显著）。"
        "因此，预注册的 checklist 融合**没有显著超过 Qwen strict**，也没有显著超过 Qwen 的整体 QWK；"
        "它把 partial recall 从 0 提到约 58%，但代价是 strict κ 下降。",
        "",
        f"**更强但更不稳定的信号来自简单的 Qwen+3C 融合（非预注册主模型，作为预定义消融）。** "
        f"它在 B 外部达到 QWK {f4(sq['B']['qwk'])}、partial recall {pct(sq['B']['partial_recall'])}、"
        f"strict κ {f4(sq['B']['strict']['kappa'])}、lenient κ {f4(sq['B']['lenient']['kappa'])}、"
        f"exact acc {sq['B']['accuracy']:.3f}，是表中 B 上最好的模型：对 Qwen "
        f"ΔQWK = {ci('stack_qwen3c__vs__qwen_binary', 'qwk')}、"
        f"Δexact acc = {ci('stack_qwen3c__vs__qwen_binary', 'accuracy')}、"
        f"Δlenient κ = {ci('stack_qwen3c__vs__qwen_binary', 'lenient')}（均不含 0），"
        f"Δstrict κ = {ci('stack_qwen3c__vs__qwen_binary', 'strict')}（不显著）；对 3C "
        f"ΔQWK = {ci('stack_qwen3c__vs__three_c_roberta', 'qwk')}、"
        f"Δstrict κ = {ci('stack_qwen3c__vs__three_c_roberta', 'strict')}（均不含 0）。"
        f"但它在 A OOF 上只有 QWK {f4(sq['A']['qwk'])}、lenient κ {f4(sq['A']['lenient']['kappa'])}，"
        f"ECE 为 {sq['B']['calibration']['ece']:.3f}（偏过度自信）。结合 B 的标签分布偏移（B 的 yes 114/250，"
        "A 为 89/250），这个融合对 batch / 标签分布敏感，**不能宣称稳定 SOTA**；它是有希望、需要更大随机人审复验的信号。",
        "",
        f"**Checklist 单独并不好，自一致性增益也很小。** Checklist Qwen（rule）在 B 上 QWK {f4(cl['B']['qwk'])}、"
        f"partial recall {pct(cl['B']['partial_recall'])}、strict κ {f4(cl['B']['strict']['kappa'])}、"
        f"lenient κ {f4(cl['B']['lenient']['kappa'])}、ECE {cl['B']['calibration']['ece']:.3f}；"
        f"模型自报 verdict 更弱（B QWK {f4(cv['B']['qwk'])}，partial recall {pct(cv['B']['partial_recall'])}）。"
        "两者都严重高报 yes（人类 partial 占 88/250，但 checklist rule 多数票只预测 25 个 partial）。"
        f"N=5 自一致性只把 exact acc 从 A {sc['A']['single_sample_exact_accuracy']:.3f} 提到 "
        f"{sc['A']['majority_exact_accuracy']:.3f}，B 从 {sc['B']['single_sample_exact_accuracy']:.3f} 提到 "
        f"{sc['B']['majority_exact_accuracy']:.3f}；rule 与 verdict 的样本级一致率为 A "
        f"{d['consistency']['A']['mean_sample_rule_verdict_consistency']:.3f}、B "
        f"{d['consistency']['B']['mean_sample_rule_verdict_consistency']:.3f}。"
        "Checklist 的价值主要是为融合提供软信号，而不是单独作为 judge。",
        "",
        f"**校准与选择性审计。** 主模型在 B 上校准最好（ECE {p['B']['calibration']['ece']:.3f}）："
        f"若自动接受置信度最高的 50% 行，exact acc 为 {rc50['exact_accuracy']:.3f}、strict agreement 为 "
        f"{rc50['strict_agreement']:.3f}，其余 {rc50['escalate_rate']:.0%} 升级人审；"
        f"80% 覆盖时 exact acc {rc80['exact_accuracy']:.3f}（全量 {rc100['exact_accuracy']:.3f}）、"
        f"strict agreement {rc80['strict_agreement']:.3f}（全量 {rc100['strict_agreement']:.3f}），"
        "但 claim-level bootstrap 置信区间很宽。若使用简单的 Qwen+3C 融合，准确率更高但 ECE 更差（0.143），"
        "高置信并不更可靠；这说明“最准的融合”与“最可审计的融合”是不同目标。",
        "",
        "**结论**：预注册的 checklist + 自一致性 + 多视图校准只在“校准 / partial recall / 选择性审计”上有部分收益，"
        "**没有解决 strict**；简单 Qwen+3C late-fusion 在 B 外部给出最强的整体数字，但在 A OOF 上不稳定，"
        "且 B 只有 50 个分层 claim、存在 batch 漂移。因此我们把它报告为**有希望但未稳定的双 judge 融合信号**，"
        "不写成 SOTA；下一步需要 169 条全量/更大随机人审与独立复核。",
    ])

    report = REPORT.read_text(encoding="utf-8")
    report = replace_once(report, "### 7.11 成本", "### 7.12 成本", "rename old 7.11 cost")
    report = replace_once(report, "### 7.10 错误分析（单次抽取，ASAP）",
                          "### 7.11 错误分析（单次抽取，ASAP）", "rename old 7.10 error")
    anchor = "### 7.11 错误分析（单次抽取，ASAP）"
    if "### 7.10 Checklist" in report:
        start = report.index("### 7.10 Checklist")
        end = report.index(anchor, start)
        report = report[:start] + "### 7.10 Checklist + 自一致性 + 多视图校准（D）\n\n" + section + "\n\n" + report[end:]
    else:
        report = report.replace(anchor, "### 7.10 Checklist + 自一致性 + 多视图校准（D）\n\n" + section + "\n\n" + anchor, 1)

    # Abstract: append one sentence after the C sentence (matched with the keywords line).
    abstract_tail = "真实硬负样本不是免费提升。\n\n**关键词**"
    abstract_add = (
        "进一步用 100 条人审做 checklist + 自一致性 + 多视图校准（7.10）：预注册的 Qwen+3C+checklist 融合在 B 外部 "
        "QWK 0.641、partial recall 58.0%、strict κ 0.480，QWK 与 Qwen 0.607 差异不显著、strict 显著低于 Qwen 0.601；"
        "简单 Qwen+3C 融合在 B 外部达到 QWK 0.728、lenient κ 0.792、partial recall 77.3%，但 A OOF 仅 QWK 0.468，"
        "说明该融合对 batch 敏感、不能宣称稳定 SOTA；checklist 单独在 B 上 QWK 0.519、partial recall 14.8%，"
        "N=5 自一致性只带来约 +0.5–1.4pp。")
    report = replace_once(report, abstract_tail,
                          "真实硬负样本不是免费提升。" + abstract_add + "\n\n**关键词**",
                          "abstract tail")

    # Conclusion: insert before "未来工作包括：".
    conclusion_add = (
        "进一步做 checklist + 多视图校准（7.10）发现：预注册主模型 Qwen+3C+checklist 在 B 外部 QWK 0.641、"
        "partial recall 58.0%、strict κ 0.480（strict 显著低于 Qwen 的 0.601，QWK 差异不显著）；"
        "简单 Qwen+3C 融合在 B 外部 QWK 0.728、lenient κ 0.792、partial recall 77.3%，但 A OOF 仅 QWK 0.468，"
        "说明它对 batch 敏感；因此“双 judge 融合”是有希望但尚未稳定的信号，需要更大随机人审复验。")
    report = replace_once(report, "未来工作包括：", conclusion_add + "未来工作包括：", "conclusion future work")

    # Limitations: refresh stale 50-claim lines and add 7.10 caveat.
    old_lim1 = (
        "- claim 核验使用 LLM judge，存在判官偏差；我们新增了 BERT/RoBERTa 跨模型 judge，但两者与原 judge "
        "的一致性仅 κ≈0.10。50 条人审 pilot 显示 Qwen 与 strict 人审更一致、CE 与 lenient 人审更一致，"
        "κ≈0.10 部分是 strict vs partial 的目标错配；但 50 条、单人标注，P4 strict-no 仅 5 条，仍不是全量金标。")
    new_lim1 = (
        "- claim 核验使用 LLM judge，存在判官偏差；我们新增了 BERT/RoBERTa 跨模型 judge，但两者与原 judge "
        "的一致性仅 κ≈0.10。100 条人审（A 50 + B 50，500 判断）显示 Qwen 与 strict 人审更一致（κ=0.519）、"
        "CE 与 lenient 人审更一致（RoBERTa κ=0.399），κ≈0.10 部分是 strict vs partial 的目标错配；"
        "但 100 条、单人标注，B 是按 Qwen 分层抽取，P4 strict-no 仅 9 条，仍不是全量金标。")
    report = replace_once(report, old_lim1, new_lim1, "limitations bullet 1")
    old_lim2 = (
        "- 合成归因验证器只覆盖 8 个电商方面；品牌/促销等 out-of-taxonomy claim（14/169）上不可靠；"
        "没有 169 条全量人工金标，50 条 pilot 只用于校准 judge 的 strict/lenient 口径。")
    new_lim2 = (
        "- 合成归因验证器只覆盖 8 个电商方面；品牌/促销等 out-of-taxonomy claim（14/169）上不可靠；"
        "没有 169 条全量人工金标，100 条人审（A 50 + B 50）只用于校准 judge 的 strict/lenient 口径；"
        "7.10 的融合校准只在 100 条上做，简单 Qwen+3C 融合 A OOF 仅 QWK 0.468、B 为 0.728，提示 batch/标签分布敏感。")
    report = replace_once(report, old_lim2, new_lim2, "limitations bullet 2")
    REPORT.write_text(report, encoding="utf-8")

    # NUMBERS 4g.
    ntxt = NUMBERS.read_text(encoding="utf-8")
    block = "\n".join([
        "## 4g. Checklist + 自一致性 + 多视图校准（A 开发 / B 外部，2026-12-14）",
        "",
        "- 100 条人审（A 50 + B 50，500 行）；checklist 4 项二元检查，Qwen3-8B N=5、T=0.7；"
        "stacking 在 A 用 claim-level 5-fold GroupKFold OOF，B 只测一次。",
        f"- 预注册主模型 `stack_qwen3c_check`：B QWK {f4(p['B']['qwk'])}、partial {pct(p['B']['partial_recall'])}、"
        f"strict κ {f4(p['B']['strict']['kappa'])}、lenient κ {f4(p['B']['lenient']['kappa'])}、"
        f"ECE {p['B']['calibration']['ece']:.3f}。",
        f"- 对照 B：Qwen QWK {f4(qw['B']['qwk'])} / strict {f4(qw['B']['strict']['kappa'])} / lenient {f4(qw['B']['lenient']['kappa'])}；"
        f"3C QWK {f4(tc['B']['qwk'])} / strict {f4(tc['B']['strict']['kappa'])} / lenient {f4(tc['B']['lenient']['kappa'])}；"
        f"Checklist 单独 QWK {f4(cl['B']['qwk'])} / partial {pct(cl['B']['partial_recall'])} / ECE {cl['B']['calibration']['ece']:.3f}。",
        f"- 简单 Qwen+3C 融合（非主模型）B：QWK {f4(sq['B']['qwk'])}、partial {pct(sq['B']['partial_recall'])}、"
        f"strict {f4(sq['B']['strict']['kappa'])}、lenient {f4(sq['B']['lenient']['kappa'])}、acc {sq['B']['accuracy']:.3f}；"
        f"但 A OOF QWK {f4(sq['A']['qwk'])}、strict {f4(sq['A']['strict']['kappa'])}、lenient {f4(sq['A']['lenient']['kappa'])}；ECE {sq['B']['calibration']['ece']:.3f}。",
        f"- 配对 bootstrap（B，400 次）：主模型 vs Qwen ΔQWK {ci('stack_qwen3c_check__vs__qwen_binary', 'qwk')}、"
        f"Δstrict {ci('stack_qwen3c_check__vs__qwen_binary', 'strict')}；"
        f"Qwen+3C vs Qwen ΔQWK {ci('stack_qwen3c__vs__qwen_binary', 'qwk')}、"
        f"Δacc {ci('stack_qwen3c__vs__qwen_binary', 'accuracy')}；"
        f"Qwen+3C vs 3C ΔQWK {ci('stack_qwen3c__vs__three_c_roberta', 'qwk')}、"
        f"Δstrict {ci('stack_qwen3c__vs__three_c_roberta', 'strict')}。",
        f"- 自一致性：A 单次 {sc['A']['single_sample_exact_accuracy']:.3f} → 5 次多数 "
        f"{sc['A']['majority_exact_accuracy']:.3f}；B {sc['B']['single_sample_exact_accuracy']:.3f} → "
        f"{sc['B']['majority_exact_accuracy']:.3f}。",
        f"- 选择性审计（主模型 B）：50% 覆盖 exact {rc50['exact_accuracy']:.3f} / strict agreement "
        f"{rc50['strict_agreement']:.3f}；80% 覆盖 exact {rc80['exact_accuracy']:.3f}（全量 {rc100['exact_accuracy']:.3f}）/ "
        f"strict {rc80['strict_agreement']:.3f}（全量 {rc100['strict_agreement']:.3f}）。",
        "- 来源：`results/gpu_upgrade/checklist_stack/checklist_stack_eval.json`；脚本 `scripts/97–101`。",
        "- **禁止表述**：不要说预注册 checklist 融合显著超过 Qwen strict（它显著更差）；"
        "不要把简单 Qwen+3C 融合的 B QWK 0.728 说成稳定 SOTA（A OOF 0.468、ECE 0.143、B 只有 50 个分层 claim）；"
        "不要说 checklist 单独解决了 partial（B partial recall 14.8%）。",
        "",
    ])
    if "## 4g." in ntxt:
        start = ntxt.index("## 4g.")
        end = ntxt.index("## 5.", start)
        ntxt = ntxt[:start] + block + "\n" + ntxt[end:]
    else:
        idx = ntxt.index("## 5.")
        ntxt = ntxt[:idx] + block + "\n" + ntxt[idx:]
    NUMBERS.write_text(ntxt, encoding="utf-8")
    print("inserted section 7.10, updated abstract/conclusion/limitations, NUMBERS 4g")


if __name__ == "__main__":
    main()

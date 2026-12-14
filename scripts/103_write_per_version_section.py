"""Integrate the per-version diagnostic (B external) into report/docs/README/Q&A."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PV = ROOT / "results/gpu_upgrade/checklist_stack/checklist_stack_per_version.json"
PV_DOC = ROOT / "research/gpu_upgrade/docs/CHECKLIST_STACK_PER_VERSION.md"
STACK_DOC = ROOT / "research/gpu_upgrade/docs/CHECKLIST_STACK.md"
REPORT = ROOT / "docs/REPORT_DRAFT.md"
NUMBERS = ROOT / "docs/NUMBERS.md"
QA = ROOT / "docs/QA_CHEATSHEET.md"
README = ROOT / "README.md"
SCRIPT = ROOT / "docs/PRESENTER_SCRIPT.md"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return text.replace(old, new, 1)


def main() -> None:
    d = json.loads(PV.read_text(encoding="utf-8"))
    bv = d["B"]["by_version"]
    agg = d["B"]["aggregates"]
    versions = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
    cols = [("qwen_binary", "Qwen bin."), ("three_c_roberta", "3C RoBERTa"),
            ("stack_qwen3c", "Qwen+3C"), ("stack_qwen3c_check", "Q+3C+Chk（主）")]

    table = [
        "| 版本 | 人审 no/partial/yes | Qwen bin. | 3C RoBERTa | Qwen+3C | Q+3C+Chk（主） |",
        "|---|---|---|---|---|---|",
    ]
    for v in versions:
        e = bv[v]
        hd = e["human_label_dist"]
        hstr = f"{hd.get('0', 0)}/{hd.get('1', 0)}/{hd.get('2', 0)}"
        row = [f"{e['models'][name]['accuracy']:.3f}" for name, _ in cols]
        table.append(f"| {v} | {hstr} | " + " | ".join(row) + " |")

    p1 = agg["P1_remove"]["delta_stack_qwen3c_vs_qwen"]["accuracy"]
    np1 = agg["non_P1"]["delta_stack_qwen3c_vs_qwen"]["accuracy"]
    hard = agg["hard_P2_P4"]["delta_stack_qwen3c_vs_qwen"]["accuracy"]
    np1_s = agg["non_P1"]["delta_stack_qwen3c_vs_qwen"]["strict_agreement"]
    p4 = bv["P4_weaken"]
    p3 = bv["P3_paraphrase"]

    block = "\n".join([
        "**表 15 Checklist / 融合校准按扰动版本拆解（B 外部，n=50/版本）**",
        "",
        *table,
        "",
        "注：表中为 3-class exact accuracy；Qwen 二分类没有 partial，因此 exact acc 低估 Qwen；"
        "完整 strict/lenient agreement、fix/break 与配对 bootstrap CI 见 `CHECKLIST_STACK_PER_VERSION.md`。",
        "",
        "**Per-version 诊断：融合收益不是只来自 P1。** 简单 Qwen+3C 在 P1_remove（无引用/少引用，"
        f"较容易）上的 exact acc 从 {agg['P1_remove']['models']['qwen_binary']['accuracy']:.3f} 到 "
        f"{agg['P1_remove']['models']['stack_qwen3c']['accuracy']:.3f}"
        f"（{p1['delta']:+.3f}，95% CI [{p1['ci95'][0]:+.3f}, {p1['ci95'][1]:+.3f}]，不显著），"
        f"而在非 P1 上从 {agg['non_P1']['models']['qwen_binary']['accuracy']:.3f} 到 "
        f"{agg['non_P1']['models']['stack_qwen3c']['accuracy']:.3f}"
        f"（{np1['delta']:+.3f}，CI [{np1['ci95'][0]:+.3f}, {np1['ci95'][1]:+.3f}]，不含 0）；"
        f"P2+P4 硬扰动为 {agg['hard_P2_P4']['models']['qwen_binary']['accuracy']:.3f}→"
        f"{agg['hard_P2_P4']['models']['stack_qwen3c']['accuracy']:.3f}"
        f"（{hard['delta']:+.3f}，CI [{hard['ci95'][0]:+.3f}, {hard['ci95'][1]:+.3f}]）。"
        "各版本的 fix/break（vs Qwen）净收益分别为 original +7、P1 +5、P2 +7、P3 +10、P4 +10。"
        f"但 strict agreement 相对 Qwen 没有显著提升（非 P1 Δ {np1_s['delta']:+.3f}，"
        f"CI [{np1_s['ci95'][0]:+.3f}, {np1_s['ci95'][1]:+.3f}]）；提升主要来自 lenient/partial"
        f"（P4 lenient：Qwen {p4['models']['qwen_binary']['lenient_agreement']:.2f} vs 融合 "
        f"{p4['models']['stack_qwen3c']['lenient_agreement']:.2f}；P3："
        f"{p3['models']['qwen_binary']['lenient_agreement']:.2f} vs "
        f"{p3['models']['stack_qwen3c']['lenient_agreement']:.2f}）。"
        "预注册主模型在各版本的 fix/break 净收益只有 +1~+5，说明它的 mixed 结论不是某个版本单独造成的。",
    ])

    report = REPORT.read_text(encoding="utf-8")
    anchor = "**Checklist 单独并不好，自一致性增益也很小。**"
    if "**表 15 Checklist" in report:
        start = report.index("**表 15 Checklist")
        end = report.index(anchor, start)
        report = report[:start] + block + "\n\n" + report[end:]
    else:
        report = replace_once(report, anchor, block + "\n\n" + anchor, "insert per-version block")
    REPORT.write_text(report, encoding="utf-8")

    # NUMBERS 4g: add bullets and update source line.
    ntxt = NUMBERS.read_text(encoding="utf-8")
    old_bullet = "- 选择性审计（主模型 B）：50% 覆盖 exact 0.720 / strict agreement 0.864；80% 覆盖 exact 0.655（全量 0.636）/ strict 0.790（全量 0.744）。"
    new_bullets = old_bullet + "\n" + "\n".join([
        f"- Per-version（B，n=50/版本）：Qwen+3C 的 exact acc 在 P1_remove 为 "
        f"{agg['P1_remove']['models']['stack_qwen3c']['accuracy']:.3f} vs Qwen "
        f"{agg['P1_remove']['models']['qwen_binary']['accuracy']:.3f}（{p1['delta']:+.3f}，CI "
        f"[{p1['ci95'][0]:+.3f}, {p1['ci95'][1]:+.3f}]）；非 P1 {np1['delta']:+.3f} "
        f"[{np1['ci95'][0]:+.3f}, {np1['ci95'][1]:+.3f}]；P2+P4 {hard['delta']:+.3f} "
        f"[{hard['ci95'][0]:+.3f}, {hard['ci95'][1]:+.3f}]。收益不是只来自 P1。",
        f"- Per-version strict：Qwen+3C 相对 Qwen 的 strict agreement 在非 P1 为 "
        f"{np1_s['delta']:+.3f} [{np1_s['ci95'][0]:+.3f}, {np1_s['ci95'][1]:+.3f}]（不显著）；"
        f"提升主要来自 lenient/partial（P4 lenient {p4['models']['stack_qwen3c']['lenient_agreement']:.2f} vs Qwen "
        f"{p4['models']['qwen_binary']['lenient_agreement']:.2f}）。主模型各版本净收益 +1~+5。",
    ])
    ntxt = replace_once(ntxt, old_bullet, new_bullets, "numbers 4g bullet")
    ntxt = replace_once(ntxt, "- 来源：`results/gpu_upgrade/checklist_stack/checklist_stack_eval.json`；脚本 `scripts/97–101`。",
                        "- 来源：`results/gpu_upgrade/checklist_stack/checklist_stack_eval.json`、`checklist_stack_per_version.json`；脚本 `scripts/97–102`。",
                        "numbers source")
    NUMBERS.write_text(ntxt, encoding="utf-8")

    # QA Q18 append per-version sentence.
    qa = QA.read_text(encoding="utf-8")
    old_q = "结论：checklist 校准只在 partial/选择性审计有部分收益，**没解决 strict**；Qwen+3C 融合是有希望但 batch 敏感的信号。"
    new_q = old_q + (
        f" B 的 per-version 拆解（表 15）显示融合收益不在 P1：P1 {p1['delta']:+.1%}（CI "
        f"[{p1['ci95'][0]:+.1%}, {p1['ci95'][1]:+.1%}]）、非 P1 {np1['delta']:+.1%}（"
        f"[{np1['ci95'][0]:+.1%}, {np1['ci95'][1]:+.1%}]）、P2+P4 {hard['delta']:+.1%}（"
        f"[{hard['ci95'][0]:+.1%}, {hard['ci95'][1]:+.1%}]）；但 strict 相对 Qwen 未显著提升"
        f"（非 P1 Δ {np1_s['delta']:+.1%}），提升主要在 lenient/partial；主模型各版本净收益仅 +1~+5。")
    qa = replace_once(qa, old_q, new_q, "QA Q18")
    QA.write_text(qa, encoding="utf-8")

    # README bullet.
    rd = README.read_text(encoding="utf-8")
    old_r = "主模型校准最好（ECE 0.039），详见 `research/gpu_upgrade/docs/CHECKLIST_STACK.md`。"
    new_r = ("主模型校准最好（ECE 0.039）；per-version 诊断显示融合收益不在 P1（非 P1 / P2+P4 exact +17pp），"
             "但 strict 仍未胜 Qwen；详见 `research/gpu_upgrade/docs/CHECKLIST_STACK.md` 与 "
             "`CHECKLIST_STACK_PER_VERSION.md`。")
    rd = replace_once(rd, old_r, new_r, "README bullet")
    README.write_text(rd, encoding="utf-8")

    # Presenter backup.
    ps = SCRIPT.read_text(encoding="utf-8")
    old_p = "Checklist 单独 B QWK 0.519、partial 14.8%；N=5 自一致性只提升 0.5–1.4pp。主模型校准最好（ECE 0.039）：80% 自动覆盖 exact 0.655（全量 0.636），20% 升级人审。一句话：**checklist 没解决 strict；Qwen+3C 融合是有希望但 batch 敏感的信号。**"
    new_p = ("Checklist 单独 B QWK 0.519、partial 14.8%；N=5 自一致性只提升 0.5–1.4pp。主模型校准最好（ECE 0.039）："
             "80% 自动覆盖 exact 0.655（全量 0.636），20% 升级人审。按扰动版本拆解，融合收益不是只来自 P1："
             f"P1 {p1['delta']:+.1%}（CI [{p1['ci95'][0]:+.1%}, {p1['ci95'][1]:+.1%}]），非 P1 {np1['delta']:+.1%}、"
             f"P2+P4 {hard['delta']:+.1%}（均不含 0），但 strict 相对 Qwen 未显著提升，提升主要在 lenient/partial。"
             "一句话：**checklist 没解决 strict；Qwen+3C 融合是有希望但 batch 敏感的信号。**")
    ps = replace_once(ps, old_p, new_p, "presenter backup")
    SCRIPT.write_text(ps, encoding="utf-8")

    # Append interpretation to per-version doc.
    pv = PV_DOC.read_text(encoding="utf-8")
    if "## 结论" not in pv:
        pv += "\n".join([
            "",
            "## 结论",
            "",
            f"- 收益不是只来自 P1（容易项）：P1_remove exact Δ {p1['delta']:+.3f} "
            f"[{p1['ci95'][0]:+.3f}, {p1['ci95'][1]:+.3f}]；非 P1 {np1['delta']:+.3f} "
            f"[{np1['ci95'][0]:+.3f}, {np1['ci95'][1]:+.3f}]；P2+P4 {hard['delta']:+.3f} "
            f"[{hard['ci95'][0]:+.3f}, {hard['ci95'][1]:+.3f}]。",
            f"- 但 strict agreement 相对 Qwen 未显著提升（非 P1 Δ {np1_s['delta']:+.3f} "
            f"[{np1_s['ci95'][0]:+.3f}, {np1_s['ci95'][1]:+.3f}]）；提升主要来自 lenient/partial"
            f"（P4 lenient {p4['models']['stack_qwen3c']['lenient_agreement']:.2f} vs Qwen "
            f"{p4['models']['qwen_binary']['lenient_agreement']:.2f}）。",
            "- 预注册主模型在各版本的 fix/break 净收益只有 +1~+5；其 mixed 结论不是某个版本单独造成的。",
            "- 因此：融合是“在硬扰动上也能提升部分/宽松口径”的信号，不是“strict 超过 Qwen”，也不是只靠 P1 的假象。",
            "",
        ])
        PV_DOC.write_text(pv, encoding="utf-8")

    # Add a cross-reference to CHECKLIST_STACK.md.
    sd = STACK_DOC.read_text(encoding="utf-8")
    if "CHECKLIST_STACK_PER_VERSION" not in sd:
        sd += "\n## Per-version 诊断\n\nB 外部按 original/P1–P4 拆解：融合收益不是只来自 P1（非 P1 / P2+P4 exact +17pp），但 strict 未显著超过 Qwen，提升主要在 lenient/partial；详见 `research/gpu_upgrade/docs/CHECKLIST_STACK_PER_VERSION.md`。\n"
        STACK_DOC.write_text(sd, encoding="utf-8")

    print("integrated per-version diagnostic into report/NUMBERS/QA/README/presenter/docs")


if __name__ == "__main__":
    main()

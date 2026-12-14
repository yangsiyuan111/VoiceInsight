"""Fill report 7.8 (audit B + merged 100) and NUMBERS 4e."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "results/gpu_upgrade/audit_b_results.json"
EXTERNAL = ROOT / "results/gpu_upgrade/partial_judge_external_b.json"
REPORT = ROOT / "docs/REPORT_DRAFT.md"
NUMBERS = ROOT / "docs/NUMBERS.md"
VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def main() -> None:
    d = json.loads(AUDIT.read_text(encoding="utf-8"))
    ext = json.loads(EXTERNAL.read_text(encoding="utf-8"))
    a, b, m = d["A"], d["B"], d["merged"]

    t11 = ["| Batch | Version | strict | lenient |", "|---|---|---|---|"]
    for label, x in [("A (50)", a), ("B (50)", b), ("merged (100)", m)]:
        for ver in VERSIONS:
            s = x["human_support"][ver]
            t11.append(f"| {label} | {ver} | {pct(s['strict']['rate'])} | {pct(s['lenient']['rate'])} |")

    t12 = ["| Batch | Qwen strict | Qwen lenient | BERT strict | BERT lenient | RoBERTa strict | RoBERTa lenient |",
           "|---|---|---|---|---|---|---|"]
    for label, x in [("A (50)", a), ("B (50)", b), ("merged (100)", m)]:
        vals = []
        for j in ("qwen", "bert", "roberta"):
            vals.append(f4(x["judge_vs_human"]["all"][j]["strict"]["kappa"]))
            vals.append(f4(x["judge_vs_human"]["all"][j]["lenient"]["kappa"]))
        t12.append(f"| {label} | " + " | ".join(vals) + " |")

    e = ext["metrics"]
    q = ext["binary_qwen"]
    text = [
        "第二批 B 从剩余 119 条未审计 claim 中选 50 条：**29 条 Qwen 判支持 + 21 条 Qwen 判不支持**"
        "（剩余 unsupported 只有 21 条，全部纳入），与第一批 A **零重叠**。B 的 250 个判断标签为 "
        "**yes 114 / partial 88 / no 48**；A 为 89 / 112 / 49。B 中 yes 比例更高，说明同一标注者在第二批"
        "更宽松；这是单人标注的 batch 漂移，分析时分开报告、不混成无偏总体估计。",
        "",
        "**表 11 人审支持率（A 50 / B 50 / 合并 100 条）**",
        "",
        *t11,
        "",
        "合并 100 条后，证据移除仍然比同义改写更容易让人审翻到不支持：strict 口径下 P1/P2 的 "
        "break|sup 为 **56.6% / 50.9%**（B 单独 46.4% / 35.7%），P3 为 **0%**；B 的 P3/P4 "
        "语义保持均为 50/50。P4 弱化对合并的 strict-no 修复为 **0/9**、lenient 为 **1/9**；"
        "Qwen 为 1/9，BERT/RoBERTa 为 4/9。**100 条人审进一步确认：weakening 修复不能说是 "
        "human-validated。**",
        "",
        "**表 12 judge-human 一致性（A / B / 合并）**",
        "",
        *t12,
        "",
        "B 上 Qwen strict κ 升到 **0.601**，BERT/RoBERTa strict 只有 **0.097 / 0.090**；"
        "但 CE 的 lenient κ 更高（BERT 0.346、RoBERTa 0.437）。合并后同样：Qwen strict **0.519** vs "
        "CE **0.204 / 0.185**；RoBERTa lenient **0.399** vs Qwen **0.339**。这加强了 7.5 的"
        "“Qwen 偏严、CE 偏松”目标错配解释：不是谁更对，而是两个口径在测不同的边界。",
        "",
        "把 7.7 的 3C RoBERTa 在 A 上训练、在 B 上做 **external test**（claim 零重叠）："
        f"QWK **{f4(e['qwk'])}**，partial recall **{pct(e['partial_recall'])}**，"
        f"strict κ **{f4(e['strict']['kappa'])}**，lenient κ **{f4(e['lenient']['kappa'])}**；"
        f"B 上 Qwen binary 的 QWK 为 {f4(q['qwk'])}、strict κ {f4(q['strict']['kappa'])}、"
        f"lenient κ {f4(q['lenient']['kappa'])}。3C 在 B 上没有复制 A-OOF 的 QWK 优势"
        "（0.501 vs 0.450），但 partial/lenient 仍然强；因此 3C 应定位为"
        "**partial/lenient 校准层**，不能替代 Qwen strict，也不能声称全面超过。",
    ]
    section = "\n".join(text)
    report = REPORT.read_text(encoding="utf-8")
    if "{{AUDIT_B_SECTION}}" not in report:
        print("WARNING: AUDIT_B_SECTION placeholder not found")
    report = report.replace("{{AUDIT_B_SECTION}}", section)
    REPORT.write_text(report, encoding="utf-8")

    ntxt = NUMBERS.read_text(encoding="utf-8")
    sec = [
        "## 4e. 第二批人审 B 与合并 100 条（2026-12-14）",
        "",
        "- A=50 claims / B=50 claims / merged=100 claims；500 judgments；B labels yes 114 / partial 88 / no 48。",
        "- Merged human support strict/lenient：original 53.0/91.0；P1 23.0/62.0；P2 27.0/67.0；"
        "P3 53.0/91.0；P4 47.0/92.0。",
        "- Merged judge-human κ：Qwen strict 0.519 / lenient 0.339；BERT 0.204 / 0.318；"
        "RoBERTa 0.185 / 0.399。",
        "- Merged P4 strict-no 0/9、lenient 1/9；Qwen 1/9；BERT/RoBERTa 4/9。",
        f"- External 3C A→B：QWK {f4(e['qwk'])}、partial {pct(e['partial_recall'])}、"
        f"strict {f4(e['strict']['kappa'])}、lenient {f4(e['lenient']['kappa'])}；"
        f"B 上 Qwen QWK {f4(q['qwk'])}、strict {f4(q['strict']['kappa'])}、lenient {f4(q['lenient']['kappa'])}。",
        "- 来源：`results/gpu_upgrade/audit_b_results.json`、`partial_judge_external_b.json`。",
        "- **禁止表述**：不要说“3C 在 B 上超过 Qwen”（B 上 Qwen QWK 0.607 > 3C 0.534）；"
        "不要说“100 条人审是随机样本”（B 是按 Qwen 分层，29/21）。",
        "",
    ]
    block = "\n".join(sec)
    if "## 4e." in ntxt:
        start = ntxt.index("## 4e.")
        end = ntxt.index("## 5.", start)
        ntxt = ntxt[:start] + block + "\n" + ntxt[end:]
    else:
        end = ntxt.index("## 5.")
        ntxt = ntxt[:end] + block + "\n" + ntxt[end:]
    NUMBERS.write_text(ntxt, encoding="utf-8")
    print("\n".join(text))
    print("wrote", REPORT, NUMBERS)


if __name__ == "__main__":
    main()

"""Fill report 7.9 (C hard-negative verifier) and NUMBERS 4f."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/gpu_upgrade/c_hardneg_eval.json"
AUDIT = ROOT / "results/gpu_upgrade/audit_b_results.json"
EXT = ROOT / "results/gpu_upgrade/partial_judge_external_b.json"
REPORT = ROOT / "docs/REPORT_DRAFT.md"
NUMBERS = ROOT / "docs/NUMBERS.md"


LABELS = {
    "c_strict_bert": "C strict BERT",
    "c_strict_roberta": "C strict RoBERTa",
    "c_lenient_bert": "C lenient BERT",
    "c_lenient_roberta": "C lenient RoBERTa",
}


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def main() -> None:
    d = json.loads(EVAL.read_text(encoding="utf-8"))
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    ext = json.loads(EXT.read_text(encoding="utf-8"))
    models = d["models"]

    table = ["| Judge | strict κ | strict acc | lenient κ | lenient acc | P1 break | P3 break |",
             "|---|---|---|---|---|---|---|"]
    for j in ("qwen", "bert", "roberta"):
        x = audit["B"]["judge_vs_human"]["all"][j]
        table.append(f"| {j} binary | {f4(x['strict']['kappa'])} | {f3(x['strict']['accuracy'])} | "
                     f"{f4(x['lenient']['kappa'])} | {f3(x['lenient']['accuracy'])} | — | — |")
    x = ext["metrics"]
    table.append(f"| 3C RoBERTa A→B | {f4(x['strict']['kappa'])} | {f3(x['strict']['accuracy'])} | "
                 f"{f4(x['lenient']['kappa'])} | {f3(x['lenient']['accuracy'])} | — | — |")
    for name, x in models.items():
        p1 = x["flips"]["P1_remove"]["break_given_supported"]
        p3 = x["flips"]["P3_paraphrase"]["break_given_supported"]
        table.append(f"| {LABELS.get(name, name)} | {f4(x['strict']['kappa'])} | {f3(x['strict']['accuracy'])} | "
                     f"{f4(x['lenient']['kappa'])} | {f3(x['lenient']['accuracy'])} | "
                     f"{'—' if p1 is None else f'{100*p1:.1f}%'} | "
                     f"{'—' if p3 is None else f'{100*p3:.1f}%'} |")

    best_len = max(models.items(), key=lambda kv: kv[1]["lenient"]["kappa"])
    best_strict = max(models.items(), key=lambda kv: kv[1]["strict"]["kappa"])
    text = [
        "C 用 **A 的 50 条人审真实 pairs** 作为硬负样本，与合成 train 12,799 条合并训练二分类 CE："
        "strict 变体（yes=1 / no=0，跳过 partial）245 条真实 pairs；lenient 变体（yes+partial=1 / no=0）"
        "460 条真实 pairs；human no 权重 2.5。**B 的 50 条完全未参与训练**，作为外部测试。",
        "",
        "**表 13 C 真实硬负样本 verifier（B 外部测试）**",
        "",
        *table,
        "",
        f"C 的 strict κ 只有 **{f4(models[best_strict[0]]['strict']['kappa'])}**（最好 "
        f"{LABELS.get(best_strict[0], best_strict[0])}），远低于 Qwen 的 0.601 和 3C 的 0.304；虽然略高于纯合成 base CE 的 "
        "0.097/0.090，但没有解决 strict。lenient 口径下最好的是 "
        f"**{LABELS.get(best_len[0], best_len[0])}**（κ {f4(best_len[1]['lenient']['kappa'])}，acc "
        f"{f3(best_len[1]['lenient']['accuracy'])}），高于 base CE 的 0.437 和 Qwen 的 0.393，"
        "但仍低于 3C 的 0.671。P1 break 约 33%–41%、P3 break 0%–5%，与 base CE 接近，"
        "没有看到“真实硬负样本”带来明显的证据敏感性提升。",
        "",
        "**结论**：C 是一个 **mixed / negative result**。真实硬负样本 + A 人审标签能把 lenient κ "
        "从 0.437 抬到 0.508，但没有解决 strict；它没有超过 3C，也没有超过 Qwen strict。"
        "这说明“把真实 claim 的 no 样本当硬负样本”不是免费的提升：A 只有 50 条、存在 batch 漂移，"
        "模型学到的是 lenient 偏置。我们保留这个负面结果，不把它包装成 SOTA。",
    ]
    section = "\n".join(text)
    report = REPORT.read_text(encoding="utf-8")
    if "{{C_SECTION}}" not in report:
        print("WARNING: C_SECTION placeholder not found")
    report = report.replace("{{C_SECTION}}", section)
    REPORT.write_text(report, encoding="utf-8")

    ntxt = NUMBERS.read_text(encoding="utf-8")
    sec = [
        "## 4f. C 真实硬负样本 verifier（B 外部测试，2026-12-14）",
        "",
        "- 训练：合成 train 12,799 + A 50 条人审真实 pairs（strict 245 / lenient 460；human no 权重 2.5）。",
        "- 测试：B 50 条（250 行，零重叠）。",
        f"- C strict 最好：{LABELS.get(best_strict[0], best_strict[0])}，strict κ {f4(best_strict[1]['strict']['kappa'])}、"
        f"acc {f3(best_strict[1]['strict']['accuracy'])}。",
        f"- C lenient 最好：{LABELS.get(best_len[0], best_len[0])}，lenient κ {f4(best_len[1]['lenient']['kappa'])}、"
        f"acc {f3(best_len[1]['lenient']['accuracy'])}。",
        "- 对照（B）：Qwen strict 0.601 / lenient 0.393；3C strict 0.304 / lenient 0.671；"
        "base CE lenient 0.346/0.437。",
        "- **禁止表述**：不要说 C 超过 3C 或 Qwen strict；C 没有解决 strict，只是 lenient 略好于 base CE。",
        "",
    ]
    block = "\n".join(sec)
    if "## 4f." in ntxt:
        start = ntxt.index("## 4f.")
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

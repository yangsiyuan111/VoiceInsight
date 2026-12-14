"""Fill the 3-class partial-aware judge section and NUMBERS 4d."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/gpu_upgrade/partial_judge.json"
REPORT = ROOT / "docs/REPORT_DRAFT.md"
NUMBERS = ROOT / "docs/NUMBERS.md"

LABELS = {
    "binary_qwen": "Qwen bin.",
    "binary_bert": "BERT bin.",
    "binary_roberta": "RoBERTa bin.",
    "full_bert": "3C BERT",
    "full_roberta": "3C RoBERTa",
    "full_ensemble": "3C full ens.",
    "logreg_bert": "3C BERT LR",
    "logreg_roberta": "3C RoBERTa LR",
    "logreg_ensemble": "3C LR ens.",
    "all_ensemble": "3C all ens.",
}
ORDER = list(LABELS)


def f4(x):
    return "—" if x is None else f"{x:.4f}"


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def main() -> None:
    data = json.loads(EVAL.read_text(encoding="utf-8"))
    results = data["results"]
    best = data["best"]
    b = results[best]
    binaries = [k for k in results if k.startswith("binary_")]
    best_bin = max(binaries, key=lambda k: results[k]["qwk"] if results[k]["qwk"] is not None else -1)
    bb = results[best_bin]
    qwen = results["binary_qwen"]

    table = ["| Judge | 3-class acc | QWK | partial R | strict κ | lenient κ |",
             "|---|---|---|---|---|---|"]
    for k in ORDER:
        if k not in results:
            continue
        r = results[k]
        table.append(f"| {LABELS[k]} | {r['accuracy']:.3f} | {f4(r['qwk'])} | "
                     f"{pct(r['partial_recall'])} | {f4(r['strict']['kappa'])} | "
                     f"{f4(r['lenient']['kappa'])} |")

    qwk_gain = (b["qwk"] or 0) - (bb["qwk"] or 0)
    if qwk_gain >= 0.05 and (b["partial_recall"] or 0) >= 0.30:
        outcome = (
            f"最佳 3-class 模型 **{LABELS.get(best, best)}** 把 QWK 从二分类最好的 "
            f"{f4(bb['qwk'])} 提到 **{f4(b['qwk'])}**，partial recall 为 "
            f"**{pct(b['partial_recall'])}**；说明 partial 信息不是完全不可恢复，"
            "三分类头比二元 hard label 更适合保留中间态。"
        )
    else:
        outcome = (
            f"最佳 3-class 模型 **{LABELS.get(best, best)}** 的 QWK 为 **{f4(b['qwk'])}**"
            f"（二分类最好 {LABELS.get(best_bin, best_bin)} 为 {f4(bb['qwk'])}），"
            f"partial recall 为 **{pct(b['partial_recall'])}**。"
            "三分类没有显著超过二分类，说明在 50 条人审上 partial 仍然很难；"
            "这本身是一个负面结果，不应包装成“解决了 partial”。"
        )

    boot = b.get("bootstrap", {})
    text = [
        "50 条 claim × 5 个版本 = 250 行；按 `claim_id` 做 5-fold GroupKFold，"
        "同一 claim 的 5 个版本不跨折。我们把二分类 BERT/RoBERTa 的编码器接上 3-class 头，"
        "并对比“全量微调”和“冻结编码器 + 3-class logistic 头”两种做法；"
        "所有指标都是 out-of-fold（OOF）。`partial R` 是人审判 partial 的行中被判 partial 的比例；"
        "`QWK` 是二次加权 Cohen's κ。",
        "",
        "**表 10 部分感知 judge（50 条 claim，claim-level 5-fold OOF）**",
        "",
        *table,
        "",
        "注：bin. = binary；LR = frozen encoder + logistic head；ens. = ensemble。",
        "",
        outcome,
        f"在 strict 口径下，最佳 3-class 的 κ 为 {f4(b['strict']['kappa'])}"
        f"（Qwen 为 {f4(qwen['strict']['kappa'])}）；"
        f"lenient 口径下为 {f4(b['lenient']['kappa'])}"
        f"（Qwen 为 {f4(qwen['lenient']['kappa'])}）。"
        "Bootstrap（按 claim 重采样 1000 次）："
        f"QWK {boot.get('qwk_ci', [0, 0])[0]:.3f}–{boot.get('qwk_ci', [0, 0])[1]:.3f}，"
        f"partial recall {boot.get('partial_recall_ci', [0, 0])[0]:.3f}–"
        f"{boot.get('partial_recall_ci', [0, 0])[1]:.3f}。",
        "**局限**：50 条 claim、单人标注，OOF 仍是在同一批 claim 上；"
        "这是 calibration pilot，不是外部测试集。三分类模型应作为**人审校准层**，"
        "不能替代双 judge，也不能声称已经解决 partial。",
    ]
    section = "\n".join(text)
    report = REPORT.read_text(encoding="utf-8")
    if "{{PARTIAL_SECTION}}" not in report:
        print("WARNING: PARTIAL_SECTION placeholder not found")
    report = report.replace("{{PARTIAL_SECTION}}", section)
    REPORT.write_text(report, encoding="utf-8")

    # NUMBERS 4d.
    ntxt = NUMBERS.read_text(encoding="utf-8")
    sec = [
        "## 4d. 部分感知 judge（3-class，50 条人审，2026-12-14）",
        "",
        f"- 250 行、50 claims、5-fold GroupKFold OOF；最佳模型：{LABELS.get(best, best)}。",
        f"- 最佳 3-class：QWK={f4(b['qwk'])}，partial recall={pct(b['partial_recall'])}，"
        f"strict κ={f4(b['strict']['kappa'])}，lenient κ={f4(b['lenient']['kappa'])}。",
        f"- 二分类最好：{LABELS.get(best_bin, best_bin)}，QWK={f4(bb['qwk'])}。",
        f"- Bootstrap：QWK 95% CI {boot.get('qwk_ci')}；partial recall CI {boot.get('partial_recall_ci')}。",
        "- 来源：`results/gpu_upgrade/partial_judge.json`；"
        "脚本 `scripts/88_train_partial_judge.py`。",
        "- **禁止表述**：不要说“三分类解决了 partial”；50 条 pilot、单人标注，"
        "只能说“在这个小样本上 QWK/partial recall 有/没有改善”。",
        "",
    ]
    block = "\n".join(sec)
    if "## 4d." in ntxt:
        start = ntxt.index("## 4d.")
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

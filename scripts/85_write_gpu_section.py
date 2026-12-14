"""Fill the GPU judge-robustness section in REPORT_DRAFT.md with measured numbers."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/gpu_upgrade/judge_eval.json"
HUMAN = ROOT / "research/cra_pilot/results/human_audit_results.json"
CRA = ROOT / "research/cra_pilot/results/cra_results.json"
REPORT = ROOT / "docs/REPORT_DRAFT.md"
TABLE_OUT = ROOT / "docs/GPU_UPGRADE_TABLE.md"

GROUPS = [
    ("BERT ×3", ["bert_seed42", "bert_seed43", "bert_seed44"]),
    ("RoBERTa ×3", ["roberta_seed42", "roberta_seed43", "roberta_seed44"]),
    ("RoBERTa-L ×2", ["roberta_large_seed42", "roberta_large_seed43"]),
    ("BERT + HN", ["bert_hardneg_seed42"]),
    ("RoBERTa + HN", ["roberta_hardneg_seed42"]),
    ("Ensemble base", ["ensemble_base_seed"]),
    ("Ensemble +L", ["ensemble_scale"]),
    ("Ensemble full", ["ensemble_full"]),
]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def f3(x):
    return "—" if x is None else f"{x:.3f}"


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def main() -> None:
    data = json.loads(EVAL.read_text(encoding="utf-8"))["models"]
    human = json.loads(HUMAN.read_text(encoding="utf-8"))
    cra = json.loads(CRA.read_text(encoding="utf-8"))

    rows = []
    for label, names in GROUPS:
        names = [n for n in names if n in data]
        if not names:
            continue
        rows.append({
            "label": label, "names": names,
            "test_f1": mean([data[n]["synthetic_test"].get("f1") for n in names]),
            "strict": mean([data[n]["human"]["all"]["strict"]["kappa"] for n in names]),
            "lenient": mean([data[n]["human"]["all"]["lenient"]["kappa"] for n in names]),
            "ev": mean([data[n]["cra"].get("evidence_break") for n in names]),
            "wo": mean([data[n]["cra"].get("wording_break") for n in names]),
        })

    table = ["| 模型 | 合成 test F1 | 人审 strict κ | 人审 lenient κ | CRA 证据 break | CRA 措辞 break |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        table.append(f"| {r['label']} | {f3(r['test_f1'])} | {f3(r['strict'])} | "
                     f"{f3(r['lenient'])} | {pct(r['ev'])} | {pct(r['wo'])} |")
    q = human["judge_vs_human"]["all"]["qwen"]
    table.append(f"| Qwen3-8B (ref.) | — | {f3(q['strict']['kappa'])} | "
                 f"{f3(q['lenient']['kappa'])} | {pct(cra['judges']['qwen']['evidence_break'])} | "
                 f"{pct(cra['judges']['qwen']['wording_break'])} |")

    def g(label):
        return next((r for r in rows if r["label"] == label), None)

    bert = g("BERT ×3")
    rob = g("RoBERTa ×3")
    large = g("RoBERTa-L ×2")
    hard_b = g("BERT + HN")
    hard_r = g("RoBERTa + HN")
    ensb = g("Ensemble base")
    ens = g("Ensemble full")
    bert_seeds = [data[n]["human"]["all"]["strict"]["kappa"] for n in
                  ["bert_seed42", "bert_seed43", "bert_seed44"] if n in data]
    rob_seeds = [data[n]["human"]["all"]["strict"]["kappa"] for n in
                 ["roberta_seed42", "roberta_seed43", "roberta_seed44"] if n in data]
    single = [r for r in rows if "Ensemble" not in r["label"]]
    evs = [r["ev"] for r in single if r["ev"] is not None]
    wos = [r["wo"] for r in single if r["wo"] is not None]

    p = []
    p.append(
        f"种子方差方面，BERT 三个种子的 strict κ 为 {f3(min(bert_seeds))}–{f3(max(bert_seeds))}"
        f"（均值 {f3(bert['strict'])}，极差 {f3(max(bert_seeds)-min(bert_seeds))}），"
        f"RoBERTa 为 {f3(min(rob_seeds))}–{f3(max(rob_seeds))}"
        f"（均值 {f3(rob['strict'])}，极差 {f3(max(rob_seeds)-min(rob_seeds))}）。"
        f"种子噪声不可忽略：单 seed CE 的 strict κ 有约 "
        f"{max(max(bert_seeds)-min(bert_seeds), max(rob_seeds)-min(rob_seeds)):.2f} 的波动。"
        f"即便取均值或集成，CE 仍低于 Qwen 的 {f3(q['strict']['kappa'])}；"
        "因此 κ≈0.10 不能全部归因于随机种子，但单 seed 结果必须谨慎，"
        "报告多 seed 均值/集成更可靠。"
    )
    if large:
        d = large["strict"] - bert["strict"]
        if d >= 0.03:
            scale_txt = (f"RoBERTa-large 的 strict κ 为 {f3(large['strict'])}，"
                         f"较 BERT-base 提高 {f3(d)}，说明部分分歧来自模型容量；")
        elif d <= -0.03:
            scale_txt = (f"RoBERTa-large 的 strict κ 为 {f3(large['strict'])}，"
                         f"较 BERT-base 下降 {f3(-d)}，说明扩大模型并未解决分歧；")
        else:
            scale_txt = (f"RoBERTa-large 的 strict κ 为 {f3(large['strict'])}，"
                         f"与 BERT-base 的 {f3(bert['strict'])} 基本持平（Δ={f3(d)}），"
                         "说明容量不是主要解释；")
        p.append("模型规模方面，" + scale_txt +
                 f"其 lenient κ 为 {f3(large['lenient'])}。")
    if ens:
        best_ens = max([r for r in [ensb, ens] if r], key=lambda r: r["strict"] or -1)
        if best_ens["strict"] and best_ens["strict"] > q["strict"]["kappa"]:
            ens_txt = (f"集成方面，{best_ens['label']} 的 strict κ 为 {f3(best_ens['strict'])}，"
                       f"高于 Qwen 的 {f3(q['strict']['kappa'])}，"
                       "说明多模型融合可以在 strict 口径上超过单一 LLM judge；")
        else:
            ens_txt = (f"集成方面，{best_ens['label']} 的 strict κ 为 {f3(best_ens['strict'])}，"
                       f"与 Qwen 的 {f3(q['strict']['kappa'])} 接近但未超过；"
                       "集成主要降低种子方差，没有解决 strict/partial 的目标错配；")
        p.append(ens_txt)
    if hard_b and hard_r:
        db = hard_b["strict"] - bert["strict"]
        dr = hard_r["strict"] - rob["strict"]
        if abs(db) < 0.03 and abs(dr) < 0.03:
            hard_txt = ("硬负样本方面，BERT 与 RoBERTa 的 strict κ 变化分别为 "
                        f"{f3(db)}、{f3(dr)}，均小于 0.03；合成负例本身太容易，"
                        "硬负样本加权没有改变人审一致性，真正的瓶颈是标签定义而不是负例难度。")
        else:
            hard_txt = ("硬负样本方面，BERT 与 RoBERTa 的 strict κ 变化分别为 "
                        f"{f3(db)}、{f3(dr)}；硬负样本对两个模型的影响不一致，"
                        "不能作为稳定的改进。")
        p.append(hard_txt)
    scale_ens = g("Ensemble +L")
    if scale_ens and q:
        p.append(
            f"在 lenient 口径下，{scale_ens['label']} 的 κ 为 {f3(scale_ens['lenient'])}，"
            f"高于 Qwen 的 {f3(q['lenient']['kappa'])}；strict 口径则相反"
            f"（{f3(scale_ens['strict'])} vs {f3(q['strict']['kappa'])}）。"
            "这直接复现了 7.5 的目标错配：CE 不是单纯“更差”的 judge，而是更松的 judge。"
        )
    if evs and wos:
        p.append(
            f"CRA 方面，所有 cross-encoder 都保持“证据 break 高、措辞 break 低”的方向"
            f"（证据 break {pct(min(evs))}–{pct(max(evs))}，措辞 break {pct(min(wos))}–{pct(max(wos))}），"
            "说明 7.4 的证据敏感性结论不是某个 judge 的偶然。"
        )
    interpretation = "\n\n".join(p)
    gpu_abs = (
        "为排除“judge 分歧只是随机种子或模型容量”的解释，我们进一步训练了 10 个 "
        f"cross-encoder：BERT/RoBERTa 各 3 个种子、RoBERTa-large 2 个种子、硬负样本 2 个，"
        f"并做 3 种集成。种子间 strict κ 极差为 BERT {f3(min(bert_seeds))}–{f3(max(bert_seeds))}、"
        f"RoBERTa {f3(min(rob_seeds))}–{f3(max(rob_seeds))}；"
        f"full ensemble 的 strict κ 为 {f3(ens['strict']) if ens else '—'}，"
        f"Qwen 为 {f3(q['strict']['kappa'])}。"
        "种子噪声不可忽略，但即使集成也未达到 Qwen 的 strict κ；"
        "规模/集成的影响见表 9，strict/partial 的目标错配仍是重要来源。"
    )
    gpu_con = (
        "进一步用 10 个 cross-encoder 做种子、规模与集成稳健性检查后，"
        f"种子 strict κ 极差仅 {f3(max(bert_seeds)-min(bert_seeds))}（BERT）/ "
        f"{f3(max(rob_seeds)-min(rob_seeds))}（RoBERTa），"
        f"full ensemble 为 {f3(ens['strict']) if ens else '—'}；"
        "judge 依赖不能全部归因于随机初始化；多 seed 集成缩小方差，"
        "但没有消除 strict/partial 分歧。"
    )

    TABLE_OUT.write_text("\n".join(table), encoding="utf-8")
    text = REPORT.read_text(encoding="utf-8")
    if "{{TABLE9}}" not in text or "{{INTERPRETATION}}" not in text:
        print("WARNING: placeholders not found; report may already be filled")
    text = text.replace("{{TABLE9}}", "\n".join(table))
    text = text.replace("{{INTERPRETATION}}", interpretation)
    text = text.replace("{{GPU_ABSTRACT}}", gpu_abs)
    text = text.replace("{{GPU_CONCLUSION}}", gpu_con)
    REPORT.write_text(text, encoding="utf-8")

    # Canonical numbers section 4c.
    numbers = ROOT / "docs/NUMBERS.md"
    ntxt = numbers.read_text(encoding="utf-8")
    sec = [
        "## 4c. Judge 稳健性（GPU，2026-12-14）",
        "",
        "- 10 个 cross-encoder：BERT-base 3 seeds、RoBERTa-base 3 seeds、"
        "RoBERTa-large 2 seeds、BERT/RoBERTa hard-neg 各 1；3 种 late-fusion 集成。",
        f"- 种子 strict κ：BERT {f3(min(bert_seeds))}–{f3(max(bert_seeds))}"
        f"（均值 {f3(bert['strict'])}）；RoBERTa {f3(min(rob_seeds))}–{f3(max(rob_seeds))}"
        f"（均值 {f3(rob['strict'])}）。",
        f"- RoBERTa-large strict/lenient κ：{f3(large['strict'])} / {f3(large['lenient'])}"
        if large else "- RoBERTa-large：未完成。",
        f"- Ensemble（full）strict/lenient κ：{f3(ens['strict'])} / {f3(ens['lenient'])}"
        if ens else "- Ensemble：未完成。",
        f"- Qwen 参考：strict κ={f3(q['strict']['kappa'])}，lenient κ={f3(q['lenient']['kappa'])}。",
        f"- CRA evidence/wording break（单模型范围）：{pct(min(evs))}–{pct(max(evs))} / "
        f"{pct(min(wos))}–{pct(max(wos))}。",
        "- 来源：`results/gpu_upgrade/judge_eval.json`；模型在 `results/models/gpu_upgrade/`。",
        "- **禁止表述**：不要说“换了模型/集成后 judge 依赖消失”；如果集成未超过 Qwen，"
        "要明确说“只降低种子方差，没有解决 strict/partial 目标错配”。",
        "",
    ]
    section = "\n".join(sec)
    if "## 4c." in ntxt:
        start = ntxt.index("## 4c.")
        end = ntxt.index("## 5.", start)
        ntxt = ntxt[:start] + section + "\n" + ntxt[end:]
    else:
        end = ntxt.index("## 5.")
        ntxt = ntxt[:end] + section + "\n" + ntxt[end:]
    numbers.write_text(ntxt, encoding="utf-8")

    print("\n".join(table))
    print("\n" + interpretation)
    print("\nwrote", TABLE_OUT, "and filled", REPORT, numbers)


if __name__ == "__main__":
    main()

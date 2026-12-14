"""Render the GPU judge-robustness table and key deltas for the report."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/gpu_upgrade/judge_eval.json"
HUMAN = ROOT / "research/cra_pilot/results/human_audit_results.json"
CRA = ROOT / "research/cra_pilot/results/cra_results.json"
OUT = ROOT / "docs/GPU_UPGRADE_TABLE.md"

GROUPS = [
    ("BERT-base（3 seeds）", ["bert_seed42", "bert_seed43", "bert_seed44"]),
    ("RoBERTa-base（3 seeds）", ["roberta_seed42", "roberta_seed43", "roberta_seed44"]),
    ("RoBERTa-large（2 seeds）", ["roberta_large_seed42", "roberta_large_seed43"]),
    ("BERT + hard neg.", ["bert_hardneg_seed42"]),
    ("RoBERTa + hard neg.", ["roberta_hardneg_seed42"]),
    ("Ensemble（base seeds）", ["ensemble_base_seed"]),
    ("Ensemble（+large）", ["ensemble_scale"]),
    ("Ensemble（full）", ["ensemble_full"]),
]


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, pct=False):
    if x is None:
        return "—"
    return f"{100*x:.1f}%" if pct else f"{x:.3f}"


def main() -> None:
    data = json.loads(EVAL.read_text(encoding="utf-8"))["models"]
    human = json.loads(HUMAN.read_text(encoding="utf-8"))
    cra = json.loads(CRA.read_text(encoding="utf-8"))

    rows = []
    for label, names in GROUPS:
        names = [n for n in names if n in data]
        if not names:
            continue
        row = {
            "label": label,
            "test_f1": mean([data[n]["synthetic_test"].get("f1") for n in names]),
            "strict": mean([data[n]["human"]["all"]["strict"]["kappa"] for n in names]),
            "lenient": mean([data[n]["human"]["all"]["lenient"]["kappa"] for n in names]),
            "ev": mean([data[n]["cra"].get("evidence_break") for n in names]),
            "wo": mean([data[n]["cra"].get("wording_break") for n in names]),
            "names": names,
        }
        rows.append(row)

    lines = ["| 模型 | 合成 test F1 | 人审 strict κ | 人审 lenient κ | CRA 证据 break | CRA 措辞 break |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['label']} | {fmt(r['test_f1'])} | {fmt(r['strict'])} | "
                     f"{fmt(r['lenient'])} | {fmt(r['ev'], True)} | {fmt(r['wo'], True)} |")
    q = human["judge_vs_human"]["all"]["qwen"]
    qev = cra["judges"]["qwen"]["evidence_break"]
    qwo = cra["judges"]["qwen"]["wording_break"]
    lines.append(f"| Qwen3-8B（参考） | — | {fmt(q['strict']['kappa'])} | "
                 f"{fmt(q['lenient']['kappa'])} | {fmt(qev, True)} | {fmt(qwo, True)} |")

    # Key deltas.
    def get(label):
        return next((r for r in rows if r["label"] == label), None)

    base = get("BERT-base（3 seeds）")
    rob = get("RoBERTa-base（3 seeds）")
    large = get("RoBERTa-large（2 seeds）")
    ens = get("Ensemble（full）")
    ensb = get("Ensemble（base seeds）")
    hard_b = get("BERT + hard neg.")
    hard_r = get("RoBERTa + hard neg.")
    bert_seeds = [data[n]["human"]["all"]["strict"]["kappa"] for n in
                  ["bert_seed42", "bert_seed43", "bert_seed44"] if n in data]
    rob_seeds = [data[n]["human"]["all"]["strict"]["kappa"] for n in
                 ["roberta_seed42", "roberta_seed43", "roberta_seed44"] if n in data]

    summary = {
        "bert_seed_strict": bert_seeds,
        "bert_seed_range": [min(bert_seeds), max(bert_seeds)] if bert_seeds else None,
        "roberta_seed_strict": rob_seeds,
        "roberta_seed_range": [min(rob_seeds), max(rob_seeds)] if rob_seeds else None,
        "base_strict": base["strict"] if base else None,
        "large_strict": large["strict"] if large else None,
        "ensemble_strict": ens["strict"] if ens else None,
        "ensemble_base_strict": ensb["strict"] if ensb else None,
        "qwen_strict": q["strict"]["kappa"],
        "qwen_lenient": q["lenient"]["kappa"],
        "hardneg_bert_delta": (hard_b["strict"] - base["strict"]) if hard_b and base else None,
        "hardneg_roberta_delta": (hard_r["strict"] - rob["strict"]) if hard_r and rob else None,
    }
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(summary, ensure_ascii=False, indent=2))
    lines.append("```")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

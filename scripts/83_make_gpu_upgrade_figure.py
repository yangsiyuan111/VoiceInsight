"""Make the two-panel judge-robustness figure from judge_eval.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/gpu_upgrade/judge_eval.json"
OUT = ROOT / "docs/figures/fig_gpu_judge_robustness.png"

# (label, member names) -- seed groups are averaged, singles/ensembles used directly.
GROUPS = [
    ("BERT-base\n(3 seeds)", ["bert_seed42", "bert_seed43", "bert_seed44"]),
    ("RoBERTa-base\n(3 seeds)", ["roberta_seed42", "roberta_seed43", "roberta_seed44"]),
    ("RoBERTa-large\n(2 seeds)", ["roberta_large_seed42", "roberta_large_seed43"]),
    ("BERT +\nhard neg.", ["bert_hardneg_seed42"]),
    ("RoBERTa +\nhard neg.", ["roberta_hardneg_seed42"]),
    ("Ensemble\n(base)", ["ensemble_base_seed"]),
    ("Ensemble\n(scale)", ["ensemble_scale"]),
    ("Ensemble\n(full)", ["ensemble_full"]),
]


def main() -> None:
    data = json.loads(EVAL.read_text(encoding="utf-8"))["models"]

    labels, strict, lenient, ev, wo = [], [], [], [], []
    for label, names in GROUPS:
        names = [n for n in names if n in data]
        if not names:
            continue
        s = np.mean([data[n]["human"]["all"]["strict"]["kappa"] for n in names])
        l = np.mean([data[n]["human"]["all"]["lenient"]["kappa"] for n in names])
        e = np.mean([data[n]["cra"].get("evidence_break") or 0 for n in names])
        w = np.mean([data[n]["cra"].get("wording_break") or 0 for n in names])
        labels.append(label)
        strict.append(float(s)); lenient.append(float(l))
        ev.append(float(e)); wo.append(float(w))

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=300)
    x = np.arange(len(labels))
    width = 0.36
    c_strict, c_lenient = "#0072B2", "#E69F00"
    axes[0].bar(x - width / 2, strict, width, label="Strict κ", color=c_strict)
    axes[0].bar(x + width / 2, lenient, width, label="Lenient κ", color=c_lenient)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=6.5, rotation=0)
    axes[0].set_ylabel("Cohen's κ vs human", fontsize=8)
    axes[0].set_ylim(0, 0.55)
    axes[0].axhline(0, color="black", linewidth=0.6)
    axes[0].grid(axis="y", alpha=0.25, linewidth=0.5)
    axes[0].legend(frameon=False, fontsize=7, loc="upper right")
    axes[0].set_title("(a) Human agreement", fontsize=9)
    for i, v in enumerate(strict):
        axes[0].text(i - width / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=5.8)
    for i, v in enumerate(lenient):
        axes[0].text(i + width / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=5.8)

    axes[1].bar(x - width / 2, ev, width, label="Evidence break", color=c_strict)
    axes[1].bar(x + width / 2, wo, width, label="Wording break", color=c_lenient)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=6.5, rotation=0)
    axes[1].set_ylabel("Break rate | originally supported", fontsize=8)
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(axis="y", alpha=0.25, linewidth=0.5)
    axes[1].legend(frameon=False, fontsize=7, loc="upper right")
    axes[1].set_title("(b) CRA sensitivity", fontsize=9)
    for i, v in enumerate(ev):
        axes[1].text(i - width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.8)
    for i, v in enumerate(wo):
        axes[1].text(i + width / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=5.8)

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT)
    for row in zip(labels, strict, lenient, ev, wo):
        print(row)


if __name__ == "__main__":
    main()

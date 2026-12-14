"""Make the two-panel checklist / multi-view calibration figure from checklist_stack_eval.json."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "results/gpu_upgrade/checklist_stack/checklist_stack_eval.json"
OUT = ROOT / "docs/figures/fig_checklist_stack.png"

MODELS = [
    ("Qwen bin.", lambda d: d["baselines"]["qwen_binary"]["B"]),
    ("3C RoBERTa", lambda d: d["baselines"]["three_c_roberta"]["B"]),
    ("Checklist", lambda d: d["baselines"]["checklist_rule"]["B"]),
    ("Qwen+3C", lambda d: d["stacks"]["stack_qwen3c"]["B"]),
    ("Primary\n(Qwen+3C+Chk)", lambda d: d["stacks"]["stack_qwen3c_check"]["B"]),
]


def main() -> None:
    d = json.loads(EVAL.read_text(encoding="utf-8"))
    labels = [m[0] for m in MODELS]
    qwk, strict, lenient = [], [], []
    for _, fn in MODELS:
        m = fn(d)
        qwk.append(float(m["qwk"]))
        strict.append(float(m["strict"]["kappa"]))
        lenient.append(float(m["lenient"]["kappa"]))

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), dpi=300)
    x = np.arange(len(labels))
    w = 0.26
    c1, c2, c3 = "#0072B2", "#009E73", "#E69F00"
    axes[0].bar(x - w, qwk, w, label="QWK", color=c1)
    axes[0].bar(x, strict, w, label="Strict $\\kappa$", color=c2)
    axes[0].bar(x + w, lenient, w, label="Lenient $\\kappa$", color=c3)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=6.4)
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("Score on audit B (n=250)", fontsize=8)
    axes[0].grid(axis="y", alpha=0.25, linewidth=0.5)
    axes[0].legend(frameon=False, fontsize=6.6, loc="upper left", ncol=1)
    axes[0].set_title("(a) External audit B: judge comparison", fontsize=9)
    for i, val in enumerate(qwk):
        axes[0].text(i - w, val + 0.015, f"{val:.2f}", ha="center", fontsize=5.6)

    rc_specs = [
        ("Primary", d["risk_coverage"]["B"], c1, "o", 1.8),
        ("Qwen+3C", d["risk_coverage"]["stack_qwen3c_B"], c2, "s", 1.8),
        ("3C RoBERTa", d["risk_coverage"]["baselines_B"]["three_c_roberta"], c3, "^", 1.5),
        ("Checklist", d["risk_coverage"]["baselines_B"]["checklist_rule"], "#CC79A7", "D", 1.4),
    ]
    for name, rows, color, marker, lw in rc_specs:
        cov = [100 * r["coverage"] for r in rows]
        acc = [r["exact_accuracy"] for r in rows]
        axes[1].plot(cov, acc, marker=marker, color=color, linewidth=lw,
                     markersize=4, label=name)
    axes[1].set_xlim(48, 102)
    axes[1].set_ylim(0.55, 0.80)
    axes[1].set_xticks([50, 60, 70, 80, 90, 100])
    axes[1].set_xlabel("Auto-accept coverage (%)", fontsize=8)
    axes[1].set_ylabel("Exact 3-class accuracy", fontsize=8)
    axes[1].grid(axis="y", alpha=0.25, linewidth=0.5)
    axes[1].legend(frameon=True, framealpha=0.9, edgecolor="none", fontsize=6.2,
                   loc="upper right")
    axes[1].set_title("(b) Selective audit: coverage vs accuracy", fontsize=9)
    axes[1].annotate("80% coverage\nprimary 0.655", xy=(80, 0.655), xytext=(72, 0.695),
                     fontsize=5.8, arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT)
    for row in zip(labels, qwk, strict, lenient):
        print(row)


if __name__ == "__main__":
    main()

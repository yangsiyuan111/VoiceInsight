"""Figure: verifier operating points on ASAP (coverage vs error recall)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS

FIG = Path("docs/figures/fig5_operating_points.png")
LABELS = {
    "single_pass": "全量通过",
    "evidence_only": "证据检查",
    "verify_only": "默认验证",
    "full": "验证+修复",
    "strict_500": "严格验证(500)",
}
# 2-series categorical palette (validated: blue/orange, light surface)
BLUE = "#257de0"
ORANGE = "#f47230"
GRAY = "#9c9c9c"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def main() -> None:
    data = json.loads((RESULTS / "operating_points.json").read_text(encoding="utf-8"))
    order = ["single_pass", "evidence_only", "verify_only", "full", "strict_500"]
    pts = [(c, data[c]) for c in order if c in data]

    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": 9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=220)

    # --- A: rejection rate vs error recall -------------------------------
    # Stagger labels to the right with leader lines: the four non-strict
    # operating points sit within 4% of each other and would collide.
    label_pos = {
        "single_pass": (2.1, -1.6),
        "evidence_only": (2.6, 1.4),
        "full": (4.7, 3.3),
        "verify_only": (4.7, 6.3),
        "strict_500": (13.2, 26.0),
    }
    for c, d in pts:
        x = (d["rejection_rate"] or 0) * 100
        y = (d["error_recall"] or 0) * 100
        is_best = c == "strict_500"
        ax1.scatter([x], [y], s=110, color=BLUE if is_best else GRAY,
                    edgecolor="white", linewidth=2, zorder=3)
        tx, ty = label_pos[c]
        ax1.annotate(f"{LABELS[c]} ({x:.1f}%, {y:.1f}%)", (x, y),
                     xytext=(tx, ty), textcoords="data",
                     ha="right" if is_best else "left", va="center",
                     fontsize=8.0,
                     color=INK if is_best else INK2,
                     fontweight="bold" if is_best else "normal",
                     arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8,
                                     shrinkA=2, shrinkB=4))
    ax1.set_xlim(-0.8, 16.5)
    ax1.set_ylim(-2.8, 29.5)
    ax1.set_yticks([0, 5, 10, 15, 20, 25])
    ax1.set_xlabel("拒绝率（%）", color=INK2)
    ax1.set_ylabel("错误召回率（%）", color=INK2)
    ax1.set_title("A. 操作点：拒绝率 vs 错误召回率", loc="left", fontsize=10.5,
                  color=INK, fontweight="bold", pad=8)
    ax1.grid(axis="y", color=GRID, linewidth=0.8)
    ax1.set_axisbelow(True)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax1.spines[s].set_color(AXIS)
    ax1.tick_params(colors=INK2, labelsize=8)

    # --- B: error recall by error type ----------------------------------
    configs = [c for c in ["verify_only", "full", "strict_500"] if c in data]
    x = range(len(configs))
    w = 0.36
    aspect = [data[c]["error_recall_aspect_absent"] * 100 for c in configs]
    polar = [data[c]["error_recall_polarity_wrong"] * 100 for c in configs]
    b1 = ax2.bar([i - w / 2 - 0.01 for i in x], aspect, width=w, color=BLUE,
                 label="方面缺失", zorder=3)
    b2 = ax2.bar([i + w / 2 + 0.01 for i in x], polar, width=w, color=ORANGE,
                 label="极性错误", zorder=3)
    for bars in (b1, b2):
        for b in bars:
            h = b.get_height()
            ax2.annotate(f"{h:.1f}%", (b.get_x() + b.get_width() / 2, h),
                         xytext=(0, 3), textcoords="offset points",
                         ha="center", va="bottom", fontsize=8, color=INK2)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([LABELS[c] for c in configs], fontsize=8.5, color=INK2)
    ax2.set_ylim(0, 33)
    ax2.set_ylabel("错误召回率（%）", color=INK2)
    ax2.set_title("B. 错误召回率分解（按错误类型）", loc="left", fontsize=10.5,
                  color=INK, fontweight="bold", pad=8)
    ax2.grid(axis="y", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax2.spines[s].set_color(AXIS)
    ax2.tick_params(colors=INK2, labelsize=8)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper left", labelcolor=INK2)
    ax2.yaxis.set_major_locator(MaxNLocator(integer=True))

    fig.text(0.5, 0.01,
             "ASAP 4,940 条评论、23,150 个候选三元组；严格验证为 500 条子集。"
             "错误召回率 = 被拒绝的错误三元组 / 全部错误三元组。",
             ha="center", fontsize=7.6, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, facecolor="white", bbox_inches="tight")
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()

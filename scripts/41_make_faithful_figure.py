"""Figure: judge-dependent claim repair (LLM holistic vs BERT atomic)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS

FIG = Path("docs/figures/fig7_faithful_repair.png")
BLUE = "#257de0"
GRAY = "#9c9c9c"
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def main() -> None:
    bert = json.loads((RESULTS / "faithful_repair_bert.json").read_text(encoding="utf-8"))
    cs = json.loads((RESULTS / "citation_set_repair.json").read_text(encoding="utf-8"))
    llm = bert["stats"]["llm"]
    ce = bert["stats"]["ce"]
    cprec = cs["stats"]["ce_citation_precision"]
    bcp = bert["stats"]["ce_citation_precision"]

    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False, "font.size": 9,
    })
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4), dpi=220)

    # --- A: LLM vs CE attribution rate, one point per intervention ----------
    pts = [
        ("original", "原始", (72.8, 78.7)),
        ("llm_recite", "LLM 重选引用", (72.8, 84.6)),
        ("ce_recite", "CE 重选引用", (43.8, 91.7)),
        ("rewrite", "仅改写", (71.6, 75.7)),
    ]
    ax1.plot([35, 80], [35, 80], ls="--", lw=1.0, color=AXIS, zorder=1)
    ax1.annotate("两 judge 一致线", (64, 64), rotation=39, fontsize=7.6,
                 color=INK2, ha="center", va="bottom")
    for key, label, (x, y) in pts:
        best = key == "ce_recite"
        ax1.scatter([x], [y], s=120, color=BLUE if best else GRAY,
                    edgecolor="white", linewidth=2, zorder=4)
        dx, dy, ha = 0.8, 0.8, "left"
        if key == "ce_recite":
            dx, dy, ha = 1.2, -1.4, "left"
        elif key == "llm_recite":
            dx, dy, ha = 0.8, 0.9, "left"
        ax1.annotate(f"{label}\n({x:.1f}%, {y:.1f}%)", (x, y),
                     xytext=(x + dx, y + dy), textcoords="data",
                     ha=ha, va="bottom", fontsize=7.8,
                     color=INK if best else INK2,
                     fontweight="bold" if best else "normal")
    ax1.annotate("LLM 认为变差\nCE 认为大幅变好", (43.8, 91.7),
                 xytext=(49, 88.2), fontsize=7.4, color=BLUE,
                 ha="left", va="top",
                 arrowprops=dict(arrowstyle="-", color=BLUE, lw=0.8,
                                 shrinkA=0, shrinkB=4))
    ax1.set_xlim(40, 79)
    ax1.set_ylim(73, 94)
    ax1.set_xlabel("LLM 整体归因支持率（%）", color=INK2)
    ax1.set_ylabel("BERT 原子归因支持率（%）", color=INK2)
    ax1.set_title("A. 同一干预，两个 judge 的结论相反", loc="left",
                  fontsize=10.5, color=INK, fontweight="bold", pad=8)
    ax1.grid(color=GRID, linewidth=0.8)
    ax1.set_axisbelow(True)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax1.spines[s].set_color(AXIS)
    ax1.tick_params(colors=INK2, labelsize=8)

    # --- B: citation precision under the BERT judge ------------------------
    order = [
        ("original", "原始", bcp["original"], False),
        ("llm_recite", "LLM 重选", bcp["llm_recite"], False),
        ("rewrite", "仅改写", bcp["rewrite"], False),
        ("ce_add", "引用增补", cprec["ce_add"], True),
        ("ce_recite", "CE 替换*", bcp["ce_recite"], True),
    ]
    ys = list(range(len(order)))
    for i, (_, label, val, accent) in enumerate(order):
        ax2.barh(i, val, height=0.62, color=BLUE if accent else GRAY, zorder=3)
        ax2.annotate(f"{val:.3f}", (val + 0.012, i), va="center", ha="left",
                     fontsize=8.2, color=INK2)
    ax2.set_yticks(ys)
    ax2.set_yticklabels([x[1] for x in order], fontsize=8.6, color=INK2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1.02)
    ax2.set_xlabel("BERT judge 的引用精确率", color=INK2)
    ax2.set_title("B. 引用精确率：增补优于替换", loc="left",
                  fontsize=10.5, color=INK, fontweight="bold", pad=8)
    ax2.grid(axis="x", color=GRID, linewidth=0.8)
    ax2.set_axisbelow(True)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax2.spines[s].set_color(AXIS)
    ax2.tick_params(colors=INK2, labelsize=8)

    fig.text(0.5, 0.01,
             "169 条真实有引用 claim；* CE 替换按构造选择 BERT 最高分候选，"
             "0.917 不是公平对比；引用增补（0.661）才是。"
             "反馈改写：46 条原始不支持 claim 中修复 8 条（17.4%，p=0.0078）。",
             ha="center", fontsize=7.4, color=INK2)
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, facecolor="white", bbox_inches="tight")
    print(f"wrote {FIG}")


if __name__ == "__main__":
    main()

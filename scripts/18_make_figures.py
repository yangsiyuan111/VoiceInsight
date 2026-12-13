"""Generate report/PPT figures from result files."""
from __future__ import annotations

import json
import os
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = ["Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = "docs/figures"
os.makedirs(OUT, exist_ok=True)


def load(name):
    p = f"results/{name}"
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def fig_doc():
    tf = load("exp_tfidf.json")
    z = load("exp_llm_zero_shot.json")
    f = load("exp_llm_few_shot.json")
    names, vals = [], []
    if tf:
        names.append("TF-IDF+LR\n(2k subset)"); vals.append(tf["test_llm_2000"]["macro_f1"])
    if z:
        names.append("Qwen3-8B\nzero-shot"); vals.append(z["macro_f1"])
    if f:
        names.append("Qwen3-8B\nfew-shot k=6"); vals.append(f["macro_f1"])
    b = load("exp_bert.json")
    if b:
        names.append("BERT-base\n(CPU)"); vals.append(b["test_llm_2000"]["macro_f1"])
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    bars = ax.bar(names, vals, color=["#4f8cff", "#f59e0b", "#ef4444", "#22c55e"][:len(vals)])
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width()/2, v + 0.005, f"{v:.4f}", ha="center", fontsize=9)
    ax.set_ylim(0.8, 1.0)
    ax.set_ylabel("Macro-F1")
    ax.set_title("文档级情感分类（2k 冻结子集）")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig1_doc_sentiment.png", dpi=160)
    plt.close(fig)


def fig_asap():
    d = load("eval_absa_asap_single_pass.json")
    if not d:
        return
    items = []
    for aspect, c in d["per_aspect"].items():
        p = c["tp"] / max(c["tp"] + c["fp"], 1)
        r = c["tp"] / max(c["tp"] + c["fn"], 1)
        f1 = 2 * p * r / max(p + r, 1e-12)
        items.append((aspect, f1))
    items.sort(key=lambda x: x[1])
    names = [a for a, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(7.2, 5.6))
    ax.barh(names, vals, color="#4f8cff")
    for i, v in enumerate(vals):
        ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7.5)
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("F1")
    ax.set_title("ASAP 单次抽取：各方面 F1")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig2_asap_per_aspect_f1.png", dpi=160)
    plt.close(fig)


def fig_report():
    fa = load("faithfulness_eval.json")
    if not fa:
        return
    rv = load("report_repair_eval.json")
    ru = load("report_repair_unverified_cited.json")
    labels, before, after = [], [], []
    for cond, name in [("unverified_cited", "未验证+引用"), ("verified_cited", "验证+引用")]:
        s = fa["summary"][cond]
        labels.append(name)
        before.append(s["attribution_support_rate"])
        repair = ru if cond == "unverified_cited" else rv
        after.append(repair["summary"]["after"]["__total__"]["attribution_rate"] if repair else np.nan)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    w = 0.35
    ax.bar(x - w/2, before, w, label="修复前", color="#f59e0b")
    ax.bar(x + w/2, after, w, label="修复后", color="#22c55e")
    for i, (b, a) in enumerate(zip(before, after)):
        ax.text(i - w/2, b + 0.01, f"{b:.1%}", ha="center", fontsize=9)
        ax.text(i + w/2, a + 0.01, f"{a:.1%}", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylim(0.5, 1.02); ax.set_ylabel("引用支持率")
    ax.set_title("claim 级核验+修复：引用支持率变化")
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig3_report_attribution.png", dpi=160)
    plt.close(fig)


def fig_confusion():
    import pandas as pd
    gold = {}
    for line in open("data/gold/asap_gold.csv", encoding="utf-8").read().splitlines()[1:]:
        rid, asp, pol = line.split(",")[:3]
        gold.setdefault(rid, {})[asp] = pol
    preds = {}
    for line in open("results/absa_asap_single_pass.jsonl", encoding="utf-8"):
        r = json.loads(line)
        preds[r["review_id"]] = {t["aspect"]: t["polarity"] for t in r["accepted"]}
    order = ["pos", "neutral", "neg"]
    cm = np.zeros((3, 3), dtype=int)
    for rid, g in gold.items():
        p = preds.get(rid, {})
        for a, gp in g.items():
            if a in p:
                cm[order.index(gp), order.index(p[a])] += 1
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), order); ax.set_yticks(range(3), order)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Gold")
    ax.set_title("ASAP 极性混淆矩阵（匹配方面）")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color="white" if cm[i, j] > cm.max()/2 else "black", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(f"{OUT}/fig4_polarity_confusion.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    fig_doc(); fig_asap(); fig_report(); fig_confusion()
    print("figures saved to", OUT)

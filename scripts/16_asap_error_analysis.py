"""Qualitative error analysis for ASAP single-pass predictions."""
from __future__ import annotations

import json
import random
import sys
from collections import Counter

import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

random.seed(42)

rev = pd.read_csv("data/interim/asap_test.csv")
texts = dict(zip(rev["review_id"], rev["review_text"]))

gold = {}
for line in open("data/gold/asap_gold.csv", encoding="utf-8").read().splitlines()[1:]:
    rid, asp, pol = line.split(",")[:3]
    gold.setdefault(rid, {})[asp] = pol

pred = {}
for line in open("results/absa_asap_single_pass.jsonl", encoding="utf-8"):
    r = json.loads(line)
    pred[r["review_id"]] = {t["aspect"]: t["polarity"] for t in r["accepted"]}

fps, fns, neutral_conf = [], [], []
for rid, g in gold.items():
    p = pred.get(rid, {})
    for a in set(p) - set(g):
        fps.append((rid, a, p[a]))
    for a in set(g) - set(p):
        fns.append((rid, a, g[a]))
    for a in set(g) & set(p):
        if g[a] == "neutral" and p[a] != "neutral":
            neutral_conf.append((rid, a, p[a]))

fp_aspect = Counter(a for _, a, _ in fps).most_common(10)
fn_aspect = Counter(a for _, a, _ in fns).most_common(10)

lines = ["# ASAP 单次抽取错误分析（自动生成）", ""]
lines += ["## 错误类型统计", "", f"- FP 总数：{len(fps)}；FN 总数：{len(fns)}；gold neutral 被预测为非 neutral：{len(neutral_conf)}", "",
          "### FP 最多的方面", "", "| aspect | count |", "|---|---|"]
lines += [f"| {a} | {c} |" for a, c in fp_aspect]
lines += ["", "### FN 最多的方面", "", "| aspect | count |", "|---|---|"]
lines += [f"| {a} | {c} |" for a, c in fn_aspect]

lines += ["", "## 典型案例", ""]
for tag, items in [("假阳性（多抽）", fps), ("假阴性（漏抽）", fns), ("中性误判", neutral_conf)]:
    lines += [f"### {tag}", ""]
    for rid, a, pol in random.sample(items, min(4, len(items))):
        txt = str(texts.get(rid, "")).replace("\n", " ")[:160]
        lines.append(f"- `{rid}` · {a}={pol} · {txt}…")
    lines.append("")

open("docs/ASAP_ERROR_ANALYSIS.md", "w", encoding="utf-8").write("\n".join(lines))
print("\n".join(lines[:40]))

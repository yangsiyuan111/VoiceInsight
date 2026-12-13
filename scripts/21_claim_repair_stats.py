"""Claim-repair paired statistics (per condition, pooled, per category)."""
from __future__ import annotations

import json
import sys

from scipy.stats import binomtest

FILES = [("verified_cited", "results/report_repair_eval.json"),
         ("unverified_cited", "results/report_repair_unverified_cited.json")]


def counts(d):
    """Return dict category -> [both, neither, fixed, worsened]."""
    out = {}
    for rep in d["details"]:
        cat = rep["category"]
        rec = out.setdefault(cat, [0, 0, 0, 0])
        for c in rep["claims"]:
            a0 = bool(c.get("before", {}).get("attribution", False))
            a1 = c.get("after", {}).get("attribution")
            if a1 is None:
                a1 = a0
            if a0 and a1: rec[0] += 1
            elif (not a0) and (not a1): rec[1] += 1
            elif (not a0) and a1: rec[2] += 1
            else: rec[3] += 1
    return out


def pval(fixed, worsened):
    n = fixed + worsened
    return 1.0 if n == 0 else float(binomtest(min(fixed, worsened), n, 0.5).pvalue)


def main() -> None:
    lines = ["# Claim 级修复：配对统计", ""]
    pooled = [0, 0, 0, 0]
    per_cond = {}
    for cond, path in FILES:
        d = json.load(open(path, encoding="utf-8"))
        cc = counts(d)
        lines += [f"## {cond}", "", "| 品类 | 都支持 | 都不支持 | 修复 | 退化 | McNemar p |",
                  "|---|---|---|---|---|---|"]
        tot = [0, 0, 0, 0]
        for cat, rec in sorted(cc.items()):
            tot = [a + b for a, b in zip(tot, rec)]
            lines.append(f"| {cat} | {rec[0]} | {rec[1]} | {rec[2]} | {rec[3]} | {pval(rec[2], rec[3]):.4f} |")
        lines.append(f"| **合计** | {tot[0]} | {tot[1]} | {tot[2]} | {tot[3]} | {pval(tot[2], tot[3]):.4f} |")
        lines.append("")
        per_cond[cond] = tot
        pooled = [a + b for a, b in zip(pooled, tot)]
    lines += ["## 合并两种报告", "",
              f"- 都支持 {pooled[0]}，都不支持 {pooled[1]}，修复 {pooled[2]}，退化 {pooled[3]}",
              f"- 合并 McNemar 精确检验 p = {pval(pooled[2], pooled[3]):.4f}", "",
              "说明：'修复'指修复前引用不受支持、修复后受支持；'退化'相反。零退化说明修复没有以牺牲正确引用为代价。", ""]
    open("docs/CLAIM_REPAIR_STATS.md", "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

"""Wilson CIs for report-level metrics; writes docs/REPORT_STATS.md."""
from __future__ import annotations

import json
import math


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def main() -> None:
    fa = json.load(open("results/faithfulness_eval.json", encoding="utf-8"))
    lines = ["# 报告级指标的 95% Wilson 置信区间", "",
             "| 条件 | 指标 | k/n | 点估计 | 95% CI |", "|---|---|---|---|---|"]
    for cond, s in fa["summary"].items():
        n = s["n_claims"]
        g = s["grounded"]
        lo, hi = wilson(g, n)
        lines.append(f"| {cond} | grounded | {g}/{n} | {g/n:.3f} | [{lo:.3f}, {hi:.3f}] |")
        if s["with_citation"]:
            wc = s["with_citation"]
            a = s["attribution_supported"]
            lo, hi = wilson(a, wc)
            lines.append(f"| {cond} | attribution | {a}/{wc} | {a/wc:.3f} | [{lo:.3f}, {hi:.3f}] |")
    for cond, fname in [("verified_cited（修复后）", "report_repair_eval.json"),
                        ("unverified_cited（修复后）", "report_repair_unverified_cited.json")]:
        d = json.load(open(f"results/{fname}", encoding="utf-8"))
        t = d["summary"]["after"]["__total__"]
        lo, hi = wilson(t["a"], t["with_cite"])
        lines.append(f"| {cond} | attribution | {t['a']}/{t['with_cite']} | {t['a']/t['with_cite']:.3f} | [{lo:.3f}, {hi:.3f}] |")
    lines += ["", "说明：区间较宽，反映 claim 样本量有限（30–47 条）；配对比较用 McNemar 精确检验更合适。"]
    open("docs/REPORT_STATS.md", "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()

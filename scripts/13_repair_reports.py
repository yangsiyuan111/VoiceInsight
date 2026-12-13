"""Add a claim-level verification+repair stage to the verified_cited reports and measure gains."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS
from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category, load_pipeline_results, texts_by_review_id
from src.report.generate import verify_attribution, verify_grounded
from src.report.repair import repair_report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default=str(RESULTS / "reports_2x2.json"))
    ap.add_argument("--single", default=str(RESULTS / "absa_ecommerce_single_pass.jsonl"))
    ap.add_argument("--verified", default=str(RESULTS / "absa_ecommerce_full.jsonl"))
    ap.add_argument("--condition", default="verified_cited", choices=["verified_cited", "unverified_cited"])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    reports = json.load(open(args.reports, encoding="utf-8"))
    single = load_pipeline_results(args.single)
    verified = load_pipeline_results(args.verified)
    texts = {**texts_by_review_id(single), **texts_by_review_id(verified)}
    source_results = verified if args.condition.startswith("verified") else single
    client = LLMClient()
    out_path = Path(args.out) if args.out else RESULTS / f"report_repair_{args.condition}.json"

    before = defaultdict(lambda: {"n": 0, "g": 0, "a": 0, "with_cite": 0})
    after = defaultdict(lambda: {"n": 0, "g": 0, "a": 0, "with_cite": 0})
    details = []
    for rep in reports:
        if rep["condition"] != args.condition:
            continue
        agg = aggregate_category(source_results, rep["category"])
        fixed = repair_report(client, rep, agg, texts)
        for c in fixed["claims"]:
            s = before[rep["category"]]
            s["n"] += 1
            s["g"] += int(c.get("before", {}).get("grounded", c.get("grounded", False)))
            if c["review_ids"]:
                s["with_cite"] += 1
                s["a"] += int(c.get("before", {}).get("attribution", False))
            t = after[rep["category"]]
            t["n"] += 1
            g2 = c.get("after", {}).get("grounded")
            a2 = c.get("after", {}).get("attribution")
            if g2 is None:
                g2 = verify_grounded(client, c["claim"], agg)["supported"]
            if a2 is None:
                a2 = verify_attribution(client, c["claim"], c["review_ids"], texts)["supported"] if c["review_ids"] else False
            t["g"] += int(g2)
            if c["review_ids"]:
                t["with_cite"] += 1
                t["a"] += int(a2)
        details.append({**fixed, "before_summary": before[rep["category"]],
                        "after_summary": after[rep["category"]]})

    summary = {"before": {}, "after": {}}
    for name, d in (("before", before), ("after", after)):
        tot = {"n": 0, "g": 0, "a": 0, "with_cite": 0}
        for cat, s in d.items():
            for k in tot:
                tot[k] += s[k]
            summary[name][cat] = {**s, "grounded_rate": s["g"] / max(s["n"], 1),
                                  "attribution_rate": s["a"] / max(s["with_cite"], 1)}
        summary[name]["__total__"] = {**tot, "grounded_rate": tot["g"] / max(tot["n"], 1),
                                      "attribution_rate": tot["a"] / max(tot["with_cite"], 1)}
    out = {"summary": summary, "details": details, "condition": args.condition}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

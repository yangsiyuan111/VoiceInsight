"""Evaluate claim-level groundedness and citation attribution of generated reports."""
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reports", default=str(RESULTS / "reports_2x2.json"))
    ap.add_argument("--single", default=str(RESULTS / "absa_ecommerce_single_pass.jsonl"))
    ap.add_argument("--verified", default=str(RESULTS / "absa_ecommerce_full.jsonl"))
    ap.add_argument("--out", default=str(RESULTS / "faithfulness_eval.json"))
    args = ap.parse_args()

    reports = json.load(open(args.reports, encoding="utf-8"))
    single = load_pipeline_results(args.single)
    verified = load_pipeline_results(args.verified)
    texts = {**texts_by_review_id(single), **texts_by_review_id(verified)}
    aggs = {}
    for name, results in (("unverified", single), ("verified", verified)):
        for cat in {r["category"] for r in reports}:
            aggs[(name, cat)] = aggregate_category(results, cat)

    client = LLMClient()
    per_condition = defaultdict(lambda: {"n_claims": 0, "grounded": 0, "with_citation": 0,
                                         "citation_id_valid": 0, "attribution_supported": 0})
    details = []
    for rep in reports:
        cond = rep["condition"]
        agg = aggs[(rep["source"], rep["category"])]
        for c in rep["claims"]:
            g = verify_grounded(client, c["claim"], agg)
            rec = {"category": rep["category"], "condition": cond, "claim": c["claim"],
                   "grounded": g["supported"], "grounded_reason": g["reason"],
                   "review_ids": c["review_ids"], "attribution": None}
            s = per_condition[cond]
            s["n_claims"] += 1
            s["grounded"] += int(g["supported"])
            if c["review_ids"]:
                s["with_citation"] += 1
                valid = [rid for rid in c["review_ids"] if rid in texts]
                if valid:
                    s["citation_id_valid"] += 1
                a = verify_attribution(client, c["claim"], c["review_ids"], texts)
                rec["attribution"] = a
                s["attribution_supported"] += int(a["supported"])
            details.append(rec)
    summary = {}
    for cond, s in per_condition.items():
        summary[cond] = {
            **s,
            "grounded_rate": s["grounded"] / max(s["n_claims"], 1),
            "citation_rate": s["with_citation"] / max(s["n_claims"], 1),
            "citation_id_valid_rate": s["citation_id_valid"] / max(s["with_citation"], 1),
            "attribution_support_rate": s["attribution_supported"] / max(s["with_citation"], 1),
        }
    out = {"summary": summary, "details": details}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

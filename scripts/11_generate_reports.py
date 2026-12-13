"""Generate insight reports under 2x2 conditions (unverified/verified x uncited/cited)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS
from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category, load_pipeline_results
from src.report.generate import generate_report

def _categories(single, verified):
    a = {r.get("cat", "") for r in single}
    b = {r.get("cat", "") for r in verified}
    return sorted((a & b) - {""})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", default=str(RESULTS / "absa_ecommerce_single_pass.jsonl"))
    ap.add_argument("--verified", default=str(RESULTS / "absa_ecommerce_full.jsonl"))
    ap.add_argument("--out", default=str(RESULTS / "reports_2x2.json"))
    args = ap.parse_args()

    single = load_pipeline_results(args.single)
    verified = load_pipeline_results(args.verified)
    client = LLMClient()
    reports = []
    for cat in _categories(single, verified):
        for source_name, results in (("unverified", single), ("verified", verified)):
            agg = aggregate_category(results, cat)
            for cited in (False, True):
                cond = f"{source_name}_{'cited' if cited else 'uncited'}"
                rep = generate_report(client, agg, require_citation=cited)
                rep.update({"category": cat, "condition": cond,
                            "source": source_name, "citation_required": cited,
                            "n_input_reviews": agg["n_reviews"],
                            "n_evidence": len(agg["evidence"])})
                reports.append(rep)
                print(f"[{cat}/{cond}] claims={len(rep['claims'])}")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

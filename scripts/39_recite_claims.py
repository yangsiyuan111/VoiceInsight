"""Run claim-preserving interventions on the real cited reports.

Arms:
  - llm_recite : claim fixed, LLM re-selects citations from the 24-item pool
  - rewrite    : citations fixed, LLM rewrites the claim

Cross-encoder re-citation is done later in 40_eval_faithful_repair.py, after
the verifier is trained.

Usage:
    python scripts/39_recite_claims.py [--limit 10] [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS
from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category
from src.report.repair import repair_claim_recite, repair_claim_rewrite_only

SOURCE_FILES = {
    "unverified": RESULTS / "absa_ecommerce_single_pass.jsonl",
    "verified": RESULTS / "absa_ecommerce_full.jsonl",
}


def load_jsonl(path: Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(RESULTS / "faithful_interventions.json"))
    args = ap.parse_args()

    reports = json.loads((RESULTS / "reports_2x2.json").read_text(encoding="utf-8"))
    results = {k: load_jsonl(p) for k, p in SOURCE_FILES.items()}
    agg_cache = {}

    def get_agg(source: str, category: str) -> dict:
        key = (source, category)
        if key not in agg_cache:
            cat_results = [r for r in results[source] if r.get("cat") == category]
            agg_cache[key] = aggregate_category(cat_results, category, max_evidence=24)
        return agg_cache[key]

    jobs = []
    for ri, rep in enumerate(reports):
        if not rep.get("citation_required"):
            continue
        for c in rep["claims"]:
            if not c.get("review_ids"):
                continue
            jobs.append((ri, rep, c))
    if args.limit:
        jobs = jobs[: args.limit]
    print(f"cited claims: {len(jobs)}", flush=True)

    client = LLMClient()

    def _one(job):
        ri, rep, c = job
        agg = get_agg(rep["source"], rep["category"])
        rec = repair_claim_recite(client, c["claim"], agg)
        rew = repair_claim_rewrite_only(client, c["claim"], c["review_ids"], agg)
        return {
            "report_idx": ri, "condition": rep["condition"], "source": rep["source"],
            "category": rep["category"], "claim": c["claim"],
            "review_ids": c["review_ids"],
            "llm_recite_ids": rec["review_ids"],
            "rewrite_claim": rew["claim"], "rewrite_drop": rew["drop"],
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        out = list(pool.map(_one, jobs))

    Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {args.out} ({len(out)} claims)")


if __name__ == "__main__":
    main()

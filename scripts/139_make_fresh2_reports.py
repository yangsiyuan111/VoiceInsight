"""Fresh2 corpus step 2: generate cited insight reports per pack.

Inputs (server):
  data/interim/fresh2_reviews.csv
  results/fresh2/absa_full.jsonl          (from scripts/05_run_absa.py --input ... --config full)
  results/fresh2/fresh2_pack_manifest.json

Outputs:
  results/fresh2/reports.json             (contains raw generations; server-only)
  results/fresh2/fresh2_report_stats.json (counts only; safe to commit)

Run from the repo root on the server:
  python scripts/139_make_fresh2_reports.py --workers 6
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category
from src.report.generate import generate_report

OUT_DIR = ROOT / "results/fresh2"
REVIEWS = ROOT / "data/interim/fresh2_reviews.csv"
MANIFEST = OUT_DIR / "fresh2_pack_manifest.json"
ABSA = OUT_DIR / "absa_full.jsonl"
OUT_REPORTS = OUT_DIR / "reports.json"
OUT_STATS = OUT_DIR / "fresh2_report_stats.json"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--retries", type=int, default=2)
    args = ap.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    reviews = pd.read_csv(REVIEWS)
    reviews["review_id"] = reviews["review_id"].astype(str)
    absa_rows = {str(r["review_id"]): r for r in load_jsonl(ABSA)}
    print("packs", len(manifest["packs"]), "absa rows", len(absa_rows), flush=True)

    client = LLMClient()

    def one(pack: dict) -> dict:
        cat = pack["category"]
        rows = [absa_rows[rid] for rid in pack["review_ids"] if rid in absa_rows]
        missing = [rid for rid in pack["review_ids"] if rid not in absa_rows]
        if not rows:
            return {"pack_id": pack["pack_id"], "category": cat, "n_reviews": 0,
                    "n_missing_absa": len(missing), "n_evidence": 0, "claims": [],
                    "raw": "", "usage": None, "attempts": 0, "parse_ok": False}
        # aggregate_category filters on r["cat"] == category; 05_run_absa wrote cat.
        agg = aggregate_category(rows, cat, max_evidence=24)
        pack_ids = set(pack["review_ids"])
        best = None
        for attempt in range(1, args.retries + 2):
            rep = generate_report(client, agg, require_citation=True)
            claims = []
            for c in rep.get("claims", []):
                raw_ids = [str(x) for x in (c.get("review_ids") or [])]
                valid_ids = [x for x in raw_ids if x in pack_ids]
                claims.append({"claim": c["claim"], "review_ids": valid_ids,
                               "raw_review_ids": raw_ids})
            best = {"pack_id": pack["pack_id"], "category": cat,
                    "n_reviews": len(rows), "n_missing_absa": len(missing),
                    "n_evidence": len(agg["evidence"]), "claims": claims,
                    "raw": rep.get("raw", ""), "usage": rep.get("usage"),
                    "attempts": attempt, "parse_ok": len(claims) > 0}
            if claims:
                break
        return best

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        reports = list(pool.map(one, manifest["packs"]))
    reports.sort(key=lambda r: r["pack_id"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_REPORTS, "w", encoding="utf-8") as f:
        json.dump(reports, f, ensure_ascii=False, indent=2)

    n_claims = sum(len(r["claims"]) for r in reports)
    n_cited = sum(1 for r in reports for c in r["claims"] if c["review_ids"])
    n_raw_cited = sum(1 for r in reports for c in r["claims"]
                      if c.get("raw_review_ids"))
    n_invalid_ids = sum(len(set(c.get("raw_review_ids", [])) - set(c["review_ids"]))
                        for r in reports for c in r["claims"])
    per_cat = defaultdict(lambda: {"packs": 0, "claims": 0, "cited_claims": 0})
    for r in reports:
        s = per_cat[r["category"]]
        s["packs"] += 1
        s["claims"] += len(r["claims"])
        s["cited_claims"] += sum(1 for c in r["claims"] if c["review_ids"])
    stats = {
        "n_packs": len(reports),
        "n_packs_with_claims": sum(1 for r in reports if r["claims"]),
        "n_packs_failed_parse": sum(1 for r in reports if not r["parse_ok"]),
        "n_claims": n_claims,
        "n_claims_cited_valid": n_cited,
        "n_claims_raw_had_citation": n_raw_cited,
        "n_invalid_citation_ids_removed": n_invalid_ids,
        "cited_share": round(n_cited / max(n_claims, 1), 4),
        "claims_per_report": round(n_claims / max(len(reports), 1), 2),
        "cited_per_report": round(n_cited / max(len(reports), 1), 2),
        "per_category": dict(per_cat),
        "elapsed_s": round(time.time() - t0, 1),
        "workers": args.workers,
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", OUT_REPORTS, OUT_STATS)


if __name__ == "__main__":
    main()

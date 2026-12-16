"""Score the local pipeline's Fresh2 reported claims with the same Qwen attribution
judge used for the closed-model end-to-end baselines, and compare descriptively.

Inputs (server):
  results/fresh2/reports.json
  data/interim/fresh2_reviews.csv
  results/fresh2/e2e_baseline/baseline_claims.jsonl

Outputs:
  results/fresh2/e2e_baseline/pipeline_claims_scored.jsonl   (server-only)
  results/fresh2/e2e_baseline/auto_comparison_summary.json    (safe to commit)

Run:
  python scripts/147_compare_e2e_pipeline.py --workers 8
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm.client import LLMClient
from src.report.generate import verify_attribution

OUT_DIR = ROOT / "results/fresh2/e2e_baseline"
REPORTS = ROOT / "results/fresh2/reports.json"
REVIEWS = ROOT / "data/interim/fresh2_reviews.csv"
BASELINE = OUT_DIR / "baseline_claims.jsonl"
OUT_SCORED = OUT_DIR / "pipeline_claims_scored.jsonl"
OUT_SUMMARY = OUT_DIR / "auto_comparison_summary.json"
QUANT = ["多数", "大部分", "大多数", "普遍", "所有", "全部", "部分", "一些", "较好", "较高", "明显", "往往", "通常", "主要"]


def wilson(k: int, n: int) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    z = 1.96
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    reps = json.loads(REPORTS.read_text(encoding="utf-8"))
    df = pd.read_csv(REVIEWS)
    df["review_id"] = df["review_id"].astype(str)
    by_id = {r["review_id"]: r for r in df.to_dict("records")}
    pack_ids = {}
    for r in df.to_dict("records"):
        pack_ids.setdefault(r["pack_id"], []).append(r["review_id"])

    rows = []
    for rep in reps:
        pid = rep["pack_id"]
        pmap = {rid: str(by_id.get(rid, {}).get("review_text", "")) for rid in pack_ids.get(pid, [])}
        for j, c in enumerate(rep.get("claims", [])):
            ids = [str(x) for x in c.get("review_ids", [])]
            if not ids:
                continue
            rows.append({"row_id": f"pipeline:{pid}:{j}", "pack_id": pid, "category": rep["category"],
                         "claim": c["claim"], "review_ids": ids, "_texts": pmap})
    print("pipeline claims to score:", len(rows), flush=True)
    client = LLMClient()

    def one(r):
        out = verify_attribution(client, r["claim"], r["review_ids"], r["_texts"])
        return {k: v for k, v in r.items() if k != "_texts"} | {
            "qwen_supported": bool(out.get("supported")), "qwen_reason": out.get("reason", "")}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        scored = list(ex.map(one, rows))
    print("scored in", round(time.time() - t0, 1), "s", flush=True)
    with open(OUT_SCORED, "w", encoding="utf-8") as f:
        for r in scored:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    base = load_jsonl(BASELINE)
    def desc(claims):
        n = len(claims)
        k = sum(1 for r in claims if r.get("qwen_supported"))
        lens = [len(str(r["claim"])) for r in claims]
        qshare = sum(1 for r in claims if any(q in str(r["claim"]) for q in QUANT)) / max(n, 1)
        return {"n_claims": n, "qwen_supported": k, "qwen_supported_rate": round(k / max(n, 1), 4),
                "wilson_95": wilson(k, n), "mean_claim_chars": round(sum(lens) / max(n, 1), 1),
                "quantifier_claim_share": round(qshare, 4)}
    summary = {"meta": {"judge": "local Qwen3-8B verify_attribution (automatic proxy; NOT human gold)",
                        "note": "pipeline claims have 1-3 evidence ids from the aggregate evidence pack; "
                                "baselines receive the same 24 raw reviews per pack and same JSON citation schema, "
                                "but without extractor/verifier stages. Claim sets are not paired.",
                        "n_packs": len(reps)},
               "sources": {"local_pipeline_full": desc(scored)}}
    by_model = defaultdict(list)
    for r in base:
        by_model[r["model"]].append(r)
    for m, claims in sorted(by_model.items()):
        summary["sources"][m] = desc(claims)
    # per-pack mean support rate (unweighted across packs with >=1 claim)
    def pack_mean(claims):
        by = defaultdict(list)
        for c in claims:
            by[c["pack_id"]].append(1 if c.get("qwen_supported") else 0)
        vals = [sum(v) / len(v) for v in by.values() if v]
        return round(sum(vals) / max(len(vals), 1), 4), len(vals)
    summary["per_pack_mean_support_rate"] = {"local_pipeline_full": pack_mean(scored)}
    for m, claims in sorted(by_model.items()):
        summary["per_pack_mean_support_rate"][m] = pack_mean(claims)
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("wrote", OUT_SCORED, OUT_SUMMARY)


if __name__ == "__main__":
    main()

"""Run the ABSA pipeline under different configurations and taxonomies.

Input CSV must contain: review_id, review_text (or text).
Configs: single_pass | verify_only | evidence_only | full
Taxonomies: ecommerce | asap
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.absa.pipeline import analyze_review
from src.absa.taxonomy import get_taxonomy
from src.config import INTERIM, RESULTS, VLLM_MODEL
from src.llm.client import LLMClient

CONFIGS = {
    "single_pass": dict(use_verifier=False, use_repair=False),
    "verify_only": dict(use_verifier=True, use_repair=False),
    "evidence_only": dict(use_verifier=True, use_repair=True, verify_mode="evidence_only"),
    "full": dict(use_verifier=True, use_repair=True, verify_mode="full"),
    "strict": dict(use_verifier=True, use_repair=True, verify_mode="strict"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(INTERIM / "absa_annotation_sheet.csv"))
    ap.add_argument("--config", default="full", choices=list(CONFIGS))
    ap.add_argument("--taxonomy", default="ecommerce", choices=["ecommerce", "asap"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    text_col = "review_text" if "review_text" in df.columns else "text"
    id_col = "review_id" if "review_id" in df.columns else "id"
    if args.limit:
        df = df.head(args.limit)
    taxonomy = get_taxonomy(args.taxonomy)

    client = LLMClient()
    t0 = time.time()

    def _one(row):
        res = analyze_review(client, str(row[text_col]), taxonomy=taxonomy, **CONFIGS[args.config])
        res["review_id"] = str(row[id_col])
        res["cat"] = str(row.get("cat", ""))
        res["text"] = str(row[text_col])
        res["taxonomy"] = args.taxonomy
        return res

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(_one, [r for _, r in df.iterrows()]))

    out = Path(args.out) if args.out else RESULTS / f"absa_{args.taxonomy}_{args.config}.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_acc = sum(len(r["accepted"]) for r in results)
    n_rej = sum(len(r["rejected"]) for r in results)
    summary = {
        "model": VLLM_MODEL, "config": args.config, "taxonomy": args.taxonomy,
        "n_reviews": len(results), "n_accepted_triples": n_acc,
        "n_rejected_triples": n_rej, "elapsed_seconds": round(time.time() - t0, 1),
        "output": str(out), "input": args.input, "config_params": CONFIGS[args.config],
    }
    summary_path = (RESULTS / f"{out.stem}_summary.json") if args.out else (
        RESULTS / f"absa_{args.taxonomy}_{args.config}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Rerank-Repair step 2b: score candidates with the Qwen3-8B verify_attribution judge.

Run while vLLM is up.  Output:
  results/gpu_upgrade/rerank_repair/scored_candidates.jsonl
  results/gpu_upgrade/rerank_repair/qwen_scoring_stats.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm.client import LLMClient
from src.report.generate import verify_attribution

CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
RDIR = ROOT / "results/gpu_upgrade/rerank_repair"
IN_CANDS = RDIR / "candidates_with_features.jsonl"
OUT_CANDS = RDIR / "scored_candidates.jsonl"
OUT_STATS = RDIR / "qwen_scoring_stats.json"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    cands = load_jsonl(IN_CANDS)
    if args.limit:
        cands = cands[: args.limit]
    print("candidates", len(cands), flush=True)

    client = LLMClient()
    t0 = time.time()

    def one(r):
        cid = int(r["claim_id"])
        pool = claims[cid]["pool_by_id"]
        texts = {rid: e.get("text", "") for rid, e in pool.items()}
        ids = [str(x) for x in r.get("review_ids", []) if str(x) in texts]
        if not ids:
            return {"qwen_supported": False, "qwen_score": 0.0,
                    "qwen_reason": "no_valid_citation", "qwen_n_valid": 0}
        try:
            out = verify_attribution(client, r["claim"], ids, texts)
            sup = bool(out.get("supported"))
            return {"qwen_supported": sup, "qwen_score": 1.0 if sup else 0.0,
                    "qwen_reason": str(out.get("reason", ""))[:100],
                    "qwen_n_valid": int(out.get("n_valid", len(ids)))}
        except Exception as exc:  # noqa: BLE001
            return {"qwen_supported": False, "qwen_score": 0.0,
                    "qwen_reason": f"error:{str(exc)[:60]}", "qwen_n_valid": len(ids),
                    "qwen_error": True}

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for j, res in enumerate(pool.map(one, cands), 1):
            results.append(res)
            step = max(1, len(cands) // 10)
            if j % step == 0 or j == len(cands):
                print(f"{j}/{len(cands)} in {time.time()-t0:.1f}s", flush=True)

    out_rows = []
    for r, q in zip(cands, results):
        row = dict(r)
        row.update(q)
        out_rows.append(row)
    with open(OUT_CANDS, "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "n_candidates": len(out_rows),
        "n_qwen_errors": sum(1 for r in out_rows if r.get("qwen_error")),
        "qwen_supported_rate": round(sum(1 for r in out_rows if r["qwen_supported"]) / max(len(out_rows), 1), 4),
        "qwen_supported_by_action": {
            a: {"n": n, "supported": sum(1 for r in out_rows if r["action"] == a and r["qwen_supported"])}
            for a, n in Counter(r["action"] for r in out_rows).items()
        },
        "elapsed_s": round(time.time() - t0, 1),
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", OUT_CANDS, OUT_STATS)


if __name__ == "__main__":
    main()

"""Experiment 3d (vLLM): score original vs ORPO-generated B claims with Qwen judge.

Run after vLLM is restored.  Automatic proxy only; no new human labels.
Outputs results/gpu_upgrade/dpo_repair/qwen_dpo_scores.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm.client import LLMClient
from src.report.generate import verify_attribution

RDIR = ROOT / "results/gpu_upgrade/dpo_repair"
RAW_GEN = RDIR / "raw/dpo_b_generations.jsonl"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
OUT = RDIR / "qwen_dpo_scores.json"


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", default=str(RAW_GEN))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    gens = load_jsonl(Path(args.gens))
    claims = {int(c["claim_id"]): c for c in load_jsonl(CLAIMS)}
    for c in claims.values():
        c["pool_by_id"] = {str(e["review_id"]): e for e in c.get("pool", [])}
    client = LLMClient()
    tasks = []
    for g in gens:
        cid = int(g["claim_id"])
        c = claims[cid]
        texts = {str(rid): e.get("text", "") for rid, e in c["pool_by_id"].items()}
        orig_ids = [str(x) for x in c.get("cited_ids", [])]
        gen = g["parsed"]
        gen_ids = [str(x) for x in gen.get("review_ids", [])] if gen.get("valid") else []
        tasks.append((g, "original", c["claim"], orig_ids, texts))
        if gen_ids:
            tasks.append((g, "generated", gen["claim"], gen_ids, texts))

    def one(t):
        g, kind, claim, ids, texts = t
        try:
            out = verify_attribution(client, claim, ids, texts)
            return {"claim_id": int(g["claim_id"]), "kind": kind,
                    "supported": bool(out.get("supported")),
                    "reason": str(out.get("reason", ""))[:120],
                    "n_valid": out.get("n_valid", len(ids))}
        except Exception as exc:  # noqa: BLE001
            return {"claim_id": int(g["claim_id"]), "kind": kind,
                    "supported": None, "reason": f"error:{exc}", "n_valid": len(ids)}

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        res = list(pool.map(one, tasks))
    print("calls", len(tasks), "in", round(time.time() - t0, 1), "s", flush=True)
    by = {}
    for r in res:
        by.setdefault(r["claim_id"], {})[r["kind"]] = r
    rows = []
    for cid in sorted(by):
        o = by[cid].get("original", {})
        g = by[cid].get("generated")
        rows.append({"claim_id": cid, "original_supported": o.get("supported"),
                     "generated_supported": g.get("supported") if g else None,
                     "original_reason": o.get("reason", ""),
                     "generated_reason": g.get("reason", "") if g else ""})
    have = [r for r in rows if r["generated_supported"] is not None]
    summary = {
        "n_claims": len(rows), "n_generated_valid": len(have),
        "original_supported_rate": round(sum(1 for r in have if r["original_supported"]) / max(len(have), 1), 4),
        "generated_supported_rate": round(sum(1 for r in have if r["generated_supported"]) / max(len(have), 1), 4),
        "n_supported_improved": sum(1 for r in have if r["generated_supported"] and not r["original_supported"]),
        "n_supported_lost": sum(1 for r in have if not r["generated_supported"] and r["original_supported"]),
        "note": "Qwen verify_attribution automatic proxy on original vs ORPO-generated B outputs; no new human audit.",
    }
    Path(args.out).write_text(json.dumps({"summary": summary, "rows": rows},
                                          ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()

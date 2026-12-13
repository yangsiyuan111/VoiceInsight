"""Citation-set repair: clean unsupported citations and add a CE-selected one.

Uses the per-citation CE scores already computed in faithful_repair_*.json.
Variants (claim text never changes):
  ce_add        : original citations + top CE candidate
  ce_clean      : keep only original citations with CE score >= threshold
  ce_clean_add  : keep supported originals, then add top CE candidate

Judged by the Qwen LLM judge; CE set-level/citation precision is computed from
the stored scores.

Usage:
    CUDA_VISIBLE_DEVICES="" python scripts/42_citation_set_repair.py \
      --details results/faithful_repair_bert.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS
from src.eval.metrics import mcnemar_test
from src.llm.client import LLMClient
from src.report.generate import verify_attribution

SOURCE_FILES = {
    "unverified": RESULTS / "absa_ecommerce_single_pass.jsonl",
    "verified": RESULTS / "absa_ecommerce_full.jsonl",
}
VARIANTS = ["ce_add", "ce_clean", "ce_clean_add"]


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return None, None
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--details", default=str(RESULTS / "faithful_repair_bert.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(RESULTS / "citation_set_repair.json"))
    args = ap.parse_args()

    data = json.loads(Path(args.details).read_text(encoding="utf-8"))
    rows = data["details"]
    threshold = float(data["stats"]["ce_threshold"])
    results = {k: load_jsonl(p) for k, p in SOURCE_FILES.items()}
    texts = {k: {str(r["review_id"]): r.get("text", "") for r in v}
             for k, v in results.items()}

    plans = []
    for j, r in enumerate(rows):
        orig = [str(x) for x in r["review_ids"]]
        sc = r["ce_scores_by_id"]["original"]
        top = r["ce_top5"][0][0] if r["ce_top5"] else None
        top_score = r["ce_top5"][0][1] if r["ce_top5"] else 0.0
        keep = [rid for rid in orig if sc.get(rid, 0.0) >= threshold]
        sets = {
            "ce_add": orig + ([top] if top and top not in orig else []),
            "ce_clean": keep if keep else ([top] if top else []),
            "ce_clean_add": (keep + ([top] if top and top not in keep else []))
                            if keep else ([top] if top else []),
        }
        scores = {rid: sc.get(rid, 0.0) for rid in orig}
        if top:
            scores[top] = top_score
        plans.append({"row": r, "sets": sets, "scores": scores})

    client = LLMClient()

    def _judge(item):
        j, variant, ids = item
        r = plans[j]["row"]
        tmap = texts[r["source"]]
        ids = [i for i in ids if i in tmap]
        if not ids:
            return j, variant, False
        return j, variant, bool(verify_attribution(
            client, r["claim"], ids, tmap).get("supported"))

    tasks = []
    for j, p in enumerate(plans):
        for v in VARIANTS:
            tasks.append((j, v, p["sets"][v]))
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        judged = list(pool.map(_judge, tasks))
    judge = {}
    for j, v, ok in judged:
        judge.setdefault(j, {})[v] = ok

    out = []
    for j, p in enumerate(plans):
        r = p["row"]
        variants = {}
        for v in VARIANTS:
            ids = p["sets"][v]
            scores = [p["scores"].get(i, 0.0) for i in ids]
            variants[v] = {
                "ids": ids,
                "llm_supported": judge.get(j, {}).get(v, False),
                "ce_supported": bool(scores and max(scores) >= threshold),
                "ce_citation_precision": (sum(s >= threshold for s in scores) / len(scores)
                                          if scores else 0.0),
            }
        out.append({"claim": r["claim"], "source": r["source"],
                    "category": r["category"], "original_ids": r["review_ids"],
                    "original": {
                        "llm_supported": r["judge_llm"]["original"],
                        "ce_supported": r["judge_ce"]["original"],
                        "ce_citation_precision": r["ce_citation_precision"]["original"]},
                    "variants": variants})

    def rate(key: str, arm: str | None):
        vals = [x["original"][key] if arm is None else x["variants"][arm][key]
                for x in out]
        k = sum(bool(v) for v in vals); n = len(vals)
        lo, hi = wilson(k, n)
        return {"n": n, "supported": k, "rate": k / n, "wilson": [lo, hi]}

    stats = {
        "n_claims": len(out), "ce_threshold": threshold,
        "llm": {"original": rate("llm_supported", None),
                **{v: rate("llm_supported", v) for v in VARIANTS}},
        "ce": {"original": rate("ce_supported", None),
               **{v: rate("ce_supported", v) for v in VARIANTS}},
        "ce_citation_precision": {
            "original": float(np.mean([x["original"]["ce_citation_precision"] for x in out])),
            **{v: float(np.mean([x["variants"][v]["ce_citation_precision"] for x in out]))
               for v in VARIANTS}},
        "mcnemar_llm": {},
    }
    for v in VARIANTS:
        y = np.ones(len(out), dtype=int)
        a = np.array([bool(x["original"]["llm_supported"]) for x in out], dtype=int)
        b = np.array([bool(x["variants"][v]["llm_supported"]) for x in out], dtype=int)
        stats["mcnemar_llm"][v] = mcnemar_test(y, a, b)

    Path(args.out).write_text(json.dumps({"stats": stats, "details": out},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

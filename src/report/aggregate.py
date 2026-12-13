"""Aggregate verified/unverified ABSA triples into report-ready evidence packs."""
from __future__ import annotations

import json
from collections import Counter, defaultdict

from src.absa.taxonomy import ASPECTS


def load_pipeline_results(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def aggregate_category(results: list[dict], category: str, max_evidence: int = 24) -> dict:
    rows = [r for r in results if r.get("cat") == category]
    stats = defaultdict(lambda: Counter())
    evidence = []
    for r in rows:
        for t in r.get("accepted", []):
            stats[t["aspect"]][t["polarity"]] += 1
            evidence.append({
                "review_id": r["review_id"], "aspect": t["aspect"],
                "polarity": t["polarity"], "evidence": t["evidence"],
            })
    aspect_table = []
    for aspect, c in sorted(stats.items(), key=lambda kv: -sum(kv[1].values())):
        aspect_table.append({"aspect": aspect, "pos": c["pos"], "neg": c["neg"],
                             "neutral": c["neutral"], "total": sum(c.values())})
    # Representative evidence: up to 2 per (aspect, polarity), prefer shorter quotes.
    picked, per = [], Counter()
    for e in sorted(evidence, key=lambda x: len(x["evidence"])):
        key = (e["aspect"], e["polarity"])
        if per[key] >= 2:
            continue
        per[key] += 1
        picked.append(e)
        if len(picked) >= max_evidence:
            break
    return {
        "category": category, "n_reviews": len(rows),
        "aspect_table": aspect_table, "evidence": picked,
    }


def texts_by_review_id(results: list[dict]) -> dict[str, str]:
    return {r["review_id"]: r.get("text", "") for r in results}

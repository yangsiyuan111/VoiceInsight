"""Feedback-conditioned rewrite-only on the originally unsupported claims.

Question: does the original repair's gain come from rewriting with the
attribution feedback (possibly narrowing the claim), rather than from
re-citation?  We keep citations fixed, give the same kind of feedback, and
measure attribution + claim drift.

Usage:
    python scripts/43_feedback_rewrite.py [--workers 6]
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS
from src.eval.metrics import mcnemar_test
from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category
from src.report.generate import verify_attribution
from src.report.repair import repair_claim_rewrite_feedback

SOURCE_FILES = {
    "unverified": RESULTS / "absa_ecommerce_single_pass.jsonl",
    "verified": RESULTS / "absa_ecommerce_full.jsonl",
}
ASPECT_KEYWORDS = {
    "quality": ["质量", "做工", "耐用", "材质", "品质", "结实", "破损", "坏了"],
    "price": ["价格", "价钱", "贵", "便宜", "性价比", "划算", "值", "优惠"],
    "logistics": ["物流", "快递", "发货", "送货", "配送", "包装", "到货"],
    "service": ["客服", "服务", "售后", "态度", "退货", "换货", "退款"],
    "appearance": ["外观", "颜值", "设计", "颜色", "好看", "漂亮", "款式"],
    "authenticity": ["正品", "真伪", "假货", "假冒", "盗版", "山寨"],
    "experience": ["体验", "使用", "好用", "易用", "口感", "效果", "舒服", "满意"],
    "OTHER": ["赠品", "尺码", "大小", "配件"],
}


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def aspect_set(claim: str) -> set[str]:
    return {a for a, kws in ASPECT_KEYWORDS.items() if any(k in claim for k in kws)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--details", default=str(RESULTS / "faithful_repair_bert.json"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default=str(RESULTS / "feedback_rewrite.json"))
    args = ap.parse_args()

    data = json.loads(Path(args.details).read_text(encoding="utf-8"))
    rows = [r for r in data["details"] if not r["judge_llm"]["original"]]
    print(f"unsupported original claims: {len(rows)}", flush=True)

    results = {k: load_jsonl(p) for k, p in SOURCE_FILES.items()}
    texts = {k: {str(r["review_id"]): r.get("text", "") for r in v}
             for k, v in results.items()}
    agg_cache = {}

    def get_agg(source: str, category: str) -> dict:
        key = (source, category)
        if key not in agg_cache:
            cat_results = [r for r in results[source] if r.get("cat") == category]
            agg_cache[key] = aggregate_category(cat_results, category, max_evidence=24)
        return agg_cache[key]

    client = LLMClient()

    def _one(r):
        agg = get_agg(r["source"], r["category"])
        tmap = texts[r["source"]]
        feedback = "attribution: 当前引用不能直接支持该 claim"
        out = repair_claim_rewrite_feedback(
            client, r["claim"], r["review_ids"], feedback, agg)
        new_claim = out["claim"]
        judged = False
        if not out["drop"]:
            judged = bool(verify_attribution(
                client, new_claim, [i for i in r["review_ids"] if i in tmap], tmap)
                .get("supported"))
        return {
            "claim": r["claim"], "source": r["source"], "category": r["category"],
            "review_ids": r["review_ids"], "new_claim": new_claim,
            "drop": out["drop"], "supported_after": judged,
            "len_old": len(r["claim"]), "len_new": len(new_claim),
            "len_ratio": len(new_claim) / max(len(r["claim"]), 1),
            "aspect_jaccard": (len(aspect_set(r["claim"]) & aspect_set(new_claim)) /
                               max(len(aspect_set(r["claim"]) | aspect_set(new_claim)), 1)),
            "same_text": r["claim"] == new_claim,
        }

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        out = list(pool.map(_one, rows))

    kept = [x for x in out if not x["drop"]]
    fixed = sum(1 for x in kept if x["supported_after"])
    y = np.ones(len(kept), dtype=int)
    a = np.zeros(len(kept), dtype=int)  # all unsupported before
    b = np.array([bool(x["supported_after"]) for x in kept], dtype=int)
    stats = {
        "n_unsupported": len(rows),
        "n_drop": len(out) - len(kept),
        "n_fixed": fixed,
        "fix_rate": fixed / max(len(kept), 1),
        "mcnemar": mcnemar_test(y, a, b) if kept else None,
        "mean_len_ratio": float(np.mean([x["len_ratio"] for x in kept])) if kept else None,
        "mean_aspect_jaccard": float(np.mean([x["aspect_jaccard"] for x in kept])) if kept else None,
        "same_text_rate": float(np.mean([x["same_text"] for x in kept])) if kept else None,
    }
    Path(args.out).write_text(json.dumps({"stats": stats, "details": out},
                                         ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    for x in out[:5]:
        print("--", x["claim"][:40], "=>", x["new_claim"][:40], "ok", x["supported_after"],
              "len", round(x["len_ratio"], 2), "jac", round(x["aspect_jaccard"], 2))


if __name__ == "__main__":
    main()

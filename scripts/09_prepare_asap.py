"""Convert the ASAP benchmark (Meituan-Dianping, NAACL 2021) to our formats.

Creates:
- data/interim/asap_test.csv           (review_id, review_text, star, cat)
- data/interim/asap_test_500.csv       (quick experiments)
- data/gold/asap_gold.csv              (review_id, aspect, polarity; no evidence spans in ASAP)
- data/interim/asap_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import GOLD, INTERIM, RAW, SEED

META_COLS = {"id", "review", "star", "index", "reviewbody"}
POL_MAP = {1: "pos", 0: "neutral", -1: "neg"}


def main() -> None:
    df = pd.read_csv(RAW / "asap" / "test.csv")
    cats = [c for c in df.columns if c not in META_COLS]
    assert len(cats) == 18, cats

    reviews, gold = [], []
    for _, r in df.iterrows():
        rid = f"asap-{r['id']}"
        text = str(r["review"])
        reviews.append({"review_id": rid, "review_text": text, "star": int(r["star"]), "cat": "asap"})
        for c in cats:
            v = int(r[c])
            if v in POL_MAP:
                gold.append({"review_id": rid, "aspect": c, "polarity": POL_MAP[v], "evidence": ""})

    rev_df = pd.DataFrame(reviews)
    gold_df = pd.DataFrame(gold)
    rev_df.to_csv(INTERIM / "asap_test.csv", index=False)
    gold_df.to_csv(GOLD / "asap_gold.csv", index=False)
    rev_df.sample(n=min(500, len(rev_df)), random_state=SEED).to_csv(
        INTERIM / "asap_test_500.csv", index=False)

    mentions = gold_df.groupby("review_id").size()
    stats = {
        "n_reviews": int(len(rev_df)),
        "n_gold_triples": int(len(gold_df)),
        "mentions_per_review": {
            "mean": float(mentions.mean()), "median": float(mentions.median()),
            "max": int(mentions.max()), "dist": mentions.value_counts().sort_index().to_dict(),
        },
        "polarity_counts": gold_df["polarity"].value_counts().to_dict(),
        "aspect_counts": gold_df["aspect"].value_counts().to_dict(),
        "review_len": {
            "mean": float(rev_df["review_text"].str.len().mean()),
            "median": float(rev_df["review_text"].str.len().median()),
            "p95": float(rev_df["review_text"].str.len().quantile(0.95)),
            "max": int(rev_df["review_text"].str.len().max()),
            "n_over_3000_chars": int((rev_df["review_text"].str.len() > 3000).sum()),
        },
    }
    with open(INTERIM / "asap_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2)[:2500])


if __name__ == "__main__":
    main()

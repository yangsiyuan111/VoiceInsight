"""Sample held-out e-commerce reviews for synthetic VoC reports.

We need reviews that were NOT used in the real report experiment, split by
review into train/val/test so that the claim verifier cannot memorize a review
across splits.  500 per category (or all remaining for rare categories).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import INTERIM, SEED

CATEGORIES = ["手机", "平板", "水果", "衣服", "书籍", "酒店", "计算机", "蒙牛", "热水器"]
REPORT_SAMPLE_FILES = ["report_sample_500.csv", "report_sample_extra.csv"]
PER_CAT = 500


def main() -> None:
    df = pd.read_csv(INTERIM / "splits_seed42.csv")
    report_ids: set[str] = set()
    for name in REPORT_SAMPLE_FILES:
        p = INTERIM / name
        if p.exists():
            d = pd.read_csv(p)
            report_ids.update(d["review_id"].astype(str))
    print(f"report sample ids: {len(report_ids)}")

    rows = []
    for i, cat in enumerate(CATEGORIES):
        sub = df[(df["cat"] == cat) & (~df["id"].astype(str).isin(report_ids))]
        n = min(PER_CAT, len(sub))
        samp = sub.sample(n=n, random_state=SEED + i).reset_index(drop=True)
        # 70/15/15 by review, deterministic.
        samp = samp.sample(frac=1.0, random_state=SEED + 100 + i).reset_index(drop=True)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        for j, r in samp.iterrows():
            split = "train" if j < n_train else ("val" if j < n_train + n_val else "test")
            rows.append({
                "review_id": str(r["id"]),
                "cat": cat,
                "review_text": str(r["text"]),
                "synth_split": split,
            })
        print(f"{cat}: available={len(sub)} sampled={n}")

    out = pd.DataFrame(rows)
    out.to_csv(INTERIM / "synth_reviews.csv", index=False)
    stats = {
        "n_reviews": int(len(out)),
        "per_category": out.groupby("cat").size().to_dict(),
        "per_split": out.groupby("synth_split").size().to_dict(),
        "categories": CATEGORIES,
    }
    (INTERIM / "synth_reviews_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Build the 500-review e-commerce sample used for report-generation experiments."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import INTERIM, SEED

CATS = ["手机", "平板", "水果", "衣服", "书籍"]
PER_CAT = 100


def main() -> None:
    df = pd.read_csv(INTERIM / "splits_seed42.csv")
    test = df[df["split"] == "test"]
    parts = []
    for cat in CATS:
        pool = test[test["cat"] == cat]
        parts.append(pool.sample(n=min(PER_CAT, len(pool)), random_state=SEED))
    out = pd.concat(parts, ignore_index=True)
    out = out.rename(columns={"id": "review_id", "text": "review_text"})
    out[["review_id", "cat", "review_text", "label"]].to_csv(
        INTERIM / "report_sample_500.csv", index=False)
    print(out.groupby("cat").size().to_dict())


if __name__ == "__main__":
    main()

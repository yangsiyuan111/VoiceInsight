"""Build cleaned data, frozen splits, the 2k LLM eval subset and the ABSA annotation sheet.

Outputs (data/interim):
- online_shopping_clean.csv
- splits_seed42.csv                  (train/val/test, frozen)
- test_llm_2000.csv                  (stratified test subset used by all LLM experiments)
- absa_annotation_sheet.csv          (300 reviews, 4 triplet slots per row)
- dataset_stats.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import INTERIM, SEED
from src.data.loader import load_chnsenticorp, load_online_shopping


def stratify_combo(df: pd.DataFrame) -> pd.Series:
    return df["cat"].astype(str) + "||" + df["label"].astype(str)


def main() -> None:
    df = load_online_shopping()
    stats = {
        "online_shopping": {
            "n_rows": int(len(df)),
            "n_unique_text": int(df["text"].nunique()),
            "label_counts": df["label"].value_counts().to_dict(),
            "cat_counts": df["cat"].value_counts().to_dict(),
            "text_len": {
                "mean": float(df["text"].str.len().mean()),
                "median": float(df["text"].str.len().median()),
                "p95": float(df["text"].str.len().quantile(0.95)),
                "max": int(df["text"].str.len().max()),
            },
        }
    }

    # Frozen 70/15/15 split, stratified on (category, label).
    train_val, test = train_test_split(
        df, test_size=0.15, random_state=SEED, stratify=stratify_combo(df)
    )
    train, val = train_test_split(
        train_val, test_size=0.15 / 0.85, random_state=SEED,
        stratify=stratify_combo(train_val),
    )
    train["split"] = "train"
    val["split"] = "val"
    test["split"] = "test"
    full = pd.concat([train, val, test], ignore_index=True)
    full.to_csv(INTERIM / "splits_seed42.csv", index=False)

    # 2k LLM-eval subset: proportional to test-set category distribution.
    share = test["cat"].value_counts(normalize=True)
    alloc = (share * 2000).round().astype(int)
    alloc[alloc.index[0]] += 2000 - int(alloc.sum())
    samples = []
    for cat, n in alloc.items():
        pool = test[test["cat"] == cat]
        samples.append(pool.sample(n=min(int(n), len(pool)), random_state=SEED))
    test_llm = pd.concat(samples, ignore_index=True)
    test_llm.to_csv(INTERIM / "test_llm_2000.csv", index=False)

    # 300-review ABSA annotation sample from the frozen LLM subset.
    share2 = test_llm["cat"].value_counts(normalize=True)
    alloc2 = (share2 * 300).round().astype(int)
    alloc2[alloc2.index[0]] += 300 - int(alloc2.sum())
    ann = []
    for cat, n in alloc2.items():
        pool = test_llm[test_llm["cat"] == cat]
        ann.append(pool.sample(n=min(max(int(n), 1), len(pool)), random_state=SEED))
    sheet = pd.concat(ann, ignore_index=True)

    # Wide annotation format is friendlier for non-CS annotators.
    out = sheet[["id", "cat", "text"]].rename(columns={"id": "review_id", "text": "review_text"}).copy()
    for k in range(1, 5):
        out[f"aspect{k}"] = ""
        out[f"polarity{k}"] = ""
        out[f"evidence{k}"] = ""
    out["note"] = ""
    out.to_csv(INTERIM / "absa_annotation_sheet.csv", index=False)

    # Stats for the report.
    stats["splits"] = {
        "train": int((full["split"] == "train").sum()),
        "val": int((full["split"] == "val").sum()),
        "test": int((full["split"] == "test").sum()),
    }
    stats["test_llm_2000"] = {
        "n": int(len(test_llm)),
        "cat_counts": test_llm["cat"].value_counts().to_dict(),
        "label_counts": test_llm["label"].value_counts().to_dict(),
    }
    stats["absa_annotation_sample"] = {
        "n": int(len(sheet)),
        "cat_counts": sheet["cat"].value_counts().to_dict(),
    }

    cs = load_chnsenticorp()
    cs.to_csv(INTERIM / "chnsenticorp_clean.csv", index=False)
    stats["chnsenticorp"] = {
        "n": int(len(cs)),
        "split_counts": cs["split"].value_counts().to_dict(),
        "label_counts": cs["label"].value_counts().to_dict(),
    }

    with open(INTERIM / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(json.dumps(stats, ensure_ascii=False, indent=2)[:3000])


if __name__ == "__main__":
    main()

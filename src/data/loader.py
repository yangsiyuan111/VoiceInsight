"""Dataset loaders with a shared schema: id, cat, text, label (pos/neg)."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import RAW
from src.data.cleaner import is_valid, normalize_text

ONLINE_SHOPPING_RAW = RAW / "online_shopping_10_cats" / "online_shopping_10_cats.csv"
CHNSENTICORP_DIR = RAW / "chnsenticorp"


def load_online_shopping() -> pd.DataFrame:
    df = pd.read_csv(ONLINE_SHOPPING_RAW, encoding="utf-8-sig")
    df = df.dropna(subset=["review"]).copy()
    df["text"] = df["review"].map(normalize_text)
    df["cat"] = df["cat"].astype(str).map(normalize_text)
    df["label"] = df["label"].astype(int).map({1: "pos", 0: "neg"})
    df = df[df["text"].map(is_valid)]
    df = df.drop_duplicates(subset=["text"]).reset_index(drop=True)
    df["id"] = [f"os-{i:06d}" for i in range(len(df))]
    return df[["id", "cat", "text", "label"]]


def load_chnsenticorp() -> pd.DataFrame:
    parts = []
    for split in ("train", "validation", "test"):
        files = sorted(CHNSENTICORP_DIR.glob(f"{split}-*.parquet"))
        if not files:
            continue
        part = pd.read_parquet(files[0])
        part["split"] = "train" if split == "train" else ("val" if split == "validation" else "test")
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    df["text"] = df["text"].map(normalize_text)
    df["label"] = df["label"].astype(int).map({1: "pos", 0: "neg"})
    df["cat"] = "chnsenticorp"
    df = df[df["text"].map(is_valid)].reset_index(drop=True)
    df["id"] = [f"cs-{i:06d}" for i in range(len(df))]
    return df[["id", "cat", "text", "label", "split"]]

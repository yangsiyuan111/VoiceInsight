"""Convert the wide annotation sheet into long gold format and report annotation stats."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.absa.taxonomy import ASPECT_KEYS
from src.config import GOLD, INTERIM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(INTERIM / "absa_annotation_sheet.csv"))
    ap.add_argument("--out", default=str(GOLD / "absa_gold_v1.csv"))
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    rows, errors = [], []
    for _, r in df.iterrows():
        rid = str(r["review_id"])
        for k in range(1, 5):
            a = r.get(f"aspect{k}")
            if not isinstance(a, str) or not a.strip():
                continue
            a = a.strip()
            if a.lower() == "none":
                continue
            if a not in ASPECT_KEYS:
                errors.append({"review_id": rid, "slot": k, "aspect": a,
                               "error": "aspect not in taxonomy"})
                continue
            rows.append({
                "review_id": rid, "aspect": a,
                "polarity": str(r.get(f"polarity{k}", "")).strip(),
                "evidence": str(r.get(f"evidence{k}", "") or "").strip(),
            })
    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    stats = {
        "n_reviews_annotated": int((out["review_id"].nunique() if len(out) else 0)),
        "n_triples": int(len(out)),
        "aspect_counts": Counter(out["aspect"]).most_common() if len(out) else [],
        "polarity_counts": Counter(out["polarity"]).most_common() if len(out) else [],
        "errors": errors,
    }
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

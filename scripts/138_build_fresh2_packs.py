"""Fresh2 corpus step 1: sample genuinely new review packs.

Fresh2 = reviews from the val+test splits of online_shopping_10_cats that were
never used in any prior report sample / claim pool / synthetic set.  All 10
categories are included; 洗发水 was not used in the original 9-category report
sample.  Each pack has 24 reviews; up to 8 packs per category.

Outputs (server):
  data/interim/fresh2_reviews.csv              (contains review texts; gitignored)
  results/fresh2/fresh2_pack_manifest.json     (ids/counts only; safe to commit)
  results/fresh2/fresh2_exclusion_stats.json   (counts only; safe to commit)

Run from the repo root on the server:
  python scripts/138_build_fresh2_packs.py
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import INTERIM, RESULTS

SEED = 20261217
PACK_SIZE = 24
MAX_PACKS_PER_CAT = 8
OUT_DIR = RESULTS / "fresh2"


def load_used_ids() -> tuple[set[str], dict]:
    used = set()
    detail = {}
    for fname, label in [
        ("report_sample_500.csv", "report_sample_500"),
        ("report_sample_extra.csv", "report_sample_extra"),
        ("synth_reviews.csv", "synth_reviews"),
    ]:
        p = INTERIM / fname
        if not p.exists():
            detail[label] = 0
            continue
        df = pd.read_csv(p)
        col = "review_id" if "review_id" in df.columns else df.columns[0]
        ids = set(df[col].astype(str))
        detail[label] = len(ids)
        used |= ids
    # Explicitly exclude all review ids referenced by the CRA claims (if present).
    claims = ROOT / "research/cra_pilot/data/claims.jsonl"
    if claims.exists():
        ids = set()
        for line in open(claims, encoding="utf-8"):
            if not line.strip():
                continue
            c = json.loads(line)
            ids |= {str(x) for x in c.get("cited_ids", [])}
            ids |= {str(e["review_id"]) for e in c.get("pool", [])}
        detail["cra_claim_pool_ids"] = len(ids)
        used |= ids
    return used, detail


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(INTERIM / "splits_seed42.csv")
    splits["id"] = splits["id"].astype(str)
    used, used_detail = load_used_ids()

    vt = splits[splits["split"].isin(["val", "test"])].copy()
    eligible = vt[~vt["id"].isin(used)].copy()
    print("val+test:", len(vt), "excluded-used:", len(vt) - len(eligible), "eligible:", len(eligible))

    rng = random.Random(SEED)
    cats = sorted(eligible["cat"].unique().tolist())
    cat_to_idx = {c: i for i, c in enumerate(cats)}
    pack_rows, pack_meta = [], []
    for cat in cats:
        pool = eligible[eligible["cat"] == cat].sort_values("id")
        n_packs = min(MAX_PACKS_PER_CAT, len(pool) // PACK_SIZE)
        if n_packs <= 0:
            print(f"[skip] {cat}: pool={len(pool)} < {PACK_SIZE}")
            continue
        ids = pool["id"].tolist()
        rng.shuffle(ids)
        take = ids[: n_packs * PACK_SIZE]
        for pi in range(n_packs):
            pack_id = f"f2-c{cat_to_idx[cat]:02d}-p{pi + 1:02d}"
            members = take[pi * PACK_SIZE:(pi + 1) * PACK_SIZE]
            sub = pool[pool["id"].isin(members)].copy()
            # Preserve deterministic order inside the pack.
            order = {rid: j for j, rid in enumerate(members)}
            sub["_ord"] = sub["id"].map(order)
            sub = sub.sort_values("_ord")
            for _, r in sub.iterrows():
                pack_rows.append({
                    "review_id": r["id"], "cat": r["cat"], "review_text": r["text"],
                    "label": r["label"], "split": r["split"], "pack_id": pack_id,
                })
            pack_meta.append({
                "pack_id": pack_id, "category": cat, "cat_index": cat_to_idx[cat],
                "n_reviews": len(members), "review_ids": members,
                "split_counts": dict(Counter(sub["split"].tolist())),
            })
        print(f"{cat}: pool={len(pool)} packs={n_packs}")

    out_csv = INTERIM / "fresh2_reviews.csv"
    pd.DataFrame(pack_rows).to_csv(out_csv, index=False, encoding="utf-8")
    manifest = {
        "name": "fresh2", "seed": SEED, "pack_size": PACK_SIZE,
        "max_packs_per_cat": MAX_PACKS_PER_CAT,
        "source": "online_shopping_10_cats val+test minus prior-used ids",
        "used_exclusions": used_detail,
        "n_packs": len(pack_meta), "n_reviews": len(pack_rows),
        "categories": cats,
        "packs": pack_meta,
    }
    (OUT_DIR / "fresh2_pack_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    stats = {
        "n_splits_total": int(len(splits)),
        "n_val_test": int(len(vt)),
        "n_excluded_used": int(len(vt) - len(eligible)),
        "n_eligible": int(len(eligible)),
        "n_packs": len(pack_meta),
        "n_reviews_sampled": len(pack_rows),
        "packs_by_category": dict(Counter(p["category"] for p in pack_meta)),
        "reviews_by_category": dict(Counter(r["cat"] for r in pack_rows)),
        "review_split": dict(Counter(r["split"] for r in pack_rows)),
        "used_exclusions": used_detail,
    }
    (OUT_DIR / "fresh2_exclusion_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", out_csv, OUT_DIR / "fresh2_pack_manifest.json")


if __name__ == "__main__":
    main()

"""Build real-claim hard-negative pairs for experiment C.

Training claims: audit A (50 claims) only.  Audit B (50 claims) is held out
for the external test.  Positive/negative labels come from A's human labels:
  strict  : yes=1, no=0, partial skipped
  lenient : yes/partial=1, no=0
Human "no" rows are upweighted as hard negatives.

Combined with the synthetic train split (12,799 pairs); synthetic val/test are
kept for threshold calibration.
"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/cra_pilot/data"
PAIRS = ROOT / "results/claim_pairs.jsonl"
OUT = ROOT / "results/gpu_upgrade"


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def build_variant(rows: list[dict], claims: dict[int, dict],
                  lenient: bool, weight_neg: float) -> list[dict]:
    out = []
    for r in rows:
        hs = (r.get("human_support") or "").strip().lower()
        if lenient:
            if hs not in ("yes", "partial", "no"):
                continue
            label = 0 if hs == "no" else 1
        else:
            if hs not in ("yes", "no"):
                continue
            label = 1 if hs == "yes" else 0
        cid = int(r["claim_id"])
        pool = claims[cid]["pool_by_id"]
        cited = [x for x in (r.get("cited_ids") or "").split("|") if x]
        for rid in cited:
            e = pool.get(rid)
            if not e:
                continue
            out.append({
                "claim": r["claim"], "review_id": rid,
                "review_text": e.get("text", ""),
                "cand_aspect": e.get("aspect", ""),
                "cand_polarity": e.get("polarity", ""),
                "cand_evidence": e.get("evidence", ""),
                "label": label, "split": "train",
                "pack_id": f"realA-{cid}-{r['version']}",
                "category": r.get("category", ""),
                "weight": 1.0 if label == 1 else weight_neg,
                "hard_neg": label == 0,
                "source": "real_A_human",
            })
    return out


def main() -> None:
    claims = {c["claim_id"]: c for c in load_jsonl(DATA / "claims.jsonl")}
    for c in claims.values():
        c["pool_by_id"] = {e["review_id"]: e for e in c.get("pool", [])}
    a = load_csv(DATA / "human_audit.csv")
    synth = load_jsonl(PAIRS)
    print(f"A rows={len(a)} synth={len(synth)}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    for variant, lenient in [("strict", False), ("lenient", True)]:
        real = build_variant(a, claims, lenient, weight_neg=2.5)
        all_rows = synth + real
        path = OUT / f"c_pairs_{variant}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for r in all_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(variant, "real pairs", len(real),
              "pos/neg", Counter(r["label"] for r in real),
              "total", len(all_rows), "wrote", path, flush=True)


if __name__ == "__main__":
    main()

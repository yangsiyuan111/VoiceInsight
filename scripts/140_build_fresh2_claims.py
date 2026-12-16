"""Fresh2 corpus step 3: build claims, sample the confirmation set, build perturbations.

Inputs (server):
  data/interim/fresh2_reviews.csv
  results/fresh2/absa_full.jsonl
  results/fresh2/fresh2_pack_manifest.json
  results/fresh2/reports.json

Outputs:
  research/fresh2/data/claims_all.jsonl        all cited claims (server-only; contains review text)
  research/fresh2/data/claims.jsonl            sampled 100 confirmation claims (server-only)
  research/fresh2/data/perturbations.jsonl     P1-P4 perturbations for those 100 claims (server-only)
  research/fresh2/data/fresh2_claims_stats.json  counts only (safe to commit)

Sampling follows docs/PREREGISTRATION_FRESH2.md: round-robin by category,
seed 20261218, 100 cited claims.  Perturbation prompts/rules are identical to
scripts/70_build_cra_pilot.py (reused via import).

Run from the repo root on the server:
  python scripts/140_build_fresh2_claims.py --workers 8
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.llm.client import LLMClient
from src.report.aggregate import aggregate_category

OUT_DATA = ROOT / "research/fresh2/data"
OUT_STATS = OUT_DATA / "fresh2_claims_stats.json"
REVIEWS = ROOT / "data/interim/fresh2_reviews.csv"
ABSA = ROOT / "results/fresh2/absa_full.jsonl"
MANIFEST = ROOT / "results/fresh2/fresh2_pack_manifest.json"
REPORTS = ROOT / "results/fresh2/reports.json"
SEED_SAMPLE = 20261218
SEED_P2 = 20261218
N_SAMPLE = 100


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def load_cra70():
    p = ROOT / "scripts/70_build_cra_pilot.py"
    spec = importlib.util.spec_from_file_location("cra70", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def round_robin(items: list[dict], k: int, rng: random.Random) -> list[dict]:
    by = defaultdict(list)
    for x in items:
        by[x["category"]].append(x)
    cats = sorted(by)
    for c in cats:
        rng.shuffle(by[c])
    out = []
    while len(out) < k and any(by[c] for c in cats):
        for c in cats:
            if by[c] and len(out) < k:
                out.append(by[c].pop())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    OUT_DATA.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    absa_rows = {str(r["review_id"]): r for r in load_jsonl(ABSA)}
    reports = json.loads(REPORTS.read_text(encoding="utf-8"))
    rep_by_pack = {r["pack_id"]: r for r in reports}

    # Build per-pack aggregates to recover the evidence pool.
    pack_agg = {}
    for p in manifest["packs"]:
        rows = [absa_rows[rid] for rid in p["review_ids"] if rid in absa_rows]
        if not rows:
            continue
        pack_agg[p["pack_id"]] = aggregate_category(rows, p["category"], max_evidence=24)

    claims_all = []
    n_filtered_invalid = 0
    for p in manifest["packs"]:
        pid = p["pack_id"]
        rep = rep_by_pack.get(pid)
        agg = pack_agg.get(pid)
        if not rep or not agg:
            continue
        pool_map = {str(e["review_id"]): e for e in agg["evidence"]}
        pool = [{
            "review_id": str(e["review_id"]), "aspect": e.get("aspect", ""),
            "polarity": e.get("polarity", ""), "evidence": e.get("evidence", ""),
            "text": absa_rows[str(e["review_id"])].get("text", "") if str(e["review_id"]) in absa_rows else "",
        } for e in agg["evidence"]]
        for c in rep.get("claims", []):
            raw_ids = [str(x) for x in c.get("raw_review_ids", c.get("review_ids", []))]
            valid_ids = []
            for rid in raw_ids:
                if rid in pool_map and rid not in valid_ids:
                    valid_ids.append(rid)
            if len(valid_ids) != len(set(raw_ids)):
                n_filtered_invalid += len(set(raw_ids)) - len(valid_ids)
            if not valid_ids:
                continue
            claims_all.append({
                "claim_id": len(claims_all),
                "claim": c["claim"],
                "category": p["category"],
                "source": "fresh2_verified",
                "condition": "verified_cited",
                "pack_id": pid,
                "cited_ids": valid_ids,
                "raw_review_ids": raw_ids,
                "pool": pool,
            })

    with open(OUT_DATA / "claims_all.jsonl", "w", encoding="utf-8") as f:
        for c in claims_all:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"claims_all={len(claims_all)} filtered_invalid_ids={n_filtered_invalid}", flush=True)

    # Sample 100 confirmation claims stratified by category.
    rng = random.Random(SEED_SAMPLE)
    picked = round_robin([dict(c) for c in claims_all], min(N_SAMPLE, len(claims_all)), rng)
    picked.sort(key=lambda c: (c["category"], c["claim_id"]))
    with open(OUT_DATA / "claims.jsonl", "w", encoding="utf-8") as f:
        for c in picked:
            # Drop helper fields not needed downstream, keep raw_review_ids for audit.
            rec = {k: c[k] for k in ["claim_id", "claim", "category", "source", "condition",
                                     "pack_id", "cited_ids", "pool"]}
            rec["raw_review_ids"] = c.get("raw_review_ids", c["cited_ids"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"sampled={len(picked)} categories={dict(Counter(c['category'] for c in picked))}", flush=True)

    # Build perturbations with the exact CRA-pilot prompts/rules.
    cra = load_cra70()
    rng2 = random.Random(SEED_P2)
    rows = []
    for c in picked:
        cid = c["claim_id"]
        cited = c["cited_ids"]
        pool_ids = [e["review_id"] for e in c["pool"]]
        non_cited = [x for x in pool_ids if x not in cited]
        p1_ids = cited[:-1] if len(cited) >= 2 else []
        rows.append({
            "claim_id": cid, "perturbation": "P1_remove",
            "original_claim": c["claim"], "perturbed_claim": c["claim"],
            "original_ids": cited, "perturbed_ids": p1_ids,
            "category": c["category"], "source": c["source"], "condition": c["condition"],
            "meta": {"removed_id": cited[-1] if cited else None,
                     "n_cited": len(cited), "pool_size": len(c["pool"])},
        })
        if non_cited:
            repl = rng2.choice(non_cited)
            p2_ids = cited[:-1] + [repl] if len(cited) >= 2 else [repl]
            meta = {"replaced_id": cited[-1] if cited else None, "replacement_id": repl}
        else:
            p2_ids = cited[:-1] if len(cited) >= 2 else []
            meta = {"replaced_id": cited[-1] if cited else None, "replacement_id": None}
        rows.append({
            "claim_id": cid, "perturbation": "P2_replace",
            "original_claim": c["claim"], "perturbed_claim": c["claim"],
            "original_ids": cited, "perturbed_ids": p2_ids,
            "category": c["category"], "source": c["source"], "condition": c["condition"],
            "meta": {**meta, "n_cited": len(cited), "pool_size": len(c["pool"])},
        })

    client = LLMClient()
    prompts, meta_rows = [], []
    for c in picked:
        for kind, template in (("P3_paraphrase", cra.P3_PROMPT), ("P4_weaken", cra.P4_PROMPT)):
            prompts.append([
                {"role": "system", "content": cra.SYSTEM},
                {"role": "user", "content": template.format(claim=c["claim"])},
            ])
            meta_rows.append((c, kind))
    print(f"generating {len(prompts)} rewrites with {args.workers} workers", flush=True)
    outs = client.batch_chat(prompts, max_workers=args.workers, max_tokens=80)

    retry_prompts, retry_idx = [], []
    for j, ((c, kind), out) in enumerate(zip(meta_rows, outs)):
        new = cra.clean_generation(out.get("content", ""))
        ok = cra.valid_p3(c["claim"], new) if kind == "P3_paraphrase" else cra.valid_p4(c["claim"], new)
        if not ok:
            if kind == "P3_paraphrase":
                extra = "注意：必须换一种说法，不能照抄原句；必须保持方面、极性方向、强度和范围不变。"
            else:
                extra = "注意：必须使用更弱、更通顺的措辞，不能照抄原句；必须保持方面和极性方向不变；不要出现生硬搭配。"
            retry_prompts.append([
                {"role": "system", "content": cra.SYSTEM},
                {"role": "user", "content": extra + "\n原句：" + c["claim"] + "\n改写："},
            ])
            retry_idx.append(j)
    if retry_prompts:
        print(f"retrying {len(retry_prompts)} invalid rewrites", flush=True)
        retry_outs = client.batch_chat(retry_prompts, max_workers=args.workers,
                                       max_tokens=80, temperature=0.3)
        for j, out in zip(retry_idx, retry_outs):
            outs[j] = out

    n_valid = {"P3_paraphrase": 0, "P4_weaken": 0}
    n_total = {"P3_paraphrase": 0, "P4_weaken": 0}
    for (c, kind), out in zip(meta_rows, outs):
        new = cra.clean_generation(out.get("content", ""))
        n_total[kind] += 1
        ok = cra.valid_p3(c["claim"], new) if kind == "P3_paraphrase" else cra.valid_p4(c["claim"], new)
        method = "llm"
        if not ok and kind == "P4_weaken":
            rw = cra.rule_weaken(c["claim"])
            if rw != c["claim"] and cra.valid_p4(c["claim"], rw):
                new, ok, method = rw, True, "rule"
        if ok:
            n_valid[kind] += 1
        rows.append({
            "claim_id": c["claim_id"], "perturbation": kind,
            "original_claim": c["claim"], "perturbed_claim": new if ok else c["claim"],
            "original_ids": c["cited_ids"], "perturbed_ids": c["cited_ids"],
            "category": c["category"], "source": c["source"], "condition": c["condition"],
            "meta": {"valid": ok, "method": method, "raw": out.get("content", "")[:300],
                     "n_cited": len(c["cited_ids"]), "pool_size": len(c["pool"])},
        })

    rows.sort(key=lambda r: (r["claim_id"], ["P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"].index(r["perturbation"])))
    with open(OUT_DATA / "perturbations.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = {
        "n_reports": len(reports),
        "n_claims_all": len(claims_all),
        "n_sampled": len(picked),
        "seed_sample": SEED_SAMPLE,
        "n_claims_by_category_all": dict(Counter(c["category"] for c in claims_all)),
        "n_sampled_by_category": dict(Counter(c["category"] for c in picked)),
        "n_perturbation_rows": len(rows),
        "p3_valid": n_valid["P3_paraphrase"], "p3_total": n_total["P3_paraphrase"],
        "p4_valid": n_valid["P4_weaken"], "p4_total": n_total["P4_weaken"],
        "n_filtered_invalid_citation_ids": n_filtered_invalid,
        "pool_size_stats": {
            "min": min((len(c["pool"]) for c in picked), default=0),
            "max": max((len(c["pool"]) for c in picked), default=0),
            "mean": round(sum(len(c["pool"]) for c in picked) / max(len(picked), 1), 2),
        },
    }
    OUT_STATS.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    print("wrote", OUT_DATA)


if __name__ == "__main__":
    main()

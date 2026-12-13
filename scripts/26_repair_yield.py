"""Repair yield / regression analysis: single_pass -> full, triple by triple.

We compare the initial candidate set (single_pass) with the final accepted set
(full, cumulative across repair rounds) for every review and aspect, and count
what happened:

    retained_correct   initial correct, still correct
    lost_correct       initial correct, final wrong or missing
    repaired           initial wrong/missing, final correct
    still_wrong        initial wrong, final wrong/missing
    added_correct      aspect not proposed initially, final correct
    added_wrong        aspect not proposed initially, final wrong
    dropped_wrong      initial wrong, final missing

The point is to explain why end-to-end F1 barely moves: repair fixes some
errors but can also drop correct triples or add new wrong ones.

Usage:
    python scripts/26_repair_yield.py
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import RESULTS
from src.eval.absa_eval import load_gold

GOLD = "data/gold/asap_gold.csv"


def load_jsonl(name: str) -> dict[str, dict]:
    out = {}
    with open(RESULTS / name, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["review_id"])] = r
    return out


def by_aspect(triples: list[dict]) -> dict[str, str]:
    d = {}
    for t in triples:
        d.setdefault(t["aspect"], t["polarity"])
    return d


def main() -> None:
    gold = load_gold(GOLD)
    initial = load_jsonl("absa_asap_single_pass.jsonl")
    final = load_jsonl("absa_asap_full.jsonl")
    common = sorted(set(initial) & set(final))

    c = Counter()
    examples = {"lost_correct": [], "repaired": [], "added_correct": [],
                "added_wrong": [], "dropped_wrong": []}

    for rid in common:
        g = {t["aspect"]: t["polarity"] for t in gold.get(rid, [])}
        ini = by_aspect(initial[rid].get("triples", []))
        fin = by_aspect(final[rid].get("accepted", []))
        for a in set(ini) | set(fin):
            i = ini.get(a)
            f = fin.get(a)
            i_ok = (i is not None and g.get(a) == i)
            f_ok = (f is not None and g.get(a) == f)
            if i is not None and f is not None:
                if i_ok and f_ok:
                    c["retained_correct"] += 1
                elif i_ok and not f_ok:
                    c["lost_correct"] += 1
                    if len(examples["lost_correct"]) < 5:
                        examples["lost_correct"].append((rid, a, i, f, g.get(a, "-")))
                elif not i_ok and f_ok:
                    c["repaired"] += 1
                    if len(examples["repaired"]) < 5:
                        examples["repaired"].append((rid, a, i, f, g.get(a, "-")))
                else:
                    c["still_wrong"] += 1
                    if i == f:
                        c["still_wrong_same_value"] += 1
            elif i is not None and f is None:
                if i_ok:
                    c["lost_correct"] += 1
                    if len(examples["lost_correct"]) < 5:
                        examples["lost_correct"].append((rid, a, i, "dropped", g.get(a, "-")))
                else:
                    c["dropped_wrong"] += 1
                    if len(examples["dropped_wrong"]) < 5:
                        examples["dropped_wrong"].append((rid, a, i, "dropped", g.get(a, "-")))
            elif i is None and f is not None:
                if f_ok:
                    c["added_correct"] += 1
                    if len(examples["added_correct"]) < 5:
                        examples["added_correct"].append((rid, a, "-", f, g.get(a, "-")))
                else:
                    c["added_wrong"] += 1
                    if len(examples["added_wrong"]) < 5:
                        examples["added_wrong"].append((rid, a, "-", f, g.get(a, "-")))

    initial_correct = sum(
        1 for rid in common for a, p in by_aspect(initial[rid].get("triples", [])).items()
        if {t["aspect"]: t["polarity"] for t in gold.get(rid, [])}.get(a) == p)
    final_correct = sum(
        1 for rid in common for a, p in by_aspect(final[rid].get("accepted", [])).items()
        if {t["aspect"]: t["polarity"] for t in gold.get(rid, [])}.get(a) == p)
    initial_total = sum(len(by_aspect(initial[rid].get("triples", []))) for rid in common)
    final_total = sum(len(by_aspect(final[rid].get("accepted", []))) for rid in common)

    result = {
        "n_reviews": len(common),
        "initial_triples": initial_total,
        "final_triples": final_total,
        "initial_correct": initial_correct,
        "final_correct": final_correct,
        "net_correct_change": final_correct - initial_correct,
        "counts": dict(c),
        "examples": examples,
    }
    out = RESULTS / "repair_yield.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {out}")
    print(json.dumps(result, ensure_ascii=False, indent=2)[:4000])


if __name__ == "__main__":
    main()

"""Analyze verifier decisions against ASAP gold: what gets rejected, and is it wrong?

For verify_only JSONL: steps[1] is verify_round_1 with verdicts aligned to extracted triples.
A triple is gold-correct if its aspect is in gold for that review AND polarity matches.
"""
from __future__ import annotations

import json
import sys
from collections import Counter

GOLD_PATH = "data/gold/asap_gold.csv"


def load_gold():
    g = {}
    for line in open(GOLD_PATH, encoding="utf-8").read().splitlines()[1:]:
        rid, asp, pol = line.split(",")[:3]
        g.setdefault(rid, {})[asp] = pol
    return g


def main(path: str) -> None:
    gold = load_gold()
    n_ext = n_rej = rej_correct = rej_wrong = 0
    acc_tot = acc_correct = 0
    wrong_total = 0
    reason_counter = Counter()
    examples = []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        rid = r["review_id"]
        g = gold.get(rid, {})
        steps = [s for s in r["steps"] if s["stage"] == "verify_round_1"]
        triples = r["triples"]
        verdicts = steps[0]["verdicts"] if steps else []
        for i, t in enumerate(triples):
            n_ext += 1
            ok = (t["aspect"] in g and g[t["aspect"]] == t["polarity"])
            correct_aspect = t["aspect"] in g
            if not ok:
                wrong_total += 1
            passed = verdicts[i]["passed"] if i < len(verdicts) else None
            if passed is True:
                acc_tot += 1
                acc_correct += int(ok)
            elif passed is False:
                n_rej += 1
                if ok:
                    rej_correct += 1
                else:
                    rej_wrong += 1
                    reason_counter[verdicts[i].get("reason", "")[:30]] += 1
                    if len(examples) < 8:
                        examples.append((rid, t["aspect"], t["polarity"], g.get(t["aspect"], "-"),
                                         t["evidence"][:40], verdicts[i].get("reason", "")))
    print(f"# {path}")
    print(f"extracted={n_ext} rejected={n_rej} ({n_rej/max(n_ext,1):.1%})")
    print(f"rejection precision (rejected & wrong) = {rej_wrong/max(n_rej,1):.3f}")
    print(f"error recall (rejected wrong / all wrong) = {rej_wrong/max(wrong_total,1):.3f}")
    print(f"accepted precision = {acc_correct/max(acc_tot,1):.3f} (accepted={acc_tot})")
    print(f"rejected-but-correct = {rej_correct} ({rej_correct/max(n_rej,1):.1%} of rejections)")
    print("top rejection reasons:")
    for k, v in reason_counter.most_common(8):
        print(f"  {v:5d}  {k}")
    print("examples:")
    for e in examples:
        print("  ", e)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/absa_asap_verify_only.jsonl")

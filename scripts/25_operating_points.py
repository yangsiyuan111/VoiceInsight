"""Operating-point analysis for the ABSA verifier on ASAP.

For every configuration we ask a single question on the *same* initial
candidate set produced by single_pass:

    would this configuration accept or reject this candidate?

That isolates the effect of the filter from the effect of repair (which can
add new triples).  We report coverage, accepted precision, rejection
precision, overall error recall and error recall split by error type
(aspect absent vs polarity wrong).

Usage:
    python scripts/25_operating_points.py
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

CONFIGS = [
    ("single_pass", "absa_asap_single_pass.jsonl"),
    ("evidence_only", "absa_asap_evidence_only.jsonl"),
    ("verify_only", "absa_asap_verify_only.jsonl"),
    ("full", "absa_asap_full.jsonl"),
    ("strict_500", "absa_asap_strict_500.jsonl"),
]

EVAL_FILES = {
    "single_pass": "eval_absa_asap_single_pass.json",
    "evidence_only": "eval_absa_asap_evidence_only.json",
    "verify_only": "eval_absa_asap_verify_only.json",
    "full": "eval_absa_asap_full.json",
    "strict_500": "eval_subset500_strict.json",
}


def load_jsonl(name: str) -> dict[str, dict]:
    out = {}
    path = RESULTS / name
    if not path.exists():
        return out
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                out[str(r["review_id"])] = r
    return out


def accepted_set(rec: dict) -> set[tuple[str, str]]:
    return {(t["aspect"], t["polarity"]) for t in rec.get("accepted", [])}


def main() -> None:
    gold = load_gold(GOLD)
    base = load_jsonl("absa_asap_single_pass.jsonl")
    if not base:
        raise SystemExit("missing results/absa_asap_single_pass.jsonl")

    rows = []
    details = {}
    for name, fname in CONFIGS:
        recs = load_jsonl(fname)
        if not recs:
            print(f"[skip] {name}: {fname} not found", flush=True)
            continue
        n_cand = n_acc = n_rej = 0
        acc_correct = acc_wrong = 0
        rej_correct = rej_wrong = 0
        wrong_total = 0
        wrong_type = Counter()
        rej_wrong_type = Counter()
        rej_correct_type = Counter()

        for rid, rec in base.items():
            if rid not in recs:
                continue
            g = {t["aspect"]: t["polarity"] for t in gold.get(rid, [])}
            acc = accepted_set(recs[rid])
            for t in rec["triples"]:
                a, p = t["aspect"], t["polarity"]
                n_cand += 1
                correct = g.get(a) == p
                is_acc = (a, p) in acc
                err_type = "correct" if correct else (
                    "aspect_absent" if a not in g else "polarity_wrong")
                if not correct:
                    wrong_total += 1
                    wrong_type[err_type] += 1
                if is_acc:
                    n_acc += 1
                    if correct:
                        acc_correct += 1
                    else:
                        acc_wrong += 1
                else:
                    n_rej += 1
                    if correct:
                        rej_correct += 1
                        rej_correct_type[err_type] += 1
                    else:
                        rej_wrong += 1
                        rej_wrong_type[err_type] += 1

        def rate(a, b):
            return round(a / b, 4) if b else None

        row = {
            "config": name,
            "n_candidates": n_cand,
            "n_accepted": n_acc,
            "n_rejected": n_rej,
            "coverage": rate(n_acc, n_cand),
            "rejection_rate": rate(n_rej, n_cand),
            "accepted_precision": rate(acc_correct, n_acc),
            "rejection_precision": rate(rej_wrong, n_rej),
            "error_recall": rate(rej_wrong, wrong_total),
            "error_recall_aspect_absent": rate(
                rej_wrong_type["aspect_absent"], wrong_type["aspect_absent"]),
            "error_recall_polarity_wrong": rate(
                rej_wrong_type["polarity_wrong"], wrong_type["polarity_wrong"]),
            "wrong_total": wrong_total,
            "wrong_aspect_absent": wrong_type["aspect_absent"],
            "wrong_polarity_wrong": wrong_type["polarity_wrong"],
            "rejected_correct": rej_correct,
            "misreject_rate": rate(rej_correct, n_rej),
            "misreject_type": dict(rej_correct_type),
        }
        ev = RESULTS / EVAL_FILES.get(name, "")
        if ev.exists():
            e = json.loads(ev.read_text(encoding="utf-8"))
            row["eval_aspect_f1"] = e.get("aspect", {}).get("f1")
            row["eval_aspect_precision"] = e.get("aspect", {}).get("precision")
            row["eval_aspect_recall"] = e.get("aspect", {}).get("recall")
            row["eval_polarity_accuracy"] = e.get("polarity_accuracy_on_matched")
            row["eval_loose_f1"] = e.get("triple", {}).get("loose_f1")
            row["eval_evidence_validity"] = e.get("evidence_substring_validity_rate")
        rows.append(row)
        details[name] = row

    out_json = RESULTS / "operating_points.json"
    out_json.write_text(json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8")

    cols = ["config", "n_candidates", "coverage", "accepted_precision",
            "rejection_precision", "error_recall", "error_recall_aspect_absent",
            "error_recall_polarity_wrong", "misreject_rate", "eval_aspect_f1",
            "eval_loose_f1"]
    out_csv = RESULTS / "operating_points.csv"
    import csv as _csv
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"wrote {out_json} and {out_csv}")
    print(" | ".join(cols))
    for r in rows:
        print(" | ".join(str(r.get(c)) for c in cols))


if __name__ == "__main__":
    main()

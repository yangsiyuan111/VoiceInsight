"""Analyze the blind human audit of ORPO B outputs (Experiment 3b v2).

Inputs:
  results/gpu_upgrade/dpo_repair/raw/dpo_b_generations_v2.jsonl
  research/cra_pilot/data/human_audit_b.csv          (original B labels)
  research/cra_pilot/data/human_audit_orpo_b.csv     (filled audit export)
Output:
  results/gpu_upgrade/dpo_repair/orpo_audit_results.json
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/gpu_upgrade/dpo_repair"
RAW = RDIR / "raw/dpo_b_generations_v2.jsonl"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
AUDIT = ROOT / "research/cra_pilot/data/human_audit_orpo_b.csv"
OUT = RDIR / "orpo_audit_results.json"


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def mcnemar_exact(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def boot_ci(values, n_boot=2000, seed=42):
    rng = random.Random(seed)
    n = len(values)
    out = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        out.append(sum(values[i] for i in idx) / n)
    out.sort()
    return [round(out[int(0.025 * n_boot)], 4), round(out[int(0.975 * n_boot) - 1], 4)]


def fmt_pct(k, n):
    return f"{k}/{n} = {100*k/max(n,1):.1f}%"


def main() -> None:
    rows_orig = [r for r in csv.DictReader(open(HUMAN_B, encoding="utf-8-sig"))
                 if r["version"] == "original"]
    orig = {int(r["claim_id"]): (r.get("human_support") or "").strip().lower()
            for r in rows_orig}
    b_ids = sorted(orig)
    gens = {int(g["claim_id"]): g for g in load_jsonl(RAW)}
    if not AUDIT.exists():
        raise SystemExit(f"missing audit export: {AUDIT}\n"
                         "Open audit_tool_orpo.html, annotate, export CSV to this path.")
    aud = {}
    for r in csv.DictReader(open(AUDIT, encoding="utf-8-sig")):
        cid = int(r["claim_id"])
        aud[cid] = {
            "support": (r.get("human_support") or "").strip().lower(),
            "preserved": (r.get("human_preserved") or "").strip().lower(),
            "notes": r.get("notes", ""),
        }
    missing = []
    recs = []
    for cid in b_ids:
        g = gens[cid]
        changed = bool(g.get("is_change"))
        if changed:
            a = aud.get(cid)
            if not a or a["support"] not in ("yes", "partial", "no"):
                missing.append(cid)
                continue
            cand_support = a["support"]
            cand_pres = a["preserved"] == "yes"
            source = "audit"
        else:
            cand_support = orig[cid]
            cand_pres = True
            source = "unchanged_reuse"
        o = orig[cid]
        recs.append({
            "claim_id": cid,
            "is_change": changed,
            "source": source,
            "original_support": o,
            "orpo_support": cand_support,
            "orpo_preserved": cand_pres,
            "orig_strict": o == "yes",
            "orpo_strict": cand_support == "yes",
            "orig_lenient": o in ("yes", "partial"),
            "orpo_lenient": cand_support in ("yes", "partial"),
            "orig_strict_pres": o == "yes",
            "orpo_strict_pres": cand_support == "yes" and cand_pres,
        })
    if missing:
        raise SystemExit(f"incomplete audit: missing {len(missing)} changed claims: {missing[:10]}")

    n = len(recs)
    def summary(rs):
        m = len(rs)
        o_strict = sum(r["orig_strict"] for r in rs)
        c_strict = sum(r["orpo_strict"] for r in rs)
        o_len = sum(r["orig_lenient"] for r in rs)
        c_len = sum(r["orpo_lenient"] for r in rs)
        o_sp = sum(r["orig_strict_pres"] for r in rs)
        c_sp = sum(r["orpo_strict_pres"] for r in rs)
        fix = sum((not r["orig_strict"]) and r["orpo_strict"] for r in rs)
        brk = sum(r["orig_strict"] and (not r["orpo_strict"]) for r in rs)
        p = mcnemar_exact(brk, fix)
        deltas = [int(r["orpo_strict"]) - int(r["orig_strict"]) for r in rs]
        deltas_sp = [int(r["orpo_strict_pres"]) - int(r["orig_strict_pres"]) for r in rs]
        return {
            "n": m,
            "original_strict": o_strict, "orpo_strict": c_strict,
            "original_strict_rate": round(o_strict / max(m, 1), 4),
            "orpo_strict_rate": round(c_strict / max(m, 1), 4),
            "delta_strict_pp": round(100 * (c_strict - o_strict) / max(m, 1), 1),
            "strict_fix": fix, "strict_broken": brk, "mcnemar_p": round(p, 5),
            "strict_ci": boot_ci(deltas),
            "original_lenient": o_len, "orpo_lenient": c_len,
            "orpo_lenient_rate": round(c_len / max(m, 1), 4),
            "original_strict_pres": o_sp, "orpo_strict_pres": c_sp,
            "orpo_strict_pres_rate": round(c_sp / max(m, 1), 4),
            "original_strict_pres_rate": round(o_sp / max(m, 1), 4),
            "strict_pres_ci": boot_ci(deltas_sp),
            "fix_strict_pres": sum((not r["orig_strict_pres"]) and r["orpo_strict_pres"] for r in rs),
            "broken_strict_pres": sum(r["orig_strict_pres"] and (not r["orpo_strict_pres"]) for r in rs),
        }

    overall = summary(recs)
    changed = summary([r for r in recs if r["is_change"]])
    unchanged = summary([r for r in recs if not r["is_change"]])
    by_orig = {}
    for lab in ("yes", "partial", "no"):
        rs = [r for r in recs if r["original_support"] == lab]
        if rs:
            by_orig[lab] = summary(rs)
    changed_pres_rate = round(
        sum(1 for r in recs if r["is_change"] and r["orpo_preserved"]) /
        max(sum(1 for r in recs if r["is_change"]), 1), 4)
    out = {
        "meta": {
            "n_claims": n, "n_changed": sum(r["is_change"] for r in recs),
            "n_unchanged_reused": sum(not r["is_change"] for r in recs),
            "note": "Unchanged ORPO outputs reuse original B labels; changed outputs are newly blind-audited. "
                    "No new random claims; same annotator/claim pool as B.",
        },
        "overall": overall,
        "changed_only": changed,
        "unchanged_only": unchanged,
        "by_original_support": by_orig,
        "changed_preserved_rate": changed_pres_rate,
        "rows": recs,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"overall": overall, "changed_only": changed,
                      "by_original_support": by_orig,
                      "changed_preserved_rate": changed_pres_rate},
                     ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

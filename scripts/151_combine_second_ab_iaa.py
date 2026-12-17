"""Combine second_ab_50 + second_ab_rest50 into a full 100-claim A/B second-annotator IAA.

Runs on the server (needs both audit_key.json files and labels). Uses the same
metrics as scripts/137_analyze_second_annotator.py.

Output: results/second_annotator/ab100_iaa_combined.json
"""
from __future__ import annotations

import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/cra_pilot/data"
PKGS = [
    (DATA / "audit_packages/second_ab_50", DATA / "audit_packages/second_ab_50/second_ab_50_human_audit.csv"),
    (DATA / "audit_packages/second_ab_rest50", DATA / "audit_packages/second_ab_rest50/second_ab_rest50_human_audit.csv"),
]
A_CSV = DATA / "human_audit.csv"
B_CSV = DATA / "human_audit_b.csv"
OUT = ROOT / "results/second_annotator/ab100_iaa_combined.json"


def load_csv(p: Path):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    spec = importlib.util.spec_from_file_location("iaa", ROOT / "scripts/137_analyze_second_annotator.py")
    iaa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(iaa)

    orig = {}
    for p in (A_CSV, B_CSV):
        for r in load_csv(p):
            orig[(int(r["claim_id"]), r["version"])] = {
                "support": iaa.norm(r.get("human_support")),
                "preserved": iaa.norm(r.get("human_preserved")),
            }
    pairs = []       # (orig, second, cid, ver)
    pres_pairs = []  # (orig, second, cid, ver)
    by_batch = Counter()
    by_version = Counter()
    for pkg, lab_path in PKGS:
        key = json.loads((pkg / "audit_key.json").read_text(encoding="utf-8"))
        labels = {(int(r["claim_id"]), (r.get("slot") or "").strip()): r for r in load_csv(lab_path)}
        for c in key["claims"]:
            cid = int(c["claim_id"]); batch = c.get("batch", "")
            for slot, ver in c["slots"].items():
                r = labels.get((cid, slot)); o = orig.get((cid, ver))
                if not r or not o:
                    continue
                s = iaa.norm(r.get("human_support"))
                if s and o["support"]:
                    pairs.append((o["support"], s, cid, ver, batch))
                    by_batch[batch] += 1; by_version[ver] += 1
                p2 = iaa.norm(r.get("human_preserved"))
                if p2 and o.get("preserved"):
                    pres_pairs.append((o["preserved"], p2, cid, ver))
            r0 = labels.get((cid, "original")); o0 = orig.get((cid, "original"))
            if r0 and o0:
                s = iaa.norm(r0.get("human_support"))
                if s and o0["support"]:
                    pairs.append((o0["support"], s, cid, "original", batch))
                    by_batch[batch] += 1; by_version["original"] += 1

    spp = [(a, b) for a, b, *_ in pairs]
    groups = [cid for _, _, cid, _, _ in pairs]
    overall = iaa.kappa_from_pairs(spp)
    overall["bootstrap_ci"] = iaa.cluster_bootstrap(spp, groups, n_boot=1000, seed=42)
    per_version = {}
    for ver in ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]:
        sub = [(a, b) for a, b, _, v, _ in pairs if v == ver]
        if sub:
            per_version[ver] = iaa.kappa_from_pairs(sub)
    per_batch = {}
    for batch in ("A", "B"):
        sub = [(a, b) for a, b, _, _, bt in pairs if bt == batch]
        if sub:
            per_batch[batch] = iaa.kappa_from_pairs(sub)
    pres = None
    if pres_pairs:
        pa = [p[0] for p in pres_pairs]; pb = [p[1] for p in pres_pairs]
        pres = {
            "n": len(pres_pairs),
            "exact_agreement": round(sum(a == b for a, b in zip(pa, pb)) / len(pres_pairs), 4),
            "kappa": iaa._r(iaa.cohen_kappa(pa, pb)),
            "confusion": {x: {y: sum(1 for a, b in zip(pa, pb) if a == x and b == y)
                              for y in ("yes", "no")} for x in ("yes", "no")},
        }
    dislikes = [{"claim_id": cid, "version": ver, "annotator_1": a, "annotator_2": b}
                for a, b, cid, ver, _ in pairs if a != b]
    report = {
        "mode": "iaa_combined_second_ab_100",
        "packages": [str(d) for d, _ in PKGS],
        "n_support_pairs": len(pairs),
        "n_claims": len({p[2] for p in pairs}),
        "n_rows_by_version": dict(by_version),
        "n_rows_by_batch": dict(by_batch),
        "overall": overall,
        "per_version": per_version,
        "per_batch": per_batch,
        "preserved": pres,
        "n_disagreements": len(dislikes),
        "label_counts_second": dict(Counter(b for a, b, *_ in pairs)),
        "label_counts_orig": dict(Counter(a for a, b, *_ in pairs)),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

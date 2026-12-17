"""Inter-annotator agreement for the closed-model baseline audit (160 claims).

Compares baseline_primary_human_audit.csv vs baseline_second_human_audit.csv
keyed by (pack_id, slot). Uses the same kappa/QWK helpers as script 137.

Output: results/fresh2/e2e_baseline/baseline_iaa.json
"""
from __future__ import annotations

import csv
import importlib.util
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "research/fresh2/audit_packages/baseline_primary"
P_KEY = PKG / "audit_key.json"
P1 = ROOT / "research/fresh2/data/human_audit_baseline_primary.csv"
P2 = ROOT / "research/fresh2/data/human_audit_baseline_second.csv"
OUT = ROOT / "results/fresh2/e2e_baseline/baseline_iaa.json"


def load_csv(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    spec = importlib.util.spec_from_file_location("iaa", ROOT / "scripts/137_analyze_second_annotator.py")
    iaa = importlib.util.module_from_spec(spec); spec.loader.exec_module(iaa)
    key = json.loads(P_KEY.read_text(encoding="utf-8"))
    slot2src = {(p["pack_id"], s): src for p in key["packs"] for s, src in p["slots"].items()}
    a = {(r["pack_id"], r["slot"]): iaa.norm(r.get("human_support")) for r in load_csv(P1)}
    b = {(r["pack_id"], r["slot"]): iaa.norm(r.get("human_support")) for r in load_csv(P2)}
    keys = sorted(set(a) & set(b))
    pairs = [(a[k], b[k], k[0], slot2src.get(k, "")) for k in keys if a[k] and b[k]]
    spp = [(x[0], x[1]) for x in pairs]
    overall = iaa.kappa_from_pairs(spp)
    pack_ids = sorted({x[2] for x in pairs})
    pack_index = {pid: i for i, pid in enumerate(pack_ids)}
    overall["bootstrap_ci"] = iaa.cluster_bootstrap(spp, [pack_index[x[2]] for x in pairs], n_boot=1000, seed=42)
    per_source = {}
    for src in ["local_pipeline", "deepseek-v4.1-flash-1214", "qwen3.8-flash", "kimi-k3.1-pro"]:
        sub = [(x[0], x[1]) for x in pairs if x[3] == src]
        if sub:
            per_source[src] = iaa.kappa_from_pairs(sub)
    disagreements = [{"pack_id": x[2], "source": x[3], "annotator_1": x[0], "annotator_2": x[1]}
                     for x in pairs if x[0] != x[1]]
    out = {
        "meta": {"n_pairs": len(pairs), "n_packs": len({x[2] for x in pairs}), "n_disagreements": len(disagreements),
                 "note": "Human labels from two blind annotators on the same 160 baseline-audit claims; source mapping from audit_key.json."},
        "overall": overall, "per_source": per_source, "disagreements": disagreements,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "disagreements"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

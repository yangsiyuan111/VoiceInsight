"""Analyze a blind-audit export: second-annotator IAA or full-census labels.

Inputs
  --package-dir   directory created by scripts/136_make_blind_audit.py
                  (reads audit_key.json and summary.json)
  --labels        exported CSV from audit_tool.html (anonymous slots)
  --mode          iaa | census

IAA mode (compare two annotators):
  --orig-csvs     comma-separated version-keyed original CSVs (A and/or B), e.g.
                  research/cra_pilot/data/human_audit.csv,research/cra_pilot/data/human_audit_b.csv
                  Slots in `--labels` are mapped to versions via audit_key.json.
  OR --ref-labels another export from the same blind package (same claim_id+slot),
                  e.g. the first annotator's Fresh2 export (then slots are shared).

Census mode (complete the remaining-claims census):
  Summarizes support labels per version via audit_key.json. If --orig-csvs is
  given (the existing A and B audits), also merges them to report the full
  169-claim census (support counts, strict/lenient rates, preserved rates).

Outputs (in --out-dir, default = package dir):
  agreement_report.json / disagreements.csv   (iaa)
  census_summary.json                         (census)

Run locally or on the server (no raw review texts are read).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = ("no", "partial", "yes")
LABEL_SET = set(LABELS)


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


_NORM_MAP = {
    "yes": "yes", "partial": "partial", "no": "no",
    # Chinese labels exported by the same blind tool
    "支持": "yes", "部分支持": "partial", "不支持": "no",
    "保持": "yes", "改变了": "no",
}


def norm(x: str) -> str:
    s = (x or "").strip()
    s = _NORM_MAP.get(s, s.lower())
    if s in ("保持", "改变了"):
        return {"保持": "yes", "改变了": "no"}[s]
    return s if s in LABEL_SET else ""


def cohen_kappa(a: list, b: list) -> float | None:
    n = len(a)
    if n == 0:
        return None
    cats = sorted(set(a) | set(b))
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = 0.0
    for c in cats:
        pa = sum(1 for x in a if x == c) / n
        pb = sum(1 for y in b if y == c) / n
        pe += pa * pb
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def qwk(a: list[int], b: list[int], n_cat: int = 3) -> float | None:
    n = len(a)
    if n == 0:
        return None
    O = [[0] * n_cat for _ in range(n_cat)]
    for x, y in zip(a, b):
        O[x][y] += 1
    hist_a = Counter(a); hist_b = Counter(b)
    num = den = 0.0
    for i in range(n_cat):
        for j in range(n_cat):
            w = ((i - j) ** 2) / ((n_cat - 1) ** 2)
            e = hist_a[i] * hist_b[j] / n
            num += w * O[i][j]
            den += w * e
    if den == 0:
        return None
    return 1.0 - num / den


def kappa_from_pairs(pairs: list[tuple[str, str]]) -> dict | None:
    """pairs = [(a, b)] over 3-class labels; returns strict/lenient/3-class metrics."""
    pairs = [(a, b) for a, b in pairs if a in LABEL_SET and b in LABEL_SET]
    if not pairs:
        return None
    a = [x for x, _ in pairs]; b = [y for _, y in pairs]
    n = len(pairs)
    out = {
        "n": n,
        "exact_agreement": round(sum(x == y for x, y in pairs) / n, 4),
        "strict_kappa": _r(cohen_kappa([x == "yes" for x in a], [y == "yes" for y in b])),
        "lenient_kappa": _r(cohen_kappa([x in ("yes", "partial") for x in a],
                                        [y in ("yes", "partial") for y in b])),
        "qwk_3class": _r(qwk([LABELS.index(x) for x in a], [LABELS.index(y) for y in b])),
        "confusion": _confusion(a, b),
    }
    for name, pred in (("strict", lambda x: x == "yes"),
                       ("lenient", lambda x: x in ("yes", "partial"))):
        xa = [pred(x) for x in a]; yb = [pred(y) for y in b]
        out[f"{name}_agreement"] = round(sum(x == y for x, y in zip(xa, yb)) / n, 4)
    return out


def _r(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 4)


def _confusion(a: list[str], b: list[str]) -> dict:
    cm = {x: {y: 0 for y in LABELS} for x in LABELS}
    for x, y in zip(a, b):
        cm[x][y] += 1
    return cm


def cluster_bootstrap(pairs: list[tuple[str, str]], groups: list[int],
                      n_boot: int = 1000, seed: int = 42) -> dict:
    """Claim-clustered bootstrap 95% CI for strict/lenient kappa, exact agreement, QWK."""
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[int(g)].append(i)
    uniq = sorted(by_g)
    rng = random.Random(seed)
    vals = {"exact_agreement": [], "strict_kappa": [], "lenient_kappa": [], "qwk_3class": []}
    for _ in range(n_boot):
        pick = [rng.choice(uniq) for _ in range(len(uniq))]
        idx = [i for g in pick for i in by_g[g]]
        m = kappa_from_pairs([pairs[i] for i in idx])
        if not m:
            continue
        for k in vals:
            if m.get(k) is not None:
                vals[k].append(m[k])
    out = {}
    for k, v in vals.items():
        if v:
            v.sort()
            out[k] = {"ci95": [round(v[int(0.025 * (len(v) - 1))], 4),
                               round(v[int(0.975 * (len(v) - 1))], 4)],
                      "n_boot_valid": len(v)}
        else:
            out[k] = {"ci95": None, "n_boot_valid": 0}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package-dir", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--mode", choices=["iaa", "census"], default="iaa")
    ap.add_argument("--orig-csvs", default="")
    ap.add_argument("--ref-labels", default="")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    pkg = Path(args.package_dir)
    out_dir = Path(args.out_dir) if args.out_dir else pkg
    out_dir.mkdir(parents=True, exist_ok=True)
    key = json.loads((pkg / "audit_key.json").read_text(encoding="utf-8"))
    claims_key = {int(c["claim_id"]): c for c in key["claims"]}

    rows = load_csv(Path(args.labels))
    print(f"labels rows={len(rows)} claims={len({r['claim_id'] for r in rows})} mode={args.mode}")

    # Normalize exported rows: support, preserved, slot
    lab_rows = []
    for r in rows:
        cid = int(r["claim_id"]); slot = (r.get("slot") or "").strip()
        sup = norm(r.get("human_support"))
        pres = norm(r.get("human_preserved"))
        if not sup and not pres:
            continue
        lab_rows.append({"claim_id": cid, "slot": slot, "claim": r.get("claim", ""),
                         "cited_ids": r.get("cited_ids", ""), "support": sup,
                         "preserved": pres, "notes": r.get("notes", "")})

    if args.mode == "census":
        # Map slots to version names via key.
        per_ver = defaultdict(lambda: Counter())
        per_ver_total = Counter()
        pres_counts = Counter()
        for r in lab_rows:
            ck = claims_key.get(r["claim_id"])
            if not ck:
                continue
            if r["slot"] == "original":
                ver = "original"
            else:
                ver = ck["slots"].get(r["slot"], r["slot"])
            if r["support"]:
                per_ver[ver][r["support"]] += 1
                per_ver_total[ver] += 1
            if r["preserved"]:
                pres_counts[(ver, r["preserved"])] += 1

        def summarize_counts(counts: Counter, total: int) -> dict:
            n = total
            if n == 0:
                return {"n": 0}
            yes = counts.get("yes", 0); part = counts.get("partial", 0); no = counts.get("no", 0)
            return {"n": n, "yes": yes, "partial": part, "no": no,
                    "strict_rate": round(yes / n, 4),
                    "lenient_rate": round((yes + part) / n, 4),
                    "counts": {k: counts.get(k, 0) for k in LABELS}}

        summary = {
            "mode": "census", "package": key.get("name"), "source": key.get("source"),
            "n_claims_labeled": len({r["claim_id"] for r in lab_rows if r["support"]}),
            "per_version": {v: summarize_counts(per_ver[v], per_ver_total[v])
                            for v in ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
                            if per_ver_total[v]},
            "preserved": {f"{v}:{k}": c for (v, k), c in sorted(pres_counts.items())},
        }

        # Optional merge with existing A/B version-keyed audits -> full 169-claim census.
        if args.orig_csvs:
            merged = defaultdict(lambda: Counter())
            merged_total = Counter()
            seen_claims = defaultdict(set)
            for p in [x for x in args.orig_csvs.split(",") if x.strip()]:
                for r in load_csv(Path(p.strip())):
                    cid = int(r["claim_id"]); ver = r.get("version", "")
                    sup = norm(r.get("human_support"))
                    if sup:
                        merged[ver][sup] += 1; merged_total[ver] += 1
                        seen_claims[ver].add(cid)
            for r in lab_rows:
                ck = claims_key.get(r["claim_id"])
                if not ck or not r["support"]:
                    continue
                ver = "original" if r["slot"] == "original" else ck["slots"].get(r["slot"], r["slot"])
                merged[ver][r["support"]] += 1; merged_total[ver] += 1
                seen_claims[ver].add(r["claim_id"])
            summary["merged_full_census"] = {
                "per_version": {v: {**summarize_counts(merged[v], merged_total[v]),
                                    "n_claims": len(seen_claims[v])}
                                for v in ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]},
                "n_unique_claims": len(set().union(*seen_claims.values())) if seen_claims else 0,
            }
        (out_dir / "census_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        print("wrote", out_dir / "census_summary.json")
        return

    # ---------------- IAA mode ----------------
    pairs = []      # (annotator1_label, annotator2_label, key metadata)
    pres_pairs = []
    # Case 1: reference labels from the same package (same slots).
    if args.ref_labels:
        ref = {}
        for r in load_csv(Path(args.ref_labels)):
            ref[(int(r["claim_id"]), (r.get("slot") or "").strip())] = {
                "support": norm(r.get("human_support")),
                "preserved": norm(r.get("human_preserved")),
                "claim": r.get("claim", ""),
            }
        for r in lab_rows:
            k = (r["claim_id"], r["slot"])
            rr = ref.get(k)
            if not rr:
                continue
            ck = claims_key.get(r["claim_id"], {})
            ver = "original" if r["slot"] == "original" else ck.get("slots", {}).get(r["slot"], r["slot"])
            if r["support"] and rr["support"]:
                pairs.append((rr["support"], r["support"], r["claim_id"], ver, r["notes"]))
            if r["preserved"] and rr["preserved"]:
                pres_pairs.append((rr["preserved"], r["preserved"], r["claim_id"], ver))

    # Case 2: version-keyed original CSVs (A/B). Map slots -> versions via key.
    if args.orig_csvs:
        orig = {}
        for p in [x for x in args.orig_csvs.split(",") if x.strip()]:
            for r in load_csv(Path(p.strip())):
                orig[(int(r["claim_id"]), r.get("version", ""))] = {
                    "support": norm(r.get("human_support")),
                    "preserved": norm(r.get("human_preserved")),
                    "claim": r.get("claim", ""),
                }
        for r in lab_rows:
            ck = claims_key.get(r["claim_id"])
            if not ck:
                continue
            ver = "original" if r["slot"] == "original" else ck["slots"].get(r["slot"], r["slot"])
            rr = orig.get((r["claim_id"], ver))
            if not rr:
                continue
            if r["support"] and rr["support"]:
                pairs.append((rr["support"], r["support"], r["claim_id"], ver, r["notes"]))
            if r["preserved"] and rr["preserved"]:
                pres_pairs.append((rr["preserved"], r["preserved"], r["claim_id"], ver))

    if not pairs:
        raise SystemExit("no overlapping support labels found for IAA")

    spp = [(a, b) for a, b, *_ in pairs]
    groups = [cid for _, _, cid, _, _ in pairs]
    overall = kappa_from_pairs(spp)
    overall["bootstrap_ci"] = cluster_bootstrap(spp, groups, args.n_boot, args.seed)
    per_version = {}
    for ver in ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]:
        sub = [(a, b) for a, b, cid, v, _ in pairs if v == ver]
        if sub:
            per_version[ver] = kappa_from_pairs(sub)
    # per batch (A/B) if available
    per_batch = {}
    for batch in ("A", "B"):
        ids = {cid for cid, ck in claims_key.items() if ck.get("batch") == batch}
        sub = [(a, b) for a, b, cid, v, _ in pairs if cid in ids]
        if sub:
            per_batch[batch] = kappa_from_pairs(sub)

    pres_metrics = None
    if pres_pairs:
        pa = [p[0] for p in pres_pairs]
        pb = [p[1] for p in pres_pairs]
        pres_metrics = {
            "n": len(pres_pairs),
            "exact_agreement": round(sum(x == y for x, y in zip(pa, pb)) / len(pres_pairs), 4),
            "kappa": _r(cohen_kappa(pa, pb)),
            "confusion": {x: {y: sum(1 for a, b in zip(pa, pb) if a == x and b == y)
                              for y in ("yes", "no")} for x in ("yes", "no")},
        }

    disagreements = []
    for a, b, cid, ver, notes in pairs:
        if a != b:
            disagreements.append({"claim_id": cid, "version": ver, "annotator_1": a,
                                  "annotator_2": b, "notes_2": notes})
    report = {
        "mode": "iaa", "package": key.get("name"), "source": key.get("source"),
        "labels_file": str(args.labels),
        "reference": args.orig_csvs or args.ref_labels,
        "n_support_pairs": len(pairs), "n_claims": len({p[2] for p in pairs}),
        "overall": overall, "per_version": per_version, "per_batch": per_batch,
        "preserved": pres_metrics,
        "n_disagreements": len(disagreements),
    }
    (out_dir / "agreement_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    with open(out_dir / "disagreements.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["claim_id", "version", "annotator_1", "annotator_2",
                                          "notes_2", "adjudicated_support", "adjudication_note"])
        w.writeheader()
        for d in disagreements:
            w.writerow({**d, "adjudicated_support": "", "adjudication_note": ""})
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("wrote", out_dir / "agreement_report.json", out_dir / "disagreements.csv")


if __name__ == "__main__":
    main()

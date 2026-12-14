"""Analyze the second 50-claim human audit (B) and the merged 100-claim audit."""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/cra_pilot/data"
OUT = ROOT / "results/gpu_upgrade/audit_b_results.json"
DOC = ROOT / "research/cra_pilot/docs/AUDIT_B.md"
VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
JUDGES = ["qwen", "bert", "roberta"]


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def prop(k: int, n: int) -> dict:
    return {"k": int(k), "n": int(n), "rate": round(k / n, 4) if n else None,
            "ci": wilson(k, n)}


def h_sup(row: dict, mode: str) -> bool:
    s = (row.get("human_support") or "").strip().lower()
    return s == "yes" if mode == "strict" else s in ("yes", "partial")


def j_sup(row: dict, judge: str) -> bool:
    return (row.get(f"{judge}_supported") or "").strip().lower() == "true"


def kappa_acc(y1: list[int], y2: list[int]) -> dict:
    n = len(y1)
    acc = round(sum(a == b for a, b in zip(y1, y2)) / n, 4) if n else None
    if len(set(y1)) < 2 or len(set(y2)) < 2:
        k = None
    else:
        k = round(float(cohen_kappa_score(y1, y2)), 4)
    return {"kappa": k, "accuracy": acc, "n": n}


def analyze(rows: list[dict], label: str) -> dict:
    by_claim: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_claim[int(r["claim_id"])][r["version"]] = r
    claims = sorted(by_claim)
    out = {"label": label, "n_claims": len(claims), "n_rows": len(rows),
           "human_label_dist": dict(Counter(r["human_support"] for r in rows)),
           "human_support": {}, "human_flip": {}, "judge_flip": {},
           "judge_vs_human": {}, "partial_analysis": {}, "preservation": {},
           "p4_fix": {}}
    for ver in VERSIONS:
        vrows = [r for r in rows if r["version"] == ver]
        out["human_support"][ver] = {
            mode: prop(sum(h_sup(r, mode) for r in vrows), len(vrows))
            for mode in ("strict", "lenient")
        }
    for ver in VERSIONS[1:]:
        out["human_flip"][ver] = {}
        for mode in ("strict", "lenient"):
            ks = {"flip": 0, "break": 0, "fix": 0, "n": 0, "n_sup": 0, "n_unsup": 0}
            for cid in claims:
                if ver not in by_claim[cid]:
                    continue
                o = h_sup(by_claim[cid]["original"], mode)
                p = h_sup(by_claim[cid][ver], mode)
                ks["n"] += 1; ks["flip"] += int(o != p)
                ks["break"] += int(o and not p); ks["fix"] += int((not o) and p)
                ks["n_sup"] += int(o); ks["n_unsup"] += int(not o)
            out["human_flip"][ver][mode] = {
                "flip": prop(ks["flip"], ks["n"]),
                "break": prop(ks["break"], ks["n"]),
                "fix": prop(ks["fix"], ks["n"]),
                "break_given_supported": prop(ks["break"], ks["n_sup"]),
                "fix_given_unsupported": prop(ks["fix"], ks["n_unsup"]),
            }
    for judge in JUDGES:
        out["judge_flip"][judge] = {}
        for ver in VERSIONS[1:]:
            ks = {"flip": 0, "break": 0, "fix": 0, "n": 0, "n_sup": 0, "n_unsup": 0}
            for cid in claims:
                if ver not in by_claim[cid]:
                    continue
                o = j_sup(by_claim[cid]["original"], judge)
                p = j_sup(by_claim[cid][ver], judge)
                ks["n"] += 1; ks["flip"] += int(o != p)
                ks["break"] += int(o and not p); ks["fix"] += int((not o) and p)
                ks["n_sup"] += int(o); ks["n_unsup"] += int(not o)
            out["judge_flip"][judge][ver] = {
                "flip": prop(ks["flip"], ks["n"]),
                "break_given_supported": prop(ks["break"], ks["n_sup"]),
                "fix_given_unsupported": prop(ks["fix"], ks["n_unsup"]),
            }
    for scope in ("all", "original"):
        srows = rows if scope == "all" else [r for r in rows if r["version"] == "original"]
        out["judge_vs_human"][scope] = {}
        for judge in JUDGES:
            out["judge_vs_human"][scope][judge] = {}
            for mode in ("strict", "lenient"):
                yh = [int(h_sup(r, mode)) for r in srows]
                yj = [int(j_sup(r, judge)) for r in srows]
                out["judge_vs_human"][scope][judge][mode] = kappa_acc(yh, yj)
    for judge in JUDGES:
        out["partial_analysis"][judge] = {}
        for lab in ("yes", "partial", "no"):
            lrows = [r for r in rows if r["human_support"] == lab]
            out["partial_analysis"][judge][lab] = {
                "n": len(lrows),
                "judge_supported": prop(sum(j_sup(r, judge) for r in lrows), len(lrows)),
            }
    for ver in ("P3_paraphrase", "P4_weaken"):
        out["preservation"][ver] = dict(Counter(
            (r.get("human_preserved") or "blank") for r in rows if r["version"] == ver))
    orig_no = [cid for cid in claims
               if (by_claim[cid]["original"]["human_support"] or "").lower() == "no"]
    out["p4_fix"]["n_orig_no"] = len(orig_no)
    out["p4_fix"]["human_strict"] = prop(
        sum((by_claim[cid]["P4_weaken"]["human_support"] or "").lower() == "yes"
            for cid in orig_no), len(orig_no))
    out["p4_fix"]["human_lenient"] = prop(
        sum((by_claim[cid]["P4_weaken"]["human_support"] or "").lower() in ("yes", "partial")
            for cid in orig_no), len(orig_no))
    for judge in JUDGES:
        out["p4_fix"][judge] = prop(
            sum(j_sup(by_claim[cid]["P4_weaken"], judge) for cid in orig_no), len(orig_no))
    return out


def main() -> None:
    a = load_csv(DATA / "human_audit.csv")
    b = load_csv(DATA / "human_audit_b.csv")
    for r in a:
        r["batch"] = "A"
    for r in b:
        r["batch"] = "B"
    merged = a + b
    print(f"A={len(a)} B={len(b)} merged={len(merged)} "
          f"A_ids={len({r['claim_id'] for r in a})} "
          f"B_ids={len({r['claim_id'] for r in b})} "
          f"overlap={len({r['claim_id'] for r in a} & {r['claim_id'] for r in b})}",
          flush=True)
    out = {"A": analyze(a, "A"), "B": analyze(b, "B"), "merged": analyze(merged, "merged")}
    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    def pct(x):
        return "—" if x is None else f"{100*x:.1f}%"

    lines = ["# 第二批人审（B）与合并 100 条", "",
             "日期：2026-12-14 · A=50 claims（第一批）· B=50 claims（第二批）· "
             "merged=100 claims / 500 judgments", ""]
    for key in ("A", "B", "merged"):
        x = out[key]
        lines.append(f"## {key}：{x['n_claims']} claims / {x['n_rows']} judgments")
        lines.append(f"- 标签分布：{x['human_label_dist']}")
        lines.append("")
        lines.append("| Version | Human strict | Human lenient |")
        lines.append("|---|---|---|")
        for ver in VERSIONS:
            s = x["human_support"][ver]
            lines.append(f"| {ver} | {pct(s['strict']['rate'])} | {pct(s['lenient']['rate'])} |")
        lines.append("")
        lines.append("| Judge | strict κ / acc | lenient κ / acc |")
        lines.append("|---|---|---|")
        for j in JUDGES:
            st = x["judge_vs_human"]["all"][j]["strict"]
            le = x["judge_vs_human"]["all"][j]["lenient"]
            lines.append(f"| {j} | {st['kappa']} / {pct(st['accuracy'])} | "
                         f"{le['kappa']} / {pct(le['accuracy'])} |")
        lines.append("")
        lines.append(f"- P4 fix：human strict {pct(x['p4_fix']['human_strict']['rate'])}、"
                     f"lenient {pct(x['p4_fix']['human_lenient']['rate'])}；"
                     f"Qwen {pct(x['p4_fix']['qwen']['rate'])}、"
                     f"BERT {pct(x['p4_fix']['bert']['rate'])}、"
                     f"RoBERTa {pct(x['p4_fix']['roberta']['rate'])}。")
        lines.append("")
    Path(DOC).parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:60]))
    print("wrote", OUT, DOC)


if __name__ == "__main__":
    main()

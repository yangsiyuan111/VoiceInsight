"""Evaluate Qwen / BERT / RoBERTa judges against the full 169-claim census labels.

Uses existing research/cra_pilot/results/judge_scores.jsonl (no new inference) and
merges human labels from A (50) + B (50) + census_remaining (69) via the blind
audit key.  Reports:
  - judge-vs-human strict / lenient accuracy & Cohen's kappa (overall, per version,
    claim-clustered bootstrap 95% CI);
  - CRA evidence vs wording sensitivity on the full census (human and judge side).

Run from the repo root on the server:
  python scripts/150_full_census_judge_eval.py
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A_CSV = ROOT / "research/cra_pilot/data/human_audit.csv"
B_CSV = ROOT / "research/cra_pilot/data/human_audit_b.csv"
C_CSV = ROOT / "research/cra_pilot/data/human_audit_census_remaining.csv"
C_KEY = ROOT / "research/cra_pilot/data/audit_packages/census_remaining/audit_key.json"
SCORES = ROOT / "research/cra_pilot/results/judge_scores.jsonl"
OUT_JSON = ROOT / "results/second_annotator/full_census_judge_eval.json"
OUT_DOC = ROOT / "research/second_annotator/docs/FULL_CENSUS_JUDGE_EVAL.md"
JUDGES = ["qwen", "bert", "roberta"]
VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
SUP_MAP = {"yes": "yes", "partial": "partial", "no": "no", "支持": "yes", "部分支持": "partial", "不支持": "no"}


def norm(x):
    s = (str(x or "")).strip()
    s = SUP_MAP.get(s, s.lower())
    return s if s in ("yes", "partial", "no") else ""


def kappa_bin(y1, y2):
    n = len(y1)
    if n == 0:
        return None
    po = sum(1 for a, b in zip(y1, y2) if bool(a) == bool(b)) / n
    pt = sum(bool(a) for a in y1) / n; pp = sum(bool(b) for b in y2) / n
    pe = pt * pp + (1 - pt) * (1 - pp)
    return round((po - pe) / (1 - pe), 4) if pe < 1 else None


def rate(k, n):
    return round(k / n, 4) if n else None


def main():
    labels = {}
    for path in (A_CSV, B_CSV):
        with open(path, encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                s = norm(r.get("human_support"))
                if s:
                    labels[(int(r["claim_id"]), r["version"])] = s
    key = json.loads(C_KEY.read_text(encoding="utf-8"))
    key_by_claim = {int(c["claim_id"]): c for c in key["claims"]}
    with open(C_CSV, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            cid = int(r["claim_id"]); slot = (r.get("slot") or "").strip()
            ck = key_by_claim.get(cid)
            if not ck:
                continue
            ver = "original" if slot == "original" else ck.get("slots", {}).get(slot)
            s = norm(r.get("human_support"))
            if ver and s:
                labels[(cid, ver)] = s
    print("human labels:", len(labels), "claims:", len({k[0] for k in labels}), flush=True)

    scores = {}
    for line in open(SCORES, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        scores[(int(r["claim_id"]), r["version"])] = r
    print("judge score rows:", len(scores), flush=True)

    rows = []
    for k, sup in labels.items():
        sc = scores.get(k)
        if not sc:
            continue
        j = sc.get("judges", {})
        rows.append({
            "claim_id": k[0], "version": k[1], "human": sup,
            "h_strict": sup == "yes", "h_lenient": sup in ("yes", "partial"),
            "qwen": bool(j.get("qwen", {}).get("supported")),
            "bert": bool(j.get("bert", {}).get("supported")),
            "roberta": bool(j.get("roberta", {}).get("supported")),
        })
    print("matched rows:", len(rows), flush=True)

    # 1) Judge-human agreement (strict / lenient)
    def agreement(subset):
        out = {}
        for jname in JUDGES:
            pred = [r[jname] for r in subset]
            hs = [r["h_strict"] for r in subset]; hl = [r["h_lenient"] for r in subset]
            out[jname] = {
                "n": len(subset),
                "strict_acc": rate(sum(a == b for a, b in zip(pred, hs)), len(subset)),
                "strict_kappa": kappa_bin(hs, pred),
                "lenient_acc": rate(sum(a == b for a, b in zip(pred, hl)), len(subset)),
                "lenient_kappa": kappa_bin(hl, pred),
            }
        return out

    def bootstrap_agreement(subset, n_boot=1000, seed=42):
        by_claim = defaultdict(list)
        for r in subset:
            by_claim[r["claim_id"]].append(r)
        claims = sorted(by_claim); rng = random.Random(seed)
        vals = {j: {"strict_kappa": [], "lenient_kappa": []} for j in JUDGES}
        for _ in range(n_boot):
            pick = [rng.choice(claims) for _ in claims]
            sub = [r for c in pick for r in by_claim[c]]
            hs = [r["h_strict"] for r in sub]; hl = [r["h_lenient"] for r in sub]
            for jname in JUDGES:
                pred = [r[jname] for r in sub]
                ks = kappa_bin(hs, pred); kl = kappa_bin(hl, pred)
                if ks is not None: vals[jname]["strict_kappa"].append(ks)
                if kl is not None: vals[jname]["lenient_kappa"].append(kl)
        out = {}
        for jname in JUDGES:
            out[jname] = {}
            for metric in ("strict_kappa", "lenient_kappa"):
                v = sorted(vals[jname][metric])
                out[jname][metric] = [round(v[int(0.025 * (len(v) - 1))], 4), round(v[int(0.975 * (len(v) - 1))], 4)] if v else None
        return out

    overall = agreement(rows)
    overall_ci = bootstrap_agreement(rows)
    per_version = {v: agreement([r for r in rows if r["version"] == v]) for v in VERSIONS}

    # 2) CRA sensitivity on full census (human side and judge side)
    by_claim = defaultdict(dict)
    for r in rows:
        by_claim[r["claim_id"]][r["version"]] = r

    def sens(db, label_key, judge=None):
        ev_b, ev_n, wo_b, wo_n, wo_f, wo_fn = [], 0, [], 0, [], 0
        for cid, d in db.items():
            o = d.get("original")
            if not o:
                continue
            if judge is None:
                o_sup = o[label_key]
                def sup(r): return r[label_key]
            else:
                o_sup = o[judge]
                def sup(r): return r[judge]
            for ver in ("P1_remove", "P2_replace"):
                r = d.get(ver)
                if r and o_sup:
                    ev_b.append(int(not sup(r))); ev_n += 1
            p3 = d.get("P3_paraphrase")
            if p3 and o_sup:
                wo_b.append(int(not sup(p3))); wo_n += 1
            p4 = d.get("P4_weaken")
            if p4 and not o_sup:
                wo_f.append(int(sup(p4))); wo_fn += 1
        return {
            "evidence_break_given_supported": rate(sum(ev_b), ev_n), "evidence_n": ev_n,
            "wording_break_given_supported": rate(sum(wo_b), wo_n), "wording_break_n": wo_n,
            "wording_fix_given_unsupported": rate(sum(wo_f), wo_fn), "wording_fix_n": wo_fn,
        }

    cens = {
        "human_strict": sens(by_claim, "h_strict"),
        "human_lenient": sens(by_claim, "h_lenient"),
    }
    for jname in JUDGES:
        cens[f"judge_{jname}"] = sens(by_claim, None, judge=jname)

    result = {
        "meta": {"n_claims": len({r["claim_id"] for r in rows}), "n_rows": len(rows),
                 "labels": "A(50)+B(50)+census_remaining(69) merged -> 169 full census; single annotator, batched",
                 "judges": JUDGES, "note": "Existing judge_scores.jsonl; no new inference. Judge outputs are binary supported."},
        "overall": overall, "overall_bootstrap_ci": overall_ci,
        "per_version": per_version,
        "cra_sensitivity_full_census": cens,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 169 条全量 census 上的 Judge 评估与 CRA 敏感性",
        "",
        "日期：2026-12-17。使用既有 `judge_scores.jsonl`（无新推理）+ A/B/census 合并的 169 条全量人审标签；同一标注者分批（含 batch drift）。",
        "",
        f"匹配行：{len(rows)} / 844（169 claims；P4 少 1 条无效）。",
        "",
        "## 1. Judge vs 全量 census 人审（strict = yes；lenient = yes+partial）",
        "",
        "| judge | strict acc | strict κ [95% CI] | lenient acc | lenient κ [95% CI] |",
        "|---|---|---|---|---|",
    ]
    for j in JUDGES:
        m = overall[j]; ci = overall_ci[j]
        lines.append(f"| {j} | {m['strict_acc']:.3f} | {m['strict_kappa']} [{ci['strict_kappa'][0]}, {ci['strict_kappa'][1]}] | "
                     f"{m['lenient_acc']:.3f} | {m['lenient_kappa']} [{ci['lenient_kappa'][0]}, {ci['lenient_kappa'][1]}] |")
    lines += ["", "### 按版本分", "", "| 版本 | judge | strict κ | lenient κ |", "|---|---|---|---|"]
    for v in VERSIONS:
        for j in JUDGES:
            m = per_version[v][j]
            lines.append(f"| {v} | {j} | {m['strict_kappa']} | {m['lenient_kappa']} |")
    lines += [
        "", "## 2. CRA sensitivity（全量 169 条 census）", "",
        "| 口径 | evidence break (P1/P2 | 原支持) | wording break (P3 | 原支持) | wording fix (P4 | 原不支持) |",
        "|---|---|---|---|",
    ]
    for name, s in cens.items():
        lines.append(f"| {name} | {s['evidence_break_given_supported']} (n={s['evidence_n']}) | "
                     f"{s['wording_break_given_supported']} (n={s['wording_break_n']}) | "
                     f"{s['wording_fix_given_unsupported']} (n={s['wording_fix_n']}) |")
    lines += [
        "",
        "说明：evidence break = 原始支持 claim 在 P1/P2 后变为不支持的比例；wording break = P3 同义改写后 break；wording fix = 原始不支持 claim 在 P4 后变为支持的比例。人审侧使用全量 census 标签；judge 侧使用其原始二分类输出。",
        "注意：census 是同一标注者分批标注（A/B 100 条 + 剩余 69 条），存在 batch drift；本表为全量描述，不替代 A/B 独立口径。",
        "",
    ]
    OUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    OUT_DOC.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("wrote", OUT_JSON, OUT_DOC)


if __name__ == "__main__":
    main()

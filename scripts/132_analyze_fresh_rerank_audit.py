"""Analyze the P1 fresh-claim blind audit of Rerank-Repair (50 of the 69
remaining cited claims; 42 changed, 8 unchanged).

Inputs:
  results/gpu_upgrade/rerank_repair/fresh_audit_sample.json  (server-only)
  research/cra_pilot/data/human_audit_rerank_fresh.csv       (filled export)
  results/gpu_upgrade/rerank_repair/selected_per_claim.jsonl (actions)
Output:
  results/gpu_upgrade/rerank_repair/fresh_audit_results.json
  research/gpu_upgrade/docs/RERANK_REPAIR_FRESH_AUDIT.md
"""
from __future__ import annotations

import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/gpu_upgrade/rerank_repair"
SAMPLE = RDIR / "fresh_audit_sample.json"
AUDIT = ROOT / "research/cra_pilot/data/human_audit_rerank_fresh.csv"
SELECTED = RDIR / "selected_per_claim.jsonl"
B_COND = RDIR / "b_conditions.json"
B_AUDIT = ROOT / "research/cra_pilot/data/human_audit_rerank_b.csv"
B_ORIG = ROOT / "research/cra_pilot/data/human_audit_b.csv"
OUT = RDIR / "fresh_audit_results.json"
DOC = ROOT / "research/gpu_upgrade/docs/RERANK_REPAIR_FRESH_AUDIT.md"


def load_jsonl(path: Path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def mcnemar_exact(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


def boot_ci(vals, n_boot=2000, seed=42):
    rng = random.Random(seed)
    n = len(vals)
    out = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        out.append(sum(vals[i] for i in idx) / n)
    out.sort()
    return [round(out[int(0.025 * n_boot)], 4), round(out[int(0.975 * n_boot) - 1], 4)]


def summarize(rs: list[dict]) -> dict:
    n = len(rs)
    def k(key):
        return sum(1 for r in rs if r[key])
    ost, cst = k("orig_strict"), k("cand_strict")
    oln, cln = k("orig_lenient"), k("cand_lenient")
    osp, csp = k("orig_strict_pres"), k("cand_strict_pres")
    fix = sum(1 for r in rs if (not r["orig_strict"]) and r["cand_strict"])
    brk = sum(1 for r in rs if r["orig_strict"] and (not r["cand_strict"]))
    fix_sp = sum(1 for r in rs if (not r["orig_strict_pres"]) and r["cand_strict_pres"])
    brk_sp = sum(1 for r in rs if r["orig_strict_pres"] and (not r["cand_strict_pres"]))
    return {
        "n": n,
        "original_strict": ost, "primary_strict": cst,
        "original_strict_rate": round(ost / max(n, 1), 4),
        "primary_strict_rate": round(cst / max(n, 1), 4),
        "delta_strict_pp": round(100 * (cst - ost) / max(n, 1), 1),
        "strict_fix": fix, "strict_broken": brk, "mcnemar_p": round(mcnemar_exact(brk, fix), 5),
        "strict_ci": boot_ci([int(r["cand_strict"]) - int(r["orig_strict"]) for r in rs]),
        "original_lenient": oln, "primary_lenient": cln,
        "original_lenient_rate": round(oln / max(n, 1), 4),
        "primary_lenient_rate": round(cln / max(n, 1), 4),
        "original_strict_pres": osp, "primary_strict_pres": csp,
        "original_strict_pres_rate": round(osp / max(n, 1), 4),
        "primary_strict_pres_rate": round(csp / max(n, 1), 4),
        "fix_strict_pres": fix_sp, "broken_strict_pres": brk_sp,
        "strict_pres_ci": boot_ci([int(r["cand_strict_pres"]) - int(r["orig_strict_pres"]) for r in rs]),
    }


def load_b_records() -> list[dict]:
    """Rebuild per-claim original/primary records for the earlier B audit."""
    cond = json.loads(B_COND.read_text(encoding="utf-8"))["conditions"]
    prim = {int(r["claim_id"]): r for r in cond if r["selector"] == "primary_rerank"}
    orig_lab = {int(r["claim_id"]): (r.get("human_support") or "").strip().lower()
                for r in csv.DictReader(open(B_ORIG, encoding="utf-8-sig"))
                if r["version"] == "original"}
    aud = {}
    for r in csv.DictReader(open(B_AUDIT, encoding="utf-8-sig")):
        aud[(int(r["claim_id"]), r["cand_id"])] = {
            "support": (r.get("human_support") or "").strip().lower(),
            "preserved": (r.get("human_preserved") or "").strip().lower(),
        }
    recs = []
    for cid in sorted(orig_lab):
        p = prim[cid]; o = orig_lab[cid]
        if p["is_change"]:
            lab = aud[(cid, p["cand_id"])]
            cand_s, preserved = lab["support"], lab["preserved"] == "yes"
        else:
            cand_s, preserved = o, True
        recs.append({
            "claim_id": cid, "category": p.get("category", ""), "changed": bool(p["is_change"]),
            "action": p.get("action", "original") if p["is_change"] else "original",
            "original_support": o, "primary_support": cand_s, "preserved": preserved,
            "orig_strict": o == "yes", "cand_strict": cand_s == "yes",
            "orig_lenient": o in ("yes", "partial"), "cand_lenient": cand_s in ("yes", "partial"),
            "orig_strict_pres": o == "yes", "cand_strict_pres": cand_s == "yes" and preserved,
        })
    return recs


def main() -> None:
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    items = {int(it["claim_id"]): it for it in sample["items"]}
    rows = list(csv.DictReader(open(AUDIT, encoding="utf-8-sig")))
    audit = {int(r["claim_id"]): r for r in rows}
    assert len(audit) == len(rows) == len(items) == 50, (len(audit), len(rows), len(items))
    assert set(audit) == set(items), (set(items) - set(audit), set(audit) - set(items))
    actions = {int(r["claim_id"]): r for r in load_jsonl(SELECTED)}

    recs = []
    for cid in sorted(items):
        it = items[cid]
        r = audit[cid]
        # Validate transcription against hidden sample mapping.
        assert r["changed"] == str(bool(it["changed"])).lower()
        assert r["a_is_original"] == str(bool(it["a_is_original"])).lower()
        A, B = it["versions"]["A"], it["versions"]["B"]
        assert r["claim_A"].strip() == A["claim"].strip(), (cid, "A claim mismatch")
        assert [x for x in r["ids_A"].split("|") if x] == [str(x) for x in A["review_ids"]], (cid, "A ids mismatch")
        if B is not None:
            assert r["claim_B"].strip() == B["claim"].strip(), (cid, "B claim mismatch")
            assert [x for x in r["ids_B"].split("|") if x] == [str(x) for x in B["review_ids"]], (cid, "B ids mismatch")
        else:
            assert not r["claim_B"].strip() and not r["ids_B"].strip()
        if not it["changed"]:
            assert r["human_support_A"] in ("yes", "partial", "no")
            orig_s = cand_s = r["human_support_A"]
            preserved = True
        else:
            assert r["human_support_A"] in ("yes", "partial", "no")
            assert r["human_support_B"] in ("yes", "partial", "no")
            assert r["human_preserved_pair"] in ("yes", "no")
            if it["a_is_original"]:
                orig_s, cand_s = r["human_support_A"], r["human_support_B"]
            else:
                orig_s, cand_s = r["human_support_B"], r["human_support_A"]
            preserved = r["human_preserved_pair"] == "yes"
        recs.append({
            "claim_id": cid, "category": it["category"], "changed": bool(it["changed"]),
            "action": actions[cid]["primary"].get("action", "original") if it["changed"] else "original",
            "original_support": orig_s, "primary_support": cand_s,
            "preserved": preserved,
            "orig_strict": orig_s == "yes", "cand_strict": cand_s == "yes",
            "orig_lenient": orig_s in ("yes", "partial"), "cand_lenient": cand_s in ("yes", "partial"),
            "orig_strict_pres": orig_s == "yes",
            "cand_strict_pres": cand_s == "yes" and preserved,
        })

    changed = [r for r in recs if r["changed"]]
    unchanged = [r for r in recs if not r["changed"]]
    by_orig = {}
    for lab in ("yes", "partial", "no"):
        sub = [r for r in recs if r["original_support"] == lab]
        if sub:
            by_orig[lab] = summarize(sub)
    by_action = {}
    for act in sorted({r["action"] for r in changed}):
        sub = [r for r in changed if r["action"] == act]
        by_action[act] = summarize(sub)
    preserved_rate = round(sum(1 for r in changed if r["preserved"]) / max(len(changed), 1), 4)
    b_recs = load_b_records()
    combined_recs = b_recs + recs
    combined = summarize(combined_recs)
    out = {
        "meta": {
            "n_sampled": len(recs), "n_changed": len(changed), "n_unchanged": len(unchanged),
            "n_remaining": sample["meta"]["n_remaining"], "seed": sample["meta"]["seed"],
            "protocol": "Fresh 50 of 69 remaining cited claims; both original and primary Rerank-Repair output were audited blind as A/B for changed claims; unchanged claims reuse one label.",
            "note": "Same annotator; held-out split not used in prior human audits, but not a new corpus.",
        },
        "overall": summarize(recs),
        "changed_only": summarize(changed),
        "unchanged_only": summarize(unchanged),
        "combined_B_plus_fresh": combined,
        "by_original_support": by_orig,
        "by_action_changed": by_action,
        "changed_preserved_rate": preserved_rate,
        "label_distributions": {
            "original_support": dict(Counter(r["original_support"] for r in recs)),
            "primary_support": dict(Counter(r["primary_support"] for r in recs)),
            "changed_original": dict(Counter(r["original_support"] for r in changed)),
            "changed_primary": dict(Counter(r["primary_support"] for r in changed)),
            "changed_preserved": dict(Counter(r["preserved"] for r in changed)),
        },
        "rows": recs,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    ov, ch = out["overall"], out["changed_only"]
    cb = out["combined_B_plus_fresh"]
    lines = [
        "# Rerank-Repair 新鲜 claim 盲审（P1：50/69 条未人审 claim）",
        "",
        "日期：2026-12-15 · 样本：从未参与此前 A/B 人审的 69 条 cited claim 中分层抽 50 条（seed=20261216）；"
        f"其中 42 条 primary 改动、8 条未改动。改动 claim 的 original 与 primary 以 A/B 盲版本同时盲审；未改动复用同一标签。",
        "",
        "## 主结果（fresh 50）",
        "",
        "| 方法 | strict（yes） | lenient（yes+partial） | strict yes & preserved | strict fix / broken | McNemar p | strict Δ 95% CI |",
        "|---|---|---|---|---|---|---|",
        f"| original | {ov['original_strict']}/50 = {100*ov['original_strict_rate']:.1f}% | {100*ov['original_lenient_rate']:.1f}% | {100*ov['original_strict_pres_rate']:.1f}% | — | — | — |",
        f"| primary_rerank | {ov['primary_strict']}/50 = {100*ov['primary_strict_rate']:.1f}% | {100*ov['primary_lenient_rate']:.1f}% | {100*ov['primary_strict_pres_rate']:.1f}% | {ov['strict_fix']} / {ov['strict_broken']} | {ov['mcnemar_p']} | {ov['delta_strict_pp']:+.1f}pp [{100*ov['strict_ci'][0]:+.1f}, {100*ov['strict_ci'][1]:+.1f}]pp |",
        "",
        f"- **overall**：strict {100*ov['original_strict_rate']:.1f}% → {100*ov['primary_strict_rate']:.1f}%（Δ {ov['delta_strict_pp']:+.1f}pp；{ov['strict_fix']} 修复 / {ov['strict_broken']} 退化；McNemar p={ov['mcnemar_p']}；bootstrap CI [{ov['strict_ci'][0]:.4f}, {ov['strict_ci'][1]:.4f}]）。",
        f"- **strict yes & preserved**：{100*ov['original_strict_pres_rate']:.1f}% → {100*ov['primary_strict_pres_rate']:.1f}%（fix/break {ov['fix_strict_pres']}/{ov['broken_strict_pres']}）；lenient {100*ov['original_lenient_rate']:.1f}% → {100*ov['primary_lenient_rate']:.1f}%。",
        f"- **改动子集（n=42）**：strict {100*ch['original_strict_rate']:.1f}% → {100*ch['primary_strict_rate']:.1f}%（Δ {ch['delta_strict_pp']:+.1f}pp；{ch['strict_fix']} 修复 / {ch['strict_broken']} 退化；p={ch['mcnemar_p']}）；preserved {sum(1 for r in changed if r['preserved'])}/{len(changed)} = {100*preserved_rate:.1f}%。",
        f"- 标签分布：original {out['label_distributions']['original_support']}；primary {out['label_distributions']['primary_support']}；改动子集 original {out['label_distributions']['changed_original']}，primary {out['label_distributions']['changed_primary']}。",
        "",
        "## 按原始人审标签",
        "",
        "| 原始 | n | original strict | primary strict | fix / broken | p |",
        "|---|---|---|---|---|---|",
    ]
    for lab in ("yes", "partial", "no"):
        if lab in by_orig:
            s = by_orig[lab]
            lines.append(f"| {lab} | {s['n']} | {100*s['original_strict_rate']:.1f}% | {100*s['primary_strict_rate']:.1f}% | {s['strict_fix']} / {s['strict_broken']} | {s['mcnemar_p']} |")
    lines += ["", "## 按动作（changed only）", "", "| 动作 | n | original strict | primary strict | fix / broken | preserved |", "|---|---|---|---|---|---|"]
    for act, s in by_action.items():
        sub = [r for r in changed if r["action"] == act]
        pres = sum(1 for r in sub if r["preserved"]) / max(len(sub), 1)
        lines.append(f"| {act} | {s['n']} | {100*s['original_strict_rate']:.1f}% | {100*s['primary_strict_rate']:.1f}% | {s['strict_fix']} / {s['strict_broken']} | {100*pres:.1f}% |")
    lines += [
        "",
        "## 合并 B + fresh（汇总，n=100；不是新的预注册主分析）",
        "",
        f"- strict：{cb['original_strict']}/100 = {100*cb['original_strict_rate']:.1f}% → {cb['primary_strict']}/100 = {100*cb['primary_strict_rate']:.1f}%（Δ {cb['delta_strict_pp']:+.1f}pp；{cb['strict_fix']} 修复 / {cb['strict_broken']} 退化；McNemar p={cb['mcnemar_p']}；claim bootstrap CI [{cb['strict_ci'][0]:.4f}, {cb['strict_ci'][1]:.4f}]）。",
        f"- strict yes & preserved：{100*cb['original_strict_pres_rate']:.1f}% → {100*cb['primary_strict_pres_rate']:.1f}%（fix/break {cb['fix_strict_pres']}/{cb['broken_strict_pres']}）；lenient {100*cb['original_lenient_rate']:.1f}% → {100*cb['primary_lenient_rate']:.1f}%。",
        "",
        "## 解读",
        "",
        f"- 在此前未人审的 50 条剩余 claim 上，预注册 primary selector 的 human strict 为 {100*ov['primary_strict_rate']:.1f}%，相对 original {100*ov['original_strict_rate']:.1f}% 变化 {ov['delta_strict_pp']:+.1f}pp（{ov['strict_fix']} 修复 / {ov['strict_broken']} 退化）；strict & preserved 为 {100*ov['primary_strict_pres_rate']:.1f}%，与 original 持平。",
        f"- 与 B 盲审（56.0%→64.0%，+8pp，4/0，p=0.125）不同，fresh 复验仅 +2.0pp（3/2，p=1.0）；合并 B+fresh 也只有 +5.0pp（7/2，p=0.18），strict&preserved 仅 +2pp（6/4）。因此 **B 的 +8pp 未能独立复现**，只能报告为小样本方向性信号，不应单独引用 +8pp。",
        f"- 子集差异：fresh 原 strict 支持率 78.0%（39/50）远高于 B 的 56.0%，原 partial 只有 11 条；primary 在 11 条原 partial 上修好 3 条（27.3%），主要收益仍来自 ce_add（16 条，11→14，+18.8pp，3 修复/0 退化），but add_cite/existing_recite 有退化。",
        "- 局限：50 条样本、同一标注者；这是此前未人审的 held-out 子集而非全新 corpus；每批 n 小，CI 很宽，不能据此宣称 Rerank-Repair 稳定有效或无效。",
        "",
    ]
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps({"overall": ov, "changed_only": ch, "combined_B_plus_fresh": cb,
                      "by_original_support": by_orig, "by_action_changed": by_action,
                      "changed_preserved_rate": preserved_rate,
                      "labels": out["label_distributions"]}, ensure_ascii=False, indent=2))
    print("wrote", OUT, DOC)


if __name__ == "__main__":
    main()

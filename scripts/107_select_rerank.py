"""Rerank-Repair step 3: drift guards, selector variants, and selection summary.

All 169 claims have an original candidate and a scored candidate pool (1081
candidates).  Selection is done per claim; original is always available and
wins ties.  No human labels are used for selection here (human audit comes next).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/gpu_upgrade/rerank_repair"
SCORED = RDIR / "scored_candidates.jsonl"
CLAIMS = ROOT / "research/cra_pilot/data/claims.jsonl"
OUT_SUMMARY = RDIR / "selection_summary.json"
OUT_SELECTED = RDIR / "selected_per_claim.jsonl"
AUDIT_SAMPLE = RDIR / "audit_candidates_pool.json"

ASPECT_KEYWORDS = {
    "quality": ["质量", "做工", "耐用", "材质", "品质", "结实", "破损", "坏了", "功能", "性能", "效果"],
    "price": ["价格", "价钱", "贵", "便宜", "性价比", "划算", "值", "优惠", "折扣", "费用"],
    "logistics": ["物流", "快递", "发货", "送货", "配送", "包装", "到货", "运输", "配送时间", "发货速度"],
    "service": ["客服", "服务", "售后", "态度", "退货", "换货", "退款"],
    "appearance": ["外观", "颜值", "设计", "颜色", "好看", "漂亮", "款式", "画面", "版面", "装帧"],
    "authenticity": ["正品", "真伪", "假货", "假冒", "盗版", "山寨"],
    "experience": ["体验", "使用", "好用", "易用", "口感", "舒服", "满意", "味道", "阅读"],
    "OTHER": ["赠品", "尺码", "大小", "配件", "内容"],
}
STRONG_TERMS = ["大多数", "多数", "大部分", "主要", "普遍", "全部", "所有", "总是", "一直",
                "都很", "非常", "十分", "明显", "显著", "较高", "很高", "严重", "完全",
                "必然", "很多", "大量", "广泛", "整体"]
WEAK_TERMS = ["部分", "一些", "少数", "个别", "偶尔", "有时", "可能", "或许", "某些",
              "一般", "有点", "略微", "稍微"]
SINGLE_SHOT_ACTIONS = ("existing_rewrite", "existing_recite")


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def load_csv_ids(path: Path) -> set[int]:
    import csv
    with open(path, encoding="utf-8-sig") as f:
        return {int(r["claim_id"]) for r in csv.DictReader(f)}


def norm(s: str) -> str:
    return re.sub(r"\s+", "", s or "")


def aspect_set(claim: str) -> set[str]:
    return {a for a, kws in ASPECT_KEYWORDS.items() if any(k in claim for k in kws)}


def number_tokens(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?%?", text or ""))


def strength_sets(text: str):
    return ({w for w in STRONG_TERMS if w in text}, {w for w in WEAK_TERMS if w in text})


def drift(orig_claim: str, orig_ids: list[str], cand_claim: str, cand_ids: list[str]) -> dict:
    oa, ca = aspect_set(orig_claim), aspect_set(cand_claim)
    on, cn = number_tokens(orig_claim), number_tokens(cand_claim)
    os_, ow = strength_sets(orig_claim)
    cs, cw = strength_sets(cand_claim)
    strong_dropped = sorted(os_ - cs)
    strong_added = sorted(cs - os_)
    added_weak = sorted(cw - ow) if not ow else []
    weakening = bool(strong_dropped) or (not ow and bool(cw))
    strengthening = bool(strong_added)
    len_ratio = len(cand_claim) / max(len(orig_claim), 1)
    aspect_ok = (oa == ca)
    numbers_ok = (on == cn)
    return {
        "aspect_orig": sorted(oa), "aspect_cand": sorted(ca),
        "aspect_jaccard": round(len(oa & ca) / max(len(oa | ca), 1), 4) if (oa or ca) else 1.0,
        "aspect_ok": aspect_ok,
        "numbers_orig": sorted(on), "numbers_cand": sorted(cn),
        "numbers_ok": numbers_ok,
        "strong_dropped": strong_dropped, "strong_added": strong_added,
        "added_weak": added_weak, "weakening": weakening, "strengthening": strengthening,
        "len_orig": len(orig_claim), "len_cand": len(cand_claim),
        "len_ratio": round(len_ratio, 4),
        "guard_pass": bool(aspect_ok and numbers_ok and not weakening and not strengthening
                           and 0.70 <= len_ratio <= 1.35),
    }


def is_change(orig: dict, cand: dict) -> bool:
    return (norm(cand.get("claim", "")) != norm(orig.get("claim", "")) or
            sorted(cand.get("review_ids", [])) != sorted(orig.get("review_ids", [])))


def pick_selector(cands: list[dict], selector: str) -> dict:
    orig = next(c for c in cands if c.get("action") == "original")
    if selector == "original":
        return orig
    if selector == "single_shot":
        for a in SINGLE_SHOT_ACTIONS:
            for c in cands:
                if c.get("action") == a:
                    return c
        return orig
    if selector == "ce_add":
        for c in cands:
            if c.get("action") == "ce_add":
                return c
        return orig
    guarded = [c for c in cands if c.get("_drift", {}).get("guard_pass")]
    if orig not in guarded:
        guarded.append(orig)
    if selector == "unconstrained_ce":
        pool = list(cands)
    else:
        pool = guarded

    def key_views(c):
        q = 1.0 if c.get("qwen_supported") else 0.0
        ce = float(c.get("ce_mean", 0.0))
        th = float(c.get("three_p_yes", 0.0))
        return q, ce, th

    def score(c):
        q, ce, th = key_views(c)
        if selector == "primary_rerank":
            return min(q, ce, th)
        if selector == "min_ce_min_3c":
            return min(q, float(c.get("ce_min", 0.0)), th)
        if selector == "uwo":
            import statistics
            vals = [q, ce, th]
            return sum(vals) / 3 - 0.5 * statistics.pstdev(vals)
        if selector == "qwen_argmax":
            return (q, ce + th)
        if selector == "ce_argmax":
            return ce
        if selector == "three_argmax":
            return th
        if selector == "unconstrained_ce":
            return ce
        raise ValueError(selector)

    scored = [(c, score(c)) for c in pool]
    best_sc = max(s for _, s in scored)
    best = [c for c, s in scored if s == best_sc]
    # Prefer original on exact score ties.
    for c in best:
        if c.get("action") == "original":
            return orig
    # Deterministic tie-break by CE, 3C, shorter length drift.
    best.sort(key=lambda c: (-float(c.get("ce_mean", 0.0)),
                             -float(c.get("three_p_yes", 0.0)),
                             abs(float(c.get("_drift", {}).get("len_ratio", 1.0)) - 1.0),
                             c.get("cand_id", "")))
    return best[0]


def summarize_selector(rows: list[dict], selector: str) -> dict:
    picks = []
    for r in rows:
        orig = next(c for c in r["candidates"] if c.get("action") == "original")
        sel = pick_selector(r["candidates"], selector)
        dr = sel.get("_drift", {})
        picks.append({
            "claim_id": r["claim_id"], "cand_id": sel.get("cand_id"),
            "action": sel.get("action"), "is_change": is_change(orig, sel),
            "claim": sel.get("claim", ""), "review_ids": sel.get("review_ids", []),
            "qwen_supported": bool(sel.get("qwen_supported")), "ce_mean": sel.get("ce_mean"),
            "ce_min": sel.get("ce_min"), "three_p_yes": sel.get("three_p_yes"),
            "three_expected": sel.get("three_expected"), "guard_pass": dr.get("guard_pass"),
            "weakening": dr.get("weakening"), "strengthening": dr.get("strengthening"),
            "aspect_ok": dr.get("aspect_ok"), "numbers_ok": dr.get("numbers_ok"),
            "len_ratio": dr.get("len_ratio"), "reason": sel.get("reason", ""),
            "original_action": orig.get("action"),
        })
    changed = [p for p in picks if p["is_change"]]
    n = len(picks)
    out = {
        "n_claims": n,
        "n_changed": len(changed),
        "change_rate": round(len(changed) / max(n, 1), 4),
        "changed_action_counts": dict(Counter(p["action"] for p in changed)),
        "changed_guard_violations": sum(1 for p in changed if not p["guard_pass"]),
        "changed_weakening": sum(1 for p in changed if p["weakening"]),
        "changed_strengthening": sum(1 for p in changed if p["strengthening"]),
        "changed_aspect_fail": sum(1 for p in changed if not p["aspect_ok"]),
        "changed_numbers_fail": sum(1 for p in changed if not p["numbers_ok"]),
        "mean_len_ratio_changed": round(sum(p["len_ratio"] for p in changed) / len(changed), 4) if changed else None,
        "selected_qwen_supported_all": round(sum(1 for p in picks if p["qwen_supported"]) / max(n, 1), 4),
        "selected_qwen_supported_changed": round(sum(1 for p in changed if p["qwen_supported"]) / len(changed), 4) if changed else None,
        "selected_ce_mean_all": round(sum(p["ce_mean"] for p in picks) / max(n, 1), 4),
        "selected_ce_mean_changed": round(sum(p["ce_mean"] for p in changed) / len(changed), 4) if changed else None,
        "selected_three_yes_all": round(sum(p["three_p_yes"] for p in picks) / max(n, 1), 4),
        "selected_three_yes_changed": round(sum(p["three_p_yes"] for p in changed) / len(changed), 4) if changed else None,
        "picks": picks,
    }
    return out


def main() -> None:
    claims_list = load_jsonl(CLAIMS)
    claim_meta = {int(c["claim_id"]): c for c in claims_list}
    cands_all = load_jsonl(SCORED)
    by_claim = defaultdict(list)
    for c in cands_all:
        by_claim[int(c["claim_id"])].append(c)
    for cid, cs in by_claim.items():
        orig = next(x for x in cs if x.get("action") == "original")
        for x in cs:
            x["_drift"] = drift(orig["claim"], orig["review_ids"], x["claim"], x["review_ids"])
    rows = [{"claim_id": cid, "claim": claim_meta[cid]["claim"],
             "original_ids": claim_meta[cid]["cited_ids"],
             "candidates": by_claim[cid]} for cid in sorted(claim_meta)]

    audited = load_csv_ids(ROOT / "research/cra_pilot/data/human_audit.csv") | \
        load_csv_ids(ROOT / "research/cra_pilot/data/human_audit_b.csv")
    remaining_ids = {cid for cid in claim_meta if cid not in audited}
    rows_remaining = [r for r in rows if r["claim_id"] in remaining_ids]

    selectors = ["original", "ce_add", "single_shot", "primary_rerank", "min_ce_min_3c",
                 "uwo", "qwen_argmax", "ce_argmax", "three_argmax", "unconstrained_ce"]
    summary = {"n_all": len(rows), "n_remaining": len(rows_remaining),
               "audited_ids": len(audited), "all": {}, "remaining": {}}
    for scope, rs in [("all", rows), ("remaining", rows_remaining)]:
        for sel in selectors:
            s = summarize_selector(rs, sel)
            summary[scope][sel] = {k: v for k, v in s.items() if k != "picks"}
    # Save selected rows (all + remaining flags) for primary and baselines.
    selected_out = []
    for r in rows:
        primary = pick_selector(r["candidates"], "primary_rerank")
        single = pick_selector(r["candidates"], "single_shot")
        orig = next(c for c in r["candidates"] if c.get("action") == "original")
        selected_out.append({
            "claim_id": r["claim_id"], "category": claim_meta[r["claim_id"]].get("category", ""),
            "is_remaining": r["claim_id"] in remaining_ids,
            "original": {"claim": orig["claim"], "review_ids": orig["review_ids"],
                         "qwen_supported": orig.get("qwen_supported"),
                         "ce_mean": orig.get("ce_mean"), "three_p_yes": orig.get("three_p_yes")},
            "primary": {k: primary.get(k) for k in ["cand_id", "action", "claim", "review_ids",
                                                    "qwen_supported", "ce_mean", "ce_min",
                                                    "three_p_yes", "three_expected", "reason"]},
            "primary_is_change": is_change(orig, primary),
            "primary_drift": primary.get("_drift"),
            "single_shot": {k: single.get(k) for k in ["cand_id", "action", "claim", "review_ids",
                                                       "qwen_supported", "ce_mean", "three_p_yes",
                                                       "reason"]},
            "single_shot_is_change": is_change(orig, single),
            "single_shot_drift": single.get("_drift"),
        })
    OUT_SELECTED.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in selected_out) + "\n",
                            encoding="utf-8")
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k in ("n_all", "n_remaining", "audited_ids")},
                     ensure_ascii=False))
    for scope in ["all", "remaining"]:
        print(f"== {scope}")
        for sel in selectors:
            s = summary[scope][sel]
            print(f"  {sel:18s} changed={s['n_changed']:3d}/{s['n_claims']:3d} "
                  f"guard_viol={s['changed_guard_violations']:2d} "
                  f"weakening={s['changed_weakening']:2d} "
                  f"qwen_sup_all={s['selected_qwen_supported_all']:.3f} "
                  f"ce={s['selected_ce_mean_all']:.3f} 3c={s['selected_three_yes_all']:.3f} "
                  f"actions={s['changed_action_counts']}")
    print("wrote", OUT_SUMMARY, OUT_SELECTED)


if __name__ == "__main__":
    main()

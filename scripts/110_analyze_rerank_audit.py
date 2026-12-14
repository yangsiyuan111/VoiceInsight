"""Analyze the Rerank-Repair blind human audit on audit B (50 claims).

Reads:
  results/gpu_upgrade/rerank_repair/b_conditions.json
  research/cra_pilot/data/human_audit_rerank_b.csv (new labels, 85 judgments)
  research/cra_pilot/data/human_audit_b.csv (original human labels for all 50)

Outputs:
  results/gpu_upgrade/rerank_repair/rerank_audit_results.json
  research/gpu_upgrade/docs/RERANK_REPAIR_AUDIT.md
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/gpu_upgrade/rerank_repair"
COND = RDIR / "b_conditions.json"
AUDIT = ROOT / "research/cra_pilot/data/human_audit_rerank_b.csv"
HUMAN_B = ROOT / "research/cra_pilot/data/human_audit_b.csv"
OUT_JSON = RDIR / "rerank_audit_results.json"
OUT_DOC = ROOT / "research/gpu_upgrade/docs/RERANK_REPAIR_AUDIT.md"

SELECTORS = ["original", "primary_rerank", "single_shot", "ce_argmax"]
LABEL_POS = {"yes", "partial", "no"}


def load_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def binom_p_two_sided(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    # exact two-sided McNemar p: sum over k <= min(b,c) in Bin(n, 0.5), x2
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def mcnemar(y0: list[bool], y1: list[bool]) -> dict:
    b = sum(1 for a, c in zip(y0, y1) if a and not c)  # old true, new false (break)
    c = sum(1 for a, c in zip(y0, y1) if not a and c)  # old false, new true (fix)
    return {"fixed": c, "broken": b, "net": c - b, "n_discordant": b + c,
            "p_exact": round(binom_p_two_sided(b, c), 4)}


def bootstrap_ci(vals_new: list[float], vals_old: list[float], groups: list[int],
                 n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired claim-level bootstrap of Δ = mean(new)-mean(old)."""
    rng = random.Random(seed)
    uniq = sorted(set(groups))
    by_g = defaultdict(list)
    for i, g in enumerate(groups):
        by_g[g].append(i)
    diffs = []
    for _ in range(n_boot):
        pick = [rng.choice(uniq) for _ in range(len(uniq))]
        idx = [i for g in pick for i in by_g[g]]
        diffs.append(sum(vals_new[i] - vals_old[i] for i in idx) / len(idx))
    diffs.sort()
    point = sum(vals_new) / len(vals_new) - sum(vals_old) / len(vals_old)
    lo = diffs[int(0.025 * (n_boot - 1))]
    hi = diffs[int(0.975 * (n_boot - 1))]
    return {"delta": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)], "n_boot": n_boot}


def pct(k, n):
    return round(k / n, 4) if n else None


def main() -> None:
    cond = json.loads(COND.read_text(encoding="utf-8"))["conditions"]
    audit_rows = load_csv(AUDIT)
    orig_rows = {int(r["claim_id"]): (r.get("human_support") or "").strip().lower()
                 for r in load_csv(HUMAN_B) if r["version"] == "original"}
    b_ids = sorted(orig_rows)

    audit_map = {}
    audit_by_content = {}
    for r in audit_rows:
        key = (int(r["claim_id"]), r["cand_id"])
        assert key not in audit_map, key
        lab = {
            "support": (r.get("human_support") or "").strip().lower(),
            "preserved": (r.get("human_preserved") or "").strip().lower(),
            "notes": r.get("notes", ""),
        }
        audit_map[key] = lab
        claim_norm = "".join((r.get("claim") or "").split())
        ids = tuple(sorted(x for x in (r.get("review_ids") or "").split("|") if x))
        audit_by_content[(int(r["claim_id"]), claim_norm, ids)] = lab
    missing = [r for r in audit_rows
               if (r.get("human_support") or "").strip().lower() not in LABEL_POS
               or (r.get("human_preserved") or "").strip().lower() not in ("yes", "no")]
    print("audit rows", len(audit_rows), "bad labels", len(missing), flush=True)

    cond_by = defaultdict(dict)
    for r in cond:
        cond_by[int(r["claim_id"])][r["selector"]] = r

    # Per-claim per-selector resolved labels.
    resolved = {}
    for cid in b_ids:
        for sel in SELECTORS:
            if sel == "original":
                sup = orig_rows[cid]
                resolved[(cid, sel)] = {
                    "support": sup, "preserved": "yes", "is_change": False,
                    "cand_id": f"{cid}:original", "action": "original",
                    "qwen_supported": None, "ce_mean": None, "three_p_yes": None,
                    "guard_pass": True,
                }
                continue
            r = cond_by[cid][sel]
            if not r["is_change"]:
                sup = orig_rows[cid]
                resolved[(cid, sel)] = {
                    "support": sup, "preserved": "yes", "is_change": False,
                    "cand_id": r["cand_id"], "action": r["action"],
                    "qwen_supported": r["qwen_supported"], "ce_mean": r["ce_mean"],
                    "three_p_yes": r["three_p_yes"], "guard_pass": r["guard_pass"],
                }
            else:
                key = (cid, r["cand_id"])
                claim_norm = "".join((r.get("claim") or "").split())
                ids = tuple(sorted(str(x) for x in r.get("review_ids", [])))
                lab = audit_map.get(key) or audit_by_content.get((cid, claim_norm, ids))
                if lab is None:
                    raise KeyError(f"missing audit label for {key} / content")
                lab = dict(lab)
                resolved[(cid, sel)] = {
                    "support": lab["support"], "preserved": lab["preserved"],
                    "is_change": True, "cand_id": r["cand_id"], "action": r["action"],
                    "qwen_supported": r["qwen_supported"], "ce_mean": r["ce_mean"],
                    "three_p_yes": r["three_p_yes"], "guard_pass": r["guard_pass"],
                    "notes": lab["notes"],
                }

    # Sanity: every changed condition has an audit row with >0 labels.
    for cid in b_ids:
        for sel in SELECTORS[1:]:
            r = cond_by[cid][sel]
            if r["is_change"]:
                assert resolved[(cid, sel)]["support"] in LABEL_POS

    def metric_vectors(sel):
        sup = [resolved[(cid, sel)]["support"] for cid in b_ids]
        pres = [resolved[(cid, sel)]["preserved"] for cid in b_ids]
        strict = [s == "yes" for s in sup]
        lenient = [s in ("yes", "partial") for s in sup]
        strict_pres = [strict[i] and pres[i] == "yes" for i in range(len(b_ids))]
        lenient_pres = [lenient[i] and pres[i] == "yes" for i in range(len(b_ids))]
        return sup, pres, strict, lenient, strict_pres, lenient_pres

    orig_sup, _, orig_strict, orig_lenient, orig_sapp, orig_lapp = metric_vectors("original")
    results = {
        "meta": {
            "n_claims": len(b_ids),
            "n_audit_rows": len(audit_rows),
            "n_audit_claims": len({r["claim_id"] for r in audit_rows}),
            "original_support_counts": dict(Counter(orig_rows[c] for c in b_ids)),
            "conditions": SELECTORS,
            "primary_selector": "primary_rerank",
            "note": "B claims; unchanged conditions reuse original B human label; changed candidates labelled blind via shuffled slots.",
        },
        "selector_metrics": {},
        "paired_vs_original": {},
        "by_original_support": {},
        "by_action": {},
    }

    for sel in SELECTORS:
        sup, pres, strict, lenient, sp, lp = metric_vectors(sel)
        changed_idx = [i for i, cid in enumerate(b_ids) if resolved[(cid, sel)]["is_change"]]
        m = {
            "n": len(b_ids),
            "strict_support": {"k": sum(strict), "n": len(b_ids), "rate": pct(sum(strict), len(b_ids))},
            "lenient_support": {"k": sum(lenient), "n": len(b_ids), "rate": pct(sum(lenient), len(b_ids))},
            "strict_yes_preserved": {"k": sum(sp), "n": len(b_ids), "rate": pct(sum(sp), len(b_ids))},
            "lenient_preserved": {"k": sum(lp), "n": len(b_ids), "rate": pct(sum(lp), len(b_ids))},
            "n_changed": len(changed_idx),
            "changed_preserved_rate": pct(sum(1 for i in changed_idx if pres[i] == "yes"), len(changed_idx)) if changed_idx else None,
            "changed_preserved_no": sum(1 for i in changed_idx if pres[i] == "no"),
            "action_counts": dict(Counter(resolved[(b_ids[i], sel)]["action"] for i in changed_idx)),
            "changed_guard_violations": sum(1 for i in changed_idx if not resolved[(b_ids[i], sel)]["guard_pass"]),
        }
        results["selector_metrics"][sel] = m
        # paired comparisons vs original
        results["paired_vs_original"][sel] = {
            "strict": {**mcnemar(orig_strict, strict),
                       **bootstrap_ci([float(x) for x in strict], [float(x) for x in orig_strict], b_ids)},
            "lenient": {**mcnemar(orig_lenient, lenient),
                        **bootstrap_ci([float(x) for x in lenient], [float(x) for x in orig_lenient], b_ids)},
            "strict_yes_preserved": {**mcnemar(orig_sapp, sp),
                                     **bootstrap_ci([float(x) for x in sp], [float(x) for x in orig_sapp], b_ids)},
        }

    # By original human support stratum.
    for label in ["yes", "partial", "no"]:
        idx = [i for i, cid in enumerate(b_ids) if orig_sup[i] == label]
        if not idx:
            continue
        results["by_original_support"][label] = {"n": len(idx), "selectors": {}}
        for sel in SELECTORS:
            sup, pres, strict, lenient, sp, lp = metric_vectors(sel)
            results["by_original_support"][label]["selectors"][sel] = {
                "strict_rate": pct(sum(strict[i] for i in idx), len(idx)),
                "lenient_rate": pct(sum(lenient[i] for i in idx), len(idx)),
                "strict_yes_preserved_rate": pct(sum(sp[i] for i in idx), len(idx)),
                "n_changed": sum(1 for i in idx if resolved[(b_ids[i], sel)]["is_change"]),
                "preserved_no": sum(1 for i in idx if resolved[(b_ids[i], sel)]["is_change"] and pres[i] == "no"),
            }

    # Primary endpoint: original strict-not-yes subset (partial/no) on all 50 B claims.
    orig_not_yes_idx = [i for i, cid in enumerate(b_ids) if not orig_strict[i]]
    results["primary_endpoint"] = {"n_orig_strict_not_yes": len(orig_not_yes_idx), "selectors": {}}
    for sel in SELECTORS:
        sup, pres, strict, lenient, sp, lp = metric_vectors(sel)
        idx = orig_not_yes_idx
        results["primary_endpoint"]["selectors"][sel] = {
            "n": len(idx),
            "strict_yes": sum(strict[i] for i in idx),
            "strict_yes_rate": pct(sum(strict[i] for i in idx), len(idx)),
            "strict_yes_preserved": sum(sp[i] for i in idx),
            "strict_yes_preserved_rate": pct(sum(sp[i] for i in idx), len(idx)),
            "lenient_rate": pct(sum(lenient[i] for i in idx), len(idx)),
            "n_changed": sum(1 for i in idx if resolved[(b_ids[i], sel)]["is_change"]),
        }

    # By action for each selector (changed only).
    for sel in SELECTORS[1:]:
        by_act = defaultdict(list)
        for i, cid in enumerate(b_ids):
            r = resolved[(cid, sel)]
            if r["is_change"]:
                by_act[r["action"]].append(i)
        results["by_action"][sel] = {}
        for act, idxs in by_act.items():
            sup, pres, strict, lenient, sp, lp = metric_vectors(sel)
            results["by_action"][sel][act] = {
                "n": len(idxs),
                "strict_yes": sum(strict[i] for i in idxs),
                "strict_rate": pct(sum(strict[i] for i in idxs), len(idxs)),
                "lenient_rate": pct(sum(lenient[i] for i in idxs), len(idxs)),
                "strict_yes_preserved_rate": pct(sum(sp[i] for i in idxs), len(idxs)),
                "preserved_no": sum(1 for i in idxs if pres[i] == "no"),
            }

    OUT_JSON.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown summary.
    def row(sel):
        m = results["selector_metrics"][sel]
        po = results["paired_vs_original"][sel]
        pres = ("—" if m["changed_preserved_rate"] is None
                else f"{m['changed_preserved_rate']:.1%}")
        return (f"| {sel} | {m['n_changed']} | {m['strict_support']['k']}/50 = {m['strict_support']['rate']:.1%} | "
                f"{m['lenient_support']['k']}/50 = {m['lenient_support']['rate']:.1%} | "
                f"{m['strict_yes_preserved']['k']}/50 = {m['strict_yes_preserved']['rate']:.1%} | "
                f"{po['strict']['fixed']}/{po['strict']['broken']} (p={po['strict']['p_exact']:.3f}) | "
                f"{pres} |")

    lines = [
        "# Rerank-Repair 盲审结果（B 外部 50 claims，85 个候选判断）\n",
        "设置：B 的 50 条 claim；原 claim 标签来自已有的 B 人审；改动的候选（primary/single_shot/ce_argmax）由你**盲审**（slots 打乱）。"
        "未改动条件复用原 B 标签。3C 特征只在 A 上训练，B 未参与选择器训练。\n",
        "## 主结果\n",
        "| 方法 | 改动 claims | 人审 strict（yes） | 人审 lenient（yes+partial） | strict yes & preserved | strict fix/broken vs 原（McNemar p） | 改动中 preserved 率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for sel in SELECTORS:
        lines.append(row(sel))
    lines += [
        "",
        f"**预注册主选择器 primary_rerank**：strict {results['selector_metrics']['primary_rerank']['strict_support']['k']}/50，"
        f"strict yes & preserved {results['selector_metrics']['primary_rerank']['strict_yes_preserved']['k']}/50；"
        f"相对原 B：strict fix {results['paired_vs_original']['primary_rerank']['strict']['fixed']} / broken "
        f"{results['paired_vs_original']['primary_rerank']['strict']['broken']}，"
        f"p={results['paired_vs_original']['primary_rerank']['strict']['p_exact']:.3f}；"
        f"Δstrict {results['paired_vs_original']['primary_rerank']['strict']['delta']:+.3f} "
        f"(95% claim bootstrap CI {results['paired_vs_original']['primary_rerank']['strict']['ci95']})。\n",
        "## 按原始 human support 拆解：strict 支持率 / strict yes & preserved\n",
        "| 原始人审 | n | " + " | ".join(SELECTORS) + " |",
        "|---|---|---|" + "---|" * (len(SELECTORS) - 1),
    ]
    for label in ["yes", "partial", "no"]:
        if label not in results["by_original_support"]:
            continue
        b = results["by_original_support"][label]
        vals = [f"{b['selectors'][s]['strict_rate']:.2%} / {b['selectors'][s]['strict_yes_preserved_rate']:.2%}" for s in SELECTORS]
        lines.append(f"| {label} | {b['n']} | " + " | ".join(vals) + " |")
    lines += [
        "",
        "## 预注册主端点：原始 strict-not-yes（partial/no）子集\n",
        "| 方法 | n | strict yes | strict yes & preserved | lenient | changed |",
        "|---|---|---|---|---|---|",
    ]
    for sel in SELECTORS:
        x = results["primary_endpoint"]["selectors"][sel]
        lines.append(f"| {sel} | {x['n']} | {x['strict_yes']}/{x['n']} = {x['strict_yes_rate']:.1%} | "
                     f"{x['strict_yes_preserved']}/{x['n']} = {x['strict_yes_preserved_rate']:.1%} | "
                     f"{x['lenient_rate']:.1%} | {x['n_changed']} |")
    lines += [
        "",
        "## 按原始标签分层的细节 / 动作拆解\n",
        f"- 原始 B 标签分布：{results['meta']['original_support_counts']}；原始 strict-not-yes = {len(orig_not_yes_idx)}/50。",
        "- 完整 JSON 含每个 selector 的 fix/broken、bootstrap CI、按动作的 strict/lenient/preserved；见 `rerank_audit_results.json`。",
        "",
        "**解释注意**：这是同一名标注者在同一批 B claim 上的新候选标签（不同候选盲评）；原 claim 标签复用 B 人审；"
        "所以不是随机新 claim 的独立复现，而是对已有人审 claim 的修复候选盲审。",
    ]
    OUT_DOC.parent.mkdir(parents=True, exist_ok=True)
    OUT_DOC.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("wrote", OUT_JSON, OUT_DOC)


if __name__ == "__main__":
    main()

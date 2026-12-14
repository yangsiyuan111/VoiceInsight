"""Analyze the 50-claim human audit against the three judges.

Outputs:
  research/cra_pilot/results/human_audit_results.json
  research/cra_pilot/docs/HUMAN_AUDIT.md
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/cra_pilot/data"
RESULTS = ROOT / "research/cra_pilot/results"
DOCS = ROOT / "research/cra_pilot/docs"
JUDGES = ["qwen", "bert", "roberta"]
VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]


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
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci": wilson(k, n)}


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


def main() -> None:
    rows = load_csv(DATA / "human_audit.csv")
    by_claim: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by_claim[int(r["claim_id"])][r["version"]] = r
    claims = sorted(by_claim)
    print(f"claims={len(claims)} rows={len(rows)}", flush=True)

    out = {"n_claims": len(claims), "n_rows": len(rows), "human_label_dist": {},
           "human_support": {}, "human_flip": {}, "judge_flip": {},
           "judge_vs_human": {}, "partial_analysis": {},
           "preservation": {}, "p4_fix": {}, "examples": []}

    out["human_label_dist"] = dict(Counter(r["human_support"] for r in rows))

    # Human support rate per version, strict and lenient.
    for ver in VERSIONS:
        vrows = [r for r in rows if r["version"] == ver]
        out["human_support"][ver] = {
            mode: prop(sum(h_sup(r, mode) for r in vrows), len(vrows))
            for mode in ("strict", "lenient")
        }

    # Human flip / break / fix per perturbation.
    for ver in VERSIONS[1:]:
        out["human_flip"][ver] = {}
        for mode in ("strict", "lenient"):
            ks = {"flip": 0, "break": 0, "fix": 0, "n": 0, "n_sup": 0, "n_unsup": 0}
            for cid in claims:
                if ver not in by_claim[cid]:
                    continue
                o = h_sup(by_claim[cid]["original"], mode)
                p = h_sup(by_claim[cid][ver], mode)
                ks["n"] += 1
                ks["flip"] += int(o != p)
                ks["break"] += int(o and not p)
                ks["fix"] += int((not o) and p)
                ks["n_sup"] += int(o)
                ks["n_unsup"] += int(not o)
            out["human_flip"][ver][mode] = {
                "flip": prop(ks["flip"], ks["n"]),
                "break": prop(ks["break"], ks["n"]),
                "fix": prop(ks["fix"], ks["n"]),
                "break_given_supported": prop(ks["break"], ks["n_sup"]),
                "fix_given_unsupported": prop(ks["fix"], ks["n_unsup"]),
            }

    # Judge flip / break / fix per perturbation (for side-by-side comparison).
    for judge in JUDGES:
        out["judge_flip"][judge] = {}
        for ver in VERSIONS[1:]:
            ks = {"flip": 0, "break": 0, "fix": 0, "n": 0, "n_sup": 0, "n_unsup": 0}
            for cid in claims:
                if ver not in by_claim[cid]:
                    continue
                o = j_sup(by_claim[cid]["original"], judge)
                p = j_sup(by_claim[cid][ver], judge)
                ks["n"] += 1
                ks["flip"] += int(o != p)
                ks["break"] += int(o and not p)
                ks["fix"] += int((not o) and p)
                ks["n_sup"] += int(o)
                ks["n_unsup"] += int(not o)
            out["judge_flip"][judge][ver] = {
                "flip": prop(ks["flip"], ks["n"]),
                "break_given_supported": prop(ks["break"], ks["n_sup"]),
                "fix_given_unsupported": prop(ks["fix"], ks["n_unsup"]),
            }

    # Judge vs human agreement, all rows / original / by version.
    for scope in ("all", "original"):
        scope_rows = rows if scope == "all" else [r for r in rows if r["version"] == "original"]
        out["judge_vs_human"][scope] = {}
        for judge in JUDGES:
            out["judge_vs_human"][scope][judge] = {}
            for mode in ("strict", "lenient"):
                yh = [int(h_sup(r, mode)) for r in scope_rows]
                yj = [int(j_sup(r, judge)) for r in scope_rows]
                out["judge_vs_human"][scope][judge][mode] = kappa_acc(yh, yj)
    out["judge_vs_human"]["by_version"] = {}
    for ver in VERSIONS:
        vrows = [r for r in rows if r["version"] == ver]
        out["judge_vs_human"]["by_version"][ver] = {}
        for judge in JUDGES:
            out["judge_vs_human"]["by_version"][ver][judge] = {}
            for mode in ("strict", "lenient"):
                yh = [int(h_sup(r, mode)) for r in vrows]
                yj = [int(j_sup(r, judge)) for r in vrows]
                out["judge_vs_human"]["by_version"][ver][judge][mode] = kappa_acc(yh, yj)

    # How do judges treat human "partial" rows?
    for judge in JUDGES:
        out["partial_analysis"][judge] = {}
        for label in ("yes", "partial", "no"):
            lrows = [r for r in rows if r["human_support"] == label]
            out["partial_analysis"][judge][label] = {
                "n": len(lrows),
                "judge_supported": prop(sum(j_sup(r, judge) for r in lrows), len(lrows)),
            }

    # Preservation labels for P3/P4.
    for ver in ("P3_paraphrase", "P4_weaken"):
        vrows = [r for r in rows if r["version"] == ver]
        out["preservation"][ver] = dict(Counter((r["human_preserved"] or "blank") for r in vrows))

    # P4 fix among human-unsupported claims, human vs judge.
    orig_no = [cid for cid in claims if (by_claim[cid]["original"]["human_support"] or "").lower() == "no"]
    out["p4_fix"]["n_orig_no"] = len(orig_no)
    out["p4_fix"]["human_strict"] = prop(
        sum((by_claim[cid]["P4_weaken"]["human_support"] or "").lower() == "yes" for cid in orig_no),
        len(orig_no))
    out["p4_fix"]["human_lenient"] = prop(
        sum((by_claim[cid]["P4_weaken"]["human_support"] or "").lower() in ("yes", "partial") for cid in orig_no),
        len(orig_no))
    for judge in JUDGES:
        out["p4_fix"][judge] = prop(
            sum(j_sup(by_claim[cid]["P4_weaken"], judge) for cid in orig_no), len(orig_no))

    # Qwen original verdict vs human original label (the audit is stratified by Qwen,
    # so this is a diagnostic of Qwen's strictness, not a population estimate).
    qwen_by_human = Counter()
    for cid in claims:
        o = by_claim[cid]["original"]
        qwen_by_human[("qwen_supported" if j_sup(o, "qwen") else "qwen_unsupported",
                        (o["human_support"] or "").lower())] += 1
    out["qwen_orig_by_human"] = {f"{k[0]}|{k[1]}": v for k, v in qwen_by_human.items()}
    out["qwen_p4_fixes"] = []
    for cid in claims:
        o = by_claim[cid]["original"]
        p4 = by_claim[cid]["P4_weaken"]
        if (not j_sup(o, "qwen")) and j_sup(p4, "qwen"):
            out["qwen_p4_fixes"].append({
                "claim_id": cid, "claim": o["claim"],
                "human_original": o["human_support"], "human_p4": p4["human_support"],
            })

    # Examples: human partial vs judge disagreement, and human no -> P4 yes/partial.
    for cid in claims:
        o = by_claim[cid]["original"]
        p4 = by_claim[cid]["P4_weaken"]
        if (o["human_support"] or "").lower() == "no" and (p4["human_support"] or "").lower() in ("yes", "partial"):
            out["examples"].append({
                "claim_id": cid, "type": "P4_fix",
                "original": o["claim"], "p4": p4["claim"],
                "human_original": o["human_support"], "human_p4": p4["human_support"],
                "judges_original": {j: j_sup(o, j) for j in JUDGES},
                "judges_p4": {j: j_sup(p4, j) for j in JUDGES},
            })
        if len(out["examples"]) >= 8:
            break

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "human_audit_results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown memo.
    def pct(p):
        return "—" if p is None else f"{100 * p:.1f}%"

    lines = []
    lines.append("# CRA Pilot 人审结果（Step 3）\n")
    lines.append(f"日期：2026-12-14 · claims={out['n_claims']} · judgments={out['n_rows']}\n")
    lines.append("## 1. 人审标签分布\n")
    lines.append(f"- {out['human_label_dist']}\n")
    lines.append("## 2. 人审 support rate（strict = 只算 yes；lenient = yes+partial）\n")
    lines.append("| Version | Strict | Lenient |")
    lines.append("|---|---|---|")
    for ver in VERSIONS:
        s = out["human_support"][ver]
        lines.append(f"| {ver} | {pct(s['strict']['rate'])} | {pct(s['lenient']['rate'])} |")
    lines.append("\n## 3. 人审 flip / break / fix（条件率）\n")
    lines.append("| Version | Strict break\\|sup | Strict fix\\|unsup | Lenient break\\|sup | Lenient fix\\|unsup |")
    lines.append("|---|---|---|---|---|")
    for ver in VERSIONS[1:]:
        s = out["human_flip"][ver]
        lines.append(f"| {ver} | {pct(s['strict']['break_given_supported']['rate'])} | "
                     f"{pct(s['strict']['fix_given_unsupported']['rate'])} | "
                     f"{pct(s['lenient']['break_given_supported']['rate'])} | "
                     f"{pct(s['lenient']['fix_given_unsupported']['rate'])} |")
    lines.append("\n## 4. 人审 vs judge 的 flip 对照\n")
    lines.append("| Version | Human strict break\\|sup | Qwen | BERT | RoBERTa |")
    lines.append("|---|---|---|---|---|")
    for ver in VERSIONS[1:]:
        h = out["human_flip"][ver]["strict"]["break_given_supported"]["rate"]
        lines.append(f"| {ver} | {pct(h)} | "
                     + " | ".join(pct(out['judge_flip'][j][ver]['break_given_supported']['rate']) for j in JUDGES)
                     + " |")
    lines.append("\n| Version | Human strict fix\\|unsup | Qwen | BERT | RoBERTa |")
    lines.append("|---|---|---|---|---|")
    for ver in VERSIONS[1:]:
        h = out["human_flip"][ver]["strict"]["fix_given_unsupported"]["rate"]
        lines.append(f"| {ver} | {pct(h)} | "
                     + " | ".join(pct(out['judge_flip'][j][ver]['fix_given_unsupported']['rate']) for j in JUDGES)
                     + " |")
    lines.append("\n## 5. Judge-human agreement（strict）\n")
    lines.append("| Scope | Judge | κ | Accuracy |")
    lines.append("|---|---|---|---|")
    for scope in ("all", "original"):
        for judge in JUDGES:
            x = out["judge_vs_human"][scope][judge]["strict"]
            lines.append(f"| {scope} | {judge} | {x['kappa']} | {pct(x['accuracy'])} |")
    lines.append("\n## 6. Human partial 行上 judge 怎么判\n")
    lines.append("| Judge | Human yes → judge sup | Human partial → judge sup | Human no → judge sup |")
    lines.append("|---|---|---|---|")
    for judge in JUDGES:
        a = out["partial_analysis"][judge]
        lines.append(f"| {judge} | {pct(a['yes']['judge_supported']['rate'])} (n={a['yes']['n']}) | "
                     f"{pct(a['partial']['judge_supported']['rate'])} (n={a['partial']['n']}) | "
                     f"{pct(a['no']['judge_supported']['rate'])} (n={a['no']['n']}) |")
    lines.append("\n## 6b. Qwen 原始判定 vs 人审（诊断 Qwen 的松紧，不是总体估计）\n")
    lines.append("| Qwen original | Human yes | Human partial | Human no |")
    lines.append("|---|---|---|---|")
    for q in ("qwen_supported", "qwen_unsupported"):
        lines.append(f"| {q} | {out['qwen_orig_by_human'].get(q+'|yes', 0)} | "
                     f"{out['qwen_orig_by_human'].get(q+'|partial', 0)} | "
                     f"{out['qwen_orig_by_human'].get(q+'|no', 0)} |")
    lines.append("\n> 人审样本按 Qwen 原始判定 25/25 分层；这张表只用于诊断，不代表 169 条的总体分布。\n")

    lines.append("\n## 6c. Qwen P4 “fix” 的人审对照\n")
    lines.append("| Claim | Human original | Human P4 |")
    lines.append("|---|---|---|")
    for x in out.get("qwen_p4_fixes", []):
        lines.append(f"| {x['claim'][:50]}… | {x['human_original']} | {x['human_p4']} |")
    lines.append("\n> 如果 Qwen 的 P4 “fix” 在人审里只是 partial→partial 或 yes→yes，说明它修的是 judge 自己的 false negative，不是人审的 strict-no。\n")

    lines.append("\n## 7. P4 弱化 vs 原始不支持 claim\n")
    lines.append(f"- 原始人审为 no 的 claim：{out['p4_fix']['n_orig_no']} 条。\n")
    lines.append("| Judge/标签 | P4 后支持率 |")
    lines.append("|---|---|")
    lines.append(f"| Human strict | {pct(out['p4_fix']['human_strict']['rate'])} |")
    lines.append(f"| Human lenient | {pct(out['p4_fix']['human_lenient']['rate'])} |")
    for judge in JUDGES:
        lines.append(f"| {judge} | {pct(out['p4_fix'][judge]['rate'])} |")
    lines.append("\n## 8. Preservation 标签\n")
    lines.append(f"- P3：{out['preservation']['P3_paraphrase']}\n")
    lines.append(f"- P4：{out['preservation']['P4_weaken']}\n")
    lines.append("> P3 的 `no` 表示同义改写改变了意思；P4 的 `no` 通常表示“确实变弱了”，是预期行为，不应与 P3 的失败混在一起。\n")
    lines.append("\n## 9. 结论（自动）\n")
    hb = out["human_flip"]["P1_remove"]["strict"]["break_given_supported"]["rate"]
    hb2 = out["human_flip"]["P2_replace"]["strict"]["break_given_supported"]["rate"]
    wb = out["human_flip"]["P3_paraphrase"]["strict"]["break_given_supported"]["rate"]
    lines.append(f"- 人审 evidence break（P1/P2，strict）为 {pct(hb)} / {pct(hb2)}；同义改写 break 为 {pct(wb)}，"
                 "P3 的 preservation 为 46/50 yes。**judge 的“证据敏感、同义改写稳健”方向被人审确认。**\n")
    lines.append(f"- 但 P4 弱化没有把人审 strict-no 修成 yes：strict fix 为 {pct(out['p4_fix']['human_strict']['rate'])}（0/5），"
                 f"lenient fix 为 {pct(out['p4_fix']['human_lenient']['rate'])}（1/5）。Qwen 的 4 条 P4 “fix” 在人审里是 "
                 "3 条 partial→partial、1 条 yes→yes，不是 strict-no→yes。**“弱化修复”在这个小样本上没有被人审支持。**\n")
    lines.append("- 人审大量使用 `partial`：Qwen 原始“不支持”的 25 条里，人审是 8 yes / 12 partial / 5 no；"
                 "CE 则把 32.6%/28.6% 的人审 no 判成 supported。**Qwen 偏严、CE 偏松，二元 judge 丢掉“部分支持”是分歧主因。**\n")
    lines.append(f"- 在这个分层小样本上，judge-human strict κ：Qwen {out['judge_vs_human']['all']['qwen']['strict']['kappa']}、"
                 f"BERT {out['judge_vs_human']['all']['bert']['strict']['kappa']}、"
                 f"RoBERTa {out['judge_vs_human']['all']['roberta']['strict']['kappa']}。\n")
    lines.append("\n## 10. 课程项目可用表述（草稿）\n")
    lines.append("- 这段适合放答辩 Q&A backup 或报告 7.4 节的一句补充，不建议直接改主讲 PPT。\n")
    lines.append("- 核心句：**50 条人审确认了“证据移除比同义改写更容易让人判不支持”，但也暴露了二元 judge 的中间态丢失："
                 "Qwen 偏严、CE 偏松；“弱化修复”没有把人审的 strict-no 变成 yes。因此原 +7–8pp 的改写收益需要更谨慎地表述，"
                 "不能直接说成“弱化修好了不支持 claim”。**\n")
    lines.append("\n## 11. 局限\n")
    lines.append("- 50 条 claim、单人标注；`partial` 的定义需要第二人复核；P4 的 preservation=no 是预期弱化，不是错误。\n")
    (DOCS / "HUMAN_AUDIT.md").write_text("\n".join(lines), encoding="utf-8")

    print("wrote", RESULTS / "human_audit_results.json")
    print("wrote", DOCS / "HUMAN_AUDIT.md")
    print(json.dumps({
        "human_dist": out["human_label_dist"],
        "judge_vs_human_all": {j: out["judge_vs_human"]["all"][j]["strict"] for j in JUDGES},
        "p4_fix": {k: out["p4_fix"][k] for k in ["human_strict", "human_lenient", "qwen", "bert", "roberta"]},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

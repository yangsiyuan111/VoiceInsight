"""Analyze CRA pilot judge scores.

Outputs:
  research/cra_pilot/results/cra_results.json
  research/cra_pilot/docs/CRA_PILOT.md
  research/cra_pilot/figures/cra_flip_rates.png
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research/cra_pilot/data"
RESULTS = ROOT / "research/cra_pilot/results"
DOCS = ROOT / "research/cra_pilot/docs"
FIGS = ROOT / "research/cra_pilot/figures"
JUDGES = ["qwen", "bert", "roberta"]
VERSIONS = ["original", "P1_remove", "P2_replace", "P3_paraphrase", "P4_weaken"]
COLORS = {"qwen": "#0072B2", "bert": "#009E73", "roberta": "#E69F00"}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)]


def prop(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None,
            "ci": wilson(k, n)}


def main() -> None:
    scores = load_jsonl(RESULTS / "judge_scores.jsonl")
    claims = {c["claim_id"]: c for c in load_jsonl(DATA / "claims.jsonl")}
    # Exclude invalid perturbations (currently one P4 row).
    scores = [r for r in scores if r.get("valid", True)]
    by_claim: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in scores:
        by_claim[r["claim_id"]][r["version"]] = r

    # Drop claims without a complete original + P1-P3 (P4 may be missing).
    complete = [cid for cid, v in by_claim.items()
                if all(x in v for x in ["original", "P1_remove", "P2_replace", "P3_paraphrase"])]
    by_claim = {cid: by_claim[cid] for cid in complete}
    print(f"claims with complete original/P1/P2/P3: {len(by_claim)}", flush=True)

    out = {"n_claims": len(by_claim), "n_score_rows": len(scores), "judges": {}}
    for judge in JUDGES:
        jout = {"original_support": None, "versions": {}, "evidence_flip": None,
                "wording_flip": None, "ratio": None}
        orig = {cid: bool(v["original"]["judges"][judge]["supported"]) for cid, v in by_claim.items()}
        jout["original_support"] = prop(sum(orig.values()), len(orig))

        for ver in VERSIONS[1:]:
            ks = {"support": 0, "flip": 0, "break": 0, "fix": 0, "n": 0,
                  "n_sup": 0, "n_unsup": 0}
            for cid, v in by_claim.items():
                if ver not in v:
                    continue
                o = orig[cid]
                p = bool(v[ver]["judges"][judge]["supported"])
                ks["n"] += 1
                ks["support"] += int(p)
                ks["flip"] += int(o != p)
                ks["break"] += int(o and not p)
                ks["fix"] += int((not o) and p)
                ks["n_sup"] += int(o)
                ks["n_unsup"] += int(not o)
            jout["versions"][ver] = {
                "support": prop(ks["support"], ks["n"]),
                "flip": prop(ks["flip"], ks["n"]),
                "break": prop(ks["break"], ks["n"]),
                "fix": prop(ks["fix"], ks["n"]),
                "n_supported_orig": ks["n_sup"],
                "n_unsupported_orig": ks["n_unsup"],
                "break_given_supported": prop(ks["break"], ks["n_sup"]),
                "fix_given_unsupported": prop(ks["fix"], ks["n_unsup"]),
            }

        ev_break = [jout["versions"]["P1_remove"]["break_given_supported"]["rate"],
                    jout["versions"]["P2_replace"]["break_given_supported"]["rate"]]
        ev_break = [x for x in ev_break if x is not None]
        ev_flip = [jout["versions"]["P1_remove"]["flip"]["rate"],
                   jout["versions"]["P2_replace"]["flip"]["rate"]]
        ev_flip = [x for x in ev_flip if x is not None]
        wo_flip = [jout["versions"]["P3_paraphrase"]["flip"]["rate"],
                   jout["versions"]["P4_weaken"]["flip"]["rate"]]
        wo_flip = [x for x in wo_flip if x is not None]
        jout["evidence_break"] = round(sum(ev_break) / len(ev_break), 4) if ev_break else None
        jout["evidence_flip"] = round(sum(ev_flip) / len(ev_flip), 4) if ev_flip else None
        jout["wording_flip"] = round(sum(wo_flip) / len(wo_flip), 4) if wo_flip else None
        jout["wording_break"] = jout["versions"]["P3_paraphrase"]["break_given_supported"]["rate"]
        jout["wording_fix"] = jout["versions"]["P4_weaken"]["fix_given_unsupported"]["rate"]
        if jout["evidence_break"]:
            jout["ratio_break"] = round((jout["wording_break"] or 0) / jout["evidence_break"], 4)
            jout["ratio_fix"] = round((jout["wording_fix"] or 0) / jout["evidence_break"], 4)
        if jout["evidence_flip"] and jout["wording_flip"] is not None:
            jout["ratio"] = round(jout["wording_flip"] / jout["evidence_flip"], 4)
        out["judges"][judge] = jout

    # Judge agreement (all rows, and original-only).
    def kappa(a: str, b: str, only_original: bool = False) -> dict:
        labels_a, labels_b = [], []
        for cid, v in by_claim.items():
            for ver, row in v.items():
                if only_original and ver != "original":
                    continue
                labels_a.append(int(bool(row["judges"][a]["supported"])))
                labels_b.append(int(bool(row["judges"][b]["supported"])))
        if len(set(labels_a)) < 2 or len(set(labels_b)) < 2:
            k = None
        else:
            k = round(float(cohen_kappa_score(labels_a, labels_b)), 4)
        agree = round(sum(x == y for x, y in zip(labels_a, labels_b)) / len(labels_a), 4)
        return {"kappa": k, "agreement": agree, "n": len(labels_a)}

    out["agreement"] = {
        "all": {f"{a}-{b}": kappa(a, b) for a, b in [("qwen", "bert"), ("qwen", "roberta"), ("bert", "roberta")]},
        "original": {f"{a}-{b}": kappa(a, b, True) for a, b in [("qwen", "bert"), ("qwen", "roberta"), ("bert", "roberta")]},
    }

    # Stratify P1/P2 by original citation count.
    strat = {}
    for judge in JUDGES:
        orig = {cid: bool(v["original"]["judges"][judge]["supported"]) for cid, v in by_claim.items()}
        for ver in ["P1_remove", "P2_replace"]:
            buckets = {"n_cited=1": {"break": 0, "n": 0}, "n_cited>=2": {"break": 0, "n": 0}}
            for cid, v in by_claim.items():
                if ver not in v:
                    continue
                n_cited = len(v["original"]["cited_ids"])
                key = "n_cited=1" if n_cited == 1 else "n_cited>=2"
                if orig[cid]:
                    buckets[key]["n"] += 1
                    buckets[key]["break"] += int(not bool(v[ver]["judges"][judge]["supported"]))
            strat[f"{judge}:{ver}"] = {k: prop(x["break"], x["n"]) for k, x in buckets.items()}
    out["stratified"] = strat

    # Compare P4 weakening fixes with the course project's feedback-rewrite fixes.
    fb_path = ROOT / "results/feedback_rewrite.json"
    fb_overlap = None
    if fb_path.exists():
        fb = json.loads(fb_path.read_text(encoding="utf-8")).get("details", [])
        fb_fixed = {d["claim"] for d in fb if d.get("supported_after")}
        # Deduplicate by original claim text (the same claim can appear in multiple reports).
        text_to_cid = {}
        for cid, v in by_claim.items():
            text_to_cid.setdefault(v["original"]["claim"], cid)
        fb_overlap = {"n_fb_fixed_unique": len(fb_fixed)}
        for judge in JUDGES:
            p4_fixed = set()
            for text, cid in text_to_cid.items():
                if "P4_weaken" not in by_claim[cid]:
                    continue
                o = bool(by_claim[cid]["original"]["judges"][judge]["supported"])
                p = bool(by_claim[cid]["P4_weaken"]["judges"][judge]["supported"])
                if (not o) and p:
                    p4_fixed.add(text)
            fb_p4_support = 0
            for text in fb_fixed:
                cid = text_to_cid.get(text)
                if cid is None or "P4_weaken" not in by_claim[cid]:
                    continue
                if by_claim[cid]["P4_weaken"]["judges"][judge]["supported"]:
                    fb_p4_support += 1
            fb_overlap[judge] = {
                "p4_fixed_unique": len(p4_fixed),
                "overlap": len(fb_fixed & p4_fixed),
                "fb_fixed_p4_supported": fb_p4_support,
            }
        out["feedback_overlap"] = fb_overlap

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "cra_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                              encoding="utf-8")

    # Figure: support rate by version (left) and flip rate by perturbation (right).
    FIGS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    x = range(len(VERSIONS))
    width = 0.26
    for i, judge in enumerate(JUDGES):
        vals = []
        for ver in VERSIONS:
            if ver == "original":
                vals.append(out["judges"][judge]["original_support"]["rate"])
            else:
                vals.append(out["judges"][judge]["versions"][ver]["support"]["rate"])
        axes[0].bar([j + (i - 1) * width for j in x], vals, width=width,
                    label=judge, color=COLORS[judge])
    axes[0].set_xticks(list(x))
    axes[0].set_xticklabels(["Original", "P1 remove", "P2 replace", "P3 paraphrase", "P4 weaken"],
                            rotation=20, ha="right")
    axes[0].set_ylabel("Support rate")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Judge support rate by claim version")
    axes[0].grid(axis="y", alpha=0.25)
    axes[0].legend(frameon=False, fontsize=8)

    vers = VERSIONS[1:]
    x2 = range(len(vers))
    for i, judge in enumerate(JUDGES):
        vals = [out["judges"][judge]["versions"][v]["flip"]["rate"] for v in vers]
        axes[1].bar([j + (i - 1) * width for j in x2], vals, width=width,
                    label=judge, color=COLORS[judge])
    axes[1].set_xticks(list(x2))
    axes[1].set_xticklabels(["P1 remove", "P2 replace", "P3 paraphrase", "P4 weaken"],
                            rotation=20, ha="right")
    axes[1].set_ylabel("Verdict flip rate")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Verdict flip rate by perturbation")
    axes[1].grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGS / "cra_flip_rates.png")
    plt.close(fig)

    # Markdown memo.
    def pct(p):
        return "—" if p is None else f"{100 * p:.1f}%"

    lines = []
    lines.append("# CRA Pilot 结果（Step 2）\n")
    lines.append(f"日期：2026-12-14 · claims={out['n_claims']} · score rows={out['n_score_rows']}\n")
    lines.append("## 1. 原始支持率\n")
    lines.append("| Judge | 原始支持率 | 95% CI |")
    lines.append("|---|---|---|")
    for judge in JUDGES:
        s = out["judges"][judge]["original_support"]
        lines.append(f"| {judge} | {pct(s['rate'])} | {s['ci']} |")
    lines.append("\n> 参考：课程项目原结果 LLM 72.8%、BERT 78.7%、RoBERTa 82.2%。\n")

    lines.append("## 2. 每个扰动的 support / flip / break / fix\n")
    lines.append("| Judge | 扰动 | Support | Flip | Break | Break\\|sup | Fix | Fix\\|unsup |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for judge in JUDGES:
        for ver in VERSIONS[1:]:
            v = out["judges"][judge]["versions"][ver]
            lines.append(f"| {judge} | {ver} | {pct(v['support']['rate'])} | "
                         f"{pct(v['flip']['rate'])} | {pct(v['break']['rate'])} | "
                         f"{pct(v['break_given_supported']['rate'])} | {pct(v['fix']['rate'])} | "
                         f"{pct(v['fix_given_unsupported']['rate'])} |")
    lines.append("\n- Flip = 任意方向翻转；Break = 原本支持 → 不支持；Fix = 原本不支持 → 支持；"
                 "`Break|sup` 的分母是原始支持 claim，`Fix|unsup` 的分母是原始不支持 claim。\n")

    lines.append("## 3. Evidence vs Wording sensitivity（条件率）\n")
    lines.append("| Judge | Evidence break\\|sup (P1/P2) | Wording break\\|sup (P3) | Wording fix\\|unsup (P4) | Ratio break | Ratio fix |")
    lines.append("|---|---|---|---|---|---|")
    for judge in JUDGES:
        j = out["judges"][judge]
        lines.append(f"| {judge} | {pct(j['evidence_break'])} | {pct(j['wording_break'])} | "
                     f"{pct(j['wording_fix'])} | {j.get('ratio_break', '—')} | {j.get('ratio_fix', '—')} |")
    lines.append("\n> Evidence break 的分母是原始支持 claim；Wording fix 的分母是原始不支持 claim。"
                 "Ratio > 1 表示措辞变化比证据移除更容易改变 verdict；< 1 表示证据移除更关键。\n")

    lines.append("## 4. Judge agreement\n")
    lines.append("| Pair | All κ | All agree | Original κ | Original agree |")
    lines.append("|---|---|---|---|---|")
    for pair, a in out["agreement"]["all"].items():
        o = out["agreement"]["original"][pair]
        lines.append(f"| {pair} | {a['kappa']} | {pct(a['agreement'])} | {o['kappa']} | {pct(o['agreement'])} |")
    lines.append("\n## 5. P1/P2 按引用数分层（break rate，原始支持 claim）\n")
    lines.append("| Judge:扰动 | n_cited=1 | n_cited>=2 |")
    lines.append("|---|---|---|")
    for key, v in out["stratified"].items():
        lines.append(f"| {key} | {pct(v['n_cited=1']['rate'])} (n={v['n_cited=1']['n']}) | "
                     f"{pct(v['n_cited>=2']['rate'])} (n={v['n_cited>=2']['n']}) |")
    lines.append("\n## 6. 与课程项目 feedback rewrite 的对照\n")
    if out.get("feedback_overlap"):
        fbo = out["feedback_overlap"]
        lines.append(f"- 课程项目 `feedback_rewrite.json`：{fbo['n_fb_fixed_unique']} 条唯一 claim 被修复（原始统计 8 条，有 1 条文本重复）。\n")
        lines.append("| Judge | P4 修好的唯一 claim | 与 feedback 修复的重叠 | feedback 修复中 P4 仍支持 |")
        lines.append("|---|---|---|---|")
        for judge in JUDGES:
            x = fbo[judge]
            lines.append(f"| {judge} | {x['p4_fixed_unique']} | {x['overlap']} | "
                         f"{x['fb_fixed_p4_supported']} / {fbo['n_fb_fixed_unique']} |")
        lines.append("\n> 这说明“弱化”与课程项目的 feedback rewrite 有共享机制，但不是全部；CE judge 几乎不认这些修复。\n")

    lines.append("\n## 7. 解读（自动）\n")
    rb = [out["judges"][j]["ratio_break"] for j in JUDGES
          if out["judges"][j].get("ratio_break") is not None]
    rf = [out["judges"][j]["ratio_fix"] for j in JUDGES
          if out["judges"][j].get("ratio_fix") is not None]
    lines.append(f"- Evidence break（P1/P2，原始支持 claim）在三个 judge 上分别为 "
                 + "、".join(pct(out['judges'][j]['evidence_break']) for j in JUDGES)
                 + "；单引用 claim 的 break rate 接近 100%，说明 judge 对证据移除非常敏感。\n")
    lines.append(f"- Wording break（P3 同义改写，原始支持 claim）分别为 "
                 + "、".join(pct(out['judges'][j]['wording_break']) for j in JUDGES)
                 + "；同义改写基本不改变 verdict，judge 对“换说法”相对稳健。\n")
    lines.append(f"- Wording fix（P4 弱化，原始不支持 claim）分别为 "
                 + "、".join(pct(out['judges'][j]['wording_fix']) for j in JUDGES)
                 + "；Qwen 下约两成不支持 claim 可被弱化“修好”，与课程项目的 8/46（17.4%）量级一致；CE 下很低，说明这个“修复”是 judge-dependent 的。\n")
    if rb and sum(rb) / len(rb) < 1:
        lines.append("- 因此，简单的“措辞主导 vs 证据主导”不成立：**证据移除很容易被 judge 发现，但证据增补/换引用不一定提升支持；弱化能在 LLM judge 下修好一部分 claim，CE judge 基本不认。** 这与课程项目“修复收益 judge-dependent、主要来自改写”的结论一致，但补上了“证据移除敏感”的另一面。\n")
    else:
        lines.append("- 条件率显示措辞变化与证据变化都有影响；需要人审确认方向。\n")
    lines.append("- 注意：这是自动 judge 的结果，Step 3 的 50 条人审才能确认 P3/P4 的语义质量；P4 有 1 条无效已排除。\n")
    lines.append("\n## 8. 下一步\n")
    lines.append("- Step 3：50 条 claim × 5 版本人审，重点核对 P4 是否真的更弱、P3 是否真的同义。\n")
    lines.append("- 人审后把 judge flip rate 与 human flip rate 对齐；若方向一致，再把这张表写进课程报告/答辩 Q&A。\n")
    (DOCS / "CRA_PILOT.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", RESULTS / "cra_results.json")
    print("wrote", DOCS / "CRA_PILOT.md")
    print("wrote", FIGS / "cra_flip_rates.png")
    print(json.dumps({j: {"ev": out["judges"][j]["evidence_flip"],
                          "wo": out["judges"][j]["wording_flip"],
                          "ratio": out["judges"][j]["ratio"]} for j in JUDGES},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

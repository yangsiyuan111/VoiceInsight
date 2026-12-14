"""Integrate the Rerank-Repair blind audit into report, NUMBERS, Q&A, README, presenter."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results/gpu_upgrade/rerank_repair/rerank_audit_results.json"
REPORT = ROOT / "docs/REPORT_DRAFT.md"
NUMBERS = ROOT / "docs/NUMBERS.md"
QA = ROOT / "docs/QA_CHEATSHEET.md"
README = ROOT / "README.md"
SCRIPT = ROOT / "docs/PRESENTER_SCRIPT.md"


def f1(x):
    return "—" if x is None else f"{100*x:.1f}%"


def replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return text.replace(old, new, 1)


def main() -> None:
    d = json.loads(RES.read_text(encoding="utf-8"))
    m = d["selector_metrics"]
    po = d["paired_vs_original"]
    pe = d["primary_endpoint"]
    bs = d["by_original_support"]
    ba = d["by_action"]

    labels = [("original", "original"), ("primary_rerank", "primary（主）"),
              ("single_shot", "single_shot"), ("ce_argmax", "ce_argmax")]
    table = [
        "| 方法 | 改动 claims | 人审 strict（yes） | 人审 lenient（yes+partial） | strict yes & preserved | strict fix/broken（McNemar p） | 改动中 preserved 率 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, label in labels:
        x = m[key]
        pres = "—" if x["changed_preserved_rate"] is None else f1(x["changed_preserved_rate"])
        p = po[key]["strict"]
        table.append(
            f"| {label} | {x['n_changed']} | {x['strict_support']['k']}/50 = {f1(x['strict_support']['rate'])} | "
            f"{x['lenient_support']['k']}/50 = {f1(x['lenient_support']['rate'])} | "
            f"{x['strict_yes_preserved']['k']}/50 = {f1(x['strict_yes_preserved']['rate'])} | "
            f"{p['fixed']}/{p['broken']} (p={p['p_exact']:.3f}) | {pres} |")

    table_note = (
        "注：primary = primary_rerank；B 的 50 条 claim 原标签复用已有 B 人审；改动过的候选由标注者盲审（85 个判断，46 条 claim，候选槽位打乱、方法名隐藏），"
        "未改动条件复用原标签。strict = 人审 yes；lenient = yes+partial；“preserved” 为候选是否保留原 claim 的方面/极性/强度。"
        "McNemar 为 exact two-sided；fix = 原非 strict → strict，broken = 原 strict → 非 strict。"
    )

    p = m["primary_rerank"]
    pp = po["primary_rerank"]
    pst = pp["strict"]
    psapp = pp["strict_yes_preserved"]
    pst_not = pe["selectors"]["primary_rerank"]
    sst_not = pe["selectors"]["single_shot"]
    cst_not = pe["selectors"]["ce_argmax"]
    s = m["single_shot"]
    c = m["ce_argmax"]
    ba_p = ba["primary_rerank"]

    section = "\n".join([
        "为把 7.4 的“修复收益主要来自改写、judge-dependent”转成可验证的正面方法，我们提出 **Rerank-Repair**："
        "先生成候选、再用独立 verifier 保守重排、最后盲人审。对 169 条真实 cited claim，用 Qwen3-8B 按 4 种策略"
        "（add_cite / minimal_edit / evidence_first / atom_preserving）各采样 2 次，共 1,352 次调用；加上原 claim，"
        "共 815 条候选（646 条生成、18 条 abstain，706 条重复去重）；再自动加入 ce_add（138 条）和旧 single-shot 修复基线"
        "（146 条），得到 **1,081 条候选 / 2,117 个 (claim, cited review) 对**。每条候选由 **10 个 cross-encoder + "
        "3C RoBERTa + Qwen verify_attribution** 打分；硬约束要求保持原 claim 的方面集合、数字/实体、强度（禁止 weakening/"
        "strengthening）且引用 1–3 条、长度比 0.70–1.35。预注册主选择器 `primary_rerank` 取 "
        "`min(Qwen 支持, CE 十模型均值, 3C p_yes)` 最大、原 claim 始终在池中并优先兜底。为保持 B 外部干净，"
        "本实验的 3C 特征只在 **A 的 250 行**上训练（B 未参与选择器训练）。",
        "",
        "我们在 B 的 50 条 claim 上做盲审：只盲评被选择器改动过的候选（primary/single_shot/ce_argmax 共 85 个候选判断，覆盖 46 条 claim），"
        "未改动条件复用已有 B 人审标签；候选槽位随机打乱、界面不显示方法名。",
        "",
        "**表 16 Rerank-Repair 盲人审（B 外部 50 claims，85 个改动候选判断）**",
        "",
        *table,
        "",
        table_note,
        "",
        f"**主结果**：预注册主选择器 `primary_rerank` 把 human strict 支持率从 {f1(m['original']['strict_support']['rate'])}"
        f"（{m['original']['strict_support']['k']}/50）提到 **{f1(p['strict_support']['rate'])}**（{p['strict_support']['k']}/50），"
        f"**+{100*pst['delta']:.1f}pp**（claim-level paired bootstrap 95% CI [{100*pst['ci95'][0]:+.1f}, {100*pst['ci95'][1]:+.1f}]pp；"
        f"{pst['fixed']} 修复 / {pst['broken']} 退化；exact McNemar p={pst['p_exact']:.3f}，受 4 条 discordant 限制为 borderline）。"
        f"strict yes & preserved 从 {f1(m['original']['strict_yes_preserved']['rate'])} 到 **{f1(p['strict_yes_preserved']['rate'])}**"
        f"（{psapp['fixed']} 修复 / {psapp['broken']} 退化，p={psapp['p_exact']:.3f}，ΔCI [{100*psapp['ci95'][0]:+.1f}, {100*psapp['ci95'][1]:+.1f}]pp）。"
        f"改动过的 29 条中 preserved 26 条（{f1(p['changed_preserved_rate'])}）；原 human yes 的 28 条在 strict 上全部保持 yes，"
        "其中 1 条被标为 preserved=no（仍支持但改变了一个原子）。预注册目标子集（原 human strict-not-yes，n=22）："
        f"primary 得到 {pst_not['strict_yes']}/22 = {f1(pst_not['strict_yes_rate'])} strict、{pst_not['strict_yes_preserved']}/22 = "
        f"{f1(pst_not['strict_yes_preserved_rate'])} strict & preserved；single-shot 只有 {sst_not['strict_yes']}/22 = "
        f"{f1(sst_not['strict_yes_rate'])}，CE-only {cst_not['strict_yes']}/22 = {f1(cst_not['strict_yes_rate'])}"
        f"（preserved {cst_not['strict_yes_preserved']}/22 = {f1(cst_not['strict_yes_preserved_rate'])}）。4 个 primary 修复全部来自原 human partial，"
        "原 human no 的 4 条没有修成 strict yes。",
        "",
        f"**对照基线**：旧 single-shot（rewrite/recite）在盲审中退化到 strict {f1(s['strict_support']['rate'])}（{s['strict_support']['k']}/50），"
        f"strict fix/broken = {po['single_shot']['strict']['fixed']}/{po['single_shot']['strict']['broken']}，p={po['single_shot']['strict']['p_exact']:.3f}；"
        f"纯 CE 的 `ce_argmax` 没有净收益（strict {f1(c['strict_support']['rate'])}，{po['ce_argmax']['strict']['fixed']}/"
        f"{po['ce_argmax']['strict']['broken']}，p={po['ce_argmax']['strict']['p_exact']:.3f}，lenient {f1(c['lenient_support']['rate'])}）。"
        "这说明“只信 CE”或“直接生成一次”都不够；**跨家族保守聚合（Qwen + 10 CE + 3C）与漂移守卫**是避免退化的关键。"
        f"`ce_argmax` 的 preserved 率更高（{f1(c['changed_preserved_rate'])}）但 strict 没有净提升，"
        f"`primary` 的 preserved 率略低（{f1(p['changed_preserved_rate'])}）却拿到 4 个 strict 修复且 0 个 strict 退化。",
        "",
        f"**按动作拆解（primary 的 29 个改动）**：ce_add 8 条（strict yes 7/8）、add_cite 7 条（6/7）、evidence_first 7 条（6/7，"
        "但 2 条 preserved=no）、atom_preserving 2 条（2/2）、minimal_edit 2 条（1/2，1 条 preserved=no）、existing rewrite/recite 3 条（2/3）。"
        "收益主要来自**增补引用和最小编辑**；`evidence_first` 虽然 strict 高，但有 2 条改变原 claim 原子，说明需要保留性约束/人审。",
        "",
        "**结论与定位**：这是项目里第一个**正面的人审修复结果**：主选择器 4 修复 / 0 退化，strict 56.0%→64.0%，"
        "同时控制 preserved 率 89.7%，并明显优于 single-shot（52.0%）和 CE-only（56.0% 无净收益）。"
        "但必须限定：只有 50 条同批 B claim、同一名标注者、85 个改动候选判断；strict 的 exact McNemar p=0.125（bootstrap CI 不含 0，"
        "两种检验不一致），样本小；未在新的随机 claim 上复验；因此只能称为 **promising pilot，不宣称 SOTA**。",
    ])

    report = REPORT.read_text(encoding="utf-8")
    report = replace_once(report, "### 7.12 成本", "### 7.13 成本", "rename old 7.12 cost")
    report = replace_once(report, "### 7.11 错误分析（单次抽取，ASAP）",
                          "### 7.12 错误分析（单次抽取，ASAP）", "rename old 7.11 error")
    anchor = "### 7.12 错误分析（单次抽取，ASAP）"
    if "### 7.11 Rerank-Repair" in report:
        start = report.index("### 7.11 Rerank-Repair")
        end = report.index(anchor, start)
        report = report[:start] + "### 7.11 Rerank-Repair：生成—重排—盲人审\n\n" + section + "\n\n" + report[end:]
    else:
        report = report.replace(anchor, "### 7.11 Rerank-Repair：生成—重排—盲人审\n\n" + section + "\n\n" + anchor, 1)

    # Abstract sentence.
    abstract_anchor = "N=5 自一致性只带来约 +0.5–1.4pp。\n\n**关键词**"
    abs_add = (
        "进一步做 Rerank-Repair（生成—重排—盲人审，7.11）：在 B 的 50 条人审 claim 上盲审 85 个改动候选；"
        "预注册主选择器把 human strict 支持率从 56.0% 提到 64.0%（+8.0pp；4 修复/0 退化，McNemar p=0.125；"
        "claim bootstrap 95% CI [+2.0,+16.0]pp），strict yes & preserved 从 56.0% 到 60.0%（3/1，p=0.625）；"
        "single-shot 52.0%（1/3），CE-only 56.0%（3/3）；仍是 50 条同批 claim 的小样本 pilot，不宣称 SOTA。")
    report = replace_once(report, abstract_anchor,
                          "N=5 自一致性只带来约 +0.5–1.4pp。" + abs_add + "\n\n**关键词**",
                          "abstract check")
    # Conclusion sentence.
    concl_add = (
        "进一步做 Rerank-Repair（7.11）：预注册主选择器在 B 50 条盲审候选上把 human strict 从 56.0% 提到 64.0%"
        "（4 修复/0 退化，McNemar p=0.125，bootstrap CI [+2,+16]pp），strict yes & preserved 56.0%→60.0%（3/1，p=0.625）；"
        "single-shot 退化到 52.0%、CE-only 无净收益；这是首个正面的人审修复 pilot，但样本小、同批 claim/同一标注者，仍需随机新 claim 复验。")
    report = replace_once(report, "未来工作包括：", concl_add + "未来工作包括：", "conclusion")
    # Limitations bullet.
    lim_anchor = "- 验证器与抽取器同源（Qwen3-8B）"
    lim_bullet = (
        "- Rerank-Repair（7.11）的盲审在 B 已有 50 条 claim 上做，原 claim 标签复用 B 人审，85 个改动候选由同一标注者盲评；"
        "strict 提升 4 修复/0 退化但 McNemar p=0.125、样本小；未在新随机 claim 上复验，3C 选择器只用 A 训练；"
        "原 human no 的 4 条没有修成 strict yes。\n")
    report = replace_once(report, lim_anchor, lim_bullet + lim_anchor, "limitations insert")
    REPORT.write_text(report, encoding="utf-8")

    # NUMBERS 4h.
    ntxt = NUMBERS.read_text(encoding="utf-8")
    block = "\n".join([
        "## 4h. Rerank-Repair 盲审（B 50 claims，2026-12-14）",
        "",
        "- 生成：169 claims；4 策略 ×2 采样 = 1,352 次 Qwen3-8B 调用；815 条候选含 original；去重 706；abstain 18；"
        "加 ce_add 138、旧基线 146 后 1,081 条候选 / 2,117 pair。",
        "- 打分：10 CE + 3C RoBERTa（B 盲审用的 3C 只在 A 250 行训练）+ Qwen verify_attribution。",
        "- 选择器：`primary_rerank = argmax min(Qwen, CE 10-model mean, 3C p_yes)`，硬 guard（aspect/数字/强度保持、"
        "引用 1–3、长度比 0.70–1.35），原 claim 兜底。",
        f"- 主结果（B 50）：original strict {m['original']['strict_support']['k']}/50 = {f1(m['original']['strict_support']['rate'])}；"
        f"primary {p['strict_support']['k']}/50 = {f1(p['strict_support']['rate'])}（+{100*pst['delta']:.1f}pp，"
        f"CI [{100*pst['ci95'][0]:+.1f}, {100*pst['ci95'][1]:+.1f}]pp，fix/break {pst['fixed']}/{pst['broken']}，p={pst['p_exact']:.3f}）；"
        f"strict yes & preserved {p['strict_yes_preserved']['k']}/50 = {f1(p['strict_yes_preserved']['rate'])}"
        f"（fix/break {psapp['fixed']}/{psapp['broken']}，p={psapp['p_exact']:.3f}）；preserved 率 {f1(p['changed_preserved_rate'])}。",
        f"- 对照：single_shot strict {s['strict_support']['k']}/50 = {f1(s['strict_support']['rate'])}"
        f"（fix/break {po['single_shot']['strict']['fixed']}/{po['single_shot']['strict']['broken']}）；"
        f"ce_argmax strict {c['strict_support']['k']}/50 = {f1(c['strict_support']['rate'])}"
        f"（fix/break {po['ce_argmax']['strict']['fixed']}/{po['ce_argmax']['strict']['broken']}）。",
        f"- 目标子集（原 human strict-not-yes n=22）：primary strict {pst_not['strict_yes']}/22 = {f1(pst_not['strict_yes_rate'])}、"
        f"strict&preserved {pst_not['strict_yes_preserved']}/22 = {f1(pst_not['strict_yes_preserved_rate'])}；"
        f"single_shot {sst_not['strict_yes']}/22 = {f1(sst_not['strict_yes_rate'])}；CE-only {cst_not['strict_yes']}/22 = {f1(cst_not['strict_yes_rate'])}。",
        "- 按动作（primary）：ce_add 7/8 strict，add_cite 6/7，evidence_first 6/7（2 preserved=no），atom 2/2，"
        "minimal 1/2，existing 2/3。",
        "- 来源：`results/gpu_upgrade/rerank_repair/rerank_audit_results.json`、`human_audit_rerank_b.csv`；脚本 `scripts/104–110`。",
        "- **禁止表述**：不要说 Rerank-Repair 显著超过原 claim（McNemar p=0.125，4 修复/0 退化，样本 50 条）；"
        "不要说它是 SOTA（同批 B claim、同一标注者、无新随机复验）；不要说 4 条 human no 被修复（是 0/4）。",
        "",
    ])
    if "## 4h." in ntxt:
        start = ntxt.index("## 4h.")
        end = ntxt.index("## 5.", start)
        ntxt = ntxt[:start] + block + "\n" + ntxt[end:]
    else:
        idx = ntxt.index("## 5.")
        ntxt = ntxt[:idx] + block + "\n" + ntxt[idx:]
    NUMBERS.write_text(ntxt, encoding="utf-8")

    # Q&A 19.
    qa = QA.read_text(encoding="utf-8")
    qa = replace_once(qa, "# 答辩 Q&A Cheat Sheet（18 题）", "# 答辩 Q&A Cheat Sheet（19 题）", "QA title")
    q_anchor = "---\n\n## 不要说的话"
    q19 = (
        "## 19. Rerank-Repair 有效吗？\n\n"
        f"在 B 的 50 条 claim 上盲审了 85 个改动候选。预注册主选择器 `primary_rerank` 把 human strict 从 "
        f"{f1(m['original']['strict_support']['rate'])}（28/50）提到 {f1(p['strict_support']['rate'])}（32/50），"
        f"+{100*pst['delta']:.1f}pp（4 修复/0 退化；bootstrap 95% CI [+2,+16]pp；exact McNemar p=0.125）。"
        f"strict yes & preserved {f1(p['strict_yes_preserved']['rate'])}（30/50；3 修复/1 退化，p=0.625）；"
        f"preserved 率 {f1(p['changed_preserved_rate'])}；原 human yes 28 条 strict 全部保持 yes。"
        f"目标子集原 strict-not-yes（n=22）：primary strict 4/22 = 18.2%，single-shot 1/22 = 4.5%，CE-only 3/22 = 13.6%；"
        f"4 个修复全部来自 human partial，human no 0/4。single-shot 反而退化到 {f1(s['strict_support']['rate'])}（1/3），"
        f"CE-only 无净收益（3/3）。结论：**首个正面人审修复 pilot，但样本小、同批 claim/同一标注者、无新随机复验，不宣称 SOTA**。\n\n"
    )
    qa = replace_once(qa, q_anchor, q19 + q_anchor, "QA Q19 insert")
    qa = qa.replace(
        "- “Checklist 单独解决了 partial”——B partial recall 只有 14.8%，模型严重高报 yes。",
        "- “Checklist 单独解决了 partial”——B partial recall 只有 14.8%，模型严重高报 yes。\n"
        "- “Rerank-Repair 显著超过原 claim / 是 SOTA”——strict 4 修复/0 退化但 McNemar p=0.125；50 条同批 B claim、同一标注者、无新随机复验。\n"
        "- “Rerank-Repair 修好了 human no”——原 human no 4 条是 0/4；修复只来自原 human partial。")
    QA.write_text(qa, encoding="utf-8")

    # README bullet.
    rd = README.read_text(encoding="utf-8")
    rd_anchor = "- **Checklist + 自一致性 + 多视图校准（D）**"
    # append after the D bullet (find its line end)
    lines = rd.splitlines()
    for i, line in enumerate(lines):
        if line.startswith(rd_anchor):
            lines.insert(i + 1, (
                "- **Rerank-Repair（E，盲人审）**：169 条 cited claim 生成 4 策略 ×2 候选（1,352 次 Qwen 调用）→ 10 CE + 3C（A-only）+ Qwen 多视图 → 硬 drift guard → 预注册主选择器；"
                "B 50 条盲审 85 个改动候选：human strict 56.0%→64.0%（+8.0pp，4 修复/0 退化，McNemar p=0.125；bootstrap CI [+2,+16]pp），"
                "strict yes & preserved 56.0%→60.0%（3/1，p=0.625）；single-shot 52.0%（1/3）、CE-only 56.0%（3/3）；详见 `research/gpu_upgrade/docs/RERANK_REPAIR_AUDIT.md`。"))
            break
    README.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Presenter backup.
    ps = SCRIPT.read_text(encoding="utf-8")
    ps_anchor = "## 如果紧张，只记住三句话"
    backup = (
        "## 备用（不讲）：如果老师问 Rerank-Repair\n\n"
        "我们把 169 条 claim 生成 4 种策略候选，再用 10 个 CE + 3C（只用 A 训练）+ Qwen 多视图保守排序，并加硬漂移守卫。"
        "B 的 50 条 claim 盲审 85 个改动候选：预注册主选择器把 human strict 从 **56.0% 提到 64.0%**（+8.0pp，4 修复/0 退化；"
        "bootstrap CI [+2,+16]pp，McNemar p=0.125），strict yes & preserved 56.0%→60.0%（3/1，p=0.625），preserved 率 89.7%；"
        "原 human yes 28 条 strict 全部保持 yes。single-shot 退化到 52.0%（1/3），CE-only 无净收益（56.0%，3/3）；"
        "4 个修复都来自原 human partial，human no 0/4。一句话：**首个正面人审修复 pilot，但 50 条同批 claim、同一标注者，不宣称 SOTA。**\n\n")
    ps = replace_once(ps, ps_anchor, backup + ps_anchor, "presenter backup")
    SCRIPT.write_text(ps, encoding="utf-8")

    print("integrated Rerank-Repair section 7.11 + abstract/conclusion/limits + NUMBERS 4h + QA 19 + README/presenter")


if __name__ == "__main__":
    main()

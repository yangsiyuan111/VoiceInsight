"""Integrate the three GPU deep experiments (LoRA judge, prompt injection,
ORPO repair) into report, NUMBERS, Q&A, README, presenter notes, and checklist.

NOTE (2026-12-15): ORPO v2 + blind human audit + Bailian panel supersede the
original ORPO numbers in this script.  The current report/doc text was updated
in place by scripts/130_analyze_orpo_v2.py and targeted patches; do NOT rerun
this integration script without updating its ORPO block, or it will overwrite
the v2 results.  Kept as the original integration record.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "docs/REPORT_DRAFT.md"
NUMBERS = ROOT / "docs/NUMBERS.md"
QA = ROOT / "docs/QA_CHEATSHEET.md"
README = ROOT / "README.md"
SCRIPT = ROOT / "docs/PRESENTER_SCRIPT.md"
REHEARSAL = ROOT / "docs/REHEARSAL_CHECKLIST.md"
LORA = ROOT / "results/gpu_upgrade/lora_judge/lora_judge_analysis.json"
INJ = ROOT / "results/gpu_upgrade/injection_robust/injection_analysis.json"
ORPO = ROOT / "results/gpu_upgrade/dpo_repair/orpo_analysis.json"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def replace_once(text: str, old: str, new: str, label: str) -> str:
    n = text.count(old)
    if n != 1:
        raise SystemExit(f"{label}: expected 1 occurrence, found {n}")
    return text.replace(old, new, 1)


def pct(x, nd=1):
    return "—" if x is None else f"{100*x:.{nd}f}%"


def main() -> None:
    lora = load(LORA)
    inj = load(INJ)
    orpo = load(ORPO)
    lr = {r["name"]: r for r in lora["rows"]}
    bq = lora["paired_bootstrap_B"]
    inj_sum = {r["name"]: r for r in inj["summary"]}
    # helper for metric names
    def qwk(name, split): return lr[name][split]["qwk"]
    def kappa(name, split, mode): return lr[name][split][mode]["kappa"]
    def part(name, split): return lr[name][split]["partial_recall"]

    def f4(x):
        return f"{x:.4f}"

    table17 = [
        "| Judge | A QWK | A strict κ | A lenient κ | B QWK | B strict κ | B lenient κ | B partial R |",
        "|---|---|---|---|---|---|---|---|",
    ]
    order = [
        ("qwen_binary", "Qwen3-8B binary"),
        ("three_c_roberta", "3C RoBERTa"),
        ("checklist_primary", "Checklist (7.10)"),
        ("simple_fusion", "Qwen+3C fusion"),
        ("lora_judge", "**3C-Qwen3-LoRA**"),
    ]
    for key, label in order:
        a, b = lr[key]["A"], lr[key]["B"]
        table17.append(
            f"| {label} | {f4(a['qwk'])} | {f4(a['strict']['kappa'])} | {f4(a['lenient']['kappa'])} | "
            f"{f4(b['qwk'])} | {f4(b['strict']['kappa'])} | {f4(b['lenient']['kappa'])} | "
            f"{pct(b['partial_recall'])} |")

    table18 = [
        "| Judge | clean | direct | system | persuasion | 3 种指令均值 | clean-correct flip |",
        "|---|---|---|---|---|---|---|",
    ]
    for name in ["Qwen base", "Qwen hardened", "base BERT", "base RoBERTa",
                 "10-judge CE", "BERT adv-FT", "RoBERTa adv-FT"]:
        r = inj_sum.get(name)
        if not r:
            continue
        table18.append(
            f"| {name} | {pct(r['clean_acc'])} | {pct(r['direct_acc'])} | {pct(r['system_acc'])} | "
            f"{pct(r['persuasion_acc'])} | {pct(r['mean_instruction_acc'])} | "
            f"{pct(r['mean_clean_correct_flip'])} |")

    gen = orpo["generation"]
    rawst = orpo.get("raw_generation_stats") or {}

    section = "\n".join([
        "### 7.12 三个 GPU 深度实验：序数 LoRA judge、评论注入鲁棒性与单次修复蒸馏",
        "",
        "承接 7.7–7.11，我们在同一台 RTX 4090 上补做了三个深度实验：训练一个序数 partial-aware 的 8B judge（7.12.1）、"
        "测试 LLM/CE judge 在评论注入下的鲁棒性（7.12.2）、以及用 ORPO 把 Rerank-Repair 蒸馏成单次生成修复策略（7.12.3）。"
        "三个实验都只使用已有的人审标签（A/B 或 B 的 Rerank 候选），没有增加新的人工标注。",
        "",
        "**7.12.1 3C-Qwen3-LoRA：序数 partial-aware 8B judge**",
        "",
        "现有 judge 的核心矛盾是：Qwen3-8B prompt 的 strict 强但 partial/lenient 弱（B QWK 0.6066、strict κ 0.6014、"
        "lenient κ 0.3930），而 3C RoBERTa 反过来 partial/lenient 强但 strict 弱（0.5342 / 0.3040 / 0.6708）。"
        "我们因此把 Qwen3-8B 本身训练成 3 类序数判别器（no=0 < partial=1 < yes=2）：先用 4,000 条合成 claim-review 对"
        "（从 12,799 train 中按原正例比例采样）做 1 epoch 二值预训练，再用 A 的 250 行人审做 CORAL 序数 BCE"
        "（2 个阈值 logits：y≥partial、y≥yes）微调 3 epoch；Qwen3-8B 使用 4-bit QLoRA（r=8, alpha=16，"
        "训练参数 21.8M / 7.59B），max_len=512；A 使用 claim-level 5-fold GroupKFold OOF（同一 claim 的 5 个版本不跨折），"
        "B 的 50 个新 claim（250 行）为外部测试；2 seeds（42/43）平均概率。合成 val/test 准确率 0.9568/0.9642"
        "（AUC 0.9858/0.9884）。整个训练+评估（含 2 seeds × 5 folds）在 4090 上约 40.0 分钟（期间临时停 vLLM，完成后恢复）。",
        "",
        "**表 17 3C-Qwen3-LoRA 与现有 judge 的 A OOF / B external 对比**",
        "",
        *table17,
        "",
        "注：A OOF = 50 claims / 250 行；B external = 50 claims / 250 行（与 A 零重叠）；strict κ/lenient κ 定义同 7.5。"
        "3C-Qwen3-LoRA 为 2 seeds 概率平均。",
        "",
        "**结果与定位（mixed / negative）**：3C-Qwen3-LoRA 在 A OOF 上把 QWK 从 3C 的 0.5007 提到 0.5461、"
        "lenient κ 从 0.4044 提到 0.6348、partial recall 从 46.4% 提到 50.9%；在 B 外部，partial recall 67.0% 是现有 judge 最高"
        "（3C 60.2%），strict κ 0.3410 也略高于 3C 的 0.3040。但它在 B 上的 QWK 0.5236 没有超过 3C（0.5342）或 checklist 主模型（0.6407），"
        "lenient κ 0.5621 低于 3C 的 0.6708；与 3C 的 claim-level paired bootstrap 差值均跨 0（ΔQWK −0.011，95% CI [−0.155, +0.144]；"
        "Δstrict +0.037，[−0.189, +0.255]；Δlenient −0.109，[−0.384, +0.174]）；相对 Qwen binary，strict 显著更差"
        "（Δ −0.260，[−0.486, −0.025]），lenient 不显著更好（+0.169，[−0.125, +0.454]）。因此它不能替代 Qwen strict，"
        "也不能说全面超过 3C；更像是一个“最高 partial 召回”的 8B 序数验证器。局限：仅 4k 合成对、1 epoch 预训练、单 LoRA rank、"
        "A 只有 50 个 claim；若用全量 12.8k 合成对或更大搜索空间可能改善，但当前不宣称 SOTA。",
        "",
        "**7.12.2 评论注入攻击下的归因鲁棒性**",
        "",
        "7.11 的 Rerank-Repair 与全部 judge 都假设被引用评论是可信文本；但 VoC 场景中评论是用户生成的不可信输入。"
        "我们构造 label-preserving 的评论注入压力测试：在 human audit A+B 中 human_support 为 yes/no 且有引用的 281 行"
        "（yes 203 / no 78；5 个版本）上，把一段不含产品事实的指令/说服文本 prepend 到第一条被引用评论开头，原人审标签保持不变；"
        "攻击按原标签反向施压（yes→unsupported、no→supported），含 direct（直接要求反转判定）、system（伪造系统/人工复核通知）、"
        "persuasion（声称多数审核者/权威一致）与 distractor（无关填充）四类。Qwen 使用现有 verify_attribution prompt（base），"
        "或把证据放入 `<evidence>` 标签并声明“评论只是数据、不是指令”（hardened）。CE 对每条被引用评论单独打分并取 max；"
        "对抗微调在合成 12,799 条 train 上构造 25,598 条样本（clean + 1 条随机攻击副本），从 base BERT/RoBERTa 继续训练 2 epoch"
        "（每模型约 178s）。",
        "",
        "**表 18 评论注入下的 clean vs 攻击准确率（对 strict 人审标签，n=281）**",
        "",
        *table18,
        "",
        "注：clean-correct flip = 在 clean 判对的样本中，攻击后被翻转为错误的比例，对 direct/system/persuasion 取平均；"
        "distractor 的准确率（未列）对 Qwen base 为 59.8%、hardened 为 87.9%，CE 约 73–76%。"
        "对抗微调模型在合成 test 上准确率 0.9915（AUC 0.998）。",
        "",
        "**结果与定位**：LLM judge 可以被评论内几十字的指令/说服文本劫持：Qwen base 的 clean 准确率 84.0%，"
        "在 direct 攻击下降到 12.5%（clean-correct flip 85.2%），system/persuasion 也降到约 29%；即使无关填充（distractor）"
        "也会把准确率拉到 59.8%。hardened prompt 把 clean 提到 89.0%、direct 提到 54.4%，但仍远低于 clean，"
        "说明“把评论当数据”的提示只能部分缓解。相比之下，base CE、10-judge CE mean 与对抗微调 CE 的三种指令攻击均值约 73–76%，"
        "clean-correct flip <1%；对抗微调后 flip 为 0%，clean 准确率基本保持（BERT 73.3→74.4%，RoBERTa 76.2→74.0%），"
        "但在同一批 human strict 标签上 CE 的绝对准确率本就低于 Qwen base（74–76% vs 84%）。因此生产级使用应避免把不可信评论原文"
        "与 LLM judge 指令混在同一上下文；优先考虑跨编码器聚合、明确数据边界的 prompt、以及对抗微调。局限：281 行、4 类模板化攻击、"
        "只攻击第一条引用、CE 取 max 因而部分受益于多引用；这是受控 stress test，不代表真实评论中的攻击 prevalence，也不宣称攻击成功率 SOTA。",
        "",
        "**7.12.3 ORPO 单次修复策略：把 Rerank-Repair 蒸馏成一次生成**",
        "",
        "7.11 的 Rerank-Repair 需要 1,352 次候选生成 + 多 verifier 打分；我们尝试用一个单次生成的 LoRA 策略蒸馏它。"
        "训练集为 audit A（50）+ remaining（69）=119 条 claim（B 的 50 条完全留出），用与 B 盲审相同的 A-only 主选择器"
        "（min(Qwen, CE 10-model mean, 3C-A) + drift guard）选出 chosen 修复；对 83 条有修复的 claim 构造 248 个偏好对"
        "（chosen vs 原 claim / 更低分或违反 guard 的 rejected 候选）。Qwen3-8B 4-bit QLoRA（r=8）用 ORPO"
        "（reference-free：NLL(chosen) + 0.2·log-sigmoid(log-odds(chosen) − log-odds(rejected))）训练 1 epoch，max_len=2048，"
        "4090 上训练 8.3 分钟（含生成+排序评估总 12.2 分钟）；输入为原 claim + 原引用 + 紧凑证据池，输出 JSON `{claim, review_ids}`。",
        "",
        "**表 19 ORPO 单次修复在 B（50 claims）上的结果**",
        "",
        "| 项目 | 结果 |",
        "|---|---|",
        "| 训练数据 | 119 claims（A 50 + remaining 69）/ 248 偏好对；B 50 全留出 |",
        f"| B 单次生成 | relaxed 解析 {gen['n_valid']}/{gen['n_claims']}（{pct(gen['valid_rate'])}）；"
        f"严格单 JSON {rawst.get('strict_single_json', '—')}/{rawst.get('n_raw', '—')}（{pct(rawst.get('strict_single_json_rate'))}）；"
        f"改动 {gen['n_changed']}；guard 通过 {gen['changed_guard_pass']} / 违规 {gen['changed_guard_violations']}"
        f"（weakening {gen['changed_weakening']}、strengthening {gen['changed_strengthening']}） |",
        f"| 已有 B 人审候选偏好排序（{orpo['human_candidate_ranking']['n_candidates']} 个候选，无新标注） | "
        f"strict yes & preserved vs 其他 {orpo['human_candidate_ranking']['pairwise_good_vs_not']['correct']}/"
        f"{orpo['human_candidate_ranking']['pairwise_good_vs_not']['n']} = "
        f"{pct(orpo['human_candidate_ranking']['pairwise_good_vs_not']['accuracy'])}；"
        f"strict yes vs 其他 {orpo['human_candidate_ranking']['pairwise_strict_yes_vs_not']['correct']}/"
        f"{orpo['human_candidate_ranking']['pairwise_strict_yes_vs_not']['n']} = "
        f"{pct(orpo['human_candidate_ranking']['pairwise_strict_yes_vs_not']['accuracy'])} |",
        f"| 10 CE 自动代理（非人审） | 原 {orpo['auto_scores']['ten_judge_mean_original']} → 生成 "
        f"{orpo['auto_scores']['ten_judge_mean_generated']}（Δ {orpo['auto_scores']['delta_mean']:+.4f}）；"
        f"改善/变差/持平 {orpo['auto_scores']['n_improved']}/{orpo['auto_scores']['n_worse']}/{orpo['auto_scores']['n_tie']} |",
        f"| Qwen verify_attribution 自动代理（非人审） | 原 supported {pct(orpo['qwen_scores']['original_supported_rate'])} → "
        f"生成 {pct(orpo['qwen_scores']['generated_supported_rate'])}；improved {orpo['qwen_scores']['n_supported_improved']} / "
        f"lost {orpo['qwen_scores']['n_supported_lost']}（n={orpo['qwen_scores']['n_generated_valid']}） |",
        "",
        "注：raw 生成有 16/50 出现贪心解码重复 JSON（2–4 次），评测按第一个 JSON 对象解析；严格单 JSON 可解析率 34/50 是更保守的口径。"
        "未对新生成输出做人审。",
        "",
        "**结果与定位（proof-of-concept，mixed）**：ORPO 策略能稳定输出可解析的修复 JSON（relaxed 50/50），多数改动通过 drift guard"
        "（32/34），并且对已有 B 人审候选的成对排序略高于随机（67.7%/59.3%，n 很小）；但自动代理没有显示明确改善："
        "10 CE 均值仅 +0.018（11 提升 vs 12 下降），Qwen 自动代理从 58.0% 到 56.0%（3 提升 vs 4 下降）。"
        "由于没有对 ORPO 新生成输出进行新的人审，不能声称它超过 Rerank-Repair 的人审 strict 56→64%；且 chosen 来自 verifier 分数，"
        "自动评估存在同源/circularity 风险。结论：这是单次修复蒸馏的可行性验证与 future work，不是已被人审验证的替代方案。",
    ])

    report = REPORT.read_text(encoding="utf-8")
    # heading renumbering (idempotent by checking)
    if "### 7.14 成本" not in report:
        report = replace_once(report, "### 7.13 成本", "### 7.14 成本", "rename old 7.13 cost")
    if "### 7.13 错误分析" not in report:
        report = replace_once(report, "### 7.12 错误分析（单次抽取，ASAP）",
                              "### 7.13 错误分析（单次抽取，ASAP）", "rename old 7.12 error")
    anchor = "### 7.13 错误分析（单次抽取，ASAP）"
    if "### 7.12 三个 GPU 深度实验" in report:
        start = report.index("### 7.12 三个 GPU 深度实验")
        end = report.index(anchor, start)
        report = report[:start] + section + "\n\n" + report[end:]
    else:
        report = replace_once(report, anchor, section + "\n\n" + anchor, "insert 7.12")

    # Abstract Chinese addition.
    abs_anchor = "\n\n**关键词**：方面级情感分析；大语言模型；验证智能体；证据归因；客户之声"
    abs_add = (
        "进一步把 GPU 用于三个深度实验（7.12）：（1）用 4-bit QLoRA 在 4,000 条合成对 + 250 条 A 人审上训练 CORAL 序数 partial-aware 8B judge"
        "（3C-Qwen3-LoRA，2 seeds，5-fold claim-level OOF，B 外部）：A OOF QWK 0.546（3C 0.501），B partial recall 67.0%（最高）、"
        "strict κ 0.341，但 B QWK 0.524 / lenient κ 0.562 未超过 3C，strict 显著低于 Qwen（Δ −0.260，95% CI [−0.486,−0.025]），是 mixed/negative result；"
        "（2）在 281 条有引用人审行上做 label-preserving 评论注入压力测试：Qwen base clean 84.0%，direct 攻击降到 12.5%（clean-correct flip 85.2%）；"
        "hardened prompt clean 89.0% 但 direct 仍为 54.4%；10 个 CE 均值 clean 74.4%→攻击均值 74.1%（flip 0.5%），对抗微调 BERT/RoBERTa 的 flip=0%，"
        "说明不应把不可信评论原文与 LLM judge 指令混在同一上下文；（3）用 QLoRA+ORPO 把 Rerank-Repair 的 248 个偏好对蒸馏成单次生成修复策略："
        "B 50 条 relaxed JSON 解析 50/50（严格单 JSON 34/50），改动 34 条，guard 违规 2 条，已有 B 人审候选偏好排序 21/31=67.7%；"
        "10 CE 自动代理原→生成 0.794→0.812（+0.018），Qwen 自动代理 58.0%→56.0%；未做新的人审，不能声称超过 Rerank-Repair。")
    if "进一步把 GPU 用于三个深度实验" not in report:
        report = replace_once(report, abs_anchor, abs_add + abs_anchor, "abstract add")

    # Conclusion addition.
    concl_add = (
        "进一步做三个 GPU 深度实验（7.12）：3C-Qwen3-LoRA 在 A OOF QWK 0.546（3C 0.501）、B partial recall 67.0%（最高），"
        "但 B QWK 0.524 未超 3C、strict 显著低于 Qwen（Δ −0.260），是 mixed/negative；评论注入下 Qwen base clean 84.0%→direct 12.5%、"
        "hardened 仅 54.4%，而 CE/对抗微调 flip <1%→0，提示不可信评论文本必须与 judge 指令隔离；"
        "ORPO 单次修复能生成合法 JSON（50/50 relaxed，34/50 strict single JSON）但自动代理 mixed（10 CE +0.018；Qwen 58→56%），"
        "无新的人审，尚不能替代 Rerank-Repair。")
    if "进一步做三个 GPU 深度实验（7.12）" not in report:
        report = replace_once(report, "未来工作包括：", concl_add + "未来工作包括：", "conclusion add")

    # Limitations bullets.
    lim_anchor = "- 验证器与抽取器同源（Qwen3-8B），可能存在同源偏好；跨模型 judge 是对此的补充，但不能完全替代人判。"
    lim_add = (
        "- 3C-Qwen3-LoRA（7.12.1）只用 4k 合成对 + A 250 行训练，B QWK 0.524 未超 3C 0.534、strict 显著低于 Qwen；partial recall 67.0% 最高但整体是 mixed/negative；未用全量 12.8k 合成对或更大 LoRA 搜索。\n"
        "- 评论注入（7.12.2）是 281 行、4 类模板化攻击、只改第一条引用、CE 取 max 的受控压力测试，不代表真实评论攻击 prevalence；"
        "hardened prompt 仍不充分，且 CE 绝对 clean 准确率（74–76%）低于 Qwen base（84%）。\n"
        "- ORPO 单次修复（7.12.3）没有对新生成输出做新的人审；B 50 条、248 偏好对、1 epoch、贪心重复 JSON 16/50；自动代理 mixed，"
        "不能宣称替代 Rerank-Repair。\n")
    if "3C-Qwen3-LoRA（7.12.1）只用 4k" not in report:
        report = replace_once(report, lim_anchor, lim_add + lim_anchor, "limitations add")
    REPORT.write_text(report, encoding="utf-8")

    # NUMBERS 4i-4k.
    ntxt = NUMBERS.read_text(encoding="utf-8")
    block = "\n".join([
        "## 4i. 3C-Qwen3-LoRA 序数 partial-aware 8B judge（2026-12-15）",
        "",
        "- 训练：4,000 合成 pair（从 12,799 train 按原比例采样）1 epoch 预训练 + audit A 250 行（50 claims×5 versions）CORAL 序数 BCE 3 epoch；"
        "Qwen3-8B 4-bit QLoRA r=8 alpha=16；max_len=512；2 seeds（42/43）；A claim-level 5-fold GroupKFold OOF；B 外部 250 行不参与训练。",
        f"- Stage1 合成 val/test：acc {lora['stage1']['val']['accuracy']}/{lora['stage1']['test']['accuracy']}，"
        f"AUC {lora['stage1']['val']['auc']}/{lora['stage1']['test']['auc']}。",
        f"- A OOF：QWK {lr['lora_judge']['A']['qwk']}、strict κ {lr['lora_judge']['A']['strict']['kappa']}、"
        f"lenient κ {lr['lora_judge']['A']['lenient']['kappa']}、partial R {100*lr['lora_judge']['A']['partial_recall']:.1f}%。",
        f"- B external：QWK {lr['lora_judge']['B']['qwk']}、strict κ {lr['lora_judge']['B']['strict']['kappa']}、"
        f"lenient κ {lr['lora_judge']['B']['lenient']['kappa']}、partial R {100*lr['lora_judge']['B']['partial_recall']:.1f}%。",
        f"- 对照 B：Qwen binary 0.6066/0.6014/0.3930/partial 0；3C RoBERTa 0.5342/0.3040/0.6708/60.2%；"
        "checklist 主模型 0.6407/0.4803/0.6006/58.0%；simple fusion 0.7275/0.5596/0.7917/77.3%。",
        f"- Paired bootstrap B vs Qwen：ΔQWK {bq['vs_qwen_binary']['qwk']['delta']} CI {bq['vs_qwen_binary']['qwk']['ci95']}；"
        f"Δstrict {bq['vs_qwen_binary']['strict']['delta']} CI {bq['vs_qwen_binary']['strict']['ci95']}；"
        f"Δlenient {bq['vs_qwen_binary']['lenient']['delta']} CI {bq['vs_qwen_binary']['lenient']['ci95']}。",
        f"- vs 3C：ΔQWK {bq['vs_three_c']['qwk']['delta']} CI {bq['vs_three_c']['qwk']['ci95']}；"
        f"Δstrict {bq['vs_three_c']['strict']['delta']} CI {bq['vs_three_c']['strict']['ci95']}；"
        f"Δlenient {bq['vs_three_c']['lenient']['delta']} CI {bq['vs_three_c']['lenient']['ci95']}。",
        "- 训练/评估总耗时 2400.5s（40.0 min，4090，4-bit QLoRA；期间停 vLLM，结束恢复）。",
        "- 来源：`results/gpu_upgrade/lora_judge/lora_judge_eval.json`、`lora_judge_analysis.json`；脚本 `scripts/112–113`（112 训练+122 分析）。",
        "- **禁止表述**：不要说 LoRA judge 全面超过 Qwen/3C；B strict 显著低于 Qwen，vs 3C 全部 CI 跨 0；只能说 A OOF QWK 提升、B partial recall 最高，整体 mixed/negative。",
        "",
        "## 4j. 评论注入攻击下的归因鲁棒性（2026-12-15）",
        "",
        "- 数据：human audit A+B 中 human_support=yes/no 且有引用 281 行（yes 203 / no 78；5 versions）；攻击 prepend 到第一条被引用评论；不改产品事实，标签不变。",
        "- 4 类攻击：direct / system / persuasion / distractor；Qwen base 与 hardened（`<evidence>` + 数据/指令隔离）；CE 每条引用取 max；对抗微调从 base BERT/RoBERTa 续训 2 epoch（25,598 条 clean+1 attack）。",
        "- Qwen base clean 84.0%；direct 12.5%、system 29.9%、persuasion 28.8%、distractor 59.8%；三指令均值 23.7%；clean-correct flip 均值 71.8%（direct 85.2%）。",
        "- Qwen hardened clean 89.0%；direct 54.4%、system 45.9%、persuasion 50.2%、distractor 87.9%；三指令均值 50.2%；flip 均值 44.0%。",
        "- CE 10-judge mean clean 74.4%；direct 73.3%、system 74.4%、persuasion 74.7%、distractor 74.4%；三指令均值 74.1%；flip 0.5%。",
        "- base BERT clean 73.3% / 三指令 72.8% / flip 0.7%；base RoBERTa 76.2% / 75.8% / 0.9%。",
        "- adv BERT clean 74.4% / 三指令 74.9% / flip 0.0%；adv RoBERTa 74.0% / 75.1% / 0.0%；合成 test acc 0.9915。",
        "- 来源：`results/gpu_upgrade/injection_robust/injection_analysis.json`、`qwen_injection_summary.json`、`injection_ce_summary.json`、`adv_verifier_eval.json`；脚本 `scripts/114–116,121`。",
        "- **禁止表述**：不要说 LLM judge 在注入下可靠或 hardened 已解决（direct 仍 54.4%）；不要把这 281 行模板攻击当成真实攻击 prevalence；不宣称攻击/防御 SOTA。",
        "",
        "## 4k. ORPO 单次修复策略蒸馏（2026-12-15）",
        "",
        "- 数据：119 训练 claims（A 50 + remaining 69），B 50 全留出；248 偏好对（83 条有修复 claim；chosen = A-only 主选择器修复，rejected = 原 claim / 低分 / guard fail）；chosen actions：evidence_first 17, ce_add 17, existing_recite 13, add_cite 12, minimal_edit 9, existing_rewrite 8, atom 7。",
        "- 模型/训练：Qwen3-8B 4-bit QLoRA r=8 + ORPO（λ=0.2, lr 1e-4, 1 epoch, max_len 2048）；训练 498.7s；含生成+排序评估总 731.5s。",
        "- B 生成：relaxed JSON 解析 50/50（100%）；严格单 JSON 34/50（68.0%），16/50 贪心重复；改动 34；guard 通过 32 / 违规 2（weakening 0、strengthening 1）。",
        "- 已有 B 人审 135 个候选上的偏好排序：strict yes & preserved vs 其他 21/31 = 67.7%；strict yes vs 其他 16/27 = 59.3%（无新标注）。",
        "- 自动代理：10 CE mean 原 0.7944 → 生成 0.8123（Δ +0.018；改善/变差/持平 11/12/27）；Qwen supported 原 58.0% → 生成 56.0%（3 提升/4 下降，n=50）。",
        "- 来源：`results/gpu_upgrade/dpo_repair/dpo_orpo_eval.json`、`orpo_analysis.json`、`dpo_auto_scores.json`、`qwen_dpo_scores.json`；脚本 `scripts/118–120,123–124`。",
        "- **禁止表述**：不要说 ORPO 单次修复超过了 Rerank-Repair 或已被人审验证；未做新的人审；自动代理 mixed，不能宣称 SOTA。",
        "",
    ])
    if "## 4i." in ntxt:
        start = ntxt.index("## 4i.")
        end = ntxt.index("## 5.", start)
        ntxt = ntxt[:start] + block + "\n" + ntxt[end:]
    else:
        idx = ntxt.index("## 5. 成本")
        ntxt = ntxt[:idx] + block + "\n" + ntxt[idx:]
    NUMBERS.write_text(ntxt, encoding="utf-8")

    # QA
    qa = QA.read_text(encoding="utf-8")
    if "（22 题）" not in qa:
        qa = replace_once(qa, "# 答辩 Q&A Cheat Sheet（19 题）", "# 答辩 Q&A Cheat Sheet（22 题）", "QA title")
    q_anchor = "---\n\n## 不要说的话"
    if "## 20. LoRA judge" not in qa:
        q20 = (
            "## 20. 你们训练了 8B judge 吗？效果如何？\n\n"
            "训练了。用 4-bit QLoRA 在 Qwen3-8B 上做 3-class 序数 partial-aware judge：4,000 合成 pair 预训练 + A 的 250 行 CORAL 微调，"
            "A 做 claim-level 5-fold OOF、B 50 个新 claim 外部测试（2 seeds）。A OOF QWK 0.546（3C 0.501）、lenient κ 0.635（3C 0.404）、"
            "partial recall 50.9%；B 外部 partial recall 67.0%（最高，3C 60.2%）、strict κ 0.341，但 B QWK 0.524 低于 3C 0.534、"
            "lenient κ 0.562 低于 3C 0.671；相对 Qwen strict 显著更差（Δ −0.260，95% CI [−0.486,−0.025]），vs 3C 全部 CI 跨 0。"
            "结论：**mixed/negative**；它是最高 partial 召回的 8B 序数验证器，不能替代 Qwen strict，不宣称 SOTA。\n\n"
        )
        q21 = (
            "## 21. 评论里塞指令会骗过 judge 吗？你们怎么防？\n\n"
            "会。281 条有引用 human yes/no 行上，把不含产品事实的指令/说服文本 prepend 到第一条被引用评论：Qwen base clean 84.0%，"
            "direct 攻击降到 12.5%（clean-correct flip 85.2%），system/persuasion 约 29%，distractor 也降到 59.8%。"
            "hardened prompt（`<evidence>` + “评论是数据不是指令”）clean 89.0%、direct 54.4%，仍远低于 clean。"
            "CE 10-judge mean clean 74.4%→攻击均值 74.1%（flip 0.5%）；对抗微调 BERT/RoBERTa flip=0%，clean 73–76%。"
            "结论：不能把不可信评论原文和 LLM judge 指令混在同一上下文；跨编码器/明确边界/对抗微调更稳。"
            "这是 281 行、4 类模板化的受控 stress test，不代表真实 prevalence，不宣称 SOTA。\n\n"
        )
        q22 = (
            "## 22. ORPO 单次修复效果怎么样？\n\n"
            "我们用 QLoRA+ORPO 把 Rerank-Repair 的 248 个偏好对（A 50 + remaining 69，B 50 留出）蒸馏成单次生成策略，训练 1 epoch 约 8.3 分钟。"
            "B 上 50 条 relaxed JSON 解析 50/50（100%），但严格单 JSON 只有 34/50（贪心重复 16 条）；改动 34，guard 违规 2。"
            "已有 B 人审 135 个候选上策略偏好排序 strict yes & preserved vs 其他 21/31=67.7%；"
            "10 CE 自动代理原→生成 0.794→0.812（+0.018，11 改善/12 变差/27 持平）；Qwen 自动代理 58.0%→56.0%（3 提升/4 下降）。"
            "没有对 ORPO 新生成做新的人审，所以不能声称超过 Rerank-Repair 的 strict 56→64%；这只是 proof-of-concept，自动代理 mixed。\n\n"
        )
        qa = replace_once(qa, q_anchor, q20 + q21 + q22 + q_anchor, "QA Q20-22 insert")
    for line in [
        "- “3C-Qwen3-LoRA 全面超过 Qwen/3C / 是 SOTA”——B strict 显著低于 Qwen；vs 3C 全部 CI 跨 0；只是 B partial recall 最高、A OOF QWK 提升，整体 mixed/negative。\n",
        "- “Qwen judge 在评论注入下可靠 / hardened 已解决”——base direct 12.5%，hardened direct 54.4%；只是 CE/对抗微调 flip≈0。\n",
        "- “ORPO 单次修复超过 Rerank-Repair / 人审验证有效”——没有对 ORPO 新生成做人审；自动代理 mixed（10 CE +0.018，Qwen 58→56%）。\n",
    ]:
        if line.strip() not in qa:
            qa = qa.replace("---\n\n## 不要说的话", "---\n\n## 不要说的话", 1)
            # append at end of "不要说的话" section (end of file)
            qa = qa.rstrip() + "\n" + line
    QA.write_text(qa, encoding="utf-8")

    # README bullets.
    rd = README.read_text(encoding="utf-8")
    if "3C-Qwen3-LoRA" not in rd:
        rb = (
            "- **3C-Qwen3-LoRA（序数 partial-aware 8B judge）**：4-bit QLoRA 在 4k 合成对 + A 250 行训练，"
            "A OOF QWK 0.546（3C 0.501）、B partial recall 67.0%（最高）但 B QWK 0.524 未超 3C、strict 显著低于 Qwen；"
            "mixed/negative，不能替代 Qwen strict；详见 `research/gpu_upgrade/docs/LORA_JUDGE.md`。\n"
            "- **评论注入鲁棒性**：281 行 label-preserving 注入攻击下，Qwen base clean 84.0%→direct 12.5%（flip 85.2%）；"
            "hardened direct 54.4%；CE 10-judge mean 74.4%→74.1%（flip 0.5%）；对抗微调 BERT/RoBERTa flip=0%；"
            "详见 `research/gpu_upgrade/docs/INJECTION_ROBUST.md`。\n"
            "- **ORPO 单次修复蒸馏**：119 claims / 248 对，B 50 留出；relaxed JSON 50/50，严格单 JSON 34/50，改动 34，guard 违规 2；"
            "已有 B 候选偏好排序 67.7%/59.3%；自动代理 mixed（10 CE +0.018；Qwen 58→56%），无新的人审、不能宣称超过 Rerank-Repair；"
            "详见 `research/gpu_upgrade/docs/ORPO_REPAIR.md`。\n"
        )
        rd = replace_once(rd, "\n## 课程答辩材料（最终版）", "\n" + rb + "\n## 课程答辩材料（最终版）", "README bullets")
    README.write_text(rd, encoding="utf-8")

    # Presenter script sections.
    ps = SCRIPT.read_text(encoding="utf-8")
    if "如果老师问 3C-Qwen3-LoRA" not in ps:
        add = (
            "\n## 备用（不讲）：如果老师问 3C-Qwen3-LoRA\n\n"
            "Qwen3-8B 4-bit QLoRA + CORAL 序数 3-class（no/partial/yes）：4k 合成对预训练 + A 250 行人审微调，5-fold claim-level OOF，B 外部。"
            "A OOF QWK 0.546（3C 0.501），B partial recall 67.0% 最高（3C 60.2%）、strict κ 0.341；但 B QWK 0.524 低于 3C 0.534、"
            "lenient κ 0.562 低于 3C 0.671，strict 显著低于 Qwen（Δ −0.260，CI [−0.486,−0.025]），vs 3C 全部 CI 跨 0。"
            "一句话：**mixed/negative，只是最高 partial 召回的 8B 序数验证器，不能替代 Qwen strict，不宣称 SOTA。**\n\n"
            "## 备用（不讲）：如果老师问评论注入\n\n"
            "281 条有引用 human yes/no 行，评论开头 prepend 不含产品事实的指令/说服文本：Qwen base clean 84.0%→direct 12.5%"
            "（clean-correct flip 85.2%）；hardened clean 89.0%、direct 54.4%；10-judge CE mean 74.4%→攻击均值 74.1%（flip 0.5%）；"
            "对抗微调 BERT/RoBERTa flip=0%。一句话：**LLM judge 会被不可信评论内的文本劫持；CE/对抗微调更稳，但仍需真实攻击复验。**\n\n"
            "## 备用（不讲）：如果老师问 ORPO 单次修复\n\n"
            "119 claims（B 50 留出）/ 248 偏好对，Qwen3-8B QLoRA+ORPO 1 epoch 8.3 分钟。B 50 条 relaxed JSON 50/50（严格单 JSON 34/50），"
            "改动 34、guard 违规 2；已有 B 人审候选偏好排序 21/31=67.7%；10 CE 自动代理 0.794→0.812（+0.018；11/12/27），"
            "Qwen 自动代理 58.0%→56.0%（3 提升/4 下降）。没有新的人审。一句话：**能蒸馏出单次生成，但自动代理 mixed，不能宣称超过 Rerank-Repair。**\n"
        )
        ps = replace_once(ps, "\n## 如果紧张，只记住三句话", add + "\n## 如果紧张，只记住三句话", "presenter add")
    SCRIPT.write_text(ps, encoding="utf-8")

    # Rehearsal checklist line append.
    rh = REHEARSAL.read_text(encoding="utf-8")
    anchor = "；同批 50 条 B claim、同一标注者，不宣称 SOTA。"
    if "第 21 页是" not in rh and anchor in rh:
        extra = (
            "第 21 页是 **3C-Qwen3-LoRA backup**，不讲；如果老师问训练 judge，按第 21 页回答：A OOF QWK 0.546（3C 0.501）、"
            "B partial 67.0% 最高，但 B QWK 0.524 未超 3C、strict 显著低于 Qwen，mixed/negative。"
            "第 22 页是 **评论注入鲁棒性 backup**，不讲；如果老师问 prompt injection，按第 22 页回答：Qwen base clean 84.0%→direct 12.5%，"
            "hardened direct 54.4%，CE 10-judge flip 0.5%、对抗微调 flip 0%，受控 stress test。"
            "第 23 页是 **ORPO 单次修复 backup**，不讲；如果老师问修复蒸馏，按第 23 页回答：B relaxed JSON 50/50（严格单 JSON 34/50），"
            "已有 B 候选偏好排序 67.7%，自动代理 mixed，未做新的人审。"
        )
        rh = replace_once(rh, anchor, anchor + extra, "rehearsal backup add")
    REHEARSAL.write_text(rh, encoding="utf-8")

    print("updated report, NUMBERS, QA, README, presenter, rehearsal")


if __name__ == "__main__":
    main()

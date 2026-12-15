"""Consolidate Experiment 3 (ORPO repair policy) results and write
research/gpu_upgrade/docs/ORPO_REPAIR.md.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/gpu_upgrade/dpo_repair"
EVAL = RDIR / "dpo_orpo_eval.json"
RAW = RDIR / "raw/dpo_b_generations.jsonl"
AUTO = RDIR / "dpo_auto_scores.json"
QWEN = RDIR / "qwen_dpo_scores.json"
OUT = RDIR / "orpo_analysis.json"
DOC = ROOT / "research/gpu_upgrade/docs/ORPO_REPAIR.md"
STATS = RDIR / "dpo_data_stats.json"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def pct(x):
    return "—" if x is None else f"{100*x:.1f}%"


def main() -> None:
    d = load(EVAL) or {}
    stats = load(STATS) or {}
    auto_raw = load(AUTO)
    qwen_raw = load(QWEN)
    auto = auto_raw.get("summary") if auto_raw else None
    qwen = qwen_raw.get("summary") if qwen_raw else None
    raw_stats = None
    if RAW.exists():
        import json as _json
        from collections import Counter
        rows = [_json.loads(l) for l in open(RAW, encoding="utf-8") if l.strip()]
        occ = Counter(r["raw_generated"].count('{"claim"') for r in rows)
        strict_single = 0
        for r in rows:
            try:
                obj = _json.loads(r["raw_generated"].strip())
                if isinstance(obj, dict):
                    strict_single += 1
            except Exception:
                pass
        raw_stats = {
            "n_raw": len(rows),
            "json_occurrence_counts": dict(occ),
            "strict_single_json": strict_single,
            "strict_single_json_rate": round(strict_single / max(len(rows), 1), 4),
        }
    meta = d.get("meta", {})
    gen = d.get("generation", {})
    rank = d.get("b_human_candidate_ranking", {})
    out = {
        "meta": meta,
        "data_stats": stats,
        "train_seconds": d.get("train_seconds"),
        "generation": gen,
        "raw_generation_stats": raw_stats,
        "human_candidate_ranking": {k: v for k, v in rank.items() if k != "rows"},
        "auto_scores": auto,
        "qwen_scores": qwen,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 单次修复策略蒸馏：ORPO 把 Rerank-Repair 压缩成一次生成（Experiment 3）\n",
        "日期：2026-12-15 · 训练集：audit A（50）+ remaining（69）=119 条 claim，B 的 50 条完全留出；"
        f"共 {stats.get('n_pairs', '—')} 个偏好对（chosen = A-only 主选择器的修复，rejected = 原 claim / 更低分或违反 guard 的候选）。"
        "动作分布：" + json.dumps(stats.get("chosen_action_counts", {}), ensure_ascii=False) + "。\n",
        "**方法**：Qwen3-8B 4-bit QLoRA + ORPO（reference-free 的单阶段偏好优化）："
        "NLL(chosen) + λ·log-sigmoid(log-odds(chosen) − log-odds(rejected))。"
        f"训练配置：λ={meta.get('lambda_orpo')}, epochs={meta.get('epochs')}, lr={meta.get('lr')}, "
        f"max_len={meta.get('max_len')}, 单卡 4090，用时 {d.get('train_seconds', 0)/60:.1f} 分钟。"
        "输入为原 claim + 原引用 + 证据池（紧凑证据摘要），输出为 JSON `claim` + `review_ids`。\n",
        "## 1) B 上单次生成（自动指标）\n",
        f"- 50 条 B claim；有效 JSON {gen.get('n_valid', '—')}/{gen.get('n_claims', '—')}（{pct(gen.get('valid_rate'))}）；"
        f"改动 {gen.get('n_changed', '—')} 条；改动中 guard 通过 {gen.get('changed_guard_pass', '—')}，"
        f"违规 {gen.get('changed_guard_violations', '—')}，weakening {gen.get('changed_weakening', '—')}，"
        f"strengthening {gen.get('changed_strengthening', '—')}。",
    ]
    if raw_stats:
        lines.append(
            f"- 原始生成输出：严格单 JSON 可解析 {raw_stats['strict_single_json']}/{raw_stats['n_raw']} "
            f"（{pct(raw_stats['strict_single_json_rate'])}）；其余为贪心解码重复 JSON（出现次数分布 "
            f"{raw_stats['json_occurrence_counts']}），评测按第一个 JSON 对象解析。")
    if auto:
        lines.append(
            f"- 10 CE 自动代理（非人审）：原 claim 均值 {auto.get('ten_judge_mean_original', '—')}，"
            f"生成均值 {auto.get('ten_judge_mean_generated', '—')}，Δ {auto.get('delta_mean', '—')}；"
            f"改善/变差/持平 = {auto.get('n_improved')}/{auto.get('n_worse')}/{auto.get('n_tie')}。")
    if qwen:
        lines.append(
            f"- Qwen verify_attribution 自动代理：原 claim supported {pct(qwen.get('original_supported_rate'))}，"
            f"生成 supported {pct(qwen.get('generated_supported_rate'))}；"
            f"improved {qwen.get('n_supported_improved')} / lost {qwen.get('n_supported_lost')}（n={qwen.get('n_generated_valid')}）。")
    lines += [
        "",
        "## 2) 已有 B 人审候选上的偏好排序一致性（使用现有人审，无新标注）\n",
        f"- B 上已有候选（原 claim + Rerank-Repair 人审过的改动候选）去重后 {rank.get('n_candidates', '—')} 个；"
        f"策略 log-prob 对 human `strict yes & preserved` vs 其他候选的成对正确率："
        f"{rank.get('pairwise_good_vs_not', {}).get('accuracy', '—')}"
        f"（{rank.get('pairwise_good_vs_not', {}).get('correct', '—')}/{rank.get('pairwise_good_vs_not', {}).get('n', '—')}）；"
        f"对 human `strict yes` vs 其他：{rank.get('pairwise_strict_yes_vs_not', {}).get('accuracy', '—')}"
        f"（{rank.get('pairwise_strict_yes_vs_not', {}).get('correct', '—')}/{rank.get('pairwise_strict_yes_vs_not', {}).get('n', '—')}）。",
        "",
        "## 结论与局限\n",
        "- **能完成什么**：证明 Rerank-Repair 的候选偏好可以被蒸馏进一个单次生成的 LoRA 策略；训练/生成代码、数据、guard 已打通；"
        "B 上输出 validity、guard 和自动 verifier 行为可度量。",
        "- **不能宣称什么**："
        "（1）没有对 ORPO 新生成的 B 输出做新的人审，因此不能声称 human strict 提升；"
        "（2）已有 B 人审候选的成对排序一致性只是“偏好模型对齐”的旁证，且样本小（B 50 claims / 85 个改动候选）；"
        "（3）用于构造 chosen 的 verifier 分数与自动评估存在同源/circularity 风险；"
        "（4）训练仅 248 对、1 epoch（或配置中的 epoch 数）、Qwen3-8B 的评测只做一次前向生成；"
        "（5）ORPO 可能学到缩短/模板化输出，需用更多随机 claim 与新人工审复核。",
        "",
    ]
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print("wrote", OUT, DOC)


if __name__ == "__main__":
    main()

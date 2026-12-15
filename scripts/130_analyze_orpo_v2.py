"""Consolidate Experiment 3b v2 (constrained ORPO) + blind human audit +
Bailian independent judge panel; write ORPO_REPAIR.md and orpo_v2_analysis.json.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RDIR = ROOT / "results/gpu_upgrade/dpo_repair"
OUT = RDIR / "orpo_v2_analysis.json"
DOC = ROOT / "research/gpu_upgrade/docs/ORPO_REPAIR.md"


def load(name):
    p = RDIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def pct(x):
    return f"{100*x:.1f}%"


def main() -> None:
    v2 = load("dpo_orpo_eval_v2.json")
    auto = load("dpo_auto_scores_v2.json")
    qwen = load("qwen_dpo_scores_v2.json")
    audit = load("orpo_audit_results.json")
    bail = load("orpo_bailian_panel.json")
    assert v2 and auto and qwen and audit and bail, "missing v2 artifacts"
    gen = v2["generation"]
    raw = v2["raw_generation_stats"]
    ov, ch = audit["overall"], audit["changed_only"]
    by = audit["by_original_support"]
    auto_s = auto.get("summary", auto)
    qwen_s = qwen.get("summary", qwen)
    panel = bail["models"]

    out = {
        "meta": {
            "date": "2026-12-15",
            "stage": "Experiment 3b v2: constrained single-JSON decoding + blind human audit (33 changed) + 4-model remote panel",
            "note": "No new random claims; unchanged ORPO outputs reuse original B labels; remote judges are automatic and not human gold.",
        },
        "generation_v2": {"generation": gen, "raw_generation_stats": raw,
                          "comparison_to_v1": v2.get("comparison_to_v1")},
        "auto_scores_v2": auto_s,
        "qwen_scores_v2": qwen_s,
        "human_audit": {k: v for k, v in audit.items() if k != "rows"},
        "bailian_panel": {m: {k: v for k, v in s.items() if k != "rows"} for m, s in panel.items()},
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    p_rows = "\n".join(
        f"| {m} | {pct(s['strict_acc_all'])} | {s['strict_kappa_all']:.3f} | {pct(s['lenient_acc_all'])} | "
        f"{pct(s['original_supported_rate'])} → {pct(s['generated_supported_rate'])} | "
        f"{s['supported_gain']} / {s['supported_loss']} |"
        for m, s in panel.items())

    md = f"""# 单次修复策略蒸馏：ORPO 把 Rerank-Repair 压缩成一次生成（Experiment 3）

日期：2026-12-15（v2：约束单 JSON 解码 + 33 条盲人审 + 4 模型远程评审面板）

训练集：audit A（50）+ remaining（69）=119 条 claim，B 的 50 条完全留出；共 248 个偏好对（chosen = A-only 主选择器的修复，rejected = 原 claim / 更低分或违反 guard 的候选）。动作分布：{{"evidence_first": 17, "ce_add": 17, "minimal_edit": 9, "existing_recite": 13, "add_cite": 12, "existing_rewrite": 8, "atom_preserving": 7}}。

**方法**：Qwen3-8B 4-bit QLoRA + ORPO（reference-free 的单阶段偏好优化）：`NLL(chosen) + λ·log-sigmoid(log-odds(chosen) − log-odds(rejected))`。训练配置：λ=0.2, epochs=1, lr=0.0001, max_len=2048, 单卡 4090，训练 8.3 分钟（含生成+排序评估总 12.2 分钟）。输入为原 claim + 原引用 + 证据池（紧凑证据摘要），输出为 JSON `claim` + `review_ids`。

## 0) v1 → v2：先修生成格式，再做盲审

- v1 贪心解码在 16/50 条上重复输出同一 JSON（2–4 次），严格单 JSON 仅 34/50（68.0%）。
- v2 在同一 adapter 上加入 **第一个完整 JSON 对象即停止** 的 stopping criterion；greedy、同一 prompt、同一 adapter。
- v2 结果：严格单 JSON **50/50（100%）**；有效 JSON 50/50；改动 **33 条**（17 条未改动），guard 通过 31 / 违规 2（weakening 0、strengthening 1）。
- 由于开启 KV cache 的 bf16 解码存在轻微非确定性，v2 与 v1 有 7/50 条候选文本或引用不同（43/50 完全一致）；后续自动代理与盲审全部使用 **v2**。

## 1) B 上单次生成（自动指标，v2）

- 10 CE 自动代理（非人审）：原 claim 均值 {auto_s['ten_judge_mean_original']:.4f} → 生成 {auto_s['ten_judge_mean_generated']:.4f}（Δ {auto_s['delta_mean']:+.4f}；改善/变差/持平 {auto_s['n_improved']}/{auto_s['n_worse']}/{auto_s['n_tie']}）。
- Qwen verify_attribution 自动代理（非人审）：原 supported {pct(qwen_s['original_supported_rate'])} → 生成 {pct(qwen_s['generated_supported_rate'])}（improved {qwen_s['n_supported_improved']} / lost {qwen_s['n_supported_lost']}，n=50）。
- 已有 B 人审 135 个候选上的策略偏好排序：strict yes & preserved vs 其他 21/31 = 67.7%；strict yes vs 其他 16/27 = 59.3%（仅旁证，无新标注）。
- **注意**：10 CE 自动代理 +0.025 是唯一正信号，但它与选择器同源，不能替代人审。

## 2) 新盲人审（33 条改动候选；17 条未改动复用 B 原标签）

**协议**：B 的 50 条 claim；v2 输出中 33 条改动的候选由人盲审（隐藏方法名，判定 support = yes/partial/no 与 preserved = yes/no）；17 条未改动输出复用 B 原人审标签（与原 claim 完全相同）；原 claim 标签复用 B 人审。仍是同一批 B claim、同一标注者，不是新随机 claim。

**主结果（overall，n=50）**

| 端点 | 原 claim | ORPO v2 | Δ | fix / broken | McNemar p | claim bootstrap 95% CI |
|---|---|---|---|---|---|---|
| human strict（yes） | 28/50 = 56.0% | 23/50 = 46.0% | **−10.0pp** | 1 / 6 | 0.125 | [−20.0, 0.0]pp |
| strict yes & preserved | 56.0% | 46.0% | −10.0pp | 1 / 6 | 0.125 | [−20.0, 0.0]pp |
| human lenient（yes+partial） | 46/50 = 92.0% | 47/50 = 94.0% | +2.0pp | — | — | — |

- **改动子集（n=33）**：strict 19/33 = 57.6% → 14/33 = **42.4%**（−15.2pp；1 修复 / 6 退化，p=0.125，CI [−30.3,0.0]pp）；preserved 32/33 = **97.0%**。
- **按原始人审标签**：原 yes（n=28）strict 100% → 78.6%（−21.4pp，0/6，p=0.03125，CI [−35.7,−7.1]pp）；原 partial（n=18）0% → 5.6%（1 修复/0 退化，p=1.0）；原 no（n=4）0% → 0%。
- 33 条盲审标签分布：yes 14 / partial 16 / no 3；preserved yes 32 / no 1。
- 失败模式：ORPO 几乎不改变措辞（preserved 97%），但会**新增/替换引用**，引入与 claim 冲突或无关的评论（例：claim 0 新增“快递很快”好评，与“主要痛点”冲突；claim 93 新增“安装也及时”与“安装服务存在不足”冲突；claim 168 移除了卫生间不满的评论但 claim 未改；claim 83 把“部分用户”改成“多数用户”被标为 preserved=no）。
- **结论**：格式修复成功（严格 JSON 50/50），但内容质量在盲人审下**显著方向为负**：strict −10pp（1 修复/6 退化），lenient 略升（92→94%）只是更多 partial 判定。

## 3) 百炼独立 judge 面板（4 个远程模型，非人审）

同一 100 行（50 原 claim + 50 ORPO v2 输出），同一 `verify_attribution` prompt；与 strict 人审标签对比：

| 远程模型 | strict acc | strict κ | lenient acc | 支持率 原→生成 | gain / loss |
|---|---|---|---|---|---|
{p_rows}

- 四个模型均未看到支持率提升：DeepSeek 5/5 持平，qwen-plus 2/1，Kimi 2/3，qwen3.8-flash 1/2；所有配对 McNemar p=1.0。
- 远程模型绝对支持率差异很大（38%–70%），再次说明归因 judge-dependent；但方向一致：ORPO 没有带来支持率收益。
- 仅 10 CE 自动代理（+0.025）偏正，可能因为 CE 与构造 chosen 的选择器同源/共享偏好，不能作为有效证据。
- 模型设置：DeepSeek v4.1-flash 与 qwen-plus 为默认模式；Kimi k3.1-pro 与 qwen3.8-flash 关闭 thinking（`enable_thinking=false`），temperature=0，max_tokens=512–1024。

## 结论与定位（negative / proof-of-concept）

- **能完成什么**：ORPO 可以把 Rerank-Repair 偏好蒸馏成一个单次生成策略；v2 解决贪心重复，严格单 JSON 50/50；输出几乎保持原 claim 措辞（preserved 97%）。
- **不能宣称什么**：新盲人审没有支持 "ORPO 修复有效"：human strict **56.0%→46.0%**（−10pp，1 修复/6 退化），strict&preserved 同步下降；4 个远程 judge 也无显著提升（qwen-plus +2pp、2/1；其余持平或略降）；因此 **ORPO 单次策略不能替代 Rerank-Repair**，本轮 P0 结论是负结果。
- 原因推测：用 verifier 构造的 chosen 偏好没有教会模型"何时不改"；单次生成无法像 Rerank-Repair 那样拒答/保留原 claim；chosen 中 ce_add/add_cite 动作占 46/83，模型倾向新增引用，反而引入冲突证据。
- 局限：33 条新判断、同一标注者、同批 B claim；远程 judge 是自动代理；248 偏好对/1 epoch；chosen 与自动评估存在同源风险。
- 后续可选：在推理时加"不改/拒答" guard、把原 claim 作为默认候选重排序、或仅把 ORPO 当候选生成器（不直接输出）；下一条主线应转向 Rerank-Repair 的新鲜 69 条 claim 复验与选择性审计。
"""
    DOC.write_text(md, encoding="utf-8")
    print("wrote", OUT, DOC)


if __name__ == "__main__":
    main()

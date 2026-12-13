"""Prompts for grounded insight reports and claim verification."""
from __future__ import annotations

REPORT_PROMPT_VERSION = "report_v1"
CLAIM_VERIFY_PROMPT_VERSION = "claim_verify_v1"

SYSTEM_REPORT = (
    "你是一名资深客户体验分析师。你只依据给定的数据与证据写作，"
    "不引入任何外部知识或臆测。你只输出 JSON。"
)


def _aspect_table(agg: dict) -> str:
    lines = ["方面\t正面\t负面\t中性\t合计"]
    for row in agg["aspect_table"]:
        lines.append(f"{row['aspect']}\t{row['pos']}\t{row['neg']}\t{row['neutral']}\t{row['total']}")
    return "\n".join(lines)


def _evidence_lines(agg: dict) -> str:
    return "\n".join(
        f"[{e['review_id']}] ({e['aspect']}/{e['polarity']}) {e['evidence']}"
        for e in agg["evidence"]
    )


def build_report_messages(agg: dict, require_citation: bool) -> list[dict]:
    base = (
        f"商品类别：{agg['category']}\n"
        f"参与分析的评论数：{agg['n_reviews']}\n\n"
        f"方面级统计：\n{_aspect_table(agg)}\n\n"
        f"代表性证据（每条附评论 id）：\n{_evidence_lines(agg)}\n\n"
        "请生成一份该品类的客户之声洞察，输出 6-10 条 claims。要求：\n"
        "1. 每条 claim 是一个具体、可行动的结论（例如指出主要痛点、优势或需要改进的环节）；\n"
        "2. 必须基于上面的统计和证据，不得编造数据或引入外部知识；\n"
        "3. 不同 claim 不要重复同一个意思；\n"
    )
    if require_citation:
        base += (
            "4. 每条 claim 必须附带 1-3 个直接支撑它的评论 id（从证据列表中选择，保持原样）；\n"
            '严格输出 JSON：{"claims": [{"claim": "...", "review_ids": ["评论id"]}]}'
        )
    else:
        base += '严格输出 JSON：{"claims": [{"claim": "..."}]}'
    return [{"role": "system", "content": SYSTEM_REPORT},
            {"role": "user", "content": base}]


VERIFY_SYSTEM = (
    "你是一名严格的事实核查员。判断 claim 是否能由给定证据直接支持。"
    "不要使用外部知识；证据不足即判为不支持。你只输出 JSON。"
)


def build_grounded_messages(claim: str, agg: dict) -> list[dict]:
    user = (
        f"claim：{claim}\n\n"
        f"数据统计：\n{_aspect_table(agg)}\n\n"
        f"证据池：\n{_evidence_lines(agg)}\n\n"
        "问题：上述统计与证据是否足以直接支持该 claim？"
        "注意：仅仅方向一致不算支持，必须能从证据直接推出。\n"
        '严格输出 JSON：{"supported": true/false, "reason": "不超过 30 字"}'
    )
    return [{"role": "system", "content": VERIFY_SYSTEM},
            {"role": "user", "content": user}]


def build_attribution_messages(claim: str, cited: list[tuple[str, str]]) -> list[dict]:
    lines = "\n".join(f"[{rid}] {text[:600]}" for rid, text in cited)
    user = (
        f"claim：{claim}\n\n"
        f"该 claim 引用的评论原文：\n{lines}\n\n"
        "问题：这些被引用的评论是否直接支持该 claim？\n"
        '严格输出 JSON：{"supported": true/false, "reason": "不超过 30 字"}'
    )
    return [{"role": "system", "content": VERIFY_SYSTEM},
            {"role": "user", "content": user}]


REPAIR_CLAIM_PROMPT_VERSION = "claim_repair_v1"


def build_recite_messages(claim: str, agg: dict) -> list[dict]:
    """Keep the claim text fixed; only re-select citations from the pool."""
    pool = "\n".join(
        f"[{e['review_id']}] ({e['aspect']}/{e['polarity']}) {e['evidence']}"
        for e in agg["evidence"]
    )
    user = (
        f"原 claim（必须保持原文，不得改写、缩短或增删）：{claim}\n\n"
        f"证据池（引用只能从这里选择）：\n{pool}\n\n"
        "请只重新选择 1-3 个能直接支持该 claim 的评论 id；"
        "如果证据池里没有任何评论能直接支持它，返回空列表。"
        '严格输出 JSON：{"review_ids": ["id"]}'
    )
    return [{"role": "system", "content": VERIFY_SYSTEM},
            {"role": "user", "content": user}]


def build_rewrite_only_messages(claim: str, cited_ids: list[str], agg: dict) -> list[dict]:
    """Keep the citations fixed; only rewrite the claim to fit them."""
    pool = "\n".join(
        f"[{e['review_id']}] ({e['aspect']}/{e['polarity']}) {e['evidence']}"
        for e in agg["evidence"]
    )
    user = (
        f"原 claim：{claim}\n"
        f"必须保留的引用：{', '.join(cited_ids) if cited_ids else '（无）'}\n\n"
        f"证据池（仅供理解上下文，不得更换引用）：\n{pool}\n\n"
        "请只改写 claim，使其能被上述引用直接支持；引用保持不变。"
        "如果无法改写，返回 drop=true。"
        '严格输出 JSON：{"claim": "...", "drop": false}'
    )
    return [{"role": "system", "content": VERIFY_SYSTEM},
            {"role": "user", "content": user}]


def build_rewrite_feedback_messages(claim: str, cited_ids: list[str], feedback: str,
                                    agg: dict) -> list[dict]:
    """Citations fixed; rewrite the claim with the attribution feedback."""
    pool = "\n".join(
        f"[{e['review_id']}] ({e['aspect']}/{e['polarity']}) {e['evidence']}"
        for e in agg["evidence"]
    )
    user = (
        f"原 claim：{claim}\n"
        f"必须保留的引用：{', '.join(cited_ids) if cited_ids else '（无）'}\n"
        f"核查反馈：{feedback}\n\n"
        f"证据池（仅供理解上下文，不得更换引用）：\n{pool}\n\n"
        "请只改写 claim，使其能被上述引用直接支持；引用保持不变。"
        "如果无法改写，返回 drop=true。"
        '严格输出 JSON：{"claim": "...", "drop": false}'
    )
    return [{"role": "system", "content": VERIFY_SYSTEM},
            {"role": "user", "content": user}]


def build_claim_repair_messages(claim: str, cited_ids: list[str], feedback: str,
                                agg: dict) -> list[dict]:
    pool = "\n".join(
        f"[{e['review_id']}] ({e['aspect']}/{e['polarity']}) {e['evidence']}"
        for e in agg["evidence"]
    )
    user = (
        f"原 claim：{claim}\n"
        f"当前引用：{', '.join(cited_ids) if cited_ids else '（无）'}\n"
        f"核查反馈：{feedback}\n\n"
        f"证据池（引用只能从这里选择）：\n{pool}\n\n"
        "请修订这条 claim，使其能被证据直接支持：\n"
        "1. 若 claim 本身有支撑但引用选错，改选能直接支持它的 1-3 个评论 id；\n"
        "2. 若 claim 没有支撑，改写为证据池能够直接支持的结论；\n"
        "3. 若无法修正，返回 drop=true。\n"
        '严格输出 JSON：{"claim": "...", "review_ids": ["id"], "drop": false}'
    )
    return [{"role": "system", "content": VERIFY_SYSTEM},
            {"role": "user", "content": user}]

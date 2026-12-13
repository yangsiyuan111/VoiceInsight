"""Prompt templates for extraction, verification and repair (taxonomy-parametric)."""
from __future__ import annotations

from src.absa.taxonomy import ASPECTS, describe_taxonomy

EXTRACT_PROMPT_VERSION = "absa_extract_v2"
VERIFY_PROMPT_VERSION = "absa_verify_v1"
VERIFY_BATCH_PROMPT_VERSION = "absa_verify_batch_v1"
REPAIR_PROMPT_VERSION = "absa_repair_v2"

SYSTEM_ABSA = (
    "你是一名严谨的中文电商/餐饮评论方面级情感分析专家。"
    "你只输出 JSON，不输出任何解释、前后缀或 Markdown。"
)


def _rules(taxonomy: dict[str, str]) -> str:
    base = (
        "任务：从评论中抽取方面级观点。\n"
        "方面只能从下面的类别中选择（aspect 必须原样使用左侧的英文键）：\n{taxonomy}\n\n"
        "规则：\n"
        "1. 每个方面在一条评论中最多出现一次；同一方面有正反两种说法时，polarity 记为 neutral。\n"
        "2. polarity 只能是 pos、neg、neutral。\n"
        "3. evidence 必须是评论原文中的连续子串（原样复制，不得改写），不超过 30 字。\n"
        "4. 只抽取评论明确提到、且有文本证据支撑的方面；不要臆测。\n"
        "5. 如果评论没有提到任何上述方面，输出 {{\"aspects\": []}}。\n"
        "6. 严格输出 JSON，格式："
        '{{"aspects": [{{"aspect": "<类别键>", "polarity": "neg", "evidence": "原文片段"}}]}}\n'
    )
    return base.format(taxonomy=describe_taxonomy(taxonomy))


def build_extract_messages(review: str, taxonomy: dict[str, str] | None = None) -> list[dict]:
    taxonomy = taxonomy or ASPECTS
    user = _rules(taxonomy)
    if taxonomy == ASPECTS:
        user += (
            "\n示例：\n"
            "评论：物流很快，包装也结实，但是价格有点贵。\n"
            '输出：{{"aspects": [{{"aspect": "logistics", "polarity": "pos", "evidence": "物流很快"}}, '
            '{{"aspect": "price", "polarity": "neg", "evidence": "价格有点贵"}}]}}\n'
        )
    user += f"\n评论：{review}\n输出："
    return [{"role": "system", "content": SYSTEM_ABSA},
            {"role": "user", "content": user}]


VERIFY_SYSTEM = (
    "你是一名严格的中文方面级情感审核员。你的任务是核查抽取结果是否被评论原文支持。"
    "你只输出 JSON。"
)


def build_verify_messages(review: str, aspect: str, polarity: str, evidence: str,
                          evidence_is_substring: bool) -> list[dict]:
    user = (
        "请核查下面这条评论的方面抽取结果是否成立。\n"
        f"评论：{review}\n"
        f"方面：{aspect}\n"
        f"极性：{polarity}\n"
        f"证据：{evidence}\n"
        f"程序检查证据是否为原文连续子串：{'是' if evidence_is_substring else '否'}\n\n"
        "请回答两个问题：\n"
        "1. aspect_supported：这条评论是否确实提到了该方面，且证据能定位到该方面？\n"
        "2. polarity_supported：该证据是否支持给定的极性（pos/neg/neutral）？\n"
        '严格输出 JSON：{"aspect_supported": true/false, "polarity_supported": true/false, "reason": "不超过 30 字"}'
    )
    return [{"role": "system", "content": VERIFY_SYSTEM},
            {"role": "user", "content": user}]


def build_verify_batch_messages(review: str, triples: list[dict],
                                substr_flags: list[bool]) -> list[dict]:
    lines = []
    for i, t in enumerate(triples):
        lines.append(
            f"{i}. aspect={t['aspect']}; polarity={t['polarity']}; evidence={t['evidence']}; "
            f"证据是原文连续子串={'是' if substr_flags[i] else '否'}"
        )
    listing = "\n".join(lines)
    user = (
        "请逐条核查下面评论的方面抽取结果。\n"
        f"评论：{review}\n\n"
        f"待审核列表（编号从 0 开始）：\n{listing}\n\n"
        "对每一条回答：\n"
        "1. aspect_supported：评论是否确实提到该方面，且证据能定位到该方面；\n"
        "2. polarity_supported：证据是否支持给定极性（pos/neg/neutral）。\n"
        "必须为列表中的每个编号都输出一条判定。\n"
        '严格输出 JSON：{"verdicts": [{"i": 0, "aspect_supported": true, "polarity_supported": true, "reason": "不超过 20 字"}]}'
    )
    return [{"role": "system", "content": VERIFY_SYSTEM},
            {"role": "user", "content": user}]


REPAIR_SYSTEM = (
    "你是一名中文方面级情感分析专家。根据审核反馈修正抽取结果。你只输出 JSON。"
)


def build_repair_messages(review: str, kept: list[dict], failed: list[dict],
                          feedback: list[str], taxonomy: dict[str, str] | None = None) -> list[dict]:
    taxonomy = taxonomy or ASPECTS
    failed_desc = "\n".join(
        f"- 方面={t['aspect']}，极性={t['polarity']}，证据={t['evidence']}；问题：{fb}"
        for t, fb in zip(failed, feedback)
    )
    kept_desc = "\n".join(
        f"- 方面={t['aspect']}，极性={t['polarity']}，证据={t['evidence']}" for t in kept
    ) or "（无）"
    user = (
        f"评论：{review}\n\n"
        f"已通过审核的方面（保留，不要重复输出）：\n{kept_desc}\n\n"
        f"未通过审核的方面及问题：\n{failed_desc}\n\n"
        "请只针对未通过的方面重新抽取：修正证据为原文连续子串、修正方面或极性；"
        "如果某个方面确实不成立，就丢弃它。不要重复已通过的方面。\n"
        "方面只能从以下类别中选择（aspect 必须原样使用英文键）：\n"
        f"{describe_taxonomy(taxonomy)}\n"
        "evidence 必须是原文连续子串且不超过 30 字；同一方面最多一次。\n"
        '严格输出 JSON：{"aspects": [{"aspect": "...", "polarity": "...", "evidence": "..."}]}'
    )
    return [{"role": "system", "content": REPAIR_SYSTEM},
            {"role": "user", "content": user}]


STRICT_VERIFY_SYSTEM = (
    "你是一名极度严格的方面级情感审核员。默认假设抽取结果有误，"
    "只有证据直接、明确地支持该方面与极性时才放行。你只输出 JSON。"
)


def build_verify_batch_messages_strict(review: str, triples: list[dict],
                                       substr_flags: list[bool]) -> list[dict]:
    lines = []
    for i, t in enumerate(triples):
        lines.append(
            f"{i}. aspect={t['aspect']}; polarity={t['polarity']}; evidence={t['evidence']}; "
            f"证据是原文连续子串={'是' if substr_flags[i] else '否'}"
        )
    listing = "\n".join(lines)
    user = (
        "请以最严格的标准逐条核查下面评论的方面抽取结果。\n"
        f"评论：{review}\n\n"
        f"待审核列表（编号从 0 开始）：\n{listing}\n\n"
        "默认假设抽取是错误的。只有同时满足以下条件才判为支持：\n"
        "1. 证据是原文连续子串；\n"
        "2. 证据中明确出现该方面的具体表述，不能只是整体评价、推测或与其他方面混在一起；\n"
        "3. 证据明确表达该极性：pos/neg 需要明确情感词；neutral 需要明确表示中性或正负混合。\n"
        "若证据模糊、需要推断、或与该方面只是间接相关，一律判为不支持。\n"
        "必须为每个编号输出一条判定。\n"
        '严格输出 JSON：{"verdicts": [{"i": 0, "aspect_supported": true, "polarity_supported": true, "reason": "不超过 20 字"}]}'
    )
    return [{"role": "system", "content": STRICT_VERIFY_SYSTEM},
            {"role": "user", "content": user}]

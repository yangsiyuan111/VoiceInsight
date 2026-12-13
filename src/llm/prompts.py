"""Prompt templates. Every template carries a version string for the report."""
from __future__ import annotations

SENTIMENT_PROMPT_VERSION = "sentiment_v1"

SYSTEM_SENTIMENT = (
    "你是一名严谨的中文电商评论情感分析专家。"
    "你只输出 JSON，不输出任何解释、前后缀或 Markdown。"
)

FEWSHOT = [
    {"text": "衣服质量很好，面料柔软，物流也快，非常满意。", "label": "pos"},
    {"text": "收到货就发现屏幕有划痕，客服还不给换，太失望了。", "label": "neg"},
    {"text": "水果很新鲜，甜度也够，下次还会回购。", "label": "pos"},
    {"text": "用了不到一周就坏了，质量太差，不推荐购买。", "label": "neg"},
    {"text": "包装完好，味道不错，孩子很喜欢。", "label": "pos"},
    {"text": "和描述完全不符，尺码偏小，退货还麻烦。", "label": "neg"},
]


def build_sentiment_messages(text: str, mode: str = "zero_shot") -> list[dict]:
    messages = [{"role": "system", "content": SYSTEM_SENTIMENT}]
    user = (
        "请判断下面这条中文商品评论的整体情感倾向是正面（pos）还是负面（neg）。\n"
        '严格输出 JSON：{"label": "pos"} 或 {"label": "neg"}。\n\n'
    )
    if mode == "few_shot":
        examples = "\n\n".join(
            f'评论：{ex["text"]}\n输出：{{"label": "{ex["label"]}"}}' for ex in FEWSHOT
        )
        user += "参考示例：\n" + examples + "\n\n"
    elif mode == "cot":
        user = (
            "请判断下面这条中文商品评论的整体情感倾向是正面（pos）还是负面（neg）。\n"
            "先给出不超过 60 字的简短理由，再给出标签。严格输出 JSON："
            '{"reason": "...", "label": "pos" 或 "neg"}。\n\n'
        )
    user += f"评论：{text}\n输出："
    messages.append({"role": "user", "content": user})
    return messages

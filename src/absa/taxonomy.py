"""Aspect taxonomies: e-commerce (system demo) and ASAP benchmark (evaluation)."""
from __future__ import annotations

ASPECTS = {
    "quality": "商品质量、做工、耐用性、功能好坏",
    "price": "价格高低、性价比",
    "logistics": "物流速度、发货、包装运输",
    "service": "客服态度、售前售后、退换货服务",
    "appearance": "外观、颜值、设计、颜色",
    "authenticity": "正品真伪、假货疑虑",
    "experience": "使用体验、易用性、口感、实际效果",
    "OTHER": "明确提及但不属于以上类别的方面（如赠品、尺码等）",
}

# ASAP (Meituan-Dianping, NAACL 2021), 18 fine-grained restaurant aspect categories.
ASAP_ASPECTS = {
    "Location#Transportation": "交通是否便利（地铁/公交/打车）",
    "Location#Downtown": "是否位于市中心/繁华地段",
    "Location#Easy_to_find": "位置是否好找、导航是否方便",
    "Service#Queue": "排队/等位时间",
    "Service#Hospitality": "服务员态度、接待热情程度",
    "Service#Parking": "停车是否方便",
    "Service#Timely": "上菜速度、服务及时性",
    "Price#Level": "价格档次、贵不贵",
    "Price#Cost_effective": "性价比",
    "Price#Discount": "优惠、折扣、团购",
    "Ambience#Decoration": "装修风格、环境氛围",
    "Ambience#Noise": "环境是否嘈杂/安静",
    "Ambience#Space": "空间大小、座位宽敞程度",
    "Ambience#Sanitary": "卫生状况、干净程度",
    "Food#Portion": "菜品份量",
    "Food#Taste": "菜品口味、好吃程度",
    "Food#Appearance": "菜品卖相、摆盘",
    "Food#Recommend": "是否值得推荐",
}

TAXONOMIES = {"ecommerce": ASPECTS, "asap": ASAP_ASPECTS}
ASPECT_KEYS = list(ASPECTS.keys())
POLARITIES = ("pos", "neg", "neutral")
TAXONOMY_VERSION = "taxonomy_v2"


def get_taxonomy(name: str) -> dict[str, str]:
    if name not in TAXONOMIES:
        raise KeyError(f"unknown taxonomy {name!r}; choose from {list(TAXONOMIES)}")
    return TAXONOMIES[name]


def describe_taxonomy(taxonomy: dict[str, str] | None = None) -> str:
    taxonomy = taxonomy or ASPECTS
    return "\n".join(f"- {k}: {v}" for k, v in taxonomy.items())

"""Aspect extraction with robust parsing and taxonomy validation."""
from __future__ import annotations

from src.absa.taxonomy import ASPECT_KEYS, POLARITIES
from src.absa.prompts import build_extract_messages
from src.llm.parse import extract_json


def _norm_polarity(p) -> str:
    p = str(p).strip().lower()
    return p if p in POLARITIES else "neutral"


def normalize_triples(obj, allowed: set[str] | None = None) -> list[dict]:
    if not isinstance(obj, dict):
        return []
    arr = obj.get("aspects", [])
    if not isinstance(arr, list):
        return []
    allowed = allowed or set(ASPECT_KEYS)
    out, seen = [], set()
    for item in arr:
        if not isinstance(item, dict):
            continue
        aspect = str(item.get("aspect", "")).strip()
        if aspect not in allowed or aspect in seen:
            continue
        evidence = str(item.get("evidence", "")).strip().strip('"').strip("'")
        if not evidence:
            continue
        seen.add(aspect)
        out.append({"aspect": aspect, "polarity": _norm_polarity(item.get("polarity")),
                    "evidence": evidence[:100]})
    return out


def extract_review(client, review: str, taxonomy: dict[str, str] | None = None) -> tuple[list[dict], dict]:
    out = client.chat(build_extract_messages(review, taxonomy=taxonomy),
                      max_tokens=384, enable_thinking=False)
    try:
        triples = normalize_triples(extract_json(out["content"]), allowed=set(taxonomy) if taxonomy else None)
    except Exception:  # noqa: BLE001
        triples = []
    return triples, out

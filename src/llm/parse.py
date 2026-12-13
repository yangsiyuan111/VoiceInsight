"""Robust JSON extraction from LLM output."""
from __future__ import annotations

import json
import re

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def extract_json(text: str):
    """Return the first JSON object/array found in text, or raise ValueError."""
    if not text:
        raise ValueError("empty output")
    text = text.strip()
    m = _FENCE_RE.search(text)
    candidates = [m.group(1).strip()] if m else []
    candidates.append(text)
    decoder = json.JSONDecoder()
    for cand in candidates:
        for i, ch in enumerate(cand):
            if ch in "[{":
                try:
                    obj, _ = decoder.raw_decode(cand[i:])
                    return obj
                except json.JSONDecodeError:
                    continue
    raise ValueError(f"no JSON found in: {text[:200]}")

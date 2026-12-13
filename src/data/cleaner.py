"""Text normalization applied identically to every dataset."""
from __future__ import annotations

import re
import unicodedata

_HTML_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"(https?://\S+|www\.\S+)")
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_WS_RE = re.compile(r"\s+")


def normalize_text(text: object) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\ufeff", "")
    text = _HTML_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = _CTRL_RE.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def is_valid(text: str, min_len: int = 4) -> bool:
    return len(text) >= min_len and any("\u4e00" <= ch <= "\u9fff" or ch.isalnum() for ch in text)

"""Project-wide paths and LLM endpoint config."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
INTERIM = DATA / "interim"
GOLD = DATA / "gold"
CACHE = DATA / "cache"
RESULTS = ROOT / "results"
PROMPTS = ROOT / "prompts"
DOCS = ROOT / "docs"

for _p in (DATA, RAW, INTERIM, GOLD, CACHE, RESULTS, PROMPTS, DOCS):
    _p.mkdir(parents=True, exist_ok=True)

# Local vLLM OpenAI-compatible server (Qwen3-8B), no auth.
VLLM_BASE_URL = os.getenv("VLLM_BASE_URL", "http://127.0.0.1:8000/v1")
VLLM_MODEL = os.getenv("VLLM_MODEL", "qwen3-8b")
LLM_CACHE_PATH = Path(os.getenv("LLM_CACHE_PATH", str(CACHE / "llm_cache.sqlite3")))

SEED = 42

"""OpenAI-compatible client for the local vLLM server with disk cache and concurrency.

Design goals:
- Deterministic: temperature=0 by default, fixed prompt versions at call sites.
- Reproducible offline: every response is cached in SQLite keyed by (model, params, messages).
- Qwen3 thinking mode is disabled by default so outputs are clean for JSON parsing.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

from openai import OpenAI

from src.config import LLM_CACHE_PATH, VLLM_BASE_URL, VLLM_MODEL

_lock = threading.Lock()


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(
        self,
        base_url: str = VLLM_BASE_URL,
        model: str = VLLM_MODEL,
        cache_path: Path | str = LLM_CACHE_PATH,
        timeout: float = 180.0,
    ) -> None:
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key="EMPTY", timeout=timeout, max_retries=0)
        self.cache_path = Path(cache_path)
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.cache_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS llm_cache (
                   cache_key TEXT PRIMARY KEY,
                   model TEXT NOT NULL,
                   params TEXT NOT NULL,
                   messages TEXT NOT NULL,
                   response TEXT NOT NULL,
                   usage TEXT,
                   created_at TEXT DEFAULT CURRENT_TIMESTAMP
               )"""
        )
        self._conn.commit()

    # ---------- cache ----------
    @staticmethod
    def _key(model: str, messages: list[dict], params: dict) -> str:
        blob = json.dumps({"model": model, "messages": messages, "params": params},
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _get_cache(self, key: str) -> dict | None:
        with _lock:
            cur = self._conn.execute(
                "SELECT response, usage FROM llm_cache WHERE cache_key=?", (key,)
            )
            row = cur.fetchone()
        if row is None:
            return None
        return {"content": row[0], "usage": json.loads(row[1]) if row[1] else None, "cached": True}

    def _put_cache(self, key: str, model: str, params: dict,
                   messages: list[dict], content: str, usage: dict | None) -> None:
        with _lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO llm_cache (cache_key, model, params, messages, response, usage) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (key, model, json.dumps(params, ensure_ascii=False),
                 json.dumps(messages, ensure_ascii=False), content,
                 json.dumps(usage, ensure_ascii=False) if usage else None),
            )
            self._conn.commit()

    # ---------- calls ----------
    def chat(
        self,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        enable_thinking: bool = False,
        response_format: dict | None = None,
        use_cache: bool = True,
        retries: int = 3,
    ) -> dict:
        """Return {"content", "usage", "cached"}."""
        params: dict[str, Any] = {
            "temperature": temperature,
            "max_tokens": max_tokens,
            "enable_thinking": enable_thinking,
        }
        if response_format is not None:
            params["response_format"] = response_format
        key = self._key(self.model, messages, params)
        if use_cache:
            hit = self._get_cache(key)
            if hit is not None:
                return hit

        extra_body: dict[str, Any] = {
            "chat_template_kwargs": {"enable_thinking": bool(enable_thinking)}
        }
        kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            extra_body=extra_body,
        )
        if response_format is not None:
            kwargs["response_format"] = response_format

        last_err: Exception | None = None
        for attempt in range(retries):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                content = resp.choices[0].message.content or ""
                usage = resp.usage.model_dump() if resp.usage else None
                self._put_cache(key, self.model, params, messages, content, usage)
                return {"content": content, "usage": usage, "cached": False}
            except Exception as exc:  # noqa: BLE001 - retry any transport/API error
                last_err = exc
                time.sleep(min(2 ** attempt, 8))
        raise LLMError(f"LLM call failed after {retries} attempts: {last_err}")

    def batch_chat(
        self,
        prompts: Iterable[list[dict]],
        *,
        max_workers: int = 8,
        **kwargs: Any,
    ) -> list[dict]:
        """Run prompts concurrently, preserving input order."""
        prompts = list(prompts)

        def _one(msgs: list[dict]) -> dict:
            return self.chat(msgs, **kwargs)

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            return list(pool.map(_one, prompts))

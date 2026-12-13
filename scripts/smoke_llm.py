"""Smoke-test the local vLLM endpoint, including Qwen3 thinking-mode control."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.llm.client import LLMClient

if __name__ == "__main__":
    client = LLMClient()
    msgs = [
        {"role": "system", "content": "你是简洁的中文助手。只回答用户要求的内容。"},
        {"role": "user", "content": "用一句话回答，并严格只输出 JSON：{\"answer\": ...}。问题：3+4 等于几？"},
    ]
    for thinking in (False, True):
        out = client.chat(msgs, max_tokens=128, enable_thinking=thinking, use_cache=False)
        print(f"thinking={thinking} cached={out['cached']} usage={out['usage']}")
        print(repr(out["content"][:300]))

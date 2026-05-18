"""Coerce LangChain / LLM payload fragments to plain Unicode strings.

Ollama and other providers may return ``message.content`` as a str, a list of blocks
(dict/str), or occasionally emit JSON ``question_steps`` entries as objects. Any
code path that does ``"\\n".join(...)`` must only see strings.
"""

from __future__ import annotations

import json
from typing import Any, List


def coerce_prompt_text(value: Any) -> str:
    """Best-effort: turn model message chunks, dicts, or nested lists into a single string."""
    if isinstance(value, str):
        return value
    if value is None:
        return ""
    if isinstance(value, list):
        parts: List[str] = []
        for block in value:
            parts.append(coerce_prompt_text(block))
        return "\n".join(p for p in parts if p)
    if isinstance(value, dict):
        for key in ("text", "content", "step", "prompt", "question", "answer", "message"):
            inner = value.get(key)
            if isinstance(inner, str) and inner.strip():
                return inner.strip()
            if isinstance(inner, (dict, list)):
                nested = coerce_prompt_text(inner)
                if nested.strip():
                    return nested.strip()
        return json.dumps(value, ensure_ascii=False)
    return str(value)

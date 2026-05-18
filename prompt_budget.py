"""Shrink prompts to fit the configured context window (vLLM / Ollama / OpenAI).

Uses ``VLLM_MAX_MODEL_LEN`` or ``OLLAMA_CONTEXT_LENGTH`` (default 8192) minus
``LLM_RESERVED_COMPLETION_TOKENS`` (default 1024) as the prompt token budget.
Estimates are conservative so trimming errs on the safe side.
"""

from __future__ import annotations

import os
import sys
from typing import List, Tuple

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage


def rough_token_count(text: str) -> int:
    """Conservative token estimate for multilingual text."""
    if not text:
        return 0
    return max(len(text) // 3, len(text.encode("utf-8")) // 4)


def get_max_context_tokens() -> int:
    raw = (
        os.environ.get("VLLM_MAX_MODEL_LEN")
        or os.environ.get("OLLAMA_CONTEXT_LENGTH")
        or "8192"
    )
    try:
        return max(int(str(raw).strip()), 256)
    except ValueError:
        return 8192


def get_reserved_completion_tokens() -> int:
    raw = os.environ.get("LLM_RESERVED_COMPLETION_TOKENS", "1024")
    try:
        return max(int(str(raw).strip()), 128)
    except ValueError:
        return 1024


def get_prompt_safety_margin_tokens() -> int:
    """Extra headroom — rough estimates often under-count vs the model tokenizer."""
    raw = os.environ.get("LLM_PROMPT_SAFETY_MARGIN", "512")
    try:
        return max(int(str(raw).strip()), 0)
    except ValueError:
        return 512


def get_prompt_budget_tokens() -> int:
    """Maximum tokens allowed for the prompt side of a chat request."""
    ctx = get_max_context_tokens()
    res = get_reserved_completion_tokens()
    margin = get_prompt_safety_margin_tokens()
    return max(ctx - res - margin, 256)


def _msg_content(msg: BaseMessage) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: List[str] = []
        for block in c:
            if isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(c or "")


def _rebuild_message(msg: BaseMessage, content: str) -> BaseMessage:
    if isinstance(msg, SystemMessage):
        return SystemMessage(content=content)
    if isinstance(msg, HumanMessage):
        return HumanMessage(content=content)
    if isinstance(msg, AIMessage):
        return AIMessage(content=content)
    return HumanMessage(content=content)


def trim_text_to_token_budget(text: str, max_tokens: int) -> str:
    """Prefer keeping the end of the string (instructions often trail)."""
    if rough_token_count(text) <= max_tokens:
        return text
    if max_tokens <= 8:
        return text[: max(16, len(text) // 10)] + "…"

    lo, hi = 1, len(text)
    best_suffix = text
    while lo <= hi:
        mid = (lo + hi) // 2
        cand = text[-mid:]
        if rough_token_count(cand) <= max_tokens:
            best_suffix = cand
            lo = mid + 1
        else:
            hi = mid - 1
    prefix = "[…truncated…]\n\n"
    out = prefix + best_suffix
    if rough_token_count(out) > max_tokens:
        return trim_text_to_token_budget(out, max_tokens)
    return out


def trim_text_middle(text: str, max_tokens: int) -> str:
    """Shrink long text by keeping both ends."""
    if rough_token_count(text) <= max_tokens:
        return text
    marker = "\n\n[... truncated ...]\n\n"
    n = len(text)
    lo, hi = 100, n
    best = text[:40] + marker + text[-40:]
    while lo <= hi:
        mid = (lo + hi) // 2
        half = max(mid // 2, 40)
        cand = text[:half] + marker + text[n - half :]
        if rough_token_count(cand) <= max_tokens:
            best = cand
            lo = mid + 1
        else:
            hi = mid - 1
    if rough_token_count(best) > max_tokens:
        return trim_text_to_token_budget(best, max_tokens)
    return best


def fit_system_user_prompts(system_prompt: str, user_prompt: str) -> Tuple[str, str]:
    """Ensure system + user strings fit the prompt budget."""
    budget = get_prompt_budget_tokens()
    sp, up = system_prompt, user_prompt
    if rough_token_count(sp) + rough_token_count(up) <= budget:
        return sp, up

    print(
        "[prompt_budget] System+user prompt exceeds context; trimming "
        f"(~{rough_token_count(sp) + rough_token_count(up)} tok > {budget}).",
        file=sys.stderr,
    )

    for _ in range(28):
        if rough_token_count(sp) + rough_token_count(up) <= budget:
            break
        if rough_token_count(sp) >= rough_token_count(up):
            sp = trim_text_middle(sp, max(rough_token_count(sp) * 3 // 4, budget // 3))
        else:
            up = trim_text_middle(up, max(rough_token_count(up) * 3 // 4, budget // 3))

    if rough_token_count(sp) + rough_token_count(up) > budget:
        up = trim_text_to_token_budget(up, max(budget - rough_token_count(sp), 96))
    if rough_token_count(sp) + rough_token_count(up) > budget:
        sp = trim_text_middle(sp, max(budget // 4, 96))

    return sp, up


def _estimate_messages(messages: List[BaseMessage]) -> int:
    return sum(rough_token_count(_msg_content(m)) for m in messages)


def trim_langchain_messages(messages: List[BaseMessage]) -> List[BaseMessage]:
    """Trim or drop turns so the message list fits the prompt budget."""
    if not messages:
        return messages

    budget = get_prompt_budget_tokens()
    if _estimate_messages(messages) <= budget:
        return messages

    print(
        "[prompt_budget] Chat messages exceed context; trimming "
        f"(~{_estimate_messages(messages)} tok > {budget}).",
        file=sys.stderr,
    )

    msgs = list(messages)

    sys_msgs: List[BaseMessage] = []
    i = 0
    while i < len(msgs) and isinstance(msgs[i], SystemMessage):
        sys_msgs.append(msgs[i])
        i += 1
    rest = msgs[i:]

    if rest:
        last = rest[-1]
        prefix = rest[:-1]
        while _estimate_messages(sys_msgs + prefix + [last]) > budget and len(prefix) >= 2:
            if isinstance(prefix[0], HumanMessage):
                prefix.pop(0)
                if prefix and isinstance(prefix[0], AIMessage):
                    prefix.pop(0)
                continue
            if isinstance(prefix[0], AIMessage):
                prefix.pop(0)
                continue
            break
        rest = prefix + [last]

    merged = sys_msgs + rest

    guard = 0
    while _estimate_messages(merged) > budget and guard < 64:
        guard += 1
        # Always trim the largest message (often the latest obfuscated user turn).
        idx = max(range(len(merged)), key=lambda j: rough_token_count(_msg_content(merged[j])))
        old = _msg_content(merged[idx])
        excess = _estimate_messages(merged) - budget
        old_toks = rough_token_count(old)
        tgt = max(old_toks - excess - 64, 96)
        new_text = trim_text_middle(old, tgt)
        if new_text == old or rough_token_count(new_text) >= old_toks:
            new_text = trim_text_to_token_budget(old, tgt)

        merged[idx] = _rebuild_message(merged[idx], new_text)
        if new_text == old:
            break

    return merged


def cap_text_for_downstream_llm(text: str, max_tokens: int) -> str:
    """Hard-cap a single string (e.g. obfuscated question) before it hits the target LLM."""
    if not text:
        return text
    if rough_token_count(text) <= max_tokens:
        return text
    print(
        f"[prompt_budget] Capping oversized text (~{rough_token_count(text)} tok > {max_tokens}).",
        file=sys.stderr,
    )
    return trim_text_middle(text, max_tokens)

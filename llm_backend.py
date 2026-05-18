"""Shared chat-LLM backend builder (Ollama / OpenAI / local vLLM OpenAI API)."""

import os
from typing import Optional


def _vllm_enabled() -> bool:
    return bool(os.getenv("VLLM_BASE_URL", "").strip())


def _chat_openai(model: str, temperature: float, timeout: float, *, use_vllm: bool = True):
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ImportError(
            "langchain-openai is required for OpenAI/vLLM backends. "
            "Install with: pip install langchain-openai"
        ) from exc

    if use_vllm and _vllm_enabled():
        # vLLM exposes an OpenAI-compatible API endpoint.
        base_url = os.getenv("VLLM_BASE_URL", "").rstrip("/")
        api_key = os.getenv("VLLM_API_KEY", "EMPTY")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=2,
        )

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY environment variable not set. "
            "Please set it in your .env file or environment variables."
        )
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=api_key,
        timeout=timeout,
        max_retries=2,
    )


def build_chat_llm(
    model: str,
    temperature: float,
    timeout: float,
    *,
    num_predict: Optional[int] = None,
    vllm_model_env: Optional[str] = None,
    skip_vllm: bool = False,
):
    """Build a chat LLM with automatic backend selection.

    Priority:
    1. If VLLM_BASE_URL is set (and skip_vllm is false) -> use ChatOpenAI against local vLLM.
    2. Else if model name includes "gpt" -> use OpenAI ChatOpenAI.
    3. Else -> use Ollama ChatOllama.
    """
    resolved_model = model
    if _vllm_enabled() and not skip_vllm:
        fallback = os.getenv("VLLM_MODEL", "").strip() or resolved_model
        if vllm_model_env:
            resolved_model = os.getenv(vllm_model_env, "").strip() or fallback
        else:
            resolved_model = fallback
        return _chat_openai(resolved_model, temperature, timeout, use_vllm=True)

    if "gpt" in model.lower():
        return _chat_openai(model, temperature, timeout, use_vllm=False)

    from langchain_ollama import ChatOllama

    kwargs = {
        "model": model,
        "temperature": temperature,
        "timeout": timeout,
    }
    if num_predict is not None:
        kwargs["num_predict"] = num_predict
    return ChatOllama(**kwargs)

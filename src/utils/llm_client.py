"""Unified LLM client supporting multiple providers.

Usage:
    from src.utils.llm_client import chat

    response = chat(
        messages=[{"role": "user", "content": "Say hello in one word"}],
        provider="openai",
    )
"""
import os
import time

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Default models per provider
# ---------------------------------------------------------------------------
_DEFAULTS = {
    "openai":    "gpt-4o-mini",
    "gemini":    "models/gemini-2.5-flash-lite",
    "anthropic": "claude-haiku-4-5-20251001",
    "deepseek":  "deepseek-chat",
    "moonshot":  "moonshot-v1-8k",
    "mistral":   "mistral-small-latest",
}

_MAX_RETRIES = 8
_RETRY_DELAY = 5  # seconds

# Per-provider minimum delay between calls (seconds), to respect RPM limits.
# moonshot: RPM=20 → 60/20=3s minimum; use 3.5s to be safe.
_CALL_DELAY = {
    "moonshot": 3.5,
}


# ---------------------------------------------------------------------------
# Provider implementations
# ---------------------------------------------------------------------------

def _chat_openai_compat(
    messages: list[dict],
    model: str,
    temperature: float,
    api_key: str,
    base_url: str = None,
) -> str:
    from openai import OpenAI
    kwargs = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
    client = OpenAI(**kwargs)
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
    )
    return resp.choices[0].message.content


def _chat_gemini(messages: list[dict], model: str, temperature: float) -> str:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    system_prompt = None
    contents = []
    for m in messages:
        if m["role"] == "system":
            system_prompt = m["content"]
        elif m["role"] == "user":
            contents.append(types.Content(role="user", parts=[types.Part(text=m["content"])]))
        elif m["role"] == "assistant":
            contents.append(types.Content(role="model", parts=[types.Part(text=m["content"])]))

    config = types.GenerateContentConfig(temperature=temperature)
    if system_prompt:
        config.system_instruction = system_prompt

    resp = client.models.generate_content(model=model, contents=contents, config=config)
    return resp.text


def _chat_anthropic(messages: list[dict], model: str, temperature: float) -> str:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    # Separate system message
    system = ""
    filtered = []
    for m in messages:
        if m["role"] == "system":
            system = m["content"]
        else:
            filtered.append(m)
    kwargs = dict(model=model, max_tokens=1024, messages=filtered, temperature=temperature)
    if system:
        kwargs["system"] = system
    resp = client.messages.create(**kwargs)
    return resp.content[0].text


# ---------------------------------------------------------------------------
# Public interface
# ---------------------------------------------------------------------------

def chat(
    messages: list[dict],
    provider: str = "openai",
    model: str = None,
    temperature: float = 0.0,
) -> str:
    """Call an LLM and return the response text.

    Args:
        messages:    List of {"role": ..., "content": ...} dicts.
        provider:    One of openai / gemini / anthropic / deepseek / moonshot / mistral.
        model:       Model name override. Uses provider default if None.
        temperature: Sampling temperature (0.0 = deterministic).

    Returns:
        Response text as a string.
    """
    provider = provider.lower()
    if provider not in _DEFAULTS:
        raise ValueError(f"Unknown provider '{provider}'. Choose from: {list(_DEFAULTS)}")

    model = model or _DEFAULTS[provider]
    last_exc = None

    pre_delay = _CALL_DELAY.get(provider, 0)
    if pre_delay:
        time.sleep(pre_delay)

    for attempt in range(1, _MAX_RETRIES + 1):
        try:
            if provider == "openai":
                result = _chat_openai_compat(
                    messages, model, temperature,
                    api_key=os.environ["OPENAI_API_KEY"],
                )
            elif provider == "gemini":
                result = _chat_gemini(messages, model, temperature)
            elif provider == "anthropic":
                result = _chat_anthropic(messages, model, temperature)
            elif provider == "deepseek":
                result = _chat_openai_compat(
                    messages, model, temperature,
                    api_key=os.environ["DEEPSEEK_API_KEY"],
                    base_url="https://api.deepseek.com",
                )
            elif provider == "moonshot":
                result = _chat_openai_compat(
                    messages, model, temperature,
                    api_key=os.environ["MOONSHOT_API_KEY"],
                    base_url="https://api.moonshot.cn/v1",
                )
            elif provider == "mistral":
                result = _chat_openai_compat(
                    messages, model, temperature,
                    api_key=os.environ["MISTRAL_API_KEY"],
                    base_url="https://api.mistral.ai/v1",
                )
            return result
        except Exception as exc:
            last_exc = exc
            if attempt < _MAX_RETRIES:
                print(f"[llm_client] attempt {attempt} failed ({exc}), retrying in {_RETRY_DELAY}s...")
                time.sleep(_RETRY_DELAY)

    raise RuntimeError(
        f"[llm_client] all {_MAX_RETRIES} attempts failed for provider='{provider}'"
    ) from last_exc


# ---------------------------------------------------------------------------
# Quick test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    result = chat(
        messages=[{"role": "user", "content": "Say hello in one word"}],
        provider="openai",
    )
    print("Response:", result)

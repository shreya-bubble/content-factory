"""Bedrock-backed Claude client.

Thin wrapper around `anthropic.AnthropicBedrock` — the Anthropic SDK with
AWS SigV4 auth. The public surface is a single function, `call_messages`,
which matches the shape of a single-turn Anthropic Messages API call.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from anthropic import AnthropicBedrock

from ..settings import settings


@lru_cache(maxsize=1)
def _client() -> AnthropicBedrock:
    return AnthropicBedrock(
        aws_access_key=settings.aws_access_key_id,
        aws_secret_key=settings.aws_secret_access_key,
        aws_region=settings.bedrock_region,
    )


def call_messages(
    *,
    messages: list[dict[str, Any]],
    max_tokens: int,
    system: str | None = None,
    model: str | None = None,
    timeout: float = 120.0,
) -> str:
    """Single-turn call to Claude via Bedrock. Returns the concatenated text.

    Mirrors the prior `httpx.post(ANTHROPIC_URL, ...)` / `data["content"][0]["text"]`
    shape so call sites can swap in with minimal churn.
    """
    client = _client().with_options(timeout=timeout)
    kwargs: dict[str, Any] = {
        "model": model or settings.bedrock_model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if system:
        kwargs["system"] = system

    msg = client.messages.create(**kwargs)
    return "".join(
        b.text for b in msg.content if getattr(b, "type", None) == "text"
    ).strip()

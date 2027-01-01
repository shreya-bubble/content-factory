"""Shared LLM clients for the content factory.

All Claude calls go through Bedrock (see `bedrock.py`). Callers should import
`call_messages` from here rather than constructing an httpx call to the
Anthropic direct API — that path was retired 2026-04-22 when we got AWS credits.
"""

from .bedrock import call_messages

__all__ = ["call_messages"]

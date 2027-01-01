"""Haiku classifier — tags an atom with topics/focus_drivers/audience_fit.

Returns a dict with keys the ContentAtom fields expect. Cheap call, ~500 tokens.
"""

from __future__ import annotations

import json
from typing import Any

import yaml

from .. import brand
from ..llm import call_messages
from ..settings import CONFIG_DIR


def _load_taxonomy() -> dict[str, Any]:
    with open(CONFIG_DIR / "taxonomy.yaml") as f:
        return yaml.safe_load(f)


_TAXONOMY_CACHE: dict[str, Any] | None = None


def _taxonomy() -> dict[str, Any]:
    global _TAXONOMY_CACHE
    if _TAXONOMY_CACHE is None:
        _TAXONOMY_CACHE = _load_taxonomy()
    return _TAXONOMY_CACHE


def classify_atom(title: str | None, body: str) -> dict[str, Any]:
    """Call Haiku to tag a piece of content. Returns dict with:
    topics, focus_drivers, audience_fit, sentiment_to_brand.
    """
    tax = _taxonomy()
    topics = tax.get("topics", [])
    tier_1 = tax.get("focus_drivers", {}).get("tier_1", [])
    tier_2 = tax.get("focus_drivers", {}).get("tier_2", [])
    all_focus = tier_1 + tier_2

    system = (
        "You are a content classifier for this brand.\n\n"
        f"{brand.block()}\n\n"
        "Classify the given content by topic, focus driver, and audience fit. "
        "Return ONLY valid JSON."
    )
    user_msg = f"""Topics (pick 0-3 most relevant): {topics}
Focus drivers (pick 0-4 most relevant): {all_focus}

Score audience_fit 0.0-1.0:
- audience: how relevant this is to the brand's audience

sentiment_to_brand: how the content relates to the brand, one of "friendly", "neutral", "competitive"

Content title: {title or "(no title)"}

Content body (truncated):
{body[:3000]}

Return JSON:
{{
  "topics": [...],
  "focus_drivers": [...],
  "audience_fit": {{"audience": 0.0}},
  "sentiment_to_brand": "neutral"
}}"""

    text = call_messages(
        messages=[{"role": "user", "content": user_msg}],
        max_tokens=500,
        system=system,
        timeout=30.0,
    )
    # Strip markdown code fences if present
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
    return json.loads(text.strip())

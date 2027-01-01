"""Atom scorer — calls Sonnet with the scoring prompt and returns a structured dict."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .. import brand
from ..llm import call_messages
from ..settings import CONFIG_DIR

PROMPT_PATH = Path(__file__).parent / "prompts" / "score.md"


def _load_weights() -> dict[str, float]:
    with open(CONFIG_DIR / "scoring_weights.yaml") as f:
        data = yaml.safe_load(f)
    return data


_WEIGHTS_CACHE: dict[str, Any] | None = None


def weights() -> dict[str, Any]:
    global _WEIGHTS_CACHE
    if _WEIGHTS_CACHE is None:
        _WEIGHTS_CACHE = _load_weights()
    return _WEIGHTS_CACHE


def _compose_score(s: dict[str, Any]) -> float:
    """Combine per-axis scores into a single composite using config weights.

    Extremity × deliverability is the product form (MrBeast Rule 2).
    """
    w = weights()
    extremity = s.get("opinion_extremity", 0)
    deliverability = s.get("evidence_deliverability", 0)
    extremity_deliverability_product = (extremity * deliverability) / 100

    composite = (
        w["brand_fit"] * s.get("brand_fit", 0)
        + w["resonance"] * s.get("audience_resonance", 0)
        + w["credibility"] * s.get("founder_pov_credibility", 0)
        + w["velocity"] * s.get("trend_velocity", 0)
        + (w["opinion_extremity"] + w["evidence_deliverability"])
        * extremity_deliverability_product
        - w["repeat_risk_penalty"] * s.get("repeat_risk", 0)
    )
    return round(composite, 2)


def _load_prompt_template() -> str:
    return brand.fill(PROMPT_PATH.read_text())


def score_atom(
    atom: dict[str, Any], recent_posts_summary: str = "(no posts published yet)"
) -> dict[str, Any]:
    """Score a single atom. Returns the full scoring dict incl. `_composite` key."""
    prompt = _load_prompt_template()
    atom_json = json.dumps(
        {
            "id": atom.get("id"),
            "source": atom.get("source"),
            "source_tier": atom.get("source_tier"),
            "title": atom.get("title"),
            "body": (atom.get("body") or "")[:4000],
            "topics": atom.get("topics"),
            "focus_drivers": atom.get("focus_drivers"),
            "audience_fit": atom.get("audience_fit"),
        },
        indent=2,
    )
    filled = prompt.replace("{atom_json}", atom_json).replace(
        "{recent_posts_summary}", recent_posts_summary
    )

    text = call_messages(
        messages=[{"role": "user", "content": filled}],
        max_tokens=1200,
        timeout=60.0,
    )
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    result: dict[str, Any] = json.loads(text.strip())

    # Ensure atom_id is set even if the model forgot
    result["atom_id"] = atom.get("id")
    result["_composite"] = _compose_score(result)
    return result

"""Instagram hashtag trend ingester. Gated behind TRENDS_IG_ENABLED."""
from __future__ import annotations

from content_factory.calendar_director.types import TrendCandidate


def fetch_instagram(*, enabled: bool) -> list[TrendCandidate]:
    if not enabled:
        return []
    raise NotImplementedError(
        "IG source requires Apify token; implement when TRENDS_IG_ENABLED flips on"
    )

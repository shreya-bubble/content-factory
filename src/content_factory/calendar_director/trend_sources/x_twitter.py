"""X (Twitter) trend ingester. Gated behind TRENDS_X_ENABLED."""
from __future__ import annotations

from content_factory.calendar_director.types import TrendCandidate


def fetch_x(*, enabled: bool) -> list[TrendCandidate]:
    if not enabled:
        return []
    raise NotImplementedError(
        "X source requires Basic-tier API; implement when TRENDS_X_ENABLED flips on"
    )

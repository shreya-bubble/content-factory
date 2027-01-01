"""ContentAtom — the universal shape every ingested thing normalises into.

Every scraper, every internal doc reader, every Slack brief handler eventually
emits one of these. The brain stores them, scoring reads them, drafting cites them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

SOURCE_TIERS = {
    "internal_expert",   # documents by people marked expert in team.yaml
    "internal_product",    # your own documents and Slack notes
    "internal_published",  # Final edited versions of posts that actually went live (canonical voice anchors)
    "external_peer",       # LinkedIn voices, X creators we track
    "external_research",   # PubMed, academic sources, approved corpus entries
    "external_trend",      # Reddit, Google Trends, general web signals
}


@dataclass
class ContentAtom:
    id: str
    source: str
    source_tier: str

    body: str
    title: str | None = None
    url: str | None = None
    author: str | None = None
    published_at: datetime | None = None
    ingested_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    topics: list[str] = field(default_factory=list)
    focus_drivers: list[str] = field(default_factory=list)
    audience_fit: dict[str, float] = field(default_factory=dict)
    sentiment_to_brand: str | None = None

    embedding: list[float] | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    visual_signature: dict[str, Any] | None = None

    # Evidence-corpus metadata (only set when source is corpus_*/gap_registry)
    evidence_tier: str | None = None
    approval_status: str | None = None
    gap_publishability: str | None = None
    gap_type: str | None = None

    duplicate_of: str | None = None

    def __post_init__(self) -> None:
        if self.source_tier not in SOURCE_TIERS:
            raise ValueError(
                f"source_tier={self.source_tier!r} not in {sorted(SOURCE_TIERS)}"
            )

    @classmethod
    def make_id(cls, source: str, url: str | None, published_at: datetime | None, body: str) -> str:
        """Deterministic hash id so re-ingesting the same content is idempotent."""
        payload = json.dumps(
            {
                "source": source,
                "url": url or "",
                "published_at": published_at.isoformat() if published_at else "",
                "body_head": body[:256],
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    def to_row(self) -> dict[str, Any]:
        """Shape matches content_atoms table columns."""
        d = asdict(self)
        # JSON-serialise dict/datetime fields as pgvector-friendly values
        d["audience_fit"] = json.dumps(self.audience_fit)
        d["raw"] = json.dumps(self.raw)
        d["visual_signature"] = json.dumps(self.visual_signature) if self.visual_signature is not None else None
        if self.published_at:
            d["published_at"] = self.published_at
        return d

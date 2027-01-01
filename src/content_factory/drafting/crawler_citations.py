"""Draft-time citation lookup against the research-paper crawler.

Drafting modules call `find_citations(query)` while writing a factual claim.
Returns up to `k` papers from the niche's approved corpus, ranked by hybrid
(pgvector + BM25) score. Each citation carries the latest approved extraction
so callers can pull study_type / sample_size / population without a second
HTTP round-trip.

Usage (from a drafter):

    from content_factory.drafting.crawler_citations import find_citations

    cites = find_citations("does sleep improve memory", k=5)
    for c in cites:
        print(c.title, c.url, c.study_type, c.sample_size)

This is a draft-time-only entry point — do not call from end-user request
paths (per crawler integration spec, section 8 point 7).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from ..ingestion.external.crawler_client import (
    CrawlerClient,
    CrawlerClientError,
    SearchHit,
)
from ..settings import settings

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Citation:
    paper_id: int
    title: str
    url: str
    abstract: str | None
    score: float
    relevance_score: float | None
    institution_name: str | None
    # Pulled from the latest approved extraction; None if no approved row exists
    # (rare — the search endpoint only returns approved papers, but extractions
    # carry their own approved flag). Callers should treat None as "skip cite".
    study_type: str | None
    sample_size: int | None
    population: str | None
    effect_size: str | None
    p_value: str | None
    extracted_json: dict[str, Any] | None


def _enrich_hit(client: CrawlerClient, hit: SearchHit) -> Citation:
    """Attach the latest approved extraction's structured fields to a hit."""
    extracted: dict[str, Any] | None = None
    try:
        ext = client.latest_approved_extraction(hit.paper_id)
        if ext is not None:
            extracted = ext.extracted_json
    except CrawlerClientError as exc:
        log.warning(
            "crawler: extraction fetch failed for paper=%s: %s", hit.paper_id, exc
        )

    def _get(key: str) -> Any:
        return (extracted or {}).get(key)

    sample_size = _get("sample_size")
    if isinstance(sample_size, str):
        try:
            sample_size = int(sample_size)
        except ValueError:
            sample_size = None

    return Citation(
        paper_id=hit.paper_id,
        title=hit.title,
        url=hit.url,
        abstract=hit.abstract,
        score=hit.score,
        relevance_score=hit.relevance_score,
        institution_name=hit.institution_name,
        study_type=_get("study_type"),
        sample_size=sample_size if isinstance(sample_size, int) else None,
        population=_get("population"),
        effect_size=_get("effect_size"),
        p_value=_get("p_value"),
        extracted_json=extracted,
    )


def find_citations(
    query: str,
    *,
    niche_slug: str | None = None,
    k: int = 5,
    mode: str = "hybrid",
    enrich: bool = True,
) -> list[Citation]:
    """Top-k citations for `query` from `niche_slug`'s approved corpus.

    `niche_slug` defaults to `settings.crawler_default_niche_slug`. Passing
    `enrich=False` skips the per-hit extraction fetch (one extra HTTP per
    hit) — useful when the caller only needs URL + title.

    Returns `[]` (not raising) when:
      - CRAWLER_API_KEY is unset
      - the niche has no approved corpus yet
      - all retries are exhausted

    Caller decides whether the empty result means "no cite available, write
    around it" or "block the draft".
    """
    if not settings.crawler_api_key:
        log.info("crawler: CRAWLER_API_KEY unset; returning [] for query=%r", query)
        return []

    slug = niche_slug or settings.crawler_default_niche_slug

    try:
        with CrawlerClient() as client:
            hits = client.search(slug, query, mode=mode, k=k)
            if not enrich:
                return [
                    Citation(
                        paper_id=h.paper_id,
                        title=h.title,
                        url=h.url,
                        abstract=h.abstract,
                        score=h.score,
                        relevance_score=h.relevance_score,
                        institution_name=h.institution_name,
                        study_type=None,
                        sample_size=None,
                        population=None,
                        effect_size=None,
                        p_value=None,
                        extracted_json=None,
                    )
                    for h in hits
                ]
            return [_enrich_hit(client, h) for h in hits]
    except CrawlerClientError as exc:
        log.warning("crawler: search failed niche=%s query=%r: %s", slug, query, exc)
        return []


def format_citations_block(citations: list[Citation]) -> str:
    """Render citations as a markdown block ready to drop into a draft prompt.

    Used by drafting prompts that want the model to cite sources verbatim.
    """
    if not citations:
        return "_(no citations found in corpus)_"
    lines: list[str] = []
    for i, c in enumerate(citations, start=1):
        meta_parts: list[str] = []
        if c.study_type:
            meta_parts.append(c.study_type)
        if c.sample_size:
            meta_parts.append(f"n={c.sample_size}")
        if c.population:
            meta_parts.append(c.population)
        if c.effect_size:
            meta_parts.append(c.effect_size)
        if c.p_value:
            meta_parts.append(f"p={c.p_value}")
        meta = " · ".join(meta_parts) if meta_parts else "no structured fields"
        lines.append(f"[{i}] {c.title} ({meta})\n    {c.url}")
    return "\n".join(lines)

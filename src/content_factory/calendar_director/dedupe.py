"""Embedding-based dedupe of scored trends against recently-published headlines."""
from __future__ import annotations

import logging
import math
from typing import Callable, Sequence

from content_factory.calendar_director.types import ScoredTrend

log = logging.getLogger(__name__)


def _default_embedder(texts: list[str]) -> list[list[float]]:
    import voyageai
    client = voyageai.Client()
    result = client.embed(texts, model="voyage-3", input_type="document")
    return result.embeddings


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def drop_recent_duplicates(
    scored: list[ScoredTrend],
    *,
    recent_titles: list[str],
    threshold: float = 0.85,
    embedder: Callable[[list[str]], list[list[float]]] = _default_embedder,
) -> list[ScoredTrend]:
    if not scored:
        return []
    if not recent_titles:
        return scored
    all_texts = [s.candidate.title for s in scored] + recent_titles
    vectors = embedder(all_texts)
    cand_vecs = vectors[: len(scored)]
    recent_vecs = vectors[len(scored) :]
    kept: list[ScoredTrend] = []
    for s, vec in zip(scored, cand_vecs):
        if any(_cosine(vec, rv) >= threshold for rv in recent_vecs):
            log.info("dedupe drop: %r", s.candidate.title)
            continue
        kept.append(s)
    return kept

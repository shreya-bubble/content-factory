# tests/calendar_director/test_dedupe.py
from datetime import datetime, timezone

from content_factory.calendar_director.dedupe import drop_recent_duplicates
from content_factory.calendar_director.types import ScoredTrend, TrendCandidate


def _scored(title):
    c = TrendCandidate(
        source="google_news", external_id=title, title=title, body="",
        url=f"https://example.com/{title}", author=None, engagement=0,
        posted_at=datetime.now(timezone.utc), raw={},
    )
    return ScoredTrend(candidate=c, score=0.9, matched_topics=["sourdough"], angle="x")


def _embedder(texts):
    out = []
    for t in texts:
        if "levain rename" in t.lower():
            out.append([1.0, 0.0, 0.0])
        elif "levain new name" in t.lower():
            out.append([0.99, 0.05, 0.0])
        else:
            out.append([0.0, 1.0, 0.0])
    return out


def test_drops_high_similarity_to_recent():
    recent_titles = ["levain rename"]
    candidates = [_scored("levain new name announced"), _scored("Espresso story")]
    kept = drop_recent_duplicates(
        candidates, recent_titles=recent_titles, threshold=0.85, embedder=_embedder,
    )
    titles = [s.candidate.title for s in kept]
    assert "levain new name announced" not in titles
    assert "Espresso story" in titles


def test_no_recent_titles_passes_all_through():
    candidates = [_scored("levain rename"), _scored("Espresso story")]
    kept = drop_recent_duplicates(
        candidates, recent_titles=[], threshold=0.85, embedder=_embedder,
    )
    assert len(kept) == 2

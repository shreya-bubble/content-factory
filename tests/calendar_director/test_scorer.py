import json
from datetime import datetime, timezone
from types import SimpleNamespace

from content_factory.calendar_director.scorer import score_batch
from content_factory.calendar_director.types import TrendCandidate


def _cand(title, body=""):
    return TrendCandidate(
        source="google_news", external_id=title, title=title, body=body,
        url="https://example.com", author=None, engagement=0,
        posted_at=datetime.now(timezone.utc), raw={},
    )


def _fake_llm(payload):
    """Return one ScoredTrend dict per candidate, keyed by index."""
    out = []
    for i, c in enumerate(payload):
        if "levain rename" in c["title"]:
            out.append({"index": i, "score": 0.95, "matched_topics": ["levain"],
                        "angle": "Indian-angle reframe", "reject_reason": None})
        elif "celebrity" in c["title"].lower():
            out.append({"index": i, "score": 0.05, "matched_topics": [],
                        "angle": "", "reject_reason": "celebrity_gossip"})
        elif "bakers are wrong" in c["title"].lower():
            out.append({"index": i, "score": 0.85, "matched_topics": ["sourdough"],
                        "angle": "", "reject_reason": "blame_others"})
        else:
            out.append({"index": i, "score": 0.5, "matched_topics": ["sourdough"],
                        "angle": "borderline", "reject_reason": None})
    return SimpleNamespace(content=[SimpleNamespace(text=json.dumps(out))])


def test_scorer_returns_scored_trends_in_order():
    cands = [_cand("levain rename"), _cand("Random article")]
    scored = score_batch(cands, hard_rejects=["blame_others"], llm_call=_fake_llm)
    assert scored[0].score == 0.95
    assert scored[0].candidate.title == "levain rename"
    assert scored[1].score == 0.5


def test_scorer_drops_hard_rejects():
    cands = [_cand("Bakers are wrong about sourdough"), _cand("levain rename")]
    scored = score_batch(cands, hard_rejects=["blame_others"], llm_call=_fake_llm)
    titles = [s.candidate.title for s in scored]
    assert "Bakers are wrong about sourdough" not in titles
    assert "levain rename" in titles


def test_scorer_drops_celebrity():
    cands = [_cand("Celebrity divorce")]
    scored = score_batch(cands, hard_rejects=["celebrity_gossip"], llm_call=_fake_llm)
    assert scored == []

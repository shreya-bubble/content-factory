# tests/calendar_director/test_reddit_source.py
from datetime import datetime, timezone
from types import SimpleNamespace

from content_factory.calendar_director.config import RedditConfig
from content_factory.calendar_director.trend_sources.reddit import fetch_reddit


def _post(id_, title, score, age_hours, body=""):
    posted = datetime.now(timezone.utc).timestamp() - age_hours * 3600
    return SimpleNamespace(
        id=id_, title=title, score=score, num_comments=10,
        author=SimpleNamespace(name="u_test"),
        url=f"https://reddit.com/r/baking/comments/{id_}",
        permalink=f"/r/baking/comments/{id_}",
        created_utc=posted,
        selftext=body,
    )


class _FakeSubreddit:
    def __init__(self, posts):
        self._posts = posts

    def hot(self, limit):
        return self._posts[:limit]

    def rising(self, limit):
        return self._posts[:limit]


class _FakeReddit:
    def __init__(self, posts):
        self._posts = posts

    def subreddit(self, name):
        return _FakeSubreddit(self._posts)


def test_fetch_filters_low_score_and_old_posts():
    posts = [
        _post("a1", "sourdough news", 100, 12),       # keep
        _post("a2", "low score", 5, 12),         # drop: under min_upvotes
        _post("a3", "too old", 100, 200),        # drop: over max_age_hours
    ]
    cfg = RedditConfig(subreddits=["sourdough"], min_upvotes=30, max_age_hours=72)
    out = fetch_reddit(cfg, client=_FakeReddit(posts))
    titles = {c.title for c in out}
    assert titles == {"sourdough news"}


def test_fetch_dedupes_hot_and_rising():
    duplicate = _post("dup", "shared post", 100, 12)
    cfg = RedditConfig(subreddits=["sourdough"], min_upvotes=30, max_age_hours=72)
    out = fetch_reddit(cfg, client=_FakeReddit([duplicate]))
    assert len(out) == 1
    assert out[0].source == "reddit"
    assert out[0].external_id == "dup"
    assert out[0].engagement == 100

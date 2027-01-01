"""Reddit trend ingester using praw."""
from __future__ import annotations

import logging
from datetime import datetime, timezone

from content_factory.calendar_director.config import RedditConfig
from content_factory.calendar_director.types import TrendCandidate

log = logging.getLogger(__name__)


def _build_client():
    import praw
    from content_factory.settings import settings
    return praw.Reddit(
        client_id=settings.reddit_client_id,
        client_secret=settings.reddit_client_secret,
        user_agent=settings.reddit_user_agent,
    )


def fetch_reddit(cfg: RedditConfig, *, client=None) -> list[TrendCandidate]:
    client = client or _build_client()
    now = datetime.now(timezone.utc).timestamp()
    cutoff_seconds = cfg.max_age_hours * 3600
    seen: dict[str, TrendCandidate] = {}

    for subreddit_name in cfg.subreddits:
        sub = client.subreddit(subreddit_name)
        for post_iter in (sub.hot(limit=25), sub.rising(limit=25)):
            for p in post_iter:
                if p.score < cfg.min_upvotes:
                    continue
                age = now - float(p.created_utc)
                if age > cutoff_seconds:
                    continue
                if p.id in seen:
                    continue
                seen[p.id] = TrendCandidate(
                    source="reddit",
                    external_id=p.id,
                    title=p.title,
                    body=getattr(p, "selftext", "") or "",
                    url=f"https://reddit.com{p.permalink}",
                    author=getattr(p.author, "name", None) if p.author else None,
                    engagement=int(p.score),
                    posted_at=datetime.fromtimestamp(p.created_utc, tz=timezone.utc),
                    raw={"subreddit": subreddit_name, "num_comments": p.num_comments},
                )
    log.info("reddit: %d candidates after filters", len(seen))
    return list(seen.values())

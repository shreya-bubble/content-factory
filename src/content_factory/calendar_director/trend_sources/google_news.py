"""Google News trend ingester using the public RSS endpoint."""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Callable
from urllib.parse import quote_plus

import feedparser
import httpx

from content_factory.calendar_director.config import GoogleNewsConfig
from content_factory.calendar_director.types import TrendCandidate

log = logging.getLogger(__name__)


def _default_fetcher(seed_term: str, region: str) -> str:
    q = quote_plus(seed_term)
    url = f"https://news.google.com/rss/search?q={q}&hl=en-{region}&gl={region}&ceid={region}:en"
    resp = httpx.get(url, timeout=20.0)
    resp.raise_for_status()
    return resp.text


def parse_feed(xml_text: str, *, seed_term: str) -> list[TrendCandidate]:
    parsed = feedparser.parse(xml_text)
    out: list[TrendCandidate] = []
    for entry in parsed.entries:
        published = (
            datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
            if getattr(entry, "published_parsed", None)
            else datetime.now(timezone.utc)
        )
        out.append(
            TrendCandidate(
                source="google_news",
                external_id=entry.link,
                title=entry.title,
                body=getattr(entry, "summary", "") or "",
                url=entry.link,
                author=getattr(entry, "source", {}).get("title")
                if isinstance(getattr(entry, "source", None), dict)
                else None,
                engagement=0,
                posted_at=published,
                raw={"seed_term": seed_term},
            )
        )
    return out


def fetch_google_news(
    cfg: GoogleNewsConfig,
    *,
    fetcher: Callable[[str, str], str] = _default_fetcher,
) -> list[TrendCandidate]:
    seen: dict[str, TrendCandidate] = {}
    for seed in cfg.seed_terms:
        try:
            xml = fetcher(seed, cfg.region)
        except Exception as exc:
            log.warning("google_news fetch failed for %r: %s", seed, exc)
            continue
        for cand in parse_feed(xml, seed_term=seed):
            seen.setdefault(cand.external_id, cand)
    log.info("google_news: %d unique candidates", len(seen))
    return list(seen.values())

# tests/calendar_director/test_google_news_source.py
from pathlib import Path

from content_factory.calendar_director.config import GoogleNewsConfig
from content_factory.calendar_director.trend_sources.google_news import (
    fetch_google_news,
    parse_feed,
)

FIXTURE = Path(__file__).parent / "fixtures" / "google_news_sample.xml"


def test_parse_feed_emits_candidates():
    items = parse_feed(FIXTURE.read_text(), seed_term="sourdough, rye")
    titles = {c.title for c in items}
    assert "sourdough officially renamed to levain" in titles
    assert "Espresso may be invisible" in titles
    assert all(c.source == "google_news" for c in items)
    assert all(c.url.startswith("https://example.com/") for c in items)


def test_fetch_dedupes_across_seed_terms():
    cfg = GoogleNewsConfig(
        seed_terms=["sourdough, rye", "coffee, espresso"],
        region="IN",
    )

    def fake_fetch(seed_term, region):
        return FIXTURE.read_text()

    out = fetch_google_news(cfg, fetcher=fake_fetch)
    assert len(out) == 2

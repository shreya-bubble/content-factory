# tests/calendar_director/test_run.py
import json
from datetime import date, datetime, timezone

from content_factory.calendar_director import run as run_mod
from content_factory.calendar_director.types import ScoredTrend, TrendCandidate


def _trend(title, score=0.9):
    c = TrendCandidate(
        source="google_news", external_id=title, title=title, body="",
        url=f"https://example.com/{title}", author=None, engagement=0,
        posted_at=datetime.now(timezone.utc), raw={},
    )
    return ScoredTrend(candidate=c, score=score, matched_topics=["sourdough"], angle="x")


def test_run_skips_in_flight_days(tmp_path, monkeypatch):
    today = date(2026, 5, 21)
    monkeypatch.setattr(run_mod, "_today", lambda: today)
    monkeypatch.setattr(run_mod, "_pull_all_trends", lambda cfg, settings: [_trend("levain rename")])
    monkeypatch.setattr(run_mod, "_score", lambda c, hr: [_trend("levain rename")])
    monkeypatch.setattr(run_mod, "_dedupe", lambda s, recent: s)
    monkeypatch.setattr(run_mod, "_load_recent_titles", lambda: [])

    result = run_mod.run_director(
        state_dir=tmp_path / "state",
        specs_dir=tmp_path / "specs",
        markdown_path=tmp_path / "calendar.md",
        in_flight_freeze_hours=48,
    )
    written_dates = sorted(p.stem for p in (tmp_path / "specs").glob("*.json"))
    assert "2026-05-22" not in written_dates
    assert "2026-05-23" not in written_dates
    assert "2026-05-24" in written_dates  # 72h out, beyond 48h freeze
    assert (tmp_path / "calendar.md").exists()
    assert (tmp_path / "state" / "2026-05-21_run.json").exists()


def test_run_idempotent_same_day(tmp_path, monkeypatch):
    today = date(2026, 5, 21)
    monkeypatch.setattr(run_mod, "_today", lambda: today)
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "2026-05-21_run.json").write_text('{"already_ran": true}')

    monkeypatch.setattr(run_mod, "_pull_all_trends", lambda c, s: (_ for _ in ()).throw(AssertionError("must not pull")))
    result = run_mod.run_director(
        state_dir=tmp_path / "state",
        specs_dir=tmp_path / "specs",
        markdown_path=tmp_path / "calendar.md",
        in_flight_freeze_hours=48,
    )
    assert result["status"] == "already_ran"

# src/content_factory/calendar_director/run.py
"""Calendar Director entrypoint. Daily 06:00 IST cron."""
from __future__ import annotations

import json
import logging
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from content_factory.calendar_director.config import (
    DirectorConfig, load_config,
)
from content_factory.calendar_director.dedupe import drop_recent_duplicates
from content_factory.calendar_director.evergreen_pool import EvergreenPool
from content_factory.calendar_director.markdown_writer import write_calendar
from content_factory.calendar_director.reel_spec_writer import write_specs
from content_factory.calendar_director.scorer import score_batch
from content_factory.calendar_director.slot_planner import plan_day
from content_factory.calendar_director.trend_sources import (
    google_news, instagram, reddit, x_twitter,
)
from content_factory.calendar_director.types import DayPlan

log = logging.getLogger(__name__)

WINDOW_DAYS = 14


def _today() -> date:
    return datetime.now(timezone(timedelta(hours=5, minutes=30))).date()


def _pull_all_trends(cfg: DirectorConfig, settings) -> list:
    out = []
    if settings.trends_reddit_enabled:
        try:
            out += reddit.fetch_reddit(cfg.reddit)
        except Exception as exc:
            log.warning("reddit source failed: %s", exc)
    if settings.trends_google_news_enabled:
        try:
            out += google_news.fetch_google_news(cfg.google_news)
        except Exception as exc:
            log.warning("google_news source failed: %s", exc)
    try:
        out += x_twitter.fetch_x(enabled=settings.trends_x_enabled)
    except Exception as exc:
        log.warning("x source failed: %s", exc)
    try:
        out += instagram.fetch_instagram(enabled=settings.trends_ig_enabled)
    except Exception as exc:
        log.warning("instagram source failed: %s", exc)
    return out


def _score(candidates, hard_rejects):
    return score_batch(candidates, hard_rejects=hard_rejects)


def _dedupe(scored, recent_titles):
    return drop_recent_duplicates(scored, recent_titles=recent_titles)


def _load_recent_titles() -> list[str]:
    """Return last 30 days of headlines we've already produced. Stub for now."""
    return []


def run_director(
    *,
    state_dir: Path,
    specs_dir: Path,
    markdown_path: Path,
    in_flight_freeze_hours: int = 48,
    config_path: Path | None = None,
    evergreen_path: Path | None = None,
) -> dict:
    today = _today()
    state_dir.mkdir(parents=True, exist_ok=True)
    run_log = state_dir / f"{today.isoformat()}_run.json"
    if run_log.exists():
        log.info("run log exists for %s, skipping", today)
        return {"status": "already_ran"}

    from content_factory.settings import settings  # local import for testability

    cfg_path = config_path or Path(__file__).with_name("config.yaml")
    cfg = load_config(cfg_path)

    ev_path = evergreen_path or Path(__file__).with_name("evergreen_pool.yaml")
    pool = EvergreenPool.from_yaml(ev_path)

    candidates = _pull_all_trends(cfg, settings)
    scored = _score(candidates, cfg.hard_rejects)
    scored = [s for s in scored if s.score >= settings.trends_relevance_threshold]
    scored = _dedupe(scored, _load_recent_titles())

    recent_styles: list[str] = []
    recent_pillars: list[str] = []
    plans: list[DayPlan] = []

    freeze_cutoff = today + timedelta(hours=in_flight_freeze_hours)
    freeze_cutoff_date = freeze_cutoff.date() if isinstance(freeze_cutoff, datetime) else (
        today + timedelta(days=in_flight_freeze_hours // 24)
    )

    for offset in range(1, WINDOW_DAYS + 1):
        target = today + timedelta(days=offset)
        if target <= freeze_cutoff_date:
            continue
        plan = plan_day(
            target_date=target,
            trends=scored,
            evergreen_pool=pool,
            recent_carousel_styles=recent_styles[-3:],
            recent_evergreen_pillars=recent_pillars[-2:],
        )
        plans.append(plan)
        recent_styles.append(plan.carousel_evergreen.style)
        if plan.carousel_trend:
            recent_styles.append(plan.carousel_trend.style)
        recent_pillars.append(plan.reel_evergreen.pillar)
        write_specs(plan, specs_dir=specs_dir)

    write_calendar(plans, target_path=markdown_path)

    summary = {
        "status": "ok",
        "target_date_run": today.isoformat(),
        "days_planned": [p.target_date.isoformat() for p in plans],
        "trend_count_in": len(candidates),
        "trend_count_kept": len(scored),
        "top_trends": [
            {"title": s.candidate.title, "score": s.score, "url": s.candidate.url}
            for s in scored[:5]
        ],
    }
    run_log.write_text(json.dumps(summary, indent=2))
    return summary

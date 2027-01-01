"""apscheduler-based cron runner for the Content Factory.

Launches a single long-running process that schedules:
  - Slack reaction poller        every 2 min  (topic approvals + draft reactions + redraft notes)
  - Slack #content-briefs poller every 5 min  (team drops ideas → atoms)
  - Slack #content-references    every 5 min  (reference-reel queue/ingest cycle)
  - Google Drive watcher         every 15 min (new docs → ideas)
  - Scoring run                  twice daily at 10:30 and 16:00 IST
  - Internal ingestion           nightly at 03:00 IST (our_data/docs)
  - Calendar regen               daily at 05:00 IST (rolls the 15-day window)
  - Calendar drafting            daily at 06:00 IST (posts daily packets)
  - Packet drafting + digest     daily at 17:00 IST (T-1 cards + summary digest)

Includes a sleep-catch-up heartbeat: if the Mac sleeps through a cron
window, the heartbeat detects the gap on wake and fires missed jobs.

Run:
  python -m content_factory.ops.scheduler

Stop: Ctrl-C. Uses BlockingScheduler so this is a foreground process.

For production: run as a systemd service or in a Docker container with
auto-restart. No external state needed beyond the Postgres DB.
"""

from __future__ import annotations

import logging
import signal
import sys
from datetime import datetime, timedelta

from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s · %(message)s",
)
log = logging.getLogger("cf.scheduler")


def _safe(name: str, fn):
    """Wrap a job so it never crashes the whole scheduler on error."""

    def wrapped():
        try:
            log.info("starting %s", name)
            fn()
            log.info("finished %s", name)
        except Exception:
            log.exception("%s failed", name)

    return wrapped


def _job_reaction_poll():
    from ..approval.reaction_poller import run_once

    run_once()


def _job_briefs_poll():
    from ..ingestion.external.slack_briefs import run_once

    run_once()


def _job_reference_reels_poll():
    from ..ingestion.external.reference_reels import run_once

    run_once()


def _job_drive_watch():
    from ..ingestion.external.drive_watcher import run_once

    run_once()


def _job_mention_poll():
    from ..approval.mention_poller import run_once

    run_once()


def _job_scoring_morning():
    from ..scoring.run_once import run

    run(top_n=3, job_name="scoring_morning")


def _job_scoring_afternoon():
    from ..scoring.run_once import run

    run(top_n=3, job_name="scoring_afternoon")


def _job_internal_ingest():
    from ..ingestion.internal.run_all import run

    run()


def _job_crawler_ingest():
    """Daily pull of approved + extracted papers + niche knowledge from the
    research-paper crawler. No-ops gracefully when the corpus is empty (until
    papers are approved).

    See: ingestion/external/crawler_ingest.py + memory `reference_crawler_api`.
    """
    from ..ingestion.external.crawler_ingest import run_once

    summary = run_once()
    log.info("crawler_ingest summary: %s", summary)


def _job_calendar_drafting():
    """Daily batch: parse the calendar and post today's review packets to #content."""
    from ..planning.calendar_scheduler import run_once

    summary = run_once()
    log.info("calendar_drafting summary: %s", summary)


def _job_calendar_regen():
    """Daily pass: roll the 15-day calendar forward via Bedrock Opus.

    Runs BEFORE calendar_drafting so the 06:00 IST drafting job reads a
    freshly-rolled calendar. Slack-notifies #content with the outcome
    (changed / unchanged / rejected).
    """
    from ..planning.regenerate_calendar import run_once

    summary = run_once()
    log.info("calendar_regen summary: %s", summary)


def _job_packet_drafting():
    """T-24h: build tomorrow's daily packet — render images, post packet
    cards to #content with reviewer @-tags, then post one summary digest
    that references the cards. Reads `content_drafts/daily_packets/<tomorrow>.md`
    for the cards and `CONTENT_CALENDAR_15_DAYS.md` for the digest.

    The digest used to fire separately at 06:30 IST T-0 (`morning_digest_daily`),
    which was retired 2026-05-01 — pairing it with packet drafting at 17:00 IST
    T-1 means the team gets cards + summary in one bundle to review
    that evening, instead of waking up to a digest that races the auto-publish
    window.
    """
    import zoneinfo
    from datetime import datetime, timedelta

    from ..planning.morning_digest import run_once as run_digest
    from ..planning.regenerate_daily_packet import regenerate_for_date
    from ..publishing.daily_packet_runner import run_for_date

    tz = zoneinfo.ZoneInfo("Asia/Kolkata")
    tomorrow_d = (datetime.now(tz) + timedelta(days=1)).date()
    tomorrow = tomorrow_d.strftime("%Y-%m-%d")

    # Regen the packet from the calendar first so the runner reads fresh
    # content. Skips files frozen by removing the AUTOREGEN marker.
    regen = regenerate_for_date(tomorrow_d, force=False, dry_run=False)
    log.info("packet_drafting regen: %s", regen)

    n = run_for_date(tomorrow, dry_run=False)
    log.info("packet_drafting (%s): %d new packet card(s) posted", tomorrow, n)

    # Digest fires AFTER cards so it appears below them in #content (newest-
    # first feed view), letting people scroll up from the digest to each card.
    digest = run_digest(target_date=tomorrow_d, framing="tomorrow")
    log.info("packet_drafting digest: %s", digest)


def _job_packet_signoff_poll():
    """Every 2 min: walk drafted packets. Each waits for one ✅ from anyone
    on its Slack card, then is scheduled to Postiz."""
    from ..publishing.packet_signoff_poller import run_once

    n = run_once()
    if n:
        log.info("packet_signoff_poller advanced %d packet(s)", n)


def _job_post_publish_announcer():
    """Every 5 min: walk scheduled packets whose scheduled_at has passed,
    ask Postiz for the public URL, fire #content nudge, mark
    published. Idempotent via `published_announced` flag."""
    from ..publishing.post_publish_announcer import run_once

    n = run_once()
    if n:
        log.info("post_publish_announcer announced %d packet(s)", n)


# ---------------------------------------------------------------------------
# Sleep catch-up heartbeat
# ---------------------------------------------------------------------------
# Maps cron job IDs → (hour, minute) so the heartbeat knows which windows
# to check.  Only cron jobs need catch-up; interval jobs resume on their own.
_CRON_JOBS: dict[str, tuple[int, int]] = {
    "scoring_morning": (10, 30),
    "scoring_afternoon": (16, 0),
    "internal_ingest_nightly": (3, 0),
    "crawler_ingest_nightly": (3, 30),
    "calendar_regen_daily": (5, 0),
    "calendar_drafting_daily": (6, 0),
    "packet_drafting_daily": (17, 0),
}

# Tracks the last time the heartbeat ticked (set at scheduler start).
_last_heartbeat: datetime | None = None

# Minimum gap (seconds) to consider a "sleep event".  Normal heartbeat
# runs every 60s; anything > 3 min means the Mac slept.
_SLEEP_GAP_THRESHOLD = 180


def _heartbeat(sched: BlockingScheduler):
    """Detect sleep gaps and fire missed cron jobs."""
    global _last_heartbeat

    import zoneinfo

    tz = zoneinfo.ZoneInfo("Asia/Kolkata")
    now = datetime.now(tz)

    if _last_heartbeat is None:
        _last_heartbeat = now
        return

    gap = (now - _last_heartbeat).total_seconds()
    if gap < _SLEEP_GAP_THRESHOLD:
        _last_heartbeat = now
        return

    log.info(
        "sleep gap detected: %.0fs (last heartbeat %s, now %s)",
        gap,
        _last_heartbeat.strftime("%H:%M:%S"),
        now.strftime("%H:%M:%S"),
    )

    for job_id, (hour, minute) in _CRON_JOBS.items():
        # Build today's scheduled time
        scheduled = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        # If the scheduled time is in the future, also check yesterday
        if scheduled > now:
            scheduled -= timedelta(days=1)
        # Was the scheduled time inside the sleep gap?
        if _last_heartbeat < scheduled <= now:
            log.info(
                "catch-up: firing missed job %s (was scheduled %s)",
                job_id,
                scheduled.strftime("%H:%M"),
            )
            job = sched.get_job(job_id)
            if job:
                try:
                    job.func()
                except Exception:
                    log.exception("catch-up: %s failed", job_id)

    _last_heartbeat = now


def build_scheduler() -> BlockingScheduler:
    # Single-worker executor: serializes all jobs onto one thread to dodge
    # the Py3.11+macOS EDEADLK race where two threads doing file I/O (yaml
    # reads, SSL cert loads) collide on fcntl. Jobs are short and I/O-bound,
    # and max_instances=1 already assumes no parallelism benefit per-job.
    sched = BlockingScheduler(
        timezone="Asia/Kolkata",
        executors={"default": ThreadPoolExecutor(max_workers=1)},
    )

    # misfire_grace_time=60: if the single-worker executor is busy running a
    # sibling poller on the same 2-min tick, this one gets queued rather than
    # silently dropped (default grace is 1s, which is shorter than the time
    # reaction_poller + mention_poller together take). Caught 2026-04-23 when
    # mention_poller never ran because reaction_poller always won the slot.
    sched.add_job(
        _safe("reaction_poller", _job_reaction_poll),
        IntervalTrigger(minutes=2),
        id="reaction_poller",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=60,
    )

    sched.add_job(
        _safe("slack_briefs_poller", _job_briefs_poll),
        IntervalTrigger(minutes=5),
        id="slack_briefs_poller",
        max_instances=1,
        coalesce=True,
    )

    sched.add_job(
        _safe("reference_reels_poller", _job_reference_reels_poll),
        IntervalTrigger(minutes=5),
        id="reference_reels_poller",
        max_instances=1,
        coalesce=True,
    )

    sched.add_job(
        _safe("drive_watcher", _job_drive_watch),
        IntervalTrigger(minutes=15),
        id="drive_watcher",
        max_instances=1,
        coalesce=True,
    )

    # Bot-mention poller: scans #content-briefs + recent draft threads for
    # @-mentions of the bot and routes them (acknowledgment, image regen,
    # text redraft). 2 min cadence matches the reaction poller — both are
    # how reviewers signal feedback, just via different idioms.
    sched.add_job(
        _safe("mention_poller", _job_mention_poll),
        IntervalTrigger(minutes=2),
        id="mention_poller",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=60,
    )

    # Scoring crons paused 2026-04-23 during brand-first architecture redesign.
    # Ingestion and scoring infrastructure stays valuable; we just don't want
    # single-channel topic cards flooding #content while the multi-channel
    # atomization pipeline is being built. Re-enable once the new pipeline
    # (essay → multi-channel derivatives) is live.
    # sched.add_job(
    #     _safe("scoring_morning", _job_scoring_morning),
    #     CronTrigger(hour=10, minute=30),
    #     id="scoring_morning",
    #     max_instances=1,
    #     coalesce=True,
    # )
    #
    # sched.add_job(
    #     _safe("scoring_afternoon", _job_scoring_afternoon),
    #     CronTrigger(hour=16, minute=0),
    #     id="scoring_afternoon",
    #     max_instances=1,
    #     coalesce=True,
    # )

    sched.add_job(
        _safe("internal_ingest_nightly", _job_internal_ingest),
        CronTrigger(hour=3, minute=0),
        id="internal_ingest_nightly",
        max_instances=1,
        coalesce=True,
    )

    # Crawler corpus pull — research-paper atoms from approved + extracted
    # papers + the niche-level knowledge synthesis. Runs 30 min after the
    # internal nightly so any conflict over Voyage rate limits is sequenced,
    # not parallel. No-ops cleanly when the crawler has no approved papers
    # yet (expected pre-2026-04-30 per the calendar).
    sched.add_job(
        _safe("crawler_ingest_nightly", _job_crawler_ingest),
        CronTrigger(hour=3, minute=30),
        id="crawler_ingest_nightly",
        max_instances=1,
        coalesce=True,
    )

    # Calendar regen: once per day at 05:00 IST, roll the 15-day calendar
    # window forward via Bedrock Opus. Runs one hour before the drafting
    # job so drafting reads a fresh calendar. See planning/regenerate_calendar.py.
    sched.add_job(
        _safe("calendar_regen_daily", _job_calendar_regen),
        CronTrigger(hour=5, minute=0),
        id="calendar_regen_daily",
        max_instances=1,
        coalesce=True,
    )

    # Calendar-driven drafting: once per day at 06:00 IST, parse the 15-day
    # calendar MD, draft every draftable row for today, post review packet
    # cards to #content. Idempotent via state file in state/calendar_scheduler/.
    # See planning/calendar_scheduler.py for the batch behavior.
    sched.add_job(
        _safe("calendar_drafting_daily", _job_calendar_drafting),
        CronTrigger(hour=6, minute=0),
        id="calendar_drafting_daily",
        max_instances=1,
        coalesce=True,
    )

    # Packet drafting: 17:00 IST every day, render images for tomorrow's
    # daily packet (content_drafts/daily_packets/<tomorrow>.md), post one
    # sign-off card per routable block to #content with images attached.
    # Distinct from calendar_drafting (which reads CONTENT_CALENDAR_15_DAYS.md
    # and produces only LinkedIn drafts) — packet drafting is cross-channel
    # (LI brand, IG, IG carousels, IG Reels) and image-mandatory.
    sched.add_job(
        _safe("packet_drafting_daily", _job_packet_drafting),
        CronTrigger(hour=17, minute=0),
        id="packet_drafting_daily",
        max_instances=1,
        coalesce=True,
    )

    # Packet sign-off poller: every 2 min. A packet needs one ✅ from anyone.
    # Cleared packets are pushed to Postiz with the original scheduled time.
    sched.add_job(
        _safe("packet_signoff_poller", _job_packet_signoff_poll),
        IntervalTrigger(minutes=2),
        id="packet_signoff_poller",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=60,
    )

    # Post-publish announcer: every 5 min. Walks `scheduled` packets whose
    # publish time has passed, asks Postiz for the public URL, then fires the
    # #content "comment + share" nudge with the link.
    sched.add_job(
        _safe("post_publish_announcer", _job_post_publish_announcer),
        IntervalTrigger(minutes=5),
        id="post_publish_announcer",
        max_instances=1,
        coalesce=True,
        misfire_grace_time=120,
    )

    # Heartbeat: runs every 60s, detects sleep gaps, fires missed cron jobs.
    sched.add_job(
        lambda: _heartbeat(sched),
        IntervalTrigger(seconds=60),
        id="sleep_catchup_heartbeat",
        max_instances=1,
        coalesce=True,
    )

    return sched


def main() -> None:
    sched = build_scheduler()

    def _shutdown(signum, frame):
        log.info("received signal %s, shutting down...", signum)
        sched.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    log.info("Content Factory scheduler starting with jobs:")
    for job in sched.get_jobs():
        log.info("  %s: %s", job.id, job.trigger)

    sched.start()


if __name__ == "__main__":
    main()

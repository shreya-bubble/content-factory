"""Regenerate the rolling 15-day content calendar.

Two surfaces:

1. CLI — for manual / ad-hoc regens:
     python -m content_factory.planning.regenerate_calendar
     python -m content_factory.planning.regenerate_calendar --notes "..."
     python -m content_factory.planning.regenerate_calendar --dry-run

2. `run_once()` — for the daily cron in ops/scheduler.py. Runs the regen,
   validates the output, writes if changed, and Slack-notifies #content
   either way.

Behaviour:
  1. Reads the existing calendar MD (source of truth for voice + structure).
  2. Pulls recently published + approved-pending-publish drafts from the DB
     so the model can see what actually shipped vs. what was planned.
  3. Asks Claude (via Bedrock) to roll the window forward to start today,
     keeping the exact structure (week tables, gating list, "what's not
     included", re-plan triggers).
  4. Writes the result back to the MD file. The CDP page at
     /dashboard/content-calendar mirrors this file; today the mirror is
     hand-copied, a follow-up will open a PR automatically.

What this is NOT:
  - A from-scratch planner. It preserves the existing calendar's voice
    and structure. The first version of this file was authored by hand;
    this module keeps it fresh.
  - A publisher. Drafting + posting lives in `calendar_scheduler.py`,
    which reads the regenerated calendar on the 06:00 IST cron.
"""

from __future__ import annotations

import base64
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any

import httpx
import typer

from .. import brand
from .._shared_ssl import SHARED_SSL_CONTEXT
from ..brain import db as brain_db
from ..llm import call_messages
from ..settings import settings

log = logging.getLogger(__name__)

app = typer.Typer(add_completion=False, help="Regenerate the 15-day content calendar.")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_CALENDAR_PATH = REPO_ROOT / "content_drafts" / "CONTENT_CALENDAR_15_DAYS.md"

# Claude picks up context-heavy rewrites well at ~16k; the calendar itself
# runs ~12k characters so we need headroom for the whole thing plus the
# prompt plus the state summary. Opus handles this cleanly.
MAX_TOKENS = 16_000

REGEN_PROMPT = """You are updating a brand's rolling 15-day content calendar.

{brand}

The current calendar is below. Roll the window forward so the first row is
dated TODAY and the last row is 14 days out. Keep the existing structure and
the table columns exactly as they are. Keep future rows that are already
there. Fill empty days with new ideas that suit the brand and its audience.

Rules:
  - No em dashes (U+2014), en dashes (U+2013) or ellipses in the rows.
  - No hashtags and no emoji.
  - Only use the channels named in the calendar's own instructions.
  - Never add Instagram Stories. They can't be posted automatically.

Today's date: {today_iso}

{state_block}

{notes_block}

--- CURRENT CALENDAR (source of truth for voice + structure) ---

{current_calendar}

--- END CURRENT CALENDAR ---

Produce the updated calendar as pure markdown. Do not wrap the output in
code fences. Do not add preamble or postamble. The first line of your
response must be the `# Content calendar, <date> -> <date>` heading with
the new date range.
"""


@app.command()
def regenerate(
    calendar_path: Annotated[
        Path,
        typer.Option("--calendar-path", help="Path to the calendar markdown file."),
    ] = DEFAULT_CALENDAR_PATH,
    notes: Annotated[
        str | None,
        typer.Option("--notes", help="Free-form note about what changed since the last regen."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run", help="Print the regenerated calendar instead of writing the file."
        ),
    ] = False,
    skip_db: Annotated[
        bool,
        typer.Option("--skip-db", help="Skip the DB lookup for recent drafts (useful offline)."),
    ] = False,
) -> None:
    """Regenerate the calendar in place (CLI path, no Slack notify)."""
    if not calendar_path.exists():
        typer.echo(f"ERROR: calendar not found at {calendar_path}", err=True)
        raise typer.Exit(code=1)

    current_calendar = calendar_path.read_text(encoding="utf-8")
    output = _generate(current_calendar=current_calendar, notes=notes, skip_db=skip_db)

    if not output.startswith("# Content calendar"):
        typer.echo(
            "[calendar-regen] WARNING: output does not start with the expected header. "
            "Writing anyway, inspect the diff before committing.",
            err=True,
        )

    if dry_run:
        sys.stdout.write(output)
        sys.stdout.write("\n")
        return

    calendar_path.write_text(output + "\n", encoding="utf-8")
    typer.echo(f"[calendar-regen] wrote {len(output):,} chars to {calendar_path}", err=True)


# ---------------------------------------------------------------------------
# Scheduler entrypoint
# ---------------------------------------------------------------------------

# Sanity bound: if the LLM returns fewer chars than this fraction of the
# current calendar, assume it was truncated or failed and refuse to write.
_MIN_SIZE_RATIO = 0.5


def run_once(
    *,
    calendar_path: Path = DEFAULT_CALENDAR_PATH,
    notes: str | None = None,
    dry_run: bool = False,
    skip_db: bool = False,
    notify: bool = True,
) -> dict[str, Any]:
    """Cron-side entrypoint. Regen the calendar, validate, write if changed,
    notify #content either way.

    Returns a summary dict: { status, chars_before, chars_after, changed,
    reason }.
    status is one of: "changed", "unchanged", "rejected", "missing".

    Never raises: the job must post a
    reason to #content rather than stay silent.
    """
    summary: dict[str, Any] = {
        "status": "unknown",
        "chars_before": 0,
        "chars_after": 0,
        "changed": False,
        "reason": "",
    }

    if not calendar_path.exists():
        summary["status"] = "missing"
        summary["reason"] = f"calendar not found at {calendar_path}"
        log.warning(summary["reason"])
        if notify:
            _notify(
                f":calendar: _calendar regen_ — skipped: {summary['reason']}. "
                f"Drop the seed MD at that path and re-run.",
            )
        return summary

    current = calendar_path.read_text(encoding="utf-8")
    summary["chars_before"] = len(current)

    try:
        output = _generate(current_calendar=current, notes=notes, skip_db=skip_db)
    except Exception as exc:
        log.exception("calendar regen failed")
        summary["status"] = "rejected"
        summary["reason"] = f"generation raised: {exc!r}"
        if notify:
            _notify(
                f":warning: _calendar regen_ — failed mid-generation: `{exc!r}`. "
                f"Calendar unchanged. Check scheduler logs.",
            )
        return summary

    summary["chars_after"] = len(output)

    if not output.startswith("# Content calendar"):
        summary["status"] = "rejected"
        summary["reason"] = "output missing expected header"
        log.warning("regen output rejected: %s", summary["reason"])
        if notify:
            _notify(
                ":warning: _calendar regen_ — output did not start with the expected "
                "`# Content calendar` header. Calendar unchanged.",
            )
        return summary

    if len(output) < len(current) * _MIN_SIZE_RATIO:
        summary["status"] = "rejected"
        summary["reason"] = (
            f"output size {len(output)} < {_MIN_SIZE_RATIO:.0%} of "
            f"current {len(current)}, likely truncated"
        )
        log.warning("regen output rejected: %s", summary["reason"])
        if notify:
            _notify(
                f":warning: _calendar regen_ — output looked truncated "
                f"({len(output):,} chars vs current {len(current):,}). "
                f"Calendar unchanged.",
            )
        return summary

    if output.rstrip() == current.rstrip():
        summary["status"] = "unchanged"
        summary["reason"] = "regen produced identical content"
        log.info("calendar regen: no changes")
        if notify:
            _notify(
                ":calendar: _calendar regen_ — ran clean, no changes this pass.",
            )
        return summary

    if not dry_run:
        calendar_path.write_text(output + "\n", encoding="utf-8")

    summary["status"] = "changed"
    summary["changed"] = True
    summary["reason"] = f"wrote {len(output):,} chars (was {len(current):,})"
    log.info("calendar regen: %s", summary["reason"])

    # Push to GitHub so the CDP page (which fetches via Contents API) sees the
    # update without a redeploy. Local file is the working copy; main is the
    # source of truth that survives rsync deploys.
    github_status = "skipped"
    github_detail = ""
    if not dry_run:
        github_status, github_detail = _push_to_github(
            content=output + "\n",
            commit_message=f"chore(calendar): regen {date.today().isoformat()}",
        )
        summary["github_status"] = github_status
        summary["github_detail"] = github_detail

    if notify:
        delta = len(output) - len(current)
        sign = "+" if delta >= 0 else ""
        repo = settings.github_calendar_repo
        path = settings.github_calendar_path
        branch = settings.github_calendar_branch
        gh_link = f"https://github.com/{repo}/blob/{branch}/{path}"
        # Only surface GitHub status when it's actionable. Daily "skipped"
        # reminders to set GITHUB_CONTENT_TOKEN are pure noise.
        gh_line = {
            "ok": " :white_check_mark: pushed to GitHub.",
            "failed": f" :warning: GitHub push failed: `{github_detail}`.",
        }.get(github_status, "")
        _notify(
            f":calendar: _calendar regen_ — updated ({sign}{delta:,} chars). "
            f"<{gh_link}|View on GitHub>.{gh_line}",
        )

    return summary


# ---------------------------------------------------------------------------
# GitHub Contents API push (CDP mirror)
# ---------------------------------------------------------------------------

_GH_API = "https://api.github.com"


def _push_to_github(*, content: str, commit_message: str) -> tuple[str, str]:
    """PUT the regenerated calendar onto the configured branch.

    Returns (status, detail) where status is one of "ok", "skipped", "failed".
    Never raises — the caller has already written the file locally; a failed
    GitHub push is degraded but not catastrophic.
    """
    token = settings.github_content_token
    if not token:
        return "skipped", "GITHUB_CONTENT_TOKEN not set"

    repo = settings.github_calendar_repo
    if not repo:
        return "skipped", "GITHUB_CALENDAR_REPO not set"
    path = settings.github_calendar_path
    branch = settings.github_calendar_branch
    url = f"{_GH_API}/repos/{repo}/contents/{path}"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }

    try:
        with httpx.Client(timeout=20, verify=SHARED_SSL_CONTEXT) as client:
            # Get current SHA so the PUT is a recognized update, not a create.
            head = client.get(url, headers=headers, params={"ref": branch})
            if head.status_code == 200:
                sha = head.json().get("sha")
            elif head.status_code == 404:
                sha = None  # First-time create
            else:
                return "failed", f"GET returned {head.status_code}: {head.text[:200]}"

            payload: dict[str, Any] = {
                "message": commit_message,
                "content": base64.b64encode(content.encode("utf-8")).decode("ascii"),
                "branch": branch,
            }
            if sha:
                payload["sha"] = sha

            put = client.put(url, headers=headers, json=payload)
            if put.status_code in (200, 201):
                return "ok", ""
            return "failed", f"PUT returned {put.status_code}: {put.text[:200]}"
    except Exception as exc:
        return "failed", f"{type(exc).__name__}: {exc}"


def _generate(*, current_calendar: str, notes: str | None, skip_db: bool) -> str:
    """Pure LLM call. Returns the model's response text unchanged."""
    today = date.today()

    state_block = "Recent publishing state: skipped (--skip-db)."
    if not skip_db:
        try:
            state_block = _build_state_block()
        except Exception as exc:
            log.warning("DB state lookup failed, continuing without it: %s", exc)
            state_block = f"Recent publishing state: unavailable ({exc})."

    notes_block = (
        f"Operator notes on what changed since the last regen:\n{notes}"
        if notes
        else "Operator notes: none provided."
    )

    prompt = REGEN_PROMPT.format(
        brand=brand.block(),
        today_iso=today.isoformat(),
        state_block=state_block,
        notes_block=notes_block,
        current_calendar=current_calendar,
    )

    log.info("[calendar-regen] calling Bedrock, max_tokens=%d", MAX_TOKENS)
    return call_messages(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=MAX_TOKENS,
    )


def _notify(text: str) -> None:
    """Best-effort Slack webhook post. Logs instead of raising on failure."""
    try:
        from ..approval.slack_client import SlackClient

        SlackClient().post_card(
            blocks=[{"type": "section", "text": {"type": "mrkdwn", "text": text}}],
            fallback_text=text,
        )
    except Exception:
        log.exception("failed to notify #content about calendar regen")


def _build_state_block() -> str:
    """Summarise recently-published + scheduled drafts for the model.

    The window is deliberately wider than the calendar itself (28 days
    back, 14 days forward) so the model can reconcile planned vs. actual.
    """
    window_start = datetime.utcnow() - timedelta(days=28)
    window_end = datetime.utcnow() + timedelta(days=14)

    rows = _fetch_drafts(window_start, window_end)
    if not rows:
        return "Recent publishing state: no drafts found in DB window."

    lines = [
        "Recent publishing state from DB (title, channel, status, scheduled_at, published_at):"
    ]
    for r in rows:
        lines.append(
            f"- {r.get('title') or '(no title)'} | "
            f"ch={r.get('channel')} | status={r.get('status')} | "
            f"scheduled={r.get('scheduled_at')} | published={r.get('published_at')}"
        )
    return "\n".join(lines)


def _fetch_drafts(start: datetime, end: datetime) -> list[dict[str, Any]]:
    sql = """
        SELECT id, title, channel, status, scheduled_at, published_at, created_at
        FROM drafts
        WHERE COALESCE(published_at, scheduled_at, created_at) BETWEEN %s AND %s
        ORDER BY COALESCE(published_at, scheduled_at, created_at) ASC
        LIMIT 200
    """
    with brain_db.connect() as conn, conn.cursor() as cur:
        cur.execute(sql, (start, end))
        cols = [d.name for d in cur.description or []]
        return [dict(zip(cols, row, strict=False)) for row in cur.fetchall()]


if __name__ == "__main__":
    app()

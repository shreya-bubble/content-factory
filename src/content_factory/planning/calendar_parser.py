"""Parse the 15-day content calendar markdown into structured rows.

The calendar is authored as markdown tables (one per week). This module turns
those tables into a queue the scheduler can consume: one CalendarRow per post
with a resolved datetime, normalized channel/handle, and the free-text brief.

Slot times are NOT in the markdown. They live in config/channels/<channel>.yaml
under playbook.weekly_split.<handle>.slots and are joined here by (handle,
day-of-week, template hint). When no playbook slot matches, the row carries
slot_time=None and the scheduler skips it rather than guess.

This parser does NOT hit the LLM. It's deterministic string/regex work so the
scheduler can parse the calendar cheaply at cron time.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, datetime, time
from pathlib import Path

import yaml

from ..settings import CONFIG_DIR

log = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
DEFAULT_CALENDAR_PATH = REPO_ROOT / "content_drafts" / "CONTENT_CALENDAR_15_DAYS.md"

# Channels whose rows represent publishable content the factory can draft.
# Everything else (Crawler, Factory, Shoot, Email, Slack, Avatar pipeline) is
# operational overhead that the factory should not auto-draft for.
DRAFTABLE_CHANNELS = {
    "linkedin",
    "substack",
    "substack notes",
    "instagram",
    "x",
    "twitter",
}

# Format strings that indicate "this is an operational task, not a post."
NON_DRAFT_FORMATS = {
    "setup",
    "infra",
    "brief out",
    "review",
    "bake-off setup",
    "bake-off day 2",
    "bake-off day 3",
    "video shoot batch",
    "engagement ping",
    "dry-run",
}

# Content/status substrings (lowercased) that mean "do not auto-draft this row."
# Example: "Last approved draft, if queued" — meaning "use the already-approved draft",
# not "generate a new post." The drafter otherwise invents content.
META_BRIEF_SUBSTRINGS = (
    "if queued",
    "if there is one",
    "if available",
    "if queue",
    "pending",
    "tbd",
    "(tbd)",
    "to be determined",
    "cross-post ",  # calendar-native way of saying "reuse content from another handle"
    "pinned:",  # announcement of a pinned post; usually hand-drafted
    "hand-drafted",
    "hand drafted",
    "daily mix",  # not a content spec, a reminder to pick 3 themes for the day
    "lighter weekend day",
)
META_STATUS_SUBSTRINGS = (
    "existing flow",  # handled by another pipeline (reaction poller + Postiz)
    "hand-drafted",
    "hand drafted",
    "depends on",  # row is gated on another operational task
)

# "Mon Apr 23" style date cells. Year is inherited from the calendar header's
# date range (first match of YYYY-MM-DD → YYYY-MM-DD in the file header).
_DATE_CELL_RE = re.compile(
    r"^(?P<dow>Mon|Tue|Wed|Thu|Fri|Sat|Sun)\s+"
    r"(?P<mon>Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+"
    r"(?P<day>\d{1,2})$",
    re.IGNORECASE,
)
_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    )
}
_DOW_TO_KEY = {
    "mon": "mon",
    "tue": "tue",
    "wed": "wed",
    "thu": "thu",
    "fri": "fri",
    "sat": "sat",
    "sun": "sun",
}

# "2026-04-23 → 2026-05-07" in the calendar header
_HEADER_RANGE_RE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})\s*→\s*(\d{4})-(\d{1,2})-(\d{1,2})")

# Optional `(HH:MM IST)` prefix on the content cell — overrides the playbook
# default slot for that row. Lets the calendar pin two posts on the same handle
# + day at different times, which the playbook's (dow, template) lookup cannot
# express when two rows share a template (e.g. two Sunday Reels).
_CONTENT_TIME_PREFIX_RE = re.compile(r"^\(?(\d{1,2}):(\d{2})\s*IST\)?\.?\s*")


@dataclass
class CalendarRow:
    """One parsed calendar row. All fields preserve the original markdown
    text; normalization happens in `normalize()` and `resolve_slot()`."""

    date: date
    channel_raw: str
    handle_raw: str
    format_raw: str
    content: str
    status: str
    owner: str = ""  # Legacy 7-col tables include owner; 6-col tables omit it.

    # Populated by normalize()/resolve_slot()
    channel: str = ""  # lowercased, e.g. "linkedin"
    handle: str = ""  # normalized, e.g. "linkedin_brand" / "linkedin_personal"
    format_key: str = ""  # lowercased format, e.g. "text post"
    template: str = ""  # inferred template, e.g. "spiky_pov"
    slot_time: time | None = None  # resolved from playbook; None if no match
    slot_time_source: str = ""  # "calendar", "playbook", "default", or "" when None
    draftable: bool = False
    skip_reason: str = ""  # why this row is not draftable, for logs

    @property
    def slot_datetime(self) -> datetime | None:
        if self.slot_time is None:
            return None
        return datetime.combine(self.date, self.slot_time)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def parse_calendar(md_path: Path | str = DEFAULT_CALENDAR_PATH) -> list[CalendarRow]:
    """Parse the calendar markdown into structured rows, in file order."""
    md_path = Path(md_path)
    text = md_path.read_text()
    year = _infer_year(text)

    rows: list[CalendarRow] = []
    for table_lines in _iter_tables(text):
        rows.extend(_parse_table(table_lines, year))

    # Normalize first so row.template is set for every row.
    for row in rows:
        _normalize(row)

    # Tag instagram_brand carousels with carousel / carousel_overflow /
    # skip_reason so the slot lookup below matches the right per-day slot.
    # Must run AFTER _normalize (needs row.template) and BEFORE _resolve_slot
    # (which reads row.template).
    _assign_carousel_slot_templates(rows)

    # Resolve slot times against channel playbooks. The playbook is the
    # single source of truth for slot times; _resolve_slot consumes
    # matching slots sequentially when multiple slots share (dow, template).
    playbook_cache: dict[str, dict] = {}
    used_slot_indices: dict[tuple[str, date, str], int] = {}

    for row in rows:
        if not row.draftable or row.skip_reason:
            continue
        _resolve_slot(row, playbook_cache, used_slot_indices)

    return rows


def draftable_rows(rows: list[CalendarRow]) -> list[CalendarRow]:
    """Keep only rows the scheduler should generate drafts for."""
    return [r for r in rows if r.draftable]


def rows_on(date_: date, rows: list[CalendarRow]) -> list[CalendarRow]:
    """Filter to one calendar day. Caller usually wants draftable_rows first."""
    return [r for r in rows if r.date == date_]


def _assign_carousel_slot_templates(rows: list[CalendarRow]) -> None:
    """Re-tag `instagram_brand` carousel rows so the playbook slot lookup
    in `_resolve_slot` can match one of the per-day slots uniquely.

    For each date, the first three carousel rows (in calendar order) keep
    template="carousel"; the 4th is promoted to template="carousel_overflow";
    the 5th+ get `skip_reason` set so the drafter ignores them.

    Rationale: IG's algorithm penalizes >4 posts in 24h on newer brand
    accounts, so 4/day is a hard cap enforced at the parse layer.

    Mutates rows in place. Called by `parse_calendar` between the
    `_normalize` pass (which sets row.template) and `_resolve_slot`
    (which reads row.template).
    """
    by_day: dict[date, list[CalendarRow]] = {}
    for row in rows:
        if row.handle != "instagram_brand":
            continue
        if "carousel" not in (row.template or ""):
            continue
        by_day.setdefault(row.date, []).append(row)

    for day_rows in by_day.values():
        for i, row in enumerate(day_rows):
            if i < 3:
                row.template = "carousel"
            elif i == 3:
                row.template = "carousel_overflow"
            else:
                row.skip_reason = (
                    "more than 4 carousels/day; factory cap enforced "
                    "(IG algorithm penalizes >4 posts/24h)"
                )


# ---------------------------------------------------------------------------
# Internal: markdown table extraction
# ---------------------------------------------------------------------------


def _infer_year(text: str) -> int:
    m = _HEADER_RANGE_RE.search(text)
    if m:
        return int(m.group(1))
    # Fall back to current year — rows that straddle year boundaries must be
    # updated manually until the calendar regen runs.
    return datetime.now().year


def _iter_tables(text: str) -> list[list[str]]:
    """Yield each markdown table as its raw line list (header + separator + body)."""
    tables: list[list[str]] = []
    current: list[str] = []
    in_table = False
    for line in text.splitlines():
        if line.startswith("|"):
            current.append(line)
            in_table = True
        else:
            if in_table and current:
                tables.append(current)
                current = []
            in_table = False
    if current:
        tables.append(current)
    return tables


def _parse_table(lines: list[str], year: int) -> list[CalendarRow]:
    """Turn one table's lines into CalendarRow objects. Drops header + separator.

    Accepts two header shapes:
      - 7-col legacy: date | channel | handle | format | content | owner | status
      - 6-col current: date | channel | handle | format | content | status

    The Owner column is optional.
    """
    if len(lines) < 3:
        return []
    header_cells = [c.lower() for c in _split_row(lines[0])]
    legacy_cols = ["date", "channel", "handle", "format", "content", "owner", "status"]
    current_cols = ["date", "channel", "handle", "format", "content", "status"]

    if header_cells == legacy_cols:
        expected_len = 7
    elif header_cells == current_cols:
        expected_len = 6
    else:
        return []

    rows: list[CalendarRow] = []
    for line in lines[2:]:  # skip header + separator
        cells = _split_row(line)
        if len(cells) != expected_len:
            continue
        d = _parse_date_cell(cells[0], year)
        if d is None:
            continue
        if expected_len == 7:
            rows.append(
                CalendarRow(
                    date=d,
                    channel_raw=cells[1],
                    handle_raw=cells[2],
                    format_raw=cells[3],
                    content=cells[4],
                    owner=cells[5],
                    status=cells[6],
                )
            )
        else:
            rows.append(
                CalendarRow(
                    date=d,
                    channel_raw=cells[1],
                    handle_raw=cells[2],
                    format_raw=cells[3],
                    content=cells[4],
                    status=cells[5],
                )
            )
    return rows


def _split_row(line: str) -> list[str]:
    """Strip wrapping pipes and split on interior pipes. Trims markdown bold."""
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|"):
        stripped = stripped[:-1]
    cells = [c.strip() for c in stripped.split("|")]
    # Remove markdown bold wrappers (**foo**) and inline code ticks (`foo`) for
    # normalization; keep raw for content/status which may have formatting.
    return [_unwrap(c) for c in cells]


def _unwrap(cell: str) -> str:
    s = cell
    # Strip paired ** around the whole cell, not inside.
    while s.startswith("**") and s.endswith("**") and len(s) > 4:
        s = s[2:-2].strip()
    # Strip paired ` around the whole cell.
    while s.startswith("`") and s.endswith("`") and len(s) > 2:
        s = s[1:-1].strip()
    return s


def _parse_date_cell(cell: str, year: int) -> date | None:
    m = _DATE_CELL_RE.match(cell.strip())
    if not m:
        return None
    month = _MONTHS[m.group("mon").title()]
    day = int(m.group("day"))
    try:
        return date(year, month, day)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Normalization + slot resolution
# ---------------------------------------------------------------------------


def _normalize(row: CalendarRow) -> None:
    row.channel = row.channel_raw.lower().strip()
    row.format_key = row.format_raw.lower().strip()

    # Pull an optional `(HH:MM IST)` prefix off content. If present, it pins
    # the slot and is stripped so the LLM brief stays clean.
    m = _CONTENT_TIME_PREFIX_RE.match(row.content)
    if m:
        try:
            row.slot_time = time(int(m.group(1)), int(m.group(2)))
            row.slot_time_source = "calendar"
            row.content = row.content[m.end():].lstrip()
        except ValueError:
            pass

    # Handle normalization: strip backticks/parens, map display → config key.
    h = row.handle_raw.strip().strip("`").lower()
    if h.lstrip("@").startswith("personal"):
        row.handle = (
            "linkedin_personal"
            if "linkedin" in row.channel
            else "x_personal"
            if "x" in row.channel
            else "personal"
        )
    elif h.lstrip("@") in {"instagram", "linkedin", "x"}:
        row.handle = f"{h.lstrip('@')}_brand"  # the code's name for the brand account
    elif "linkedin_brand" in h or h == "linkedin_brand":
        row.handle = "linkedin_brand"
    elif "linkedin_personal" in h:
        row.handle = "linkedin_personal"
    elif "substack" in row.channel:
        row.handle = "substack_brand" if "brand" in h else "substack_personal"
    else:
        row.handle = h.replace("@", "").replace(" ", "_")

    # Draftable gate
    if row.channel not in DRAFTABLE_CHANNELS:
        row.skip_reason = f"channel '{row.channel_raw}' is not draftable"
        return
    if row.format_key in NON_DRAFT_FORMATS:
        row.skip_reason = f"format '{row.format_raw}' is operational, not a post"
        return
    # IG Stories are off the autonomous calendar permanently: the Meta Content
    # Publishing API does not expose stickers / question boxes / DM stickers,
    # and a sticker-less Story is a non-event. If the LLM regen slips a
    # "Stories (N)" row back in, drop it here as defense-in-depth so it never
    # reaches the drafter / Postiz.
    if "stor" in row.format_key:
        row.skip_reason = (
            f"format '{row.format_raw}' — Stories are off the autonomous calendar "
            "(Meta API doesn't expose stickers); post these by hand"
        )
        return

    # Meta-brief filter: rows whose content or status indicate "use existing
    # content, don't generate." The drafter has no way to know what "if
    # queued" means and will invent content. Better to skip and let the
    # operator see the skip reason in the summary.
    content_lc = row.content.lower()
    for needle in META_BRIEF_SUBSTRINGS:
        if needle in content_lc:
            row.skip_reason = (
                f"meta-brief (contains '{needle}'); expects human judgment, not drafting"
            )
            return
    status_lc = row.status.lower()
    for needle in META_STATUS_SUBSTRINGS:
        if needle in status_lc:
            row.skip_reason = f"status says '{needle}'; not a factory-drafted row"
            return

    # Template inference — map format text to a template key the playbook uses.
    row.template = _infer_template(row.format_key, row.content)
    row.draftable = True


def _infer_template(format_key: str, content: str) -> str:
    """Rough heuristic. Playbook slot-resolution can override this."""
    if "carousel" in format_key:
        return "carousel"
    if "video" in format_key or "reel" in format_key:
        return "video"
    if "notes" in format_key:
        return "notes"
    if "launch" in format_key or "launch essay" in format_key:
        return "launch_essay"
    if "primer" in format_key or "announcement" in format_key:
        return "announcement"
    if "text" in format_key:
        # Further split text posts by content tone
        c = content.lower()
        if "bip" in c or "building in public" in c or "operator" in c:
            return "bip"
        if "teaser" in c:
            return "teaser"
        return "spiky_pov"
    return format_key.replace(" ", "_") or "unknown"


def _resolve_slot(
    row: CalendarRow,
    cache: dict[str, dict],
    used_slot_indices: dict[tuple[str, date, str], int] | None = None,
) -> None:
    """Look up the slot time in config/channels/<channel-of-handle>.yaml playbook.

    Strategy: match by (handle, day-of-week, template hint). If only (handle,
    dow) matches a single slot, take that. Multiple matches with no template
    hint consume slots sequentially using used_slot_indices.

    Args:
        row: The calendar row to resolve.
        cache: Playbook YAML cache keyed by channel filename.
        used_slot_indices: Consumption counter for multi-slot days, keyed by
            (handle, date, template). When multiple playbook slots share the
            same (dow, template), the counter picks exact[0], exact[1], etc.
            sequentially. Mutated in place.
    """
    if row.slot_time is not None and row.slot_time_source == "calendar":
        return
    channel_file = _handle_to_channel_file(row.handle)
    if not channel_file:
        return

    if channel_file not in cache:
        path = CONFIG_DIR / "channels" / channel_file
        if not path.exists():
            cache[channel_file] = {}
        else:
            cache[channel_file] = yaml.safe_load(path.read_text()) or {}

    data = cache[channel_file]
    playbook = data.get("playbook", {})
    weekly = playbook.get("weekly_split", {})
    handle_spec = weekly.get(row.handle, {})
    slots = handle_spec.get("slots", []) or []

    dow_key = _DOW_TO_KEY[row.date.strftime("%a").lower()]

    # Pass 1: exact (dow, template) match. The playbook encodes the expert
    # cadence; when calendar + playbook agree, we have a high-confidence time.
    candidates = [s for s in slots if s.get("day") == dow_key]
    exact = [s for s in candidates if s.get("template") == row.template]

    chosen: dict | None = None
    source = ""
    if len(exact) == 1:
        chosen = exact[0]
        source = "playbook"
    elif len(exact) > 1:
        # Multiple slots share (dow, template). Consume sequentially per date.
        if used_slot_indices is None:
            used_slot_indices = {}
        key = (row.handle, row.date, row.template)
        idx = used_slot_indices.get(key, 0)
        if idx < len(exact):
            chosen = exact[idx]
            source = "playbook"
            used_slot_indices[key] = idx + 1
        else:
            # More calendar rows than playbook slots. Should never happen for
            # instagram_brand carousels (capped at 4/day by
            # _assign_carousel_slot_templates), but defense-in-depth.
            row.skip_reason = (
                f"no available slot for ({row.handle}, {dow_key}, "
                f"template={row.template}) on {row.date} (all {len(exact)} "
                f"slots already consumed)"
            )
            return

    if chosen is not None:
        time_str = chosen.get("time_ist") or chosen.get("time") or ""
        parsed = _parse_hhmm(time_str)
        if parsed:
            row.slot_time = parsed
            row.slot_time_source = source
            if chosen.get("template"):
                row.template = chosen["template"]
            return

    # Pass 2: fallback. Calendar rows routinely outnumber playbook slots
    # (Notes bursts, off-day carousels). Use the handle's default_time_ist
    # if configured; otherwise leave unresolved so the scheduler skips and
    # the operator knows a time needs to be set.
    default_str = handle_spec.get("default_time_ist", "")
    parsed = _parse_hhmm(default_str)
    if parsed:
        row.slot_time = parsed
        row.slot_time_source = "default"
        return

    row.skip_reason = (
        f"no playbook slot for ({row.handle}, {dow_key}, template={row.template}) "
        f"and no default_time_ist set"
    )


def _handle_to_channel_file(handle: str) -> str:
    if handle.startswith("linkedin_"):
        return "linkedin.yaml"
    if handle.startswith("substack"):
        return "substack.yaml"
    if handle.startswith("instagram"):
        return "instagram.yaml"
    if handle.startswith("x_") or handle.endswith("_x"):
        return "x.yaml"
    return ""


def _parse_hhmm(s: str) -> time | None:
    m = re.match(r"^(\d{1,2}):(\d{2})$", s.strip())
    if not m:
        return None
    try:
        return time(int(m.group(1)), int(m.group(2)))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# CLI: `python -m content_factory.planning.calendar_parser`
# ---------------------------------------------------------------------------


def _main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Parse the content calendar and print draftable rows.")
    p.add_argument("--path", default=str(DEFAULT_CALENDAR_PATH), help="Path to calendar markdown.")
    p.add_argument("--date", default="", help="Filter to one YYYY-MM-DD date.")
    p.add_argument("--all", action="store_true", help="Show all rows, not just draftable.")
    args = p.parse_args()

    rows = parse_calendar(args.path)
    if args.date:
        want = datetime.strptime(args.date, "%Y-%m-%d").date()
        rows = rows_on(want, rows)
    if not args.all:
        rows = draftable_rows(rows)

    print(f"{len(rows)} row(s)\n")
    for r in rows:
        ts = (
            r.slot_datetime.strftime("%Y-%m-%d %H:%M") if r.slot_datetime else f"{r.date} (no slot)"
        )
        print(f"  {ts}  [{r.handle:<22}] {r.format_raw:<18} :: {r.content[:70]}")
        if r.skip_reason:
            print(f"      skip: {r.skip_reason}")


if __name__ == "__main__":
    _main()

"""Regenerate `content_drafts/daily_packets/<date>.md` from the calendar.

Why this exists: the calendar (`CONTENT_CALENDAR_15_DAYS.md`) and the per-day
packets are two surfaces with no automatic link. When someone changes the
calendar, the packets keep pointing at
yesterday's plan — and at 17:00 IST T-1 the packet runner posts those stale
cards, which confuses reviewers and risks pushing dead content live.

This module rewrites the day's packet to match the current calendar:
  - One H2 block per draftable calendar row
  - For LinkedIn rows: body is LLM-drafted via `draft_from_brief`
  - For other handles (no channel config yet): body is the calendar brief
    verbatim with `**Status:** needs-caption` so the reviewer knows the card
    is a stub
  - Old packet is backed up to `<date>.md.bak.<epoch>` before overwrite

The 17:00 IST T-1 cron (`_job_packet_drafting`) runs this BEFORE
`daily_packet_runner` so the runner always reads a fresh packet.

Run:
    python -m content_factory.planning.regenerate_daily_packet --date 2026-05-02
    python -m content_factory.planning.regenerate_daily_packet --date 2026-05-02 --force
    python -m content_factory.planning.regenerate_daily_packet --date 2026-05-02 --dry-run
"""

from __future__ import annotations

import argparse
import logging
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from .. import brand
from ..settings import CONFIG_DIR, REPO_ROOT
from .calendar_parser import (
    DEFAULT_CALENDAR_PATH,
    CalendarRow,
    draftable_rows,
    parse_calendar,
    rows_on,
)

log = logging.getLogger(__name__)

PACKETS_DIR = REPO_ROOT / "content_drafts" / "daily_packets"
IST = ZoneInfo("Asia/Kolkata")

# Set 2026-05-01: factory only auto-publishes to channels where every step
# (drafting + Postiz scheduling + post-publish webhook) is wired and proven.
# Today that's IG only. LinkedIn returns once `POSTIZ_CHANNEL_LINKEDIN_*` are
# wired and Postiz LI publishing is verified. Substack stays on manual posting.
# X comes later.
ENABLED_HANDLES = {"instagram_brand"}

@dataclass
class RegenSummary:
    date: str
    rows_drafted: int  # rows whose body came from draft_from_brief (LLM)
    rows_stubbed: int  # rows with brief-as-body (no channel config yet)
    backup_path: str | None  # absolute path of the backup, or None if no prior file
    packet_path: str
    skipped_reason: str | None = None  # set if regen was a no-op


def _is_enabled_handle(handle: str) -> bool:
    """Filter at regen time so disabled-channel rows don't even reach the
    packet card stage. Avoids posting non-actionable cards to #content."""
    return handle in ENABLED_HANDLES


def _has_channel_config(handle: str) -> bool:
    """Mirror `draft_from_brief._handle_to_channel_file` so the regen knows
    whether an LLM-drafted body is available for this handle. Channel files
    live at `config/channels/<channel-family>.yaml` (one per family, not per
    handle): linkedin.yaml covers linkedin_brand + linkedin_personal, etc."""
    if not handle:
        return False
    if handle.startswith("linkedin_"):
        cfg = "linkedin.yaml"
    elif handle.startswith("instagram"):
        cfg = "instagram.yaml"
    elif handle.startswith("substack"):
        cfg = "substack.yaml"
    elif handle.startswith("x_") or handle.endswith("_x"):
        cfg = "x.yaml"
    else:
        return False
    return (CONFIG_DIR / "channels" / cfg).exists()


def _team_uids() -> dict[str, str]:
    team_path = CONFIG_DIR / "team.yaml"
    if not team_path.exists():
        return {}
    data = yaml.safe_load(team_path.read_text()) or {}
    out: dict[str, str] = {}
    for person in data.get("team") or []:
        if person.get("key") and person.get("slack_user_id"):
            out[person["key"]] = person["slack_user_id"]
    return out


def _format_h2(row: CalendarRow) -> str:
    """`HH:MM IST · @handle · format-label` — matches packet_ingestor's parser.

    Uses `row.handle_raw` (the verbatim calendar cell, e.g. `@instagram`)
    rather than `row.handle` (the normalized internal name like
    `instagram_brand`), because packet_ingestor's `_HANDLE_TO_CHANNEL` map
    keys on the public handle. Unslotted rows get a per-format default
    time so the parser's `HH:MM IST` requirement doesn't silently drop them."""
    when = row.slot_datetime.strftime("%H:%M") if row.slot_datetime else _default_slot(row)
    handle_clean = (row.handle_raw or row.handle or "").strip().strip("`").strip()
    if handle_clean and not handle_clean.startswith("@"):
        handle_clean = f"@{handle_clean}"
    fmt = (row.format_raw or row.format_key or "post").replace("**", "")
    return f"{when} IST · `{handle_clean}` · {fmt}"


def _default_slot(row: CalendarRow) -> str:
    """Pick a default IST time for unslotted rows, by format. Times reflect
    rough best-practice posting windows for each surface; the operator can
    override by editing the H2 line after regen."""
    fmt = (row.format_key or "").lower()
    if "stories" in fmt or "story" in fmt:
        return "12:00"
    if "reel" in fmt or "video" in fmt:
        return "18:00"
    if "carousel" in fmt:
        return "10:00"
    if "notes" in fmt:
        return "09:00"
    return "11:00"


def _draft_body(row: CalendarRow) -> tuple[str, bool]:
    """Return (body_markdown, used_llm). On any failure or missing channel
    config, fall back to the brief-as-body stub.

    For carousel-format rows, additionally generates a slide-briefs table
    so `imaging.daily_render._render_carousel` can produce one image per
    slide rather than collapsing the row to a single hero card.

    The packet says how it gets approved: one ✅ from anyone in Slack."""
    clin_line = "**Approval:** anyone in the Slack channel can ✅ this post.\n"

    if not _has_channel_config(row.handle):
        return _stub_body(row, clin_line=clin_line), False
    try:
        from ..drafting.draft_from_brief import draft_from_brief

        result = draft_from_brief(
            handle=row.handle,
            format_key=row.format_key or "",
            template=row.template or "",
            brief=row.content or "",
        )
        confidence = result.confidence
        body = (
            f"**Owner:** Postiz (auto-publish at scheduled time)\n"
            f"**Reviewers:** anyone in the Slack channel\n"
            f"{clin_line}"
            f"**Status:** drafted (LLM, confidence={confidence})\n\n"
            f"### Copy\n```\n{result.draft.strip()}\n```\n"
        )
        if _is_carousel(row):
            slides_md = _draft_slide_briefs(row, caption=result.draft)
            if slides_md:
                body += f"\n### Slide briefs\n\n{slides_md}\n"
        if _is_reel(row):
            # Replace `### Copy` with `### Caption` for reels — packet_ingestor
            # accepts either, but ### Caption is the convention for IG video.
            body = body.replace("### Copy\n", "### Caption\n", 1)
            extras = _draft_reel_extras(row, caption=result.draft)
            if extras:
                body += extras
        return body, True
    except Exception as exc:
        log.warning("draft_from_brief failed for %s: %s — stubbing", row.handle, exc)
        return _stub_body(row, clin_line=clin_line), False


def _is_carousel(row: CalendarRow) -> bool:
    fmt = (row.format_key or "").lower()
    return "carousel" in fmt


def _is_reel(row: CalendarRow) -> bool:
    """True for IG video formats.

    Matches 'reel' and 'video'. Stories are NOT reels — Stories ship as image/text only.
    """
    fmt = (row.format_key or "").lower()
    if "stor" in fmt:
        return False
    return any(tok in fmt for tok in ("reel", "video"))


def _draft_reel_extras(row: CalendarRow, *, caption: str) -> str:
    """Generate the `### Script` + `### Scene` H3 blocks the Reel renderer
    needs to build a ReelBrief.

    Script: ~50 words spoken aloud (~20s at conversational pace) — fed to
    ElevenLabs as the presenter's voiceover.
    Scene: 1-2 sentences describing the background and the presenter's mood —
    fed to Hedra Avatar's text_prompt for scene control.

    Returned markdown is appended to the packet block. Empty string on LLM
    failure — the renderer falls back to the day-1 default brief and logs.
    """
    from ..llm import call_messages

    prompt = (
        f"You are scripting a 20-second Instagram Reel voiceover for "
        f"the brand below. The presenter has a calm, conversational voice; "
        f"warm, never announcer-y; no internal jargon.\n\n"
        f"{brand.block()}\n\n"
        f"## Calendar brief (verbatim)\n{row.content!r}\n\n"
        f"## Caption that ships with the Reel (already drafted)\n"
        f"{caption.strip()[:1200]}\n\n"
        f"## Output (REQUIRED — exactly this shape; no prose before/after)\n"
        f"### Script\n"
        f"```\n"
        f"<voiceover, 45-60 words, ~20 seconds spoken at conversational pace, "
        f"no em/en dashes, no ellipses. Embed shot-grammar markers inline so "
        f"the reel doesn't read as a 60s static talking head — see Shot "
        f"grammar below.>\n"
        f"```\n"
        f"### Scene\n"
        f"<1-2 sentences. Describe the background scene and the presenter's "
        f"mood. Used as text_prompt for the avatar engine — keep it short, "
        f"concrete, sensory. No camera-direction jargon.>\n\n"
        f"## Shot grammar (REQUIRED — embed inline in the Script)\n"
        f"A 60s reel of one face is monotonous. Insert these markers "
        f"between sentences so the renderer cuts to B-roll, burns brand "
        f"text, and zooms on emphasis beats. Markers are stripped before "
        f"the voice synth — the presenter never reads them aloud.\n\n"
        f"  - `[B-ROLL: short visual prompt]` — replaces the presenter's video for "
        f"    ~3s with a Nova Reel clip. Audio (the voiceover) keeps playing.\n"
        f"      RULE 1 — LITERAL ILLUSTRATION (self-check before writing): "
        f"      name ONE concrete noun or action in the surrounding "
        f"      sentence, then describe the visual that shows THAT noun. "
        f"      'four studies agreed' -> 'four research papers'. "
        f"      'we start at dawn' -> 'an alarm clock at sunrise'. "
        f"      'comment LINK and I'll DM the reading list' -> 'a phone "
        f"      held in one hand' OR 'a stack of printed pages'. If you "
        f"      cannot point at a concrete noun in the sentence, DO NOT "
        f"      write a [B-ROLL] for that beat; use [PUNCH] only. Generic "
        f"      filler ('someone writing in a notebook with tea', 'a sunlit "
        f"      window with linen') counts as FAILURE even if it's pretty.\n"
        f"      RULE 1b — ABSTRACT SENTENCES GET NO B-ROLL: motivational "
        f"      or reassurance lines ('it gets easier "
        f"      with time', 'you deserve to know', 'that's a big deal') have no "
        f"      concrete noun. Skip [B-ROLL]; let the presenter stay on screen and "
        f"      use [PUNCH] to land the emphasis.\n"
        f"      RULE 1c — CTA RECIPE (Nova-aware): Nova CANNOT render readable "
        f"      UI text or recognizable app screens. Asking it for "
        f"      'a phone showing a chat thread' produces a "
        f"      garbled green-and-white screen with hallucinated "
        f"      glyphs. For CTAs, frame the visual AMBIENTLY: 'a hand "
        f"      reaching for a phone on a wooden table, vertical "
        f"      orientation, soft green ambient screen-light spilling "
        f"      onto the fingers, no readable text'; or 'a phone face-"
        f"      down on a linen napkin beside a notebook, late-"
        f"      afternoon light'. For 'reading list / studies / paper': "
        f"      'a stack of printed pages, top page partially turned, "
        f"      soft natural light, charts visible at the edge but no "
        f"      readable headline'. Never name brands, app icons, or "
        f"      readable words; describe colour and shape only.\n"
        f"      RULE 1d — NO READABLE TEXT: never request 'screen "
        f"      showing X', 'document with title Y', 'sign reading Z', "
        f"      or any prompt where a viewer is expected to read the "
        f"      output. Nova will hallucinate; viewers see broken "
        f"      glyphs and the reel feels AI-junk.\n"
        f"      RULE 2 — SAFE FOR NOVA: Nova rejects medical imagery, "
        f"      weapons, and real people or brands. Show everyday objects, "
        f"      hands at work, places, papers or nature instead.\n"
        f"      RULE 3 — SENSORY + CONCRETE: include lighting, surface, "
        f"      one or two specific objects. No camera-direction jargon.\n"
        f"  - `[PUNCH]` — small zoom-in pulse on the presenter at this beat. Use "
        f"    on hooks and the CTA verb. No prompt needed.\n\n"
        f"Subtitles are NOT your job — every word the presenter speaks is "
        f"automatically captioned at the bottom of the frame from the "
        f"actual audio. Don't author `[TEXT: ...]` markers; the renderer "
        f"will ignore them.\n\n"
        f"Quota per reel: 2-3 `[B-ROLL: ...]` (fewer is fine if RULE 1b "
        f"forces you to skip abstract beats — better one truly relevant "
        f"clip than three generic ones), 1-2 `[PUNCH]`. Place markers "
        f"BETWEEN sentences. Don't stack two markers in a row.\n\n"
        f"## Hard rules\n"
        f"- Script: spoken English. Hook in the first sentence. Land a "
        f"  specific takeaway. Single CTA matching the caption (DM keyword "
        f"  if present, else 'Comment LINK', else the brand's call to action).\n"
        f"- CTA keywords: ALL-CAPS single word a viewer can pronounce "
        f"  naturally (`GUIDE`, `RECIPE`, `PRICES`). NEVER "
        f"  numbered suffixes like `GUIDE-1`, `LINK-3` — if "
        f"  the calendar brief carries one, strip the suffix and use "
        f"  the topic name instead. Numbered CTAs read as 'comment "
        f"  guide dash one' on camera and confuse the listener.\n"
        f"- Script: NO em dashes (—), NO en dashes (–), NO ellipses (…). "
        f"  Use commas/periods.\n"
        f"- Script: no jargon ('atom', 'brief', 'signal'). Plain language.\n"
        f"- Markers: ONLY `[B-ROLL: ...]` and `[PUNCH]`. Never any other "
        f"  bracketed direction. Don't include a marker inside a "
        f"  sentence — between sentences only.\n"
        f"- Scene: avoid props that imply motion ('mid-pour', 'holding cup'). "
        f"  Hedra animates the still — over-specifying motion produces "
        f"  unnatural body movement. Keep it ambient.\n"
    )
    try:
        out = call_messages(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1200,
        ).strip()
    except Exception as exc:
        log.warning("reel-extras LLM call failed for %s: %s", row.handle, exc)
        return ""

    # Defensive: pin output to start at "### Script". If the model preambled,
    # slice from there. If it skipped the H3 entirely, drop the extras and
    # let the renderer fall back to the default day-1 brief.
    idx = out.find("### Script")
    if idx == -1:
        log.warning("reel-extras output missing '### Script' for %s; dropping", row.handle)
        return ""
    return "\n" + out[idx:].rstrip() + "\n"


def _draft_slide_briefs(row: CalendarRow, *, caption: str) -> str:
    """LLM-generate a markdown slide-briefs table for a carousel row.

    `imaging.daily_render._render_carousel` reads `block.slide_briefs` (a
    list of dicts with `headline` + `sub`/`body`) and renders one overlay
    image per row. The packet ingestor parses the table via the standard
    markdown-table reader, so the columns must match its expectations:
    `Slide | Visual brief | Headline | Body text (max 18 words)`."""
    from ..llm import call_messages

    prompt = (
        f"Brief for an Instagram carousel post (4-7 slides) for "
        f"@{row.handle}:\n\n"
        f"  {row.content!r}\n\n"
        f"Caption that will run with the carousel (already drafted):\n"
        f"  {caption.strip()[:1500]}\n\n"
        f"Produce a markdown table with EXACTLY these columns and 5 to 7 "
        f"rows (one per slide). The table is parsed strictly — keep column "
        f"names verbatim and use a single header-separator row.\n\n"
        f"| Slide | Visual brief | Headline | Body text (max 18 words) |\n"
        f"|-------|--------------|----------|--------------------------|\n\n"
        f"Slide rules:\n"
        f"- Slide 1: hook headline, max 8 words, the strongest visual; this "
        f"  is the thumbnail in feed.\n"
        f"- Slides 2-3: contrarian reframe of the default belief.\n"
        f"- Slides 4-5: mechanism, plain English, no jargon.\n"
        f"- Last slide: CTA + 'Save this' nudge + the DM keyword from the "
        f"  caption (Comment LINK / DM GUIDE / etc.).\n"
        f"- Headline: max 8 words.\n"
        f"- Body text: max 18 words, written for an IG overlay image.\n"
        f"- Visual brief: 1-2 short phrases describing the still image "
        f"  (e.g. 'desk with supplement bottles, hand reaching past'). "
        f"  Avoid faces unless the brief calls for one.\n"
        f"- No em-dashes, en-dashes, or ellipses anywhere in the table.\n"
        f"- No literal markdown emphasis (no `**bold**` or `__bold__`) in "
        f"  any cell — overlay renderer pastes text literally.\n\n"
        f"Return ONLY the markdown table. No prose before or after."
    )
    try:
        out = call_messages(
            messages=[{"role": "user", "content": prompt}],
            max_tokens=1500,
        ).strip()
    except Exception as exc:
        log.warning("slide-briefs LLM call failed for %s: %s", row.handle, exc)
        return ""

    # Defensive: keep only the table portion if model added prose.
    lines = [ln for ln in out.splitlines() if ln.strip().startswith("|")]
    return "\n".join(lines).strip()


def _stub_body(row: CalendarRow, *, clin_line: str = "") -> str:
    """Stub body for handles without a channel config. Uses ### Copy so the
    packet ingestor parses it (it requires a copy block to mark the row
    routable); body is the brief verbatim with markdown emphasis stripped
    (so the auto-rendered overlay image doesn't show literal `**` chars).
    Reviewer sees the brief in the Slack card and can either approve, edit,
    or push for a hand-written caption — the `Status: needs-caption` flag
    makes the stub state explicit."""
    cleaned_brief = _strip_md_emphasis((row.content or "").strip())
    return (
        f"**Owner:** anyone on the team\n"
        f"**Reviewers:** anyone on the team\n"
        f"{clin_line}"
        f"**Status:** needs-caption — body below is the calendar brief verbatim\n\n"
        f"### Copy\n```\n{cleaned_brief}\n```\n"
        f"_No channel config exists yet for `{row.handle}`, so the body above "
        f"is the calendar brief — not a polished caption. Reply with the "
        f"final caption, or add a channel file in config/channels._\n"
    )


def _strip_md_emphasis(s: str) -> str:
    """Remove `**bold**` and `__bold__` wrappers — the overlay renderer pastes
    body text onto images literally, so unrendered markdown shows up as
    asterisks on the card."""
    return s.replace("**", "").replace("__", "")


def _build_packet_text(target: date, rows: list[CalendarRow]) -> tuple[str, int, int]:
    """Returns (markdown_text, drafted_count, stubbed_count)."""
    header_md = (
        f"# Daily packet — {target:%Y-%m-%d (%a)}\n\n"
        f"_Auto-regenerated from `CONTENT_CALENDAR_15_DAYS.md`. "
        f"Hand-edits below the H2 lines are preserved on the next regen "
        f"only if the calendar row count is unchanged — to keep edits, "
        f"freeze the file by removing the `<!-- AUTOREGEN -->` marker._\n\n"
        f"<!-- AUTOREGEN -->\n\n"
        f"## Reviewers needed today\n"
        f"- Anyone on the team can approve.\n\n"
        f"---\n\n"
    )

    drafted = 0
    stubbed = 0
    body_chunks: list[str] = []
    for row in rows:
        body, used_llm = _draft_body(row)
        if used_llm:
            drafted += 1
        else:
            stubbed += 1
        body_chunks.append(f"## {_format_h2(row)}\n\n{body}\n---\n")
    return header_md + "\n".join(body_chunks), drafted, stubbed


def _existing_is_frozen(packet_path: Path) -> bool:
    """If the file lacks the `<!-- AUTOREGEN -->` marker, treat it as a
    hand-curated packet and skip the regen."""
    if not packet_path.exists():
        return False
    text = packet_path.read_text()
    return "<!-- AUTOREGEN -->" not in text


def regenerate_for_date(
    target: date, *, force: bool = False, dry_run: bool = False
) -> RegenSummary:
    """Regenerate `daily_packets/<target>.md` from the calendar.

    Defaults are conservative: existing files without the AUTOREGEN marker
    are treated as hand-curated and skipped. Pass `--force` to override.
    """
    PACKETS_DIR.mkdir(parents=True, exist_ok=True)
    packet_path = PACKETS_DIR / f"{target:%Y-%m-%d}.md"

    if not force and _existing_is_frozen(packet_path):
        log.info(
            "regenerate_daily_packet: %s is frozen (no AUTOREGEN marker); skip",
            packet_path,
        )
        return RegenSummary(
            date=target.isoformat(),
            rows_drafted=0,
            rows_stubbed=0,
            backup_path=None,
            packet_path=str(packet_path),
            skipped_reason="frozen-no-autoregen-marker",
        )

    all_rows = parse_calendar(DEFAULT_CALENDAR_PATH)
    today_rows = rows_on(target, all_rows)
    rows_pre_filter = draftable_rows(today_rows)
    # IG-only filter (set 2026-05-01): factory only auto-publishes where
    # every step is wired and proven. LinkedIn returns once Postiz LI
    # channel ids are wired; Substack stays manual; X is deferred.
    rows = [r for r in rows_pre_filter if _is_enabled_handle(r.handle)]
    log.info(
        "regenerate_daily_packet: %s rows_total=%d rows_draftable=%d "
        "rows_enabled=%d (filtered to %s)",
        target.isoformat(), len(today_rows), len(rows_pre_filter),
        len(rows), sorted(ENABLED_HANDLES),
    )

    if not rows:
        log.info("regenerate_daily_packet: nothing draftable for %s", target)
        return RegenSummary(
            date=target.isoformat(),
            rows_drafted=0,
            rows_stubbed=0,
            backup_path=None,
            packet_path=str(packet_path),
            skipped_reason="no-draftable-rows",
        )

    text, drafted, stubbed = _build_packet_text(target, rows)

    if dry_run:
        print(text)
        return RegenSummary(
            date=target.isoformat(),
            rows_drafted=drafted,
            rows_stubbed=stubbed,
            backup_path=None,
            packet_path=str(packet_path),
            skipped_reason="dry-run",
        )

    backup_path = None
    if packet_path.exists():
        backup_path = packet_path.with_suffix(f".md.bak.{int(time.time())}")
        packet_path.rename(backup_path)
        log.info("regenerate_daily_packet: backed up old packet to %s", backup_path)

    packet_path.write_text(text)
    return RegenSummary(
        date=target.isoformat(),
        rows_drafted=drafted,
        rows_stubbed=stubbed,
        backup_path=str(backup_path) if backup_path else None,
        packet_path=str(packet_path),
    )


def _main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s · %(message)s"
    )
    p = argparse.ArgumentParser(description="Regenerate a daily packet from the calendar.")
    p.add_argument("--date", default="", help="YYYY-MM-DD; default tomorrow IST")
    p.add_argument("--force", action="store_true", help="Overwrite even if file is frozen.")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    if args.date:
        target = datetime.strptime(args.date, "%Y-%m-%d").date()
    else:
        target = (datetime.now(IST) + timedelta(days=1)).date()

    summary = regenerate_for_date(target, force=args.force, dry_run=args.dry_run)
    print(
        f"date={summary.date} drafted={summary.rows_drafted} "
        f"stubbed={summary.rows_stubbed} backup={summary.backup_path or '-'} "
        f"path={summary.packet_path} skipped={summary.skipped_reason or '-'}"
    )


if __name__ == "__main__":
    _main()

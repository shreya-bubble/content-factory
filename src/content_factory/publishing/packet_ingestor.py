"""Markdown packet ingestor.

Reads a daily-packet markdown file (one per day in `content_drafts/daily_packets/`)
and parses each H2 block into a structured `PostSpec`. The ingestor is the bridge
between human-edited markdown (the source of truth) and the publishing router.

Packet block conventions the parser relies on:

  ## HH:MM IST · `@handle` · format-label
  **Owner:** Postiz | Me | Auto
  **Reviewers:** @Sam + @Lee
  **Status:** drafted | needs-review | approved | posted
  **Image:** path-or-brief

  ### Copy
  ```
  body copy here
  ```

  ### First comment
  ```
  optional first-comment copy
  ```

  ### Image brief / Slide briefs / Script
  ...

The parser is deliberately defensive: if a block can't be classified into a
shippable channel, we log + skip but continue. This lets a packet hold both
Postiz-routed and self-posted blocks side by side without one
tripping the other.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterator
from zoneinfo import ZoneInfo

from .base import Channel, MediaAsset, PostSpec

IST = ZoneInfo("Asia/Kolkata")

# Map handle-as-written-in-H2 to a Channel literal. Substack maps to a channel
# we surface but don't auto-post to, so the caller decides what to do.
_HANDLE_TO_CHANNEL: dict[str, Channel | str] = {
    "linkedin_brand": "linkedin_brand",
    "@linkedin_brand": "linkedin_brand",
    "@linkedin": "linkedin_brand",
    "@instagram": "instagram_brand",
    "@personal-LI": "linkedin_personal",
    "@personal-X": "x_personal",
    "Substack": "substack_personal",
    "substack": "substack_personal",
    # Substack Notes are not mapped on purpose: they are posted by hand.
}


@dataclass
class ParsedBlock:
    """One H2 block as raw fields. Promoted to PostSpec by `to_post_spec`."""
    h2_line: str  # original H2 text, for debugging
    time_ist: str | None  # "11:30"
    raw_handle: str  # "@linkedin_brand" / "Substack" / etc.
    format_label: str  # "text + image", "carousel", "reel", "notes burst"
    owner: str | None
    reviewers_raw: str | None
    status: str | None
    image_field: str | None
    copy: str | None
    first_comment: str | None
    image_brief: str | None
    slide_briefs: list[dict[str, str]]  # parsed slide-brief table
    script: str | None
    notes: str | None
    # Set 2026-05-02: scene description for Reel rendering. Populated from a
    # `### Scene` H3 in the packet block; fed to Hedra Avatar as text_prompt
    # so the background ambience matches the script. Optional — if absent,
    # the reel renderer falls back to the default scene.
    scene: str | None = None

    def channel(self) -> str | None:
        # Strip backticks from raw_handle when matching the table
        cleaned = self.raw_handle.strip("` ")
        return _HANDLE_TO_CHANNEL.get(cleaned)


# ---- regexes ----------------------------------------------------------------

_H2_RE = re.compile(r"^##\s+(.*?)\s*$", re.MULTILINE)
_TIME_RE = re.compile(r"\b(\d{1,2}:\d{2})\s*IST\b")
_OWNER_RE = re.compile(r"\*\*Owner:\*\*\s*(.+?)\s*$", re.MULTILINE)
_REVIEWERS_RE = re.compile(r"\*\*Reviewers:\*\*\s*(.+?)\s*$", re.MULTILINE)
_STATUS_RE = re.compile(r"\*\*Status:\*\*\s*(.+?)\s*$", re.MULTILINE)
_IMAGE_FIELD_RE = re.compile(r"\*\*Image:\*\*\s*(.+?)\s*$", re.MULTILINE)
# Code blocks: ```...```
_CODE_BLOCK_RE = re.compile(r"```(?:[a-zA-Z]*\n)?(.*?)```", re.DOTALL)
# H3 sections we look under for code blocks
_H3_RE = re.compile(r"^###\s+(.+?)\s*$", re.MULTILINE)


@dataclass
class PacketHeader:
    """Day-level metadata: the 'Reviewers needed today' lookup + workflow notes.

    Per-block `**Reviewers:**` lines are written human-style ("@Sam (voice
    + final read)") without inline Slack IDs. The IDs live in the day-level
    'Reviewers needed today' section. We parse that once into a name->id map,
    then resolve each block's reviewers against it.
    """
    reviewer_id_by_name: dict[str, str]


def parse_packet(packet_path: Path) -> tuple[PacketHeader, list[ParsedBlock]]:
    """Read a packet markdown file. Return the day header + one ParsedBlock
    per scheduled-post H2 section.
    """
    text = packet_path.read_text(encoding="utf-8")
    header = _parse_header(text)

    # Slice between H2 boundaries. The first slice (before any H2) is the
    # day-level header; ignore it. Subsequent slices each correspond to one H2.
    slices: list[tuple[str, str]] = []  # (h2_line, body)
    cur_h2: str | None = None
    cur_chunks: list[str] = []
    for line in text.splitlines(keepends=True):
        m = _H2_RE.match(line)
        if m:
            if cur_h2 is not None:
                slices.append((cur_h2, "".join(cur_chunks)))
            cur_h2 = m.group(1)
            cur_chunks = []
        else:
            if cur_h2 is not None:
                cur_chunks.append(line)
    if cur_h2 is not None:
        slices.append((cur_h2, "".join(cur_chunks)))

    blocks: list[ParsedBlock] = []
    for h2_line, body in slices:
        block = _parse_block(h2_line, body)
        if block is not None:
            blocks.append(block)
    return header, blocks


def _parse_header(text: str) -> PacketHeader:
    """Parse the day-level 'Reviewers needed today' section into a name->id map.

    Expected lines look like:
        - @Sam (`<Slack member ID>`) — final read on …

    Anything that doesn't have a backticked Slack ID is skipped.
    """
    pattern = re.compile(
        r"^Reviewers needed today\s*\n(?P<body>(?:- .*\n?)+)",
        re.MULTILINE,
    )
    # 'Reviewers needed today' itself is an H2 in the packet template; the
    # H2-stripping above swallowed it, so look for the bullets in raw text.
    m = re.search(r"## Reviewers needed today\s*\n(?P<body>(?:- .*\n?)+)", text)
    if not m:
        return PacketHeader(reviewer_id_by_name={})

    bullets = m.group("body").splitlines()
    id_by_name: dict[str, str] = {}
    for ln in bullets:
        # E.g. `- @Sam (\`<Slack member ID>\`) — note`. Capture name + id.
        bm = re.match(r"-\s*@?([A-Za-z][\w\s.\-']+?)\s*\(`(U[A-Z0-9]+)`\)", ln)
        if bm:
            id_by_name[bm.group(1).strip()] = bm.group(2)
    return PacketHeader(reviewer_id_by_name=id_by_name)


def _parse_block(h2_line: str, body: str) -> ParsedBlock | None:
    """Parse a single H2 + its body into a ParsedBlock, or return None if the
    block is not a post (e.g. day-level "Reviewers needed today" section).
    """
    # Quick filter: only H2s that look like a scheduled post have "IST" + a
    # handle separator. Day-summary H2s like "Reviewers needed today" are
    # filtered out here.
    has_time = bool(_TIME_RE.search(h2_line))
    has_handle = "·" in h2_line or "@" in h2_line or "Substack" in h2_line
    if not (has_time and has_handle):
        return None

    time_match = _TIME_RE.search(h2_line)
    time_ist = time_match.group(1) if time_match else None

    # Handle is the second " · " field of the H2; format-label is the third.
    parts = [p.strip() for p in h2_line.split("·")]
    raw_handle = parts[1] if len(parts) > 1 else ""
    format_label = parts[2] if len(parts) > 2 else ""

    owner = (m.group(1) if (m := _OWNER_RE.search(body)) else None)
    reviewers_raw = (m.group(1) if (m := _REVIEWERS_RE.search(body)) else None)
    status = (m.group(1) if (m := _STATUS_RE.search(body)) else None)
    image_field = (m.group(1) if (m := _IMAGE_FIELD_RE.search(body)) else None)

    copy = _extract_code_block_under(body, "Copy")
    if copy is None:
        # Some blocks use `### Caption` (IG/Reels) instead of `### Copy`
        copy = _extract_code_block_under(body, "Caption")
    first_comment = _extract_code_block_under(body, "First comment")
    image_brief = _extract_text_under(body, "Image brief")
    script = _extract_code_block_under(body, "Script") or _extract_code_block_under(
        body, "On-camera script"
    )
    notes = _extract_text_under(body, "Notes")
    scene = _extract_text_under(body, "Scene")
    slide_briefs = _extract_slide_table(body)
    return ParsedBlock(
        h2_line=h2_line,
        time_ist=time_ist,
        raw_handle=raw_handle,
        format_label=format_label,
        owner=owner,
        reviewers_raw=reviewers_raw,
        status=status,
        image_field=image_field,
        copy=copy,
        first_comment=first_comment,
        image_brief=image_brief,
        slide_briefs=slide_briefs,
        script=script,
        notes=notes,
        scene=scene,
    )


def _extract_code_block_under(body: str, h3_label: str) -> str | None:
    """Return the text inside the first fenced code block under `### h3_label`.

    Returns None if the H3 section isn't present or contains no code block.
    """
    section = _section_for(body, h3_label)
    if not section:
        return None
    m = _CODE_BLOCK_RE.search(section)
    return m.group(1).strip() if m else None


def _extract_text_under(body: str, h3_label: str) -> str | None:
    """Return the prose under an H3, with code blocks stripped. Used for
    free-text sections like 'Image brief', 'Notes', 'Scene'.

    `_section_for` includes the matched `### h3_label` line at the top of
    the slice; we strip the first line so callers get just the prose.
    """
    section = _section_for(body, h3_label)
    if not section:
        return None
    lines = section.splitlines()
    if lines and lines[0].lstrip().startswith("###"):
        lines = lines[1:]
    # The block separator `---` between H2s is part of the slice when this is
    # the last H3 in a block; strip trailing separator/blank lines so callers
    # get just the prose.
    while lines and (not lines[-1].strip() or lines[-1].strip() == "---"):
        lines.pop()
    cleaned = _CODE_BLOCK_RE.sub("", "\n".join(lines)).strip()
    return cleaned or None


def _section_for(body: str, h3_label: str) -> str | None:
    """Slice `body` from the first `### h3_label` (case-insensitive) up to the
    next H3 or end-of-block. Returns None if the H3 isn't found.
    """
    pattern = re.compile(
        rf"^###\s+{re.escape(h3_label)}\s*$.*?(?=^###\s+|\Z)",
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    m = pattern.search(body)
    return m.group(0) if m else None


def _extract_slide_table(body: str) -> list[dict[str, str]]:
    """Parse the slide-briefs markdown table under '### Slide briefs', if any.

    Expected header: | # | Headline | Sub / body | (sometimes more cols).
    Returns one dict per slide row with keys derived from the header.
    """
    section = _section_for(body, "Slide briefs")
    if not section:
        return []
    lines = [ln.rstrip() for ln in section.splitlines() if ln.strip().startswith("|")]
    if len(lines) < 3:
        return []
    headers = [c.strip().lower() for c in lines[0].strip("|").split("|")]
    rows: list[dict[str, str]] = []
    for ln in lines[2:]:  # skip header + separator row
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) != len(headers):
            continue
        rows.append(dict(zip(headers, cells)))
    return rows


# ---- ParsedBlock → PostSpec -------------------------------------------------


def to_post_spec(
    block: ParsedBlock,
    packet_date: str,
    packet_path: Path,
    media_paths: list[str] | None = None,
    header: PacketHeader | None = None,
) -> PostSpec | None:
    """Promote a parsed block to a PostSpec. Returns None if the block is not
    routable (e.g. a Substack block we don't auto-publish, or a block missing
    required fields).
    """
    channel = block.channel()
    if not channel or channel == "substack_personal":
        # Substack essays + Notes are posted by hand. Surface as info but
        # don't try to schedule via Postiz.
        return None
    if not block.copy or not block.time_ist:
        return None

    h, m = block.time_ist.split(":")
    y, mo, d = packet_date.split("-")
    scheduled_at = datetime(
        year=int(y), month=int(mo), day=int(d), hour=int(h), minute=int(m), tzinfo=IST
    )

    # MP4 paths route through Postiz as kind="video" — Cloudinary's video
    # upload endpoint takes them, Meta's IG content-publish classifier reads
    # them as Reels when there's exactly one. Mixing image+video in a single
    # post isn't supported by IG; we trust the renderer to emit only one kind.
    media = [
        MediaAsset(
            path=p,
            kind="video" if p.lower().endswith((".mp4", ".mov", ".webm")) else "image",
        )
        for p in (media_paths or [])
    ]

    reviewer_ids = _resolve_reviewer_ids(block.reviewers_raw, header)

    return PostSpec(
        channel=channel,  # type: ignore[arg-type]
        body=block.copy,
        scheduled_at=scheduled_at,
        title=None,
        media=media,
        first_comment=block.first_comment,
        thread_segments=None,
        reviewers_required=reviewer_ids,
        source_packet_path=str(packet_path),
    )


def _resolve_reviewer_ids(
    reviewers_raw: str | None,
    header: PacketHeader | None,
) -> list[str]:
    """Resolve a per-block reviewer line to Slack user IDs.

    Strategy:
    1. First, scan the raw line for inline `Uxxxx` Slack IDs (caller already
       embedded them).
    2. Otherwise, walk @Name mentions in the line and look each up against the
       day-level `Reviewers needed today` map parsed by `_parse_header`.
    """
    if not reviewers_raw:
        return []

    inline = re.findall(r"`(U[A-Z0-9]+)`", reviewers_raw)
    if inline:
        return inline

    if not header or not header.reviewer_id_by_name:
        return []

    # Walk @Name mentions; one or two words, e.g. `@Sam` or `@Sam Roy`.
    mentions = re.findall(r"@([A-Za-z][\w.\-']*(?:\s+[A-Za-z][\w.\-']*)?)", reviewers_raw)
    resolved: list[str] = []
    for name in mentions:
        # Try exact match, then prefix match (e.g. "Sam" matches "Sam Roy")
        slack_id = header.reviewer_id_by_name.get(name.strip())
        if not slack_id:
            for known_name, known_id in header.reviewer_id_by_name.items():
                if known_name.lower().startswith(name.strip().lower()):
                    slack_id = known_id
                    break
        if slack_id and slack_id not in resolved:
            resolved.append(slack_id)
    return resolved


# ---- iteration helpers ------------------------------------------------------


def iter_posts_for_date(date_str: str, packets_dir: Path | None = None) -> Iterator[
    tuple[ParsedBlock, PostSpec | None]
]:
    """Yield (ParsedBlock, PostSpec or None) for every block in the packet
    file matching `date_str`. PostSpec is None for blocks the ingestor parses
    but does not schedule (Substack, missing copy, etc.).
    """
    if packets_dir is None:
        # Default: <repo>/content_drafts/daily_packets
        repo_root = Path(__file__).resolve().parents[3]
        packets_dir = repo_root / "content_drafts" / "daily_packets"

    packet_path = packets_dir / f"{date_str}.md"
    if not packet_path.exists():
        raise FileNotFoundError(f"No packet for {date_str} at {packet_path}")

    header, blocks = parse_packet(packet_path)
    for block in blocks:
        yield block, to_post_spec(block, date_str, packet_path, header=header)


# ---- CLI --------------------------------------------------------------------


def _print_block(block: ParsedBlock, spec: PostSpec | None) -> None:
    print(f"\n{'=' * 72}")
    print(f"H2: {block.h2_line}")
    print(f"  channel    = {block.channel()}")
    print(f"  time IST   = {block.time_ist}")
    print(f"  owner      = {block.owner}")
    print(f"  reviewers  = {block.reviewers_raw}")
    print(f"  status     = {block.status}")
    print(f"  copy?      = {'yes' if block.copy else 'no'} ({len(block.copy or '')} chars)")
    print(f"  first cmt? = {'yes' if block.first_comment else 'no'}")
    print(f"  slides     = {len(block.slide_briefs)}")
    print(f"  routable   = {'yes' if spec else 'no (Substack / missing fields)'}")
    if spec:
        print(f"  → would schedule via Postiz at {spec.scheduled_at.isoformat()}")
        print(f"  → reviewers (Slack IDs): {spec.reviewers_required}")


def main() -> None:
    import argparse

    p = argparse.ArgumentParser(description="Parse a daily packet markdown file.")
    p.add_argument("--date", required=True, help="Packet date, e.g. 2026-04-26")
    p.add_argument("--packets-dir", help="Override default content_drafts/daily_packets")
    p.add_argument(
        "--print-copy",
        action="store_true",
        help="Print full copy + first-comment text for each block (verbose)",
    )
    args = p.parse_args()

    packets_dir = Path(args.packets_dir) if args.packets_dir else None
    n_total = 0
    n_routable = 0
    for block, spec in iter_posts_for_date(args.date, packets_dir):
        n_total += 1
        if spec:
            n_routable += 1
        _print_block(block, spec)
        if args.print_copy and block.copy:
            print(f"\n--- copy ({block.h2_line[:50]}) ---")
            print(block.copy)
            if block.first_comment:
                print(f"\n--- first comment ---")
                print(block.first_comment)

    print(f"\n{'=' * 72}")
    print(f"Parsed {n_total} block(s); {n_routable} routable through Postiz.")


if __name__ == "__main__":
    main()

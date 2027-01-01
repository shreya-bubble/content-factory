"""Multimodal analysis of a reference reel.

Sends the MP4 + transcript to Gemini 2.5 Flash and returns a structured
`ReelAnalysis`. Also exposes `compose_atom_from_analysis(...)` which folds
the analysis + Slack metadata into a `ContentAtom` ready for upsert.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ...llm.gemini_client import analyze_video_file
from ...reels_engine.lane_a.transcribe import Transcript
from ..atom import ContentAtom


_PROMPT = """You are analysing a short Instagram/TikTok reel that our
team admires and wants the content drafter to learn from. Describe both
what is said and how it is delivered.

Respond as JSON with these keys (all required, use null only if truly absent):

  "topics":           array of 1-5 short topic tags (e.g. ["baking", "pricing"])
  "hook_style":       one short phrase (e.g. "bold-claim", "rhetorical-question",
                      "shock-stat")
  "structure":        one short phrase (e.g. "problem-agitate-solve",
                      "myth-busting", "personal-anecdote")
  "pacing_notes":     one sentence on how fast / how many beats / pause patterns
  "sentiment_to_brand": "friendly" | "neutral" | "competitive"
  "visual_signature": {
      "hook_frames":          what the first 2 seconds shows on screen
      "cut_rhythm":           rough cut count and style (hard, jump, match)
      "on_screen_text_style": colour, position, font character (sans/serif),
                              caps style
      "lighting_notes":       e.g. warm bedroom single key, harsh daylight
      "pacing":               e.g. fast-talking, no pauses; or slow with breaths
  }

Anchor your answer to what is actually visible/audible in the clip, not your
prior. Don't invent topics that aren't discussed.
"""


@dataclass(frozen=True)
class ReelAnalysis:
    topics: list[str]
    hook_style: str
    structure: str
    pacing_notes: str
    sentiment_to_brand: str | None
    visual_signature: dict[str, str]
    raw: dict[str, Any]


def analyze(mp4_path: Path, transcript: Transcript) -> ReelAnalysis:
    """Run Gemini multimodal analysis. Returns structured `ReelAnalysis`."""
    prompt = _PROMPT + "\n\nFull transcript (for reference):\n" + (transcript.text or "(no speech detected)")
    raw = analyze_video_file(mp4_path, prompt=prompt)
    return ReelAnalysis(
        topics=raw.get("topics", []) or [],
        hook_style=raw.get("hook_style", "") or "",
        structure=raw.get("structure", "") or "",
        pacing_notes=raw.get("pacing_notes", "") or "",
        sentiment_to_brand=raw.get("sentiment_to_brand"),
        visual_signature=raw.get("visual_signature", {}) or {},
        raw=raw,
    )


def compose_atom_from_analysis(
    *,
    slack_message_ts: str,
    slack_channel_id: str,
    submitter_user_id: str,
    submitter_display_name: str,
    submitter_note: str,
    s3_uri: str,
    transcript: Transcript,
    analysis: ReelAnalysis,
    origin_url: str | None = None,
    origin_platform: str | None = None,
) -> ContentAtom:
    """Pure function: inputs -> ContentAtom. No I/O. Tested in tests/."""

    body_parts = [transcript.text or "(no speech detected)"]
    body_parts.append(f"\n\nHook style: {analysis.hook_style}")
    body_parts.append(f"Structure: {analysis.structure}")
    body_parts.append(f"Pacing: {analysis.pacing_notes}")
    body = "\n".join(body_parts).strip()

    published_at = datetime.fromtimestamp(float(slack_message_ts), tz=timezone.utc)
    # When the source was a public IG/YT URL, use that as the atom's url
    # field — make_id then deduplicates re-shares of the same reel by
    # different teammates. File uploads keep the slack:// pseudo-URL so
    # each individual upload gets a distinct atom id.
    url = origin_url or f"slack://{slack_channel_id}/{slack_message_ts}"

    atom_id = ContentAtom.make_id(
        source="slack_reference_reel",
        url=url,
        published_at=published_at,
        body=body,
    )

    transcript_head = (transcript.text or "").strip().split("\n")[0][:60]
    title = transcript_head if transcript_head else f"reel from {submitter_display_name}"

    return ContentAtom(
        id=atom_id,
        source="slack_reference_reel",
        source_tier="external_peer",
        title=title,
        body=body,
        url=url,
        author=submitter_display_name,
        published_at=published_at,
        topics=analysis.topics,
        sentiment_to_brand=analysis.sentiment_to_brand,
        visual_signature=analysis.visual_signature or None,
        raw={
            "slack_msg_ts": slack_message_ts,
            "slack_channel_id": slack_channel_id,
            "submitter_user_id": submitter_user_id,
            "submitter_note": submitter_note,
            "s3_uri": s3_uri,
            "gemini_raw": analysis.raw,
            "origin_url": origin_url,
            "origin_platform": origin_platform or "slack_upload",
        },
    )

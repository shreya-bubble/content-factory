"""Test the pure atom-composer for reference reels."""

from __future__ import annotations

import json
from pathlib import Path

from content_factory.ingestion.media.video_analyze import (
    ReelAnalysis,
    compose_atom_from_analysis,
)
from content_factory.reels_engine.lane_a.transcribe import (
    Transcript,
    TranscribedWord,
)


FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _load_analysis() -> ReelAnalysis:
    raw = json.loads((FIXTURE_DIR / "gemini_analysis_sample.json").read_text())
    return ReelAnalysis(
        topics=raw["topics"],
        hook_style=raw["hook_style"],
        structure=raw["structure"],
        pacing_notes=raw["pacing_notes"],
        sentiment_to_brand=raw["sentiment_to_brand"],
        visual_signature=raw["visual_signature"],
        raw=raw,
    )


def test_compose_produces_well_shaped_atom():
    transcript = Transcript(
        text="Did you know 1 in 10 people bake sourdough and don't know it?",
        words=[
            TranscribedWord(text="Did", start_s=0.0, end_s=0.2),
            TranscribedWord(text="you", start_s=0.2, end_s=0.4),
        ],
    )
    analysis = _load_analysis()

    atom = compose_atom_from_analysis(
        slack_message_ts="1714905600.000100",
        slack_channel_id="C0REFERENCES",
        submitter_user_id="U_SAM",
        submitter_display_name="Sam Roy",
        submitter_note="loved this sourdough hook",
        s3_uri="s3://my-reels/references/abc123.mp4",
        transcript=transcript,
        analysis=analysis,
    )

    assert atom.source == "slack_reference_reel"
    assert atom.source_tier == "external_peer"
    assert atom.url == "slack://C0REFERENCES/1714905600.000100"
    assert atom.author == "Sam Roy"
    assert "sourdough" in atom.body
    assert "Hook style: shock-stat" in atom.body
    assert "Structure: problem-agitate-solve" in atom.body
    assert atom.topics == ["sourdough", "baking"]
    assert atom.visual_signature is not None
    assert atom.visual_signature["cut_rhythm"] == "3 hard cuts in 12s"
    assert atom.raw["s3_uri"] == "s3://my-reels/references/abc123.mp4"
    assert atom.raw["submitter_note"] == "loved this sourdough hook"

    second_atom = compose_atom_from_analysis(
        slack_message_ts="1714905600.000100",
        slack_channel_id="C0REFERENCES",
        submitter_user_id="U_SAM",
        submitter_display_name="Sam Roy",
        submitter_note="loved this sourdough hook",
        s3_uri="s3://my-reels/references/abc123.mp4",
        transcript=transcript,
        analysis=analysis,
    )
    assert atom.id == second_atom.id


def test_compose_handles_silent_clip():
    transcript = Transcript(text="", words=[])
    analysis = _load_analysis()

    atom = compose_atom_from_analysis(
        slack_message_ts="1714905600.000200",
        slack_channel_id="C0REFERENCES",
        submitter_user_id="U_SAM",
        submitter_display_name="Sam Roy",
        submitter_note="",
        s3_uri="s3://x/y.mp4",
        transcript=transcript,
        analysis=analysis,
    )

    assert "(no speech detected)" in atom.body
    assert atom.title == "reel from Sam Roy"

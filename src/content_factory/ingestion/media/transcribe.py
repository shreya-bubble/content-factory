"""Transcribe a local MP4 by extracting audio and delegating to the
existing AWS Transcribe pipeline used by Lane A.

Why this module exists: Lane A's `transcribe()` takes a WAV path because
its upstream produces audio directly. Reference reels arrive as MP4s with
embedded audio, so we extract first.

Why not Whisper: AWS credits already in place, boto3 already wired in
broll/lane_a, no new key to provision. Same reasoning as bedrock.py vs.
direct Anthropic API.
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from ...reels_engine.lane_a.transcribe import Transcript, transcribe as _aws_transcribe


def transcribe_mp4(mp4_path: Path, *, language_code: str | None = None) -> Transcript:
    """Extract audio from an MP4 with ffmpeg, then run AWS Transcribe.

    `language_code=None` falls back to `"en-US"` — the safest default for
    the IG/TikTok creators we follow. Pass an explicit code (e.g. `"en-IN"`,
    `"hi-IN"`) when you know the creator's language up front.
    """
    if not mp4_path.exists():
        raise FileNotFoundError(mp4_path)

    with tempfile.TemporaryDirectory() as tmp:
        wav_path = Path(tmp) / f"{mp4_path.stem}.wav"
        # 16kHz mono WAV — AWS Transcribe's preferred format, smallest
        # upload, and matches what Lane A already produces.
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(mp4_path),
                "-vn", "-acodec", "pcm_s16le",
                "-ar", "16000", "-ac", "1",
                str(wav_path),
            ],
            check=True, capture_output=True,
        )
        # Default fallback if caller didn't specify: en-US is the safest
        # bet for IG/TikTok creators we follow.
        return _aws_transcribe(wav_path, language_code=language_code or "en-US")

"""Inline shot-grammar cues for Reel scripts.

Drafters embed two marker types inline in the script the same way you'd
write a stage direction:

    Today is day one of ten thousand. [PUNCH]
    Welcome back. [B-ROLL: a wooden desk by a window, open notebook, soft morning light]
    Each day, I'll share one thing that helped a real woman feel better.

`[B-ROLL: prompt]` — at this beat, replace the talking-head video with a
~3s Nova Reel clip generated from `prompt`. Audio (the presenter VO) keeps playing.

`[PUNCH]` — at this beat, apply a short zoom-in pulse on the presenter. Used to
emphasise hook lines and stat callouts so the cut isn't a 60s static head.

The parser strips markers from the spoken text fed to ElevenLabs (so EL
never reads them aloud) and returns ordered `Cue` objects with character
offsets into the clean script. Time placement is computed later, once the
synthesised audio's true duration is known — see `place_cues_on_audio`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

CueKind = Literal["broll", "punch", "text"]

# Match `[B-ROLL: prompt]`, `[PUNCH]`, or `[TEXT: caption]`. Case-insensitive
# on the keyword. `.+?` is non-greedy so adjacent markers don't collapse.
_MARKER_RE = re.compile(
    r"\[(?:"
    r"(?P<broll>B-ROLL)\s*:\s*(?P<broll_prompt>.+?)"
    r"|(?P<text>TEXT)\s*:\s*(?P<text_caption>.+?)"
    r"|(?P<punch>PUNCH)"
    r")\]",
    re.IGNORECASE | re.DOTALL,
)


@dataclass(frozen=True)
class Cue:
    """One shot-grammar marker, resolved to its position in the clean script.

    `kind` is "broll", "punch", or "text".
    `prompt` carries the Nova Reel text prompt for B-roll cues, the
        on-screen caption for text cues, and is empty for punches.
    `clean_offset` is the character index in the EL-fed script where
        the marker was placed (0-based).
    `time_s` is filled by `place_cues_on_audio` once the audio duration
        is known; it's None until then.
    """
    kind: CueKind
    prompt: str
    clean_offset: int
    time_s: float | None = None


def parse_script(raw_script: str) -> tuple[str, list[Cue]]:
    """Split `raw_script` into (clean_script_for_EL, ordered_cues).

    Markers are removed from the clean script; double spaces left behind
    by stripping inline markers are collapsed. `clean_offset` records
    where each marker SAT in the clean script, so we can later convert
    that to a timestamp via the audio's chars-per-second rate.
    """
    cues: list[Cue] = []
    out_chunks: list[str] = []
    cursor = 0
    clean_len = 0  # running length of clean text emitted so far

    for m in _MARKER_RE.finditer(raw_script):
        # Emit everything before the marker as clean text.
        before = raw_script[cursor:m.start()]
        out_chunks.append(before)
        clean_len += len(before)

        if m.group("broll"):
            prompt = m.group("broll_prompt").strip()
            cues.append(Cue(kind="broll", prompt=prompt, clean_offset=clean_len))
        elif m.group("text"):
            caption = m.group("text_caption").strip()
            cues.append(Cue(kind="text", prompt=caption, clean_offset=clean_len))
        elif m.group("punch"):
            cues.append(Cue(kind="punch", prompt="", clean_offset=clean_len))

        cursor = m.end()

    out_chunks.append(raw_script[cursor:])
    clean = "".join(out_chunks)

    # A marker often sits between sentences with whitespace on either side
    # ("foo. [PUNCH] Bar") — collapse the resulting "  " back to a single
    # space so EL doesn't render an awkward pause.
    clean = re.sub(r"[ \t]{2,}", " ", clean)
    # Strip whitespace immediately before sentence-ending punctuation that
    # the marker may have introduced ("foo .").
    clean = re.sub(r"\s+([.,!?;:])", r"\1", clean)
    clean = clean.strip()

    return clean, cues


def place_cues_on_audio(
    cues: list[Cue],
    clean_script: str,
    audio_duration_s: float,
) -> list[Cue]:
    """Assign `time_s` to each cue using char-position-proportional timing.

    This is approximate — speakers don't pronounce every character at the
    same rate — but for cuts ±0.3-0.7s feels indistinguishable from intent.
    A more accurate path would use ElevenLabs' character-level alignment
    response, but it's not exposed on the streaming TTS endpoint we use,
    and the simpler model has been good enough for the formats we ship.
    """
    if not cues or not clean_script:
        return cues
    chars_per_s = len(clean_script) / max(audio_duration_s, 0.1)
    placed: list[Cue] = []
    for c in cues:
        t = c.clean_offset / chars_per_s
        # Clamp into [0, audio_duration]; B-roll cues need ~3s of headroom
        # and text cues need ~2.5s so the overlay doesn't tail past audio.
        if c.kind == "broll":
            t = min(t, max(0.0, audio_duration_s - 3.0))
        elif c.kind == "text":
            t = min(t, max(0.0, audio_duration_s - 2.5))
        else:
            t = min(t, audio_duration_s)
        placed.append(Cue(kind=c.kind, prompt=c.prompt, clean_offset=c.clean_offset, time_s=t))
    return placed

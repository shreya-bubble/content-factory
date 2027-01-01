"""Adapter: existing Cue-pipeline state → v2 contracts.

Stage-1 shim. Lane A currently operates on a ReelBrief + Cue[] + flat
script text. Stage 2 replaces that with a Beat Writer LLM. Until then,
this module synthesises the contract objects so the v2 Critic can grade
per-beat without the Beat Writer actually existing.

The adapter is a set of pure functions — no I/O, no network — so every
mapping rule is unit-testable.
"""

from __future__ import annotations

import re
from pathlib import Path

from .brief import ReelBrief
from .contracts import (
    Beat,
    Shot,
    TimedAudio,
    TranscribedWordRef,
)
from .script_cues import Cue
from .transcribe import Transcript


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")


def _split_sentences(text: str) -> list[str]:
    """Split on sentence-terminal punctuation followed by a capital letter.

    Conservative: only counts a boundary when the next char is uppercase,
    so "Dr. Lee" doesn't become two beats. Empty pieces are dropped.
    """
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    return sentences or [text.strip()]


def _role_for_beat(beat_text: str, cues: list[Cue], beat_char_start: int) -> str:
    """Pick a role based on whether a cue's clean_offset falls inside the beat."""
    beat_end = beat_char_start + len(beat_text)
    hit_broll = any(
        c.kind == "broll" and c.clean_offset is not None
        and beat_char_start <= c.clean_offset < beat_end
        for c in cues
    )
    if hit_broll:
        return "broll"
    return "presenter"


def _emphasis_for_beat(idx: int, total: int) -> str:
    """First beat is always 'high' per spec §3; last is 'mid'; others 'mid'.

    Kept deliberately simple — the Beat Writer in Stage 2 will produce
    its own emphasis labels per beat intent. This shim gives the Critic
    something non-uniform to grade against without being wrong.
    """
    if idx == 0:
        return "high"
    return "mid"


def brief_to_beats(brief: ReelBrief) -> list[Beat]:
    """Synthesise a `Beat[]` from `brief.script_text` + `brief.cues`.

    Rules (Stage-1 shim):
      - One beat per sentence-like chunk of the script.
      - role = "broll" if any B-roll cue's clean_offset lands inside the
        beat's character span; else "presenter".
      - emphasis = "high" for the first beat, "mid" for the rest.
      - shot_intent is a short label derived from position
        (first = "hook", last = "cta", middle = "beat N").
      - target_seconds apportioned proportional to character count so the
        sum of target_seconds equals brief.total_seconds (a heuristic —
        the real timing is derived from the transcribed audio later).
    """
    sentences = _split_sentences(brief.script_text)
    total_chars = sum(len(s) for s in sentences) or 1
    total_seconds = brief.total_seconds or sum(len(s) for s in sentences) / 20.0

    beats: list[Beat] = []
    char_cursor = 0
    for i, text in enumerate(sentences):
        role = _role_for_beat(text, brief.cues, char_cursor)
        emphasis = _emphasis_for_beat(i, len(sentences))
        if i == 0:
            intent = "hook"
        elif i == len(sentences) - 1:
            intent = "cta"
        else:
            intent = f"beat {i + 1}"
        target = (len(text) / total_chars) * total_seconds
        beats.append(Beat(
            id=f"b{i + 1:02d}",
            text=text,
            role=role,
            emphasis=emphasis,
            shot_intent=intent,
            target_seconds=round(target, 2),
        ))
        char_cursor += len(text) + 1  # +1 for the delimiter we split on

    return beats


def transcript_to_timed_audio(
    *,
    wav_path: Path,
    total_duration_s: float,
    transcript: Transcript | None,
    beats: list[Beat],
) -> TimedAudio:
    """Bundle the rendered WAV + transcript + beat windows into TimedAudio.

    Beat windows are interpolated by looking up the transcript word whose
    cumulative character count (across the script) lands at each beat's
    boundary. When the transcript is None (ASR failed), falls back to a
    proportional split of `total_duration_s` over the beats.
    """
    words: list[TranscribedWordRef] = []
    if transcript is not None:
        words = [
            TranscribedWordRef(text=w.text, start_s=w.start_s, end_s=w.end_s)
            for w in transcript.words
        ]

    if not beats:
        return TimedAudio(
            wav_path=wav_path, total_duration_s=total_duration_s,
            beat_windows={}, word_timestamps=words,
        )

    if len(beats) == 1:
        return TimedAudio(
            wav_path=wav_path, total_duration_s=total_duration_s,
            beat_windows={beats[0].id: (0.0, total_duration_s)},
            word_timestamps=words,
        )

    # Character-budget apportionment: walk the transcript's word list and
    # assign words to beats by cumulative text length of beats.
    beat_windows: dict[str, tuple[float, float]] = {}
    if words:
        total_beat_chars = sum(len(b.text) for b in beats) or 1
        cumulative_char = 0
        cursor = 0.0
        for i, beat in enumerate(beats):
            cumulative_char += len(beat.text)
            frac = cumulative_char / total_beat_chars
            if i == len(beats) - 1:
                end_s = total_duration_s
            else:
                end_s = _nearest_word_boundary_s(words, total_duration_s * frac)
            beat_windows[beat.id] = (cursor, end_s)
            cursor = end_s
    else:
        # Proportional fallback on target_seconds.
        total_target = sum(b.target_seconds for b in beats) or 1.0
        cursor = 0.0
        for i, beat in enumerate(beats):
            span = (beat.target_seconds / total_target) * total_duration_s
            end_s = total_duration_s if i == len(beats) - 1 else cursor + span
            beat_windows[beat.id] = (cursor, end_s)
            cursor = end_s

    return TimedAudio(
        wav_path=wav_path, total_duration_s=total_duration_s,
        beat_windows=beat_windows, word_timestamps=words,
    )


def _nearest_word_boundary_s(words: list[TranscribedWordRef], target_s: float) -> float:
    """Snap target_s to the nearest word-end boundary so we don't cut mid-word."""
    if not words:
        return target_s
    best = min(words, key=lambda w: abs(w.end_s - target_s))
    return best.end_s


def cues_to_shots(
    *,
    beats: list[Beat],
    timed_audio: TimedAudio,
    cues: list[Cue],
) -> list[Shot]:
    """Produce `Shot[]` from beats + resolved cues.

    Each beat yields one "presenter" shot covering its full beat_window. For
    every B-roll cue whose time_s falls inside a beat, we split the
    containing presenter shot into presenter → broll → presenter segments, preserving
    ordering by start_s. Stage-1 simplification: we don't try to guess
    broll duration from the compose logic; we use a fixed 3.0s span
    (matching compose.BROLL_SPAN_S) capped at the remaining beat time.
    """
    BROLL_SPAN_S = 3.0

    shots: list[Shot] = []
    broll_cues = sorted(
        [c for c in cues if c.kind == "broll" and c.time_s is not None],
        key=lambda c: c.time_s or 0.0,
    )

    for beat in beats:
        start_s, end_s = timed_audio.beat_windows[beat.id]
        hits = [c for c in broll_cues if start_s <= (c.time_s or -1) < end_s]

        if not hits:
            shots.append(Shot(
                beat_id=beat.id, kind="presenter",
                start_s=start_s, end_s=end_s, params={},
            ))
            continue

        cursor = start_s
        for cue in hits:
            if (cue.time_s or cursor) > cursor:
                shots.append(Shot(
                    beat_id=beat.id, kind="presenter",
                    start_s=cursor, end_s=cue.time_s or cursor, params={},
                ))
            broll_start = cue.time_s or cursor
            broll_end = min(broll_start + BROLL_SPAN_S, end_s)
            shots.append(Shot(
                beat_id=beat.id, kind="broll",
                start_s=broll_start, end_s=broll_end,
                params={"nova_prompt": cue.prompt or ""},
            ))
            cursor = broll_end
        if cursor < end_s:
            shots.append(Shot(
                beat_id=beat.id, kind="presenter",
                start_s=cursor, end_s=end_s, params={},
            ))

    return shots

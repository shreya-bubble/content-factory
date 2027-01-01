"""Convert the spoken script + a word-timed transcript into burn-in subtitle cues.

The display text comes from the SCRIPT (what the presenter was supposed to say);
timing comes from the TRANSCRIPT (when each word was actually spoken).
This split is load-bearing — if we used transcript text directly we'd
burn-in whatever AWS Transcribe heard, which can drift on special terms, in which case the on-screen caption echoes
the broken-sounding ASR rather than the correct word. Anchoring display
text to the script means a viewer reading the subtitles always sees
the right vocabulary even if the audio briefly slurs.

How it works:

  1. Walk the script and the transcript word stream side-by-side, greedy-
     align bare tokens. Matches give us a precise timestamp; misses
     (script word that ASR didn't catch, or a near-variant) get NULL
     and are filled later by interpolating between neighbouring anchors.
  2. Chunk on script punctuation + word-count + duration caps. Punctuation
     in the original script is reliable; transcript punctuation isn't.
  3. Each cue's text is the joined script tokens for that chunk; timing
     is `[start_of_first_word, start_of_next_chunk]`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .transcribe import Transcript, TranscribedWord

_MAX_WORDS_PER_CHUNK = 6
_MAX_DURATION_S = 2.4
_GAP_BREAK_S = 0.35
_MIN_WORDS_FOR_SOFT_BREAK = 3
_TAIL_PAD_S = 0.4

# Pixel-aware wrap budget. Word-count heuristics (was: 4-words-per-line,
# then 3) keep clipping when a chunk holds long special terms — e.g.
# "OVULATION CYCLE REGULARITY" measures 1130px in DM Sans uppercase at
# fontsize=76, against a 1080px frame. We measure each candidate line
# with PIL and break to the next line when it exceeds the budget.
# Single words wider than the budget render as-is (rare; visually
# clipping is preferable to dropping the word).
#
# Must agree with compose.py:
#   TARGET_W (1080) - 2 * SUBTITLE_SAFE_MARGIN_PX (40)  → 1000px
# and `_FONT_SIZE_PX` here must equal compose.SUBTITLE_FONTSIZE.
_FONT_PATH = Path(__file__).resolve().parents[4] / "assets" / "fonts" / "DMSans.ttf"
_FONT_SIZE_PX = 76
_FRAME_W_PX = 1080
_SAFE_MARGIN_PX = 40
_MAX_LINE_WIDTH_PX = _FRAME_W_PX - 2 * _SAFE_MARGIN_PX

_STRONG_PUNCT = {".", "?", "!"}
_SOFT_PUNCT = {",", ";", ":", "—", "–"}

# How far ahead in the transcript stream we'll look for a script word
# before declaring it un-matched (and falling back to interpolation).
_ALIGN_LOOKAHEAD = 6


@dataclass(frozen=True)
class SubtitleCue:
    """One line-or-two of caption text with display timing.

    `text` is the joined display string with `\n` between wrapped lines;
    `start_s` is when it appears, `end_s` is when it disappears.
    """
    text: str
    start_s: float
    end_s: float


def _bare(s: str) -> str:
    """Lowercase + strip punctuation around a single word."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _strip_trailing_punct(s: str) -> str:
    return re.sub(r"[\s.,!?;:—–]+$", "", s)


@lru_cache(maxsize=1)
def _font():
    """Load DM Sans once. PIL is already a project dep (Pillow)."""
    from PIL import ImageFont
    return ImageFont.truetype(str(_FONT_PATH), _FONT_SIZE_PX)


def _measure_px(text: str) -> int:
    """Pixel width of `text` in burn-in caps (matches compose's `.upper()`)."""
    bbox = _font().getbbox(text.upper())
    return bbox[2] - bbox[0]


def _wrap(words: list[str]) -> str:
    """Pack words greedily into lines that fit the frame width.

    Each word is added to the current line if the resulting line width
    stays within `_MAX_LINE_WIDTH_PX`; otherwise the word starts a new
    line. A single word wider than the budget claims its own line and
    will visually clip — drop the script-side word size if you see this
    in QA. The previous word-count heuristic was wrong because the same
    word count can produce wildly different pixel widths depending on
    which special terms appear.
    """
    if not words:
        return ""
    lines: list[list[str]] = [[words[0]]]
    for w in words[1:]:
        candidate = " ".join(lines[-1] + [w])
        if _measure_px(candidate) <= _MAX_LINE_WIDTH_PX:
            lines[-1].append(w)
        else:
            lines.append([w])
    return "\n".join(" ".join(line) for line in lines)


def _ends_with(token: str, chars: set[str]) -> bool:
    return bool(token) and token[-1] in chars


@dataclass
class _Anchored:
    """One script token with optional timing pulled from the transcript."""
    display: str       # original token (with punctuation), e.g. "metformin,"
    start_s: float | None
    end_s: float | None


def _align(
    script_tokens: list[str], transcript_words: list[TranscribedWord]
) -> list[_Anchored]:
    """Greedy-align script tokens to transcript words. Unmatched tokens
    get None timing (filled in by `_fill_gaps`)."""
    out: list[_Anchored] = []
    ti = 0
    for tok in script_tokens:
        bare_tok = _bare(tok)
        if not bare_tok:
            out.append(_Anchored(display=tok, start_s=None, end_s=None))
            continue

        # Look for a match in [ti, ti + lookahead). First exact bare-form
        # match wins; if nothing matches, leave timing unresolved.
        match_idx: int | None = None
        for j in range(ti, min(ti + _ALIGN_LOOKAHEAD, len(transcript_words))):
            if _bare(transcript_words[j].text) == bare_tok:
                match_idx = j
                break

        if match_idx is not None:
            w = transcript_words[match_idx]
            out.append(_Anchored(display=tok, start_s=w.start_s, end_s=w.end_s))
            ti = match_idx + 1
        else:
            out.append(_Anchored(display=tok, start_s=None, end_s=None))
    return out


def _fill_gaps(anchored: list[_Anchored], audio_duration_s: float) -> None:
    """Linearly interpolate `start_s` / `end_s` for any None entries.

    Assumes neighbouring anchors are roughly correct. Edge cases:
      - A run of unmatched tokens at the very start uses the first match
        as their end-anchor and 0 as the start.
      - At the end, uses `audio_duration_s` as the right-anchor.
    """
    if not anchored:
        return

    n = len(anchored)
    # Resolve any token where both ends are None by linear sweep.
    # First pass: find next anchored timing for each None entry.
    next_anchor: list[tuple[int, float] | None] = [None] * n
    last_seen: tuple[int, float] | None = None
    for i in range(n - 1, -1, -1):
        if anchored[i].start_s is not None:
            last_seen = (i, anchored[i].start_s)
        next_anchor[i] = last_seen

    prev_anchor: list[tuple[int, float] | None] = [None] * n
    last_seen = None
    for i in range(n):
        if anchored[i].start_s is not None:
            last_seen = (i, anchored[i].end_s if anchored[i].end_s is not None else anchored[i].start_s)
        prev_anchor[i] = last_seen

    for i, a in enumerate(anchored):
        if a.start_s is not None:
            continue
        prev = prev_anchor[i]
        nxt = next_anchor[i]
        # Pick a left edge: previous anchor end, or 0 if none yet.
        left_idx, left_t = (prev if prev is not None else (-1, 0.0))
        # Pick a right edge: next anchor start, or audio end if none after.
        right_idx, right_t = (nxt if nxt is not None else (n, audio_duration_s))
        # Linear interp: position the unmatched token by its index ratio
        # between left and right anchors.
        span = max(1, right_idx - left_idx)
        ratio = (i - left_idx) / span
        t = left_t + ratio * (right_t - left_t)
        # End of an unmatched token gets the next-token start (or +0.2s).
        if i + 1 < n and anchored[i + 1].start_s is not None:
            end_t = anchored[i + 1].start_s
        else:
            end_t = min(audio_duration_s, t + 0.25)
        anchored[i].start_s = t
        anchored[i].end_s = end_t


def chunk_to_cues(
    transcript: Transcript,
    audio_duration_s: float,
    script_text: str | None = None,
) -> list[SubtitleCue]:
    """Build subtitle cues from the script text, anchored on transcript timing.

    `script_text` is what the presenter was supposed to say. When provided (the
    standard flow), the displayed caption text comes from the script, so
    pronunciation drift never propagates into the on-screen caption. If
    None (legacy / no-script flow), we fall back to using the transcript
    text directly — which is what we did before 2026-05-04.
    """
    if not transcript.words:
        return []
    if script_text:
        return _cues_from_script(script_text, transcript, audio_duration_s)
    return _cues_from_transcript(transcript, audio_duration_s)


def _cues_from_script(
    script_text: str, transcript: Transcript, audio_duration_s: float
) -> list[SubtitleCue]:
    """Drive cues off the script's tokens + punctuation."""
    raw_tokens = re.findall(r"\S+", script_text)
    anchored = _align(raw_tokens, transcript.words)
    _fill_gaps(anchored, audio_duration_s)

    cues: list[SubtitleCue] = []
    buf: list[_Anchored] = []

    def flush(end_at: float | None = None) -> None:
        if not buf:
            return
        words_disp = [_strip_trailing_punct(t.display) or t.display for t in buf]
        start_s = buf[0].start_s if buf[0].start_s is not None else 0.0
        if end_at is None:
            tail = buf[-1].end_s if buf[-1].end_s is not None else (start_s + 0.5)
            end_at = tail
        cues.append(SubtitleCue(
            text=_wrap(words_disp), start_s=max(0.0, start_s), end_s=end_at,
        ))
        buf.clear()

    for i, a in enumerate(anchored):
        buf.append(a)
        next_anchor = anchored[i + 1] if i + 1 < len(anchored) else None
        chunk_start = buf[0].start_s if buf[0].start_s is not None else 0.0
        chunk_end = a.end_s if a.end_s is not None else chunk_start
        chunk_dur = chunk_end - chunk_start

        close = False
        if _ends_with(a.display, _STRONG_PUNCT):
            close = True
        elif _ends_with(a.display, _SOFT_PUNCT) and len(buf) >= _MIN_WORDS_FOR_SOFT_BREAK:
            close = True
        elif len(buf) >= _MAX_WORDS_PER_CHUNK:
            close = True
        elif chunk_dur >= _MAX_DURATION_S:
            close = True
        elif (
            next_anchor is not None
            and a.end_s is not None
            and next_anchor.start_s is not None
            and (next_anchor.start_s - a.end_s) > _GAP_BREAK_S
        ):
            close = True

        if close:
            end_s = next_anchor.start_s if (next_anchor and next_anchor.start_s is not None) else (a.end_s or chunk_start)
            flush(end_at=end_s)

    if buf:
        tail = buf[-1].end_s if buf[-1].end_s is not None else audio_duration_s
        flush(end_at=min(tail + _TAIL_PAD_S, audio_duration_s))

    return [c for c in cues if c.end_s - c.start_s > 0.05]


def _cues_from_transcript(
    transcript: Transcript, audio_duration_s: float
) -> list[SubtitleCue]:
    """Legacy fallback when no script is provided. Same shape as before
    2026-05-04: chunks driven off the transcript word stream."""
    annotated = _project_punctuation(transcript)
    cues: list[SubtitleCue] = []
    buf: list[TranscribedWord] = []
    buf_text: list[str] = []

    def flush(end_at: float | None = None) -> None:
        if not buf:
            return
        words_disp = [_strip_trailing_punct(t) or t for t in buf_text]
        cues.append(SubtitleCue(
            text=_wrap(words_disp),
            start_s=buf[0].start_s,
            end_s=end_at if end_at is not None else buf[-1].end_s,
        ))
        buf.clear()
        buf_text.clear()

    for i, (word, display) in enumerate(annotated):
        buf.append(word)
        buf_text.append(display)
        next_word = annotated[i + 1][0] if i + 1 < len(annotated) else None

        close = False
        chunk_dur = word.end_s - buf[0].start_s

        if _ends_with(display, _STRONG_PUNCT):
            close = True
        elif _ends_with(display, _SOFT_PUNCT) and len(buf) >= _MIN_WORDS_FOR_SOFT_BREAK:
            close = True
        elif len(buf) >= _MAX_WORDS_PER_CHUNK:
            close = True
        elif chunk_dur >= _MAX_DURATION_S:
            close = True
        elif next_word is not None and (next_word.start_s - word.end_s) > _GAP_BREAK_S:
            close = True

        if close:
            end_s = next_word.start_s if next_word is not None else word.end_s
            flush(end_at=end_s)

    if buf:
        flush(end_at=min(buf[-1].end_s + _TAIL_PAD_S, audio_duration_s))
    return [c for c in cues if c.end_s - c.start_s > 0.05]


def _project_punctuation(t: Transcript) -> list[tuple[TranscribedWord, str]]:
    """Greedy-match each word against `transcript.text` to recover the
    trailing punctuation Transcribe puts in separate items.
    """
    raw_tokens = re.findall(r"\S+", t.text)
    annotated: list[tuple[TranscribedWord, str]] = []
    word_iter = iter(t.words)
    for tok in raw_tokens:
        bare = re.sub(r"[^\w'-]", "", tok).lower()
        try:
            w = next(word_iter)
        except StopIteration:
            break
        if bare and w.text.lower() != bare:
            annotated.append((w, tok))
            continue
        annotated.append((w, tok))
    for w in word_iter:
        annotated.append((w, w.text))
    return annotated

"""Shot Planner -- deterministic Beat[] + TimedAudio -> Shot[].

No network calls. For each Beat we:
  1. Resolve the shot window to `TimedAudio.beat_windows[beat.id]`.
  2. Assemble a `Shot.params` payload that the matching Compositor
     submodule will consume.

The planner also authors the Nova B-roll prompt and the Banana stills
prompt -- pushing that authorship out of the Beat Writer keeps the
textual brief clean (the beat.text is exactly what the presenter says) and
concentrates visual prompt-craft in one place.

Cut cadence is currently mirrored per-beat (one shot per beat); Stage 2
follow-up will split long beats into multiple shots using the
`reference_grammar.Grammar` passed in, but not in this first cut -- the
Compositor already handles arbitrary shot sequences.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from ... import brand
from .contracts import Beat, Shot, TimedAudio
from .reference_grammar import DEFAULT_GRAMMAR, Grammar

log = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "so", "to", "of", "in", "on", "at",
    "for", "with", "from", "by", "as", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "do", "does", "did", "this", "that", "these",
    "those", "it", "its", "we", "our", "you", "your", "they", "their", "them",
    "i", "me", "my", "he", "she", "his", "her", "what", "who", "when", "where",
    "why", "how", "if", "then", "than", "just", "some", "any", "all", "not",
    "no", "yes", "will", "would", "could", "should", "can", "may", "might",
    "one", "two", "three", "get", "got", "make", "made", "like", "about",
    "here", "there", "most", "more", "much", "many",
}


@dataclass(frozen=True)
class ShotPlannerInputs:
    """Optional context for the planner.

    `hedra_mp4` is threaded through for `role="presenter"` beats; Stage 2
    still renders Hedra upstream of the Compositor (one lip-synced MP4
    over the whole joined beat WAV), then slices per shot.
    """
    hedra_mp4: Path | None = None
    grammar: Grammar = DEFAULT_GRAMMAR


def plan(
    beats: list[Beat],
    timed_audio: TimedAudio,
    *,
    inputs: ShotPlannerInputs | None = None,
) -> list[Shot]:
    """Map each Beat to exactly one Shot, in order."""
    inputs = inputs or ShotPlannerInputs()
    shots: list[Shot] = []
    for beat in beats:
        window = timed_audio.beat_windows.get(beat.id)
        if window is None:
            raise ValueError(
                f"shot_planner: TimedAudio missing window for beat {beat.id!r}"
            )
        start_s, end_s = window
        if end_s <= start_s:
            raise ValueError(
                f"shot_planner: beat {beat.id!r} has non-positive window "
                f"[{start_s}, {end_s}]"
            )

        # Mixed beats are layered (typography over stills, etc); compose
        # doesn't render them natively yet, so we downgrade to typography
        # so the Shot that hits the Compositor is one it can dispatch.
        kind = beat.role
        if kind == "mixed":
            log.warning(
                "[shot_planner] beat %s role=mixed not yet supported; "
                "emitting as typography",
                beat.id,
            )
            kind = "typography"

        params = _params_for(beat, kind, inputs)
        shots.append(Shot(
            beat_id=beat.id, kind=kind,
            start_s=round(start_s, 3), end_s=round(end_s, 3),
            params=params,
        ))

        if kind == "presenter" and (end_s - start_s) > 8.0:
            log.warning(
                "[shot_planner] presenter beat %s is %.1fs (>8s ceiling); "
                "Beat Writer should re-cut but planner emits anyway",
                beat.id, end_s - start_s,
            )
    return shots


def _params_for(beat: Beat, kind: str, inputs: ShotPlannerInputs) -> dict:
    if kind == "presenter":
        return _presenter_params(beat, inputs)
    if kind == "typography":
        return _typography_params(beat)
    if kind == "broll":
        return _broll_params(beat)
    if kind == "stills":
        return _stills_params(beat)
    raise ValueError(f"shot_planner: unsupported beat.role={kind!r}")


def _presenter_params(beat: Beat, inputs: ShotPlannerInputs) -> dict:
    params: dict = {"zoom": 1.12 if beat.emphasis == "high" else 1.0}
    if inputs.hedra_mp4 is not None:
        params["hedra_mp4"] = str(inputs.hedra_mp4)
    return params


def _typography_params(beat: Beat) -> dict:
    """Emit up to 3 uppercase 'key phrase' lines from the beat text.

    Heuristic keyword pick:
      - split the beat into clauses at punctuation,
      - score each token by rarity within the beat (TF-IDF on a single
        document devolves to TF inverse to docfreq == 1, so just take
        non-stopword nouns/verbs),
      - take the first 3 remaining phrases in order so the on-screen
        lines arrive in the same cadence as the voice.
    """
    clauses = [c.strip() for c in re.split(r"[.,;!?]", beat.text) if c.strip()]
    picks: list[str] = []
    for clause in clauses:
        tokens = [t for t in re.findall(r"[A-Za-z']+", clause) if t.lower() not in _STOPWORDS]
        if tokens:
            picks.append(" ".join(tokens[:3]).upper())
        if len(picks) == 3:
            break
    if not picks:
        picks = [beat.text.strip().upper()[:40] or brand.name().upper()]
    lines = []
    for idx, text in enumerate(picks):
        line: dict = {"text": text, "size": 120 if idx == 0 else 100}
        if idx == len(picks) - 1 and beat.emphasis == "high":
            line["accent"] = True
        lines.append(line)
    return {"lines": lines, "accent_rule": beat.emphasis != "low"}


def _broll_params(beat: Beat) -> dict:
    """Derive a Nova prompt from the beat text + shot_intent.

    Short + declarative reads best on Nova v1; we strip fluff and
    prepend a setting cue from the beat's shot_intent when present.
    """
    topic = _strip_stopwords(beat.text)
    setting = beat.shot_intent or "calm editorial scene"
    prompt = (
        f"{setting}. Visual metaphor for: {topic}. "
        "Soft morning light, warm palette, slow camera move, "
        "no text, no logos, documentary style."
    )
    return {"nova_prompt": prompt[:512]}


def _stills_params(beat: Beat) -> dict:
    """Banana prompt for a 9:16 still + ken-burns direction.

    Direction alternates on emphasis so consecutive stills don't feel
    identical: high -> in (zoom), mid -> up, low -> out (pull back).
    """
    direction = {"high": "in", "mid": "up", "low": "out"}.get(beat.emphasis, "in")
    topic = _strip_stopwords(beat.text)
    prompt = (
        f"9:16 vertical still. {topic}. Editorial photography, "
        "warm natural light, soft focus, no text overlays, no watermarks, "
        "documentary realism."
    )
    return {
        "banana_prompt": prompt[:512],
        "direction": direction,
        "zoom_from": 1.0,
        "zoom_to": 1.12,
    }


def _strip_stopwords(text: str) -> str:
    tokens = re.findall(r"[A-Za-z0-9'\-]+", text)
    kept = [t for t in tokens if t.lower() not in _STOPWORDS]
    if not kept:
        kept = tokens
    return " ".join(kept[:12])

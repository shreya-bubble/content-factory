"""Beat Writer -- brief -> Beat[].

One Claude Opus call (via Bedrock) per reel. Output is a JSON array of
beats matching the `Beat` dataclass contract. Returns parsed `Beat[]`
or raises `BeatWriterError` after 3 failed attempts (usually a schema
miss).

The prompt locks:
  * total target <= 35s
  * at least 60% of beats have role != "presenter"
  * first beat has emphasis="high" + target_seconds <= 3
  * presenter beats have target_seconds <= 8
  * role vocabulary is exactly: presenter, typography, broll, stills, mixed

`write(brief, reference_text=None, reference_role_sequence=None)` returns
a validated `list[Beat]`. Reference inputs are optional -- the caller
threads them in from the nearest reference reel when available.

Retry loop: on a schema/constraint violation we re-prompt Claude once
with the violation appended as a correction, up to 2 retries. Hard fail
on the 3rd attempt -- orchestrator can then fall back or DM triage.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from ... import brand
from ...llm import call_messages
from ...settings import settings
from .brief import ReelBrief
from .contracts import Beat

log = logging.getLogger(__name__)

_MAX_RETRIES = 2
_MAX_TOTAL_SECONDS = 35.0
_MAX_PRESENTER_BEAT_SECONDS = 8.0
_MAX_BEAT_SECONDS = 6.0            # single-sentence ceiling (EL sentence-pause
                                   # silences trip audio_rms_ok when a beat
                                   # spans multiple sentences)
_MIN_NON_PRESENTER_FRACTION = 0.6
_MAX_FIRST_BEAT_SECONDS = 3.0

_VALID_ROLES = {"presenter", "typography", "broll", "stills", "mixed"}
_VALID_EMPHASIS = {"low", "mid", "high"}


class BeatWriterError(RuntimeError):
    """Raised after the retry budget is exhausted."""


_SYSTEM = (
    "You are the Beat Writer for a brand's short videos. You convert a "
    "brief into a short, structured beat sequence that drives a 25-30s "
    "vertical reel. You speak plainly, use evidence, and avoid "
    "jargon. You never use em-dashes, en-dashes, or ellipses."
)

_RESPONSE_CONTRACT = """Respond with a single JSON array and nothing else.

Each element is an object with these keys:
  id            -- "b01", "b02", ... (sequential, zero-padded)
  text          -- what the presenter says (no stage directions, no markers)
  role          -- one of: presenter (presenter on camera), typography, broll, stills, mixed
  emphasis      -- one of: low, mid, high
  shot_intent   -- 2-4 word phrase (e.g. "fast hook", "stat reveal")
  target_seconds -- number (float). Approximate; real timing from voice synth.

Hard constraints (reject your own draft and retry if any fail):
  1. Total sum of target_seconds <= 35.
  2. At least 60% of beats have role != "presenter".
  3. First beat must have emphasis="high" AND target_seconds <= 3.
  4. Any beat with role="presenter" must have target_seconds <= 8.
  5. Every beat must have target_seconds <= 6 -- a single sentence.
     Natural sentence-boundary silences inside a longer beat read as
     dead air to the Critic. Split multi-sentence thoughts into
     separate beats.
  6. 4 to 6 beats total.
  7. text is plain prose, no brackets, no markers like [B-ROLL].
"""


def write(
    brief: ReelBrief,
    *,
    reference_text: str | None = None,
    reference_role_sequence: list[str] | None = None,
    allowed_roles: list[str] | None = None,
    model: str | None = None,
) -> list[Beat]:
    """Produce a validated Beat[] for the brief.

    `reference_text` -- transcript of the nearest reference reel, if any.
    `reference_role_sequence` -- its role_hint (from reference_grammar).
    `allowed_roles` -- restrict beats to this subset (defaults to all five).
        Useful for no-Hedra smokes: pass ["typography", "stills", "broll"]
        to guarantee zero the presenter cost.
    """
    if allowed_roles is not None:
        bad = set(allowed_roles) - _VALID_ROLES
        if bad:
            raise ValueError(f"allowed_roles contains invalid roles: {sorted(bad)}")
        if not allowed_roles:
            raise ValueError("allowed_roles cannot be empty")
    prompt = _build_prompt(
        brief, reference_text, reference_role_sequence, allowed_roles,
    )
    violations: list[str] = []
    last_text = ""

    for attempt in range(_MAX_RETRIES + 1):
        retry_note = ""
        if violations:
            retry_note = (
                "\n\n## Previous attempt failed\n"
                + "Your last draft violated these constraints; re-draft:\n"
                + "\n".join(f"- {v}" for v in violations)
                + "\n\nLast draft was:\n```\n"
                + last_text
                + "\n```"
            )
        text = call_messages(
            system=f"{_SYSTEM}\n\n{brand.block()}",
            messages=[{"role": "user", "content": prompt + retry_note}],
            max_tokens=1500,
            model=model or settings.bedrock_model,
        )
        last_text = text
        log.info("[beat_writer] attempt %d response=%d chars", attempt + 1, len(text))

        try:
            beats = _parse(text)
            _validate(beats, allowed_roles=allowed_roles)
            return beats
        except BeatWriterError as exc:
            violations = [str(exc)]
            log.warning(
                "[beat_writer] attempt %d failed: %s (retry left: %d)",
                attempt + 1, exc, _MAX_RETRIES - attempt,
            )
            continue

    raise BeatWriterError(
        f"beat writer exhausted retries; last violations: {violations}"
    )


# --- parsing + validation --------------------------------------------------


_JSON_BLOCK = re.compile(r"\[\s*\{.*?\}\s*\]", re.DOTALL)


def _parse(text: str) -> list[Beat]:
    """Extract a JSON array of beats from Claude's text. Tolerates
    code-fences and surrounding prose."""
    # Strip ```json ... ``` fences if present.
    fence = re.search(r"```(?:json)?\s*(.+?)\s*```", text, re.DOTALL)
    payload = fence.group(1) if fence else text

    match = _JSON_BLOCK.search(payload)
    if not match:
        raise BeatWriterError("no JSON array found in response")

    try:
        raw = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise BeatWriterError(f"JSON parse failed: {exc}") from exc

    if not isinstance(raw, list) or not raw:
        raise BeatWriterError("expected a non-empty JSON array")

    beats: list[Beat] = []
    for i, item in enumerate(raw):
        if not isinstance(item, dict):
            raise BeatWriterError(f"beats[{i}] not an object")
        try:
            beats.append(Beat(
                id=str(item["id"]),
                text=str(item["text"]).strip(),
                role=str(item["role"]),
                emphasis=str(item["emphasis"]),
                shot_intent=str(item.get("shot_intent", "")).strip(),
                target_seconds=float(item["target_seconds"]),
            ))
        except (KeyError, ValueError) as exc:
            raise BeatWriterError(f"beats[{i}] invalid: {exc}") from exc
    return beats


def _validate(beats: list[Beat], *, allowed_roles: list[str] | None = None) -> None:
    if not 4 <= len(beats) <= 6:
        raise BeatWriterError(f"want 4-6 beats, got {len(beats)}")

    allowed = set(allowed_roles) if allowed_roles else _VALID_ROLES

    for b in beats:
        if b.role not in _VALID_ROLES:
            raise BeatWriterError(f"beat {b.id}: role={b.role!r} not in {sorted(_VALID_ROLES)}")
        if b.role not in allowed:
            raise BeatWriterError(
                f"beat {b.id}: role={b.role!r} not in allowed_roles {sorted(allowed)}"
            )
        if b.emphasis not in _VALID_EMPHASIS:
            raise BeatWriterError(f"beat {b.id}: emphasis={b.emphasis!r} invalid")
        if "[" in b.text or "]" in b.text:
            raise BeatWriterError(f"beat {b.id}: text contains markers (square brackets)")

    total = sum(b.target_seconds for b in beats)
    if total > _MAX_TOTAL_SECONDS:
        raise BeatWriterError(f"total target_seconds={total:.1f} > {_MAX_TOTAL_SECONDS}")

    non_presenter = sum(1 for b in beats if b.role != "presenter")
    if non_presenter / len(beats) < _MIN_NON_PRESENTER_FRACTION:
        raise BeatWriterError(
            f"only {non_presenter}/{len(beats)} beats are non-presenter; need >= "
            f"{int(_MIN_NON_PRESENTER_FRACTION * 100)}%"
        )

    first = beats[0]
    if first.emphasis != "high":
        raise BeatWriterError(f"first beat must have emphasis=high, got {first.emphasis!r}")
    if first.target_seconds > _MAX_FIRST_BEAT_SECONDS:
        raise BeatWriterError(
            f"first beat target_seconds={first.target_seconds:.1f} > {_MAX_FIRST_BEAT_SECONDS}"
        )

    for b in beats:
        if b.role == "presenter" and b.target_seconds > _MAX_PRESENTER_BEAT_SECONDS:
            raise BeatWriterError(
                f"beat {b.id}: presenter target_seconds={b.target_seconds:.1f} > "
                f"{_MAX_PRESENTER_BEAT_SECONDS}s ceiling"
            )
        if b.target_seconds > _MAX_BEAT_SECONDS:
            raise BeatWriterError(
                f"beat {b.id}: target_seconds={b.target_seconds:.1f} > "
                f"{_MAX_BEAT_SECONDS}s ceiling (split into two single-sentence beats)"
            )


# --- prompt ---------------------------------------------------------------


def _build_prompt(
    brief: ReelBrief,
    reference_text: str | None,
    reference_role_sequence: list[str] | None,
    allowed_roles: list[str] | None = None,
) -> str:
    parts = [
        "## Brief\n",
        f"Day: {brief.day_number}\n",
        f"Date: {brief.date}\n",
        f"Voice direction: {brief.voice_direction}\n",
        f"Total target seconds (approx): {brief.total_seconds:.1f}\n\n",
    ]
    if brief.setup_description:
        parts.append(f"Setup/scene context:\n{brief.setup_description}\n\n")
    if brief.script_text:
        parts.append(
            "Existing script (use as topic grounding; you may re-shape into beats):\n"
            f"{brief.script_text}\n\n"
        )

    if allowed_roles:
        parts.append(
            f"## Role restriction\nEVERY beat must use role ∈ {sorted(allowed_roles)}.\n"
            "Do not emit roles outside this set even if the script feels face-on.\n\n"
        )

    if reference_text:
        parts.append("## Reference reel transcript (mirror its shape, not its content)\n")
        parts.append(reference_text[:1500] + "\n\n")
    if reference_role_sequence:
        parts.append(
            f"Reference reel role cadence: {reference_role_sequence}\n\n"
        )

    parts.append("## Response\n")
    parts.append(_RESPONSE_CONTRACT)
    return "".join(parts)
